//! Oracle differential for the filters19 filters (random, repeatfields,
//! shear, shuffleframes, shuffleplanes).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w71_filters19` from pinned
//! rawvideo inputs at 64x48, rate 1, every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and `-f rawvideo`.
//! `-cpuflags 0` disables the x86 SIMD paths so the scalar C reference is
//! what the port is compared against; `-filter_threads 1` forces a single
//! slice job. `-fps_mode passthrough` is required because `random` and
//! `shuffleframes` output frames out of pts order and `repeatfields` emits
//! `AV_NOPTS_VALUE` timestamps, which the CLI's default vsync would drop.
//!
//! Inputs (`ffmpeg -f lavfi -i SRC=size=64x48:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`) use `testsrc2`. Filter runs re-read the raw input (`-f
//! rawvideo -pix_fmt F -s 64x48 -r 1`) and apply the matching `-vf` chain:
//!
//! * `random=frames=3:seed=42`, `random=frames=2:seed=7`,
//!   `random=frames=5:seed=42` on 6 input frames;
//! * `repeatfields` on 4 input frames;
//! * `shear=...` chains (bilinear/nearest, negative factors, fill colours);
//! * `shuffleframes=0|2|1`, `1|0|2`, `2|-1|0`, `0|0|0` and the default on 6
//!   input frames;
//! * `shuffleplanes=...` permutations, including the duplicate-plane copy
//!   path.
//!
//! All rawvideo comparisons are byte-exact.

use rustmpeg_filter::filters15::{run_stream, StreamFilter};
use rustmpeg_filter::filters19::{
    RandomFilter, RepeatFieldsFilter, ShearFilter, ShuffleFramesFilter, ShufflePlanesFilter,
    AVCOL_RANGE_JPEG,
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

// inputs
fixture!(in_t2_yuv420p, "f19_in_t2_yuv420p.hex");
fixture!(in_t2_yuv420p_4f, "f19_in_t2_yuv420p_4f.hex");
fixture!(in_t2_yuv420p_6f, "f19_in_t2_yuv420p_6f.hex");
fixture!(in_t2_rgb24, "f19_in_t2_rgb24.hex");
fixture!(in_t2_gray, "f19_in_t2_gray.hex");
fixture!(in_t2_gbrp, "f19_in_t2_gbrp.hex");
fixture!(in_t2_yuva420p, "f19_in_t2_yuva420p.hex");
fixture!(in_t2_yuv420p_odd, "f19_in_t2_yuv420p_odd.hex");
fixture!(in_t2_yuv410p, "f19_in_t2_yuv410p.hex");
fixture!(in_t2_nv12, "f19_in_t2_nv12.hex");

// random
fixture!(random_f3_s42_yuv420p, "f19_random_f3_s42_yuv420p.hex");
fixture!(random_f2_s7_yuv420p, "f19_random_f2_s7_yuv420p.hex");
fixture!(random_f5_s42_yuv420p, "f19_random_f5_s42_yuv420p.hex");
fixture!(random_f10_s42_yuv420p, "f19_random_f10_s42_yuv420p.hex");

// repeatfields
fixture!(repeatfields_yuv420p, "f19_repeatfields_yuv420p.hex");
fixture!(repeatfields_gray, "f19_repeatfields_gray.hex");
fixture!(repeatfields_odd_yuv420p, "f19_repeatfields_odd_yuv420p.hex");

// shear
fixture!(shear_bl_yuv420p, "f19_shear_bl_yuv420p.hex");
fixture!(shear_nn_yuv420p, "f19_shear_nn_yuv420p.hex");
fixture!(shear_bl_neg_yuv420p, "f19_shear_bl_neg_yuv420p.hex");
fixture!(shear_red_yuv420p, "f19_shear_red_yuv420p.hex");
fixture!(shear_zero_yuv420p, "f19_shear_zero_yuv420p.hex");
fixture!(shear_bl_gray, "f19_shear_bl_gray.hex");
fixture!(shear_bl_gbrp, "f19_shear_bl_gbrp.hex");
fixture!(shear_bl_yuva420p, "f19_shear_bl_yuva420p.hex");
fixture!(shear_bl_odd_yuv420p, "f19_shear_bl_odd_yuv420p.hex");
fixture!(shear_bl_yuv410p, "f19_shear_bl_yuv410p.hex");

// shuffleframes
fixture!(
    shuffleframes_021_yuv420p,
    "f19_shuffleframes_021_yuv420p.hex"
);
fixture!(
    shuffleframes_102_yuv420p,
    "f19_shuffleframes_102_yuv420p.hex"
);
fixture!(
    shuffleframes_skip_yuv420p,
    "f19_shuffleframes_skip_yuv420p.hex"
);
fixture!(
    shuffleframes_dup_yuv420p,
    "f19_shuffleframes_dup_yuv420p.hex"
);
fixture!(
    shuffleframes_default_yuv420p,
    "f19_shuffleframes_default_yuv420p.hex"
);
fixture!(
    shuffleframes_partial_yuv420p,
    "f19_shuffleframes_partial_yuv420p.hex"
);

// shuffleplanes
fixture!(
    shuffleplanes_0210_yuv420p,
    "f19_shuffleplanes_0210_yuv420p.hex"
);
fixture!(shuffleplanes_gbrp, "f19_shuffleplanes_gbrp.hex");
fixture!(shuffleplanes_yuva420p, "f19_shuffleplanes_yuva420p.hex");
fixture!(
    shuffleplanes_dup_yuva420p,
    "f19_shuffleplanes_dup_yuva420p.hex"
);
fixture!(shuffleplanes_rgb24, "f19_shuffleplanes_rgb24.hex");
fixture!(shuffleplanes_gray, "f19_shuffleplanes_gray.hex");
fixture!(shuffleplanes_nv12, "f19_shuffleplanes_nv12.hex");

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

/// Run frames through a filter's `filter_frame` entry point.
fn run_frames<F: FilterInstance + ?Sized>(
    flt: &mut F,
    link: &Link,
    frames: Vec<AVFrame>,
) -> Vec<u8> {
    flt.configure(link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames.into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        let o = flt.filter_frame(link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    run_frames(flt, &link_for(fmt, w, h), frames_from_raw(fmt, w, h, raw))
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

// ----------------------------------------------------------------- random

#[test]
fn oracle_random() {
    for (args, want, name) in [
        (
            "frames=3:seed=42",
            random_f3_s42_yuv420p(),
            "random frames=3 seed=42",
        ),
        (
            "frames=2:seed=7",
            random_f2_s7_yuv420p(),
            "random frames=2 seed=7",
        ),
        (
            "frames=5:seed=42",
            random_f5_s42_yuv420p(),
            "random frames=5 seed=42",
        ),
        (
            // cache larger than the input: the EOF drain emits all frames
            // in reverse slot order.
            "frames=10:seed=42",
            random_f10_s42_yuv420p(),
            "random frames=10 seed=42",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = RandomFilter::parse(args).expect("parse random");
        let got = run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 64, 48, &in_t2_yuv420p_6f());
        assert_bytes_eq(name, &got, &want);
    }
}

// ----------------------------------------------------------- repeatfields

#[test]
fn oracle_repeatfields() {
    for (fmt, raw, want, name) in [
        (
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p_4f(),
            repeatfields_yuv420p(),
            "repeatfields yuv420p",
        ),
        (
            AV_PIX_FMT_GRAY8,
            in_t2_gray(),
            repeatfields_gray(),
            "repeatfields gray",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = RepeatFieldsFilter::parse("").expect("parse repeatfields");
        assert_bytes_eq(
            name,
            &run_stream_video(f.as_mut(), fmt, 64, 48, &raw),
            &want,
        );
    }
}

// ------------------------------------------------------------------ shear

#[test]
fn oracle_shear() {
    for (args, fmt, raw, want, name) in [
        (
            "shx=0.2:shy=0.1",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shear_bl_yuv420p(),
            "shear bilinear yuv420p",
        ),
        (
            "shx=0.2:shy=0.1:interp=nearest",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shear_nn_yuv420p(),
            "shear nearest yuv420p",
        ),
        (
            "shx=-0.2:shy=-0.1",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shear_bl_neg_yuv420p(),
            "shear bilinear negative yuv420p",
        ),
        (
            "shx=0.2:shy=0.1:fillcolor=red",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shear_red_yuv420p(),
            "shear red fill yuv420p",
        ),
        (
            "0",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shear_zero_yuv420p(),
            "shear zero yuv420p",
        ),
        (
            "shx=0.2:shy=0.1",
            AV_PIX_FMT_GBRP,
            in_t2_gbrp(),
            shear_bl_gbrp(),
            "shear bilinear gbrp",
        ),
        (
            "shx=0.2:shy=0.1",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            shear_bl_yuva420p(),
            "shear bilinear yuva420p",
        ),
        (
            // 4x4 chroma subsampling.
            "shx=0.2:shy=0.1",
            AV_PIX_FMT_YUV410P,
            in_t2_yuv410p(),
            shear_bl_yuv410p(),
            "shear bilinear yuv410p",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ShearFilter::parse(args).expect("parse shear");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

/// The rawvideo demuxer tags `gray` frames as full range (`pc`), so
/// `ff_draw_init_from_link` uses `AVCOL_RANGE_JPEG` for the fill colour.
#[test]
fn oracle_shear_gray_pc_range() {
    let mut f = ShearFilter::parse("shx=0.2:shy=0.1").expect("parse shear");
    f.color_range = AVCOL_RANGE_JPEG;
    assert_bytes_eq(
        "shear gray (pc range)",
        &run_video(f.as_mut(), AV_PIX_FMT_GRAY8, 64, 48, &in_t2_gray()),
        &shear_bl_gray(),
    );
}

// ---------------------------------------------------------- shuffleframes

#[test]
fn oracle_shuffleframes() {
    for (args, raw, want, name) in [
        (
            "0|2|1",
            in_t2_yuv420p_6f(),
            shuffleframes_021_yuv420p(),
            "shuffleframes 0|2|1",
        ),
        (
            "1|0|2",
            in_t2_yuv420p_6f(),
            shuffleframes_102_yuv420p(),
            "shuffleframes 1|0|2",
        ),
        (
            "2|-1|0",
            in_t2_yuv420p_6f(),
            shuffleframes_skip_yuv420p(),
            "shuffleframes 2|-1|0",
        ),
        (
            "0|0|0",
            in_t2_yuv420p_6f(),
            shuffleframes_dup_yuv420p(),
            "shuffleframes 0|0|0",
        ),
        (
            "",
            in_t2_yuv420p_6f(),
            shuffleframes_default_yuv420p(),
            "shuffleframes default",
        ),
        (
            // one full group from 3 frames: the last frame stays buffered
            // and is dropped at EOF.
            "1|0",
            in_t2_yuv420p(),
            shuffleframes_partial_yuv420p(),
            "shuffleframes 1|0 partial group",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ShuffleFramesFilter::parse(args).expect("parse shuffleframes");
        let got = run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 64, 48, &raw);
        assert_bytes_eq(name, &got, &want);
    }
}

// ---------------------------------------------------------- shuffleplanes

#[test]
fn oracle_shuffleplanes() {
    for (args, fmt, raw, want, name) in [
        (
            "0:2:1:0",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            shuffleplanes_0210_yuv420p(),
            "shuffleplanes 0:2:1:0 yuv420p",
        ),
        (
            "0:2:1:2",
            AV_PIX_FMT_GBRP,
            in_t2_gbrp(),
            shuffleplanes_gbrp(),
            "shuffleplanes 0:2:1:2 gbrp",
        ),
        (
            "0:2:1:3",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            shuffleplanes_yuva420p(),
            "shuffleplanes 0:2:1:3 yuva420p",
        ),
        (
            "3:1:2:3",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            shuffleplanes_dup_yuva420p(),
            "shuffleplanes 3:1:2:3 yuva420p (copy)",
        ),
        (
            "0:0:0:0",
            AV_PIX_FMT_RGB24,
            in_t2_rgb24(),
            shuffleplanes_rgb24(),
            "shuffleplanes 0:0:0:0 rgb24 (copy)",
        ),
        (
            "0:0:0:0",
            AV_PIX_FMT_GRAY8,
            in_t2_gray(),
            shuffleplanes_gray(),
            "shuffleplanes 0:0:0:0 gray (copy)",
        ),
        (
            // semi-planar: plane 1 maps to itself twice, copy path.
            "0:1:1:0",
            AV_PIX_FMT_NV12,
            in_t2_nv12(),
            shuffleplanes_nv12(),
            "shuffleplanes 0:1:1:0 nv12 (copy)",
        ),
    ] {
        eprintln!("case: {name}");
        let mut f = ShufflePlanesFilter::parse(args).expect("parse shuffleplanes");
        assert_bytes_eq(name, &run_video(f.as_mut(), fmt, 64, 48, &raw), &want);
    }
}

/// Odd 63x47 dimensions: chroma plane heights are ceil-shifted, and
/// repeatfields copies `planeheight/2` rows (floor division) per field.
#[test]
fn oracle_odd_dimensions() {
    let raw = in_t2_yuv420p_odd();
    let mut f = RepeatFieldsFilter::parse("").expect("parse repeatfields");
    assert_bytes_eq(
        "repeatfields odd yuv420p",
        &run_stream_video(f.as_mut(), AV_PIX_FMT_YUV420P, 63, 47, &raw),
        &repeatfields_odd_yuv420p(),
    );
    let mut f = ShearFilter::parse("shx=0.2:shy=0.1").expect("parse shear");
    assert_bytes_eq(
        "shear odd yuv420p",
        &run_video(f.as_mut(), AV_PIX_FMT_YUV420P, 63, 47, &raw),
        &shear_bl_odd_yuv420p(),
    );
}

// -------------------------------------------------------- option handling

#[test]
fn filter_registration_and_rejections() {
    for spec in [
        "random=frames=2",
        "repeatfields",
        "shear=shx=0.5",
        "shuffleframes=0|1",
        "shuffleplanes=0:1:2:3",
    ] {
        assert!(
            rustmpeg_filter::filters19::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters19::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters19::create_filter("nope").is_err());

    // shear's pix_fmts[] list has no packed RGB format.
    let mut f = ShearFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48))
            .unwrap_err(),
        -22
    );
    // repeatfields only accepts its 6 listed formats (yuvj variants differ).
    let mut f = RepeatFieldsFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUVJ420P, 64, 48))
            .unwrap_err(),
        -22
    );
    // default shuffleplanes map only negotiates 4-plane formats.
    let mut f = ShufflePlanesFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48))
            .unwrap_err(),
        -22
    );
    let mut f = ShufflePlanesFilter::parse("0:2:1:0").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)).is_ok());
}
