//! Oracle differential for the filters29 filters (field, separatefields,
//! dblur, tile, lumakey).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w85_filters29` from pinned
//! rawvideo inputs at 32x24 (the odd-height input is 32x25), rate 1, every
//! run with `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Every case is a byte-exact comparison of the full rawvideo output stream.
//! The oracle runs were one rawvideo input with `-vf "<filter>=..."`:
//!
//! * `field`: `field`, `field=top`, `field=bottom`, ... (output height is
//!   `(h + 1) / 2` for the top field, `h / 2` for the bottom one).
//! * `separatefields`: `separatefields` and, for the field-flag paths,
//!   `setfield=tff,separatefields` / `setfield=bff,separatefields` (the Rust
//!   test sets the same frame flags on its inputs).
//! * `dblur`: `dblur`, `dblur=angle=...:radius=...:planes=...`.
//! * `tile`: `tile`, `tile=2x2`, `tile=layout=...:margin=...` ... (multi-frame
//!   buffering; several cases emit more than one output frame).
//! * `lumakey`: `lumakey`, `lumakey=threshold=...:tolerance=...:softness=...`.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`; the odd
//! input is `testsrc2=size=32x26` cropped to 32x25 with `crop=...:exact=1`.
//! The `yuva*` inputs carry alpha 255 everywhere (the format conversion from
//! the opaque testsrc2 output), which `lumakey` only rewrites inside its luma
//! window.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters29::{
    DBlurFilter, FieldFilter, LumakeyFilter, SeparateFieldsFilter, TileFilter,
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

// inputs
fixture!(in_yuv420p, "f29_in_yuv420p.hex");
fixture!(in_yuv420p_8f, "f29_in_yuv420p_8f.hex");
fixture!(in_rgb24, "f29_in_rgb24.hex");
fixture!(in_gray, "f29_in_gray.hex");
fixture!(in_yuv444p, "f29_in_yuv444p.hex");
fixture!(in_yuva420p, "f29_in_yuva420p.hex");
fixture!(in_yuva422p, "f29_in_yuva422p.hex");
fixture!(in_yuva444p, "f29_in_yuva444p.hex");
fixture!(in_gbrp, "f29_in_gbrp.hex");
fixture!(in_yuv422p, "f29_in_yuv422p.hex");
fixture!(in_yuv410p, "f29_in_yuv410p.hex");
fixture!(in_yuvj420p, "f29_in_yuvj420p.hex");
fixture!(in_yuv420p_odd, "f29_in_yuv420p_odd.hex");

// field
fixture!(field_default_yuv420p, "f29_field_default_yuv420p.hex");
fixture!(field_top_yuv420p, "f29_field_top_yuv420p.hex");
fixture!(field_bottom_yuv420p, "f29_field_bottom_yuv420p.hex");
fixture!(field_bottom_rgb24, "f29_field_bottom_rgb24.hex");
fixture!(field_top_gray, "f29_field_top_gray.hex");
fixture!(field_bottom_yuv444p, "f29_field_bottom_yuv444p.hex");
fixture!(field_top_yuv410p, "f29_field_top_yuv410p.hex");
fixture!(field_bottom_yuv422p, "f29_field_bottom_yuv422p.hex");
fixture!(field_bottom_odd_yuv420p, "f29_field_bottom_odd_yuv420p.hex");
fixture!(field_bottom_yuva420p, "f29_field_bottom_yuva420p.hex");

// separatefields
fixture!(sep_default_yuv420p, "f29_sep_default_yuv420p.hex");
fixture!(sep_default_rgb24, "f29_sep_default_rgb24.hex");
fixture!(sep_default_gray, "f29_sep_default_gray.hex");
fixture!(sep_tff_yuv420p, "f29_sep_tff_yuv420p.hex");
fixture!(sep_bff_yuv420p, "f29_sep_bff_yuv420p.hex");
fixture!(sep_default_yuv410p, "f29_sep_default_yuv410p.hex");
fixture!(sep_default_yuva420p, "f29_sep_default_yuva420p.hex");

// dblur
fixture!(dblur_default_yuv420p, "f29_dblur_default_yuv420p.hex");
fixture!(dblur_angle0_yuv420p, "f29_dblur_angle0_yuv420p.hex");
fixture!(dblur_angle90_r3_yuv420p, "f29_dblur_angle90_r3_yuv420p.hex");
fixture!(
    dblur_angle305_r125_yuv420p,
    "f29_dblur_angle305_r125_yuv420p.hex"
);
fixture!(dblur_r0_yuv420p, "f29_dblur_r0_yuv420p.hex");
fixture!(dblur_planes1_yuv420p, "f29_dblur_planes1_yuv420p.hex");
fixture!(dblur_planes2_yuv420p, "f29_dblur_planes2_yuv420p.hex");
fixture!(dblur_planes4_yuva420p, "f29_dblur_planes4_yuva420p.hex");
fixture!(dblur_default_gray, "f29_dblur_default_gray.hex");
fixture!(dblur_default_gbrp, "f29_dblur_default_gbrp.hex");
fixture!(dblur_default_yuv444p, "f29_dblur_default_yuv444p.hex");
fixture!(dblur_default_yuvj420p, "f29_dblur_default_yuvj420p.hex");
fixture!(
    dblur_angle123_r75_yuv410p,
    "f29_dblur_angle123_r75_yuv410p.hex"
);
fixture!(dblur_pos_yuv420p, "f29_dblur_pos_yuv420p.hex");

// tile
fixture!(tile_default_yuv420p, "f29_tile_default_yuv420p.hex");
fixture!(tile_2x2_yuv420p, "f29_tile_2x2_yuv420p.hex");
fixture!(tile_2x2_margin3_yuv420p, "f29_tile_2x2_margin3_yuv420p.hex");
fixture!(
    tile_2x2_padding2_yuv420p,
    "f29_tile_2x2_padding2_yuv420p.hex"
);
fixture!(tile_2x2_red_rgb24, "f29_tile_2x2_red_rgb24.hex");
fixture!(
    tile_2x2_blue_m1_p1_yuv420p,
    "f29_tile_2x2_blue_m1_p1_yuv420p.hex"
);
fixture!(tile_3x1_yuv420p, "f29_tile_3x1_yuv420p.hex");
fixture!(
    tile_2x2_overlap1_yuv420p,
    "f29_tile_2x2_overlap1_yuv420p.hex"
);
fixture!(
    tile_2x2_initpad1_yuv420p,
    "f29_tile_2x2_initpad1_yuv420p.hex"
);
fixture!(tile_2x2_nbf3_yuv420p, "f29_tile_2x2_nbf3_yuv420p.hex");
fixture!(tile_2x2_gbrp, "f29_tile_2x2_gbrp.hex");
fixture!(
    tile_2x2_initpad1_overlap1_yuv420p,
    "f29_tile_2x2_initpad1_overlap1_yuv420p.hex"
);

// lumakey
fixture!(lumakey_default_yuva420p, "f29_lumakey_default_yuva420p.hex");
fixture!(lumakey_thr05_yuva420p, "f29_lumakey_thr05_yuva420p.hex");
fixture!(
    lumakey_thr03_tol02_yuva420p,
    "f29_lumakey_thr03_tol02_yuva420p.hex"
);
fixture!(lumakey_soft02_yuva420p, "f29_lumakey_soft02_yuva420p.hex");
fixture!(
    lumakey_thr05_tol04_soft01_yuva420p,
    "f29_lumakey_thr05_tol04_soft01_yuva420p.hex"
);
fixture!(lumakey_default_yuva444p, "f29_lumakey_default_yuva444p.hex");
fixture!(lumakey_default_yuva422p, "f29_lumakey_default_yuva422p.hex");
fixture!(lumakey_pos_yuva420p, "f29_lumakey_pos_yuva420p.hex");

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
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

/// Run a stream filter (possibly many outputs per input) and flush at EOF.
fn run_stream_video<F: rustmpeg_filter::filters15::StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    run_stream_video_flags(flt, fmt, w, h, raw, 0)
}

/// Same, tagging every input frame with `flags` (setfield-style).
fn run_stream_video_flags<F: rustmpeg_filter::filters15::StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    flags: i32,
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames: Vec<AVFrame> = tagged_frames(fmt, w, h, raw, &link)
        .into_iter()
        .map(|mut fr| {
            fr.flags = flags;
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

// ------------------------------------------------------------------ tests

#[test]
fn option_ranges_and_defaults() {
    // field
    assert_eq!(FieldFilter::parse("").expect("field").type_, 0);
    assert_eq!(FieldFilter::parse("top").unwrap().type_, 0);
    assert_eq!(FieldFilter::parse("bottom").unwrap().type_, 1);
    assert_eq!(FieldFilter::parse("type=1").unwrap().type_, 1);
    assert_eq!(FieldFilter::parse("type=bottom").unwrap().type_, 1);
    assert!(FieldFilter::parse("type=2").is_err());
    assert!(FieldFilter::parse("type=-1").is_err());
    assert!(FieldFilter::parse("type=bottom2").is_err());
    assert!(FieldFilter::parse("bogus=1").is_err());

    // separatefields has no options
    assert!(SeparateFieldsFilter::parse("").is_ok());
    assert!(SeparateFieldsFilter::parse("x=1").is_err());

    // dblur
    let d = DBlurFilter::parse("").expect("dblur");
    assert_eq!((d.angle, d.radius, d.planes), (45.0, 5.0, 0xF));
    let d = DBlurFilter::parse("90:2:1").expect("dblur pos");
    assert_eq!((d.angle, d.radius, d.planes), (90.0, 2.0, 1));
    assert!(DBlurFilter::parse("angle=360").is_ok());
    assert!(DBlurFilter::parse("angle=361").is_err());
    assert!(DBlurFilter::parse("radius=8192").is_ok());
    assert!(DBlurFilter::parse("radius=-1").is_err());
    assert!(DBlurFilter::parse("planes=16").is_err());
    assert!(DBlurFilter::parse("bogus=1").is_err());

    // tile
    let t = TileFilter::parse("").expect("tile");
    assert_eq!(
        (
            t.w,
            t.h,
            t.nb_frames,
            t.margin,
            t.padding,
            t.overlap,
            t.init_padding
        ),
        (6, 5, 30, 0, 0, 0, 0)
    );
    assert_eq!(t.rgba_color, [0, 0, 0, 255]);
    assert_eq!((t.color_range, t.colorspace), (0, 2));
    let t = TileFilter::parse("2x2").expect("tile pos");
    assert_eq!((t.w, t.h, t.nb_frames, t.current()), (2, 2, 4, 0));
    let t = TileFilter::parse(
        "layout=3x2:nb_frames=5:margin=2:padding=1:color=red@0.5:overlap=1:init_padding=1",
    )
    .expect("tile opts");
    assert_eq!(
        (
            t.w,
            t.h,
            t.nb_frames,
            t.margin,
            t.padding,
            t.overlap,
            t.init_padding,
            t.current()
        ),
        (3, 2, 5, 2, 1, 1, 1, 1)
    );
    assert_eq!(t.rgba_color, [255, 0, 0, 127]);
    let t = TileFilter::parse("layout=ntsc").expect("named layout");
    assert_eq!((t.w, t.h, t.nb_frames), (720, 480, 345_600));
    // overlap is clamped below nb_frames
    assert_eq!(
        TileFilter::parse("layout=2x2:overlap=9").unwrap().overlap,
        3
    );
    // init_padding >= nb_frames only warns: current stays 0
    let t = TileFilter::parse("layout=2x2:init_padding=9").unwrap();
    assert_eq!((t.init_padding, t.current()), (9, 0));
    assert!(TileFilter::parse("layout=0x5").is_err());
    assert!(TileFilter::parse("nb_frames=31").is_err());
    assert!(TileFilter::parse("margin=1025").is_err());
    assert!(TileFilter::parse("padding=-1").is_err());
    assert!(TileFilter::parse("color=bogus").is_err());
    assert!(TileFilter::parse("bogus=1").is_err());
    // the padding overflow check from init()
    assert!(TileFilter::parse("layout=2147483647x2:padding=1024").is_err());

    // lumakey
    let l = LumakeyFilter::parse("").expect("lumakey");
    assert_eq!((l.threshold, l.tolerance, l.softness), (0.0, 0.01, 0.0));
    let l = LumakeyFilter::parse("0.5:0.2:0.3").expect("lumakey pos");
    assert_eq!((l.threshold, l.tolerance, l.softness), (0.5, 0.2, 0.3));
    assert!(LumakeyFilter::parse("threshold=1").is_ok());
    assert!(LumakeyFilter::parse("threshold=1.1").is_err());
    assert!(LumakeyFilter::parse("tolerance=-0.1").is_err());
    assert!(LumakeyFilter::parse("softness=1.5").is_err());
    assert!(LumakeyFilter::parse("bogus=1").is_err());
}

#[test]
fn configure_errors() {
    // field: zero output height for a 1-line input
    let mut f = FieldFilter::parse("bottom").expect("field");
    assert!(
        f.configure_output(&link_for(AV_PIX_FMT_YUV420P, 32, 1))
            .is_err()
    );
    // field: incomplete bottom chroma field (yuv410p: h=3 -> chroma 1 > 0)
    let mut f = FieldFilter::parse("bottom").expect("field");
    assert!(
        f.configure_output(&link_for(AV_PIX_FMT_YUV410P, 32, 3))
            .is_err()
    );
    let mut f = FieldFilter::parse("top").expect("field");
    assert!(
        f.configure_output(&link_for(AV_PIX_FMT_YUV410P, 32, 3))
            .is_ok()
    );

    // separatefields: odd height / odd chroma height
    let mut s = SeparateFieldsFilter::parse("").expect("sep");
    assert!(
        s.configure_output(&link_for(AV_PIX_FMT_YUV420P, 32, 25))
            .is_err()
    );
    let mut s = SeparateFieldsFilter::parse("").expect("sep");
    assert!(
        s.configure_output(&link_for(AV_PIX_FMT_YUV410P, 32, 2))
            .is_err()
    );
    let mut s = SeparateFieldsFilter::parse("").expect("sep");
    assert!(
        s.configure_output(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_ok()
    );

    // dblur: format list + 8-bit only
    let mut d = DBlurFilter::parse("").expect("dblur");
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut d = DBlurFilter::parse("").expect("dblur");
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    let mut d = DBlurFilter::parse("").expect("dblur");
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_ok()
    );

    // tile: draw formats (8-bit path only)
    let mut t = TileFilter::parse("layout=2x2").expect("tile");
    assert!(
        t.configure_output(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    let mut t = TileFilter::parse("layout=2x2").expect("tile");
    assert!(
        t.configure_output(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_ok()
    );
    let mut t = TileFilter::parse("layout=2x2:color=red").expect("tile");
    assert!(
        t.configure_output(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_ok()
    );

    // lumakey: only alpha YUVA formats
    let mut l = LumakeyFilter::parse("").expect("lumakey");
    assert!(
        l.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );
    let mut l = LumakeyFilter::parse("").expect("lumakey");
    assert!(
        l.configure_input(&link_for(AV_PIX_FMT_YUVA420P, 32, 24))
            .is_ok()
    );
}

#[test]
fn oracle_field() {
    for (args, fmt, w, h, input, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            field_default_yuv420p(),
            "field default",
        ),
        (
            "top",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            field_top_yuv420p(),
            "field top",
        ),
        (
            "bottom",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            field_bottom_yuv420p(),
            "field bottom",
        ),
        (
            "bottom",
            AV_PIX_FMT_RGB24,
            32,
            24,
            in_rgb24(),
            field_bottom_rgb24(),
            "field bottom rgb24",
        ),
        (
            "top",
            AV_PIX_FMT_GRAY8,
            32,
            24,
            in_gray(),
            field_top_gray(),
            "field top gray",
        ),
        (
            "bottom",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            field_bottom_yuv444p(),
            "field bottom yuv444p",
        ),
        (
            "top",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p(),
            field_top_yuv410p(),
            "field top yuv410p",
        ),
        (
            "bottom",
            AV_PIX_FMT_YUV422P,
            32,
            24,
            in_yuv422p(),
            field_bottom_yuv422p(),
            "field bottom yuv422p",
        ),
        (
            "bottom",
            AV_PIX_FMT_YUV420P,
            32,
            25,
            in_yuv420p_odd(),
            field_bottom_odd_yuv420p(),
            "field bottom odd",
        ),
        (
            "bottom",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p(),
            field_bottom_yuva420p(),
            "field bottom yuva420p",
        ),
    ] {
        let mut f = FieldFilter::parse(args).expect("field");
        let got = run_video(&mut *f, fmt, w, h, &input);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_separatefields() {
    use frame_flag::{INTERLACED, TOP_FIELD_FIRST};
    for (fmt, w, h, input, flags, want, name) in [
        (
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            0,
            sep_default_yuv420p(),
            "separatefields yuv420p",
        ),
        (
            AV_PIX_FMT_RGB24,
            32,
            24,
            in_rgb24(),
            0,
            sep_default_rgb24(),
            "separatefields rgb24",
        ),
        (
            AV_PIX_FMT_GRAY8,
            32,
            24,
            in_gray(),
            0,
            sep_default_gray(),
            "separatefields gray",
        ),
        (
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            INTERLACED | TOP_FIELD_FIRST,
            sep_tff_yuv420p(),
            "separatefields tff",
        ),
        (
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p(),
            INTERLACED,
            sep_bff_yuv420p(),
            "separatefields bff",
        ),
        (
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p(),
            0,
            sep_default_yuv410p(),
            "separatefields yuv410p",
        ),
        (
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            in_yuva420p(),
            0,
            sep_default_yuva420p(),
            "separatefields yuva420p",
        ),
    ] {
        let mut f = SeparateFieldsFilter::parse("").expect("sep");
        let got = run_stream_video_flags(&mut *f, fmt, w, h, &input, flags);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_dblur() {
    for (args, fmt, input, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_default_yuv420p(),
            "dblur default",
        ),
        (
            "angle=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_angle0_yuv420p(),
            "dblur angle 0",
        ),
        (
            "angle=90:radius=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_angle90_r3_yuv420p(),
            "dblur angle 90 radius 3",
        ),
        (
            "angle=30.5:radius=1.25",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_angle305_r125_yuv420p(),
            "dblur angle 30.5 radius 1.25",
        ),
        (
            "radius=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_r0_yuv420p(),
            "dblur radius 0",
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_planes1_yuv420p(),
            "dblur planes 1",
        ),
        (
            "planes=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_planes2_yuv420p(),
            "dblur planes 2",
        ),
        (
            "planes=4",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            dblur_planes4_yuva420p(),
            "dblur planes 4 yuva",
        ),
        (
            "",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            dblur_default_gray(),
            "dblur gray",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            dblur_default_gbrp(),
            "dblur gbrp",
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            dblur_default_yuv444p(),
            "dblur yuv444p",
        ),
        (
            "",
            AV_PIX_FMT_YUVJ420P,
            in_yuvj420p(),
            dblur_default_yuvj420p(),
            "dblur yuvj420p",
        ),
        (
            "angle=123:radius=7.5",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            dblur_angle123_r75_yuv410p(),
            "dblur yuv410p",
        ),
        (
            "10:2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            dblur_pos_yuv420p(),
            "dblur positional",
        ),
    ] {
        let mut f = DBlurFilter::parse(args).expect("dblur");
        let got = run_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_tile() {
    for (args, fmt, input, want, name) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_default_yuv420p(),
            "tile default",
        ),
        (
            "2x2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_yuv420p(),
            "tile 2x2",
        ),
        (
            "layout=2x2:margin=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_margin3_yuv420p(),
            "tile 2x2 margin 3",
        ),
        (
            "layout=2x2:padding=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_padding2_yuv420p(),
            "tile 2x2 padding 2",
        ),
        (
            "layout=2x2:color=red",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
            tile_2x2_red_rgb24(),
            "tile 2x2 red rgb24",
        ),
        (
            "layout=2x2:color=blue:margin=1:padding=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_blue_m1_p1_yuv420p(),
            "tile 2x2 blue margin 1 padding 1",
        ),
        (
            "3x1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_3x1_yuv420p(),
            "tile 3x1",
        ),
        (
            "layout=2x2:overlap=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            tile_2x2_overlap1_yuv420p(),
            "tile 2x2 overlap 1",
        ),
        (
            "layout=2x2:init_padding=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_initpad1_yuv420p(),
            "tile 2x2 init_padding 1",
        ),
        (
            "layout=2x2:nb_frames=3",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            tile_2x2_nbf3_yuv420p(),
            "tile 2x2 nb_frames 3",
        ),
        (
            "2x2",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            tile_2x2_gbrp(),
            "tile 2x2 gbrp",
        ),
        (
            "layout=2x2:init_padding=1:overlap=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p_8f(),
            tile_2x2_initpad1_overlap1_yuv420p(),
            "tile 2x2 init_padding 1 overlap 1",
        ),
    ] {
        let mut f = TileFilter::parse(args).expect("tile");
        let got = run_stream_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(name, &got, &want);
    }
}

#[test]
fn oracle_lumakey() {
    for (args, fmt, input, want, name) in [
        (
            "",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_default_yuva420p(),
            "lumakey default",
        ),
        (
            "threshold=0.5",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_thr05_yuva420p(),
            "lumakey threshold 0.5",
        ),
        (
            "threshold=0.3:tolerance=0.2",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_thr03_tol02_yuva420p(),
            "lumakey threshold 0.3 tolerance 0.2",
        ),
        (
            "softness=0.2",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_soft02_yuva420p(),
            "lumakey softness 0.2",
        ),
        (
            "threshold=0.5:tolerance=0.4:softness=0.1",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_thr05_tol04_soft01_yuva420p(),
            "lumakey threshold 0.5 tolerance 0.4 softness 0.1",
        ),
        (
            "",
            AV_PIX_FMT_YUVA444P,
            in_yuva444p(),
            lumakey_default_yuva444p(),
            "lumakey yuva444p",
        ),
        (
            "",
            AV_PIX_FMT_YUVA422P,
            in_yuva422p(),
            lumakey_default_yuva422p(),
            "lumakey yuva422p",
        ),
        (
            "0.2:0.3:0.4",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            lumakey_pos_yuva420p(),
            "lumakey positional",
        ),
    ] {
        let mut f = LumakeyFilter::parse(args).expect("lumakey");
        let got = run_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(name, &got, &want);
    }
}
