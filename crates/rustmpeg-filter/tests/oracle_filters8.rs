//! Oracle differential for the filters8 filters
//! (boxblur / lut / lutrgb / maskedmerge / smartblur).
//!
//! Fixtures under `tests/fixtures/` (`f8_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w58_filters8`:
//!
//! * input: `testsrc=size=64x48:rate=25:duration=0.16` (4 frames) converted to
//!   yuv420p / yuv444p / rgb24 / rgba / gray / gbrp / yuva420p rawvideo; the
//!   rgba/yuva420p alpha planes carry a horizontal gradient (`geq`);
//! * maskedmerge inputs: base = the testsrc yuv420p stream, overlay =
//!   `smptebars`, mask = horizontal luma gradient (`geq`);
//! * reference: the same frames through `-cpuflags 0 -vf <filter>` (or
//!   `-filter_complex` for maskedmerge) to rawvideo of the same pixel format.
//!
//! Every ffmpeg invocation uses `-cpuflags 0` so the x86 SIMD variants cannot
//! diverge from the scalar C reference the port follows. All comparisons are
//! byte-exact; hex is decoded at test time so the tests are standalone.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters8::{MaskedMergeFilter, create_filter};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, PixDesc, av_pix_fmt_desc_get};

fn unhex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    assert!(b.len() % 2 == 0, "hex length");
    let mut out = Vec::with_capacity(b.len() / 2);
    let val = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("bad hex digit"),
        }
    };
    let mut i = 0;
    while i < b.len() {
        out.push((val(b[i]) << 4) | val(b[i + 1]));
        i += 2;
    }
    out
}

// ---------------------------------------------------------------- fixtures

const IN_YUV420P: &str = include_str!("fixtures/f8_in_yuv420p.hex");
const IN_YUV444P: &str = include_str!("fixtures/f8_in_yuv444p.hex");
const IN_RGB24: &str = include_str!("fixtures/f8_in_rgb24.hex");
const IN_RGBA: &str = include_str!("fixtures/f8_in_rgba.hex");
const IN_GRAY: &str = include_str!("fixtures/f8_in_gray.hex");
const IN_GBRP: &str = include_str!("fixtures/f8_in_gbrp.hex");
const IN_GRAY16LE: &str = include_str!("fixtures/f8_in_gray16le.hex");
const IN_YUV420P10LE: &str = include_str!("fixtures/f8_in_yuv420p10le.hex");
const IN_YUVA420P: &str = include_str!("fixtures/f8_in_yuva420p.hex");
const IN_MM_OVERLAY: &str = include_str!("fixtures/f8_in_mm_overlay.hex");
const IN_MM_MASK: &str = include_str!("fixtures/f8_in_mm_mask.hex");
const IN_MM_OVERLAY_GBRP: &str = include_str!("fixtures/f8_in_mm_overlay_gbrp.hex");
const IN_MM_MASK_GBRP: &str = include_str!("fixtures/f8_in_mm_mask_gbrp.hex");

const BOX_DEFAULT_YUV420P: &str = include_str!("fixtures/f8_out_box_default_yuv420p.hex");
const BOX_P3_YUV444P: &str = include_str!("fixtures/f8_out_box_p3_yuv444p.hex");
const BOX_EXPR_YUV420P: &str = include_str!("fixtures/f8_out_box_expr_yuv420p.hex");
const BOX_GRAY: &str = include_str!("fixtures/f8_out_box_gray.hex");
const BOX_GBRP: &str = include_str!("fixtures/f8_out_box_gbrp.hex");
const BOX_ALPHA_YUVA420P: &str = include_str!("fixtures/f8_out_box_alpha_yuva420p.hex");

const LUT_DEFAULT_YUV420P: &str = include_str!("fixtures/f8_out_lut_default_yuv420p.hex");
const LUT_EXPR_YUV420P: &str = include_str!("fixtures/f8_out_lut_expr_yuv420p.hex");
const LUT_GRAY: &str = include_str!("fixtures/f8_out_lut_gray.hex");
const LUT_YUVA420P: &str = include_str!("fixtures/f8_out_lut_yuva420p.hex");
const LUT_RGB24: &str = include_str!("fixtures/f8_out_lut_rgb24.hex");
const LUT_GAMMA_YUV420P: &str = include_str!("fixtures/f8_out_lut_gamma_yuv420p.hex");
const LUT_GRAY16LE: &str = include_str!("fixtures/f8_out_lut_gray16le.hex");
const LUT_YUV420P10LE: &str = include_str!("fixtures/f8_out_lut_yuv420p10le.hex");
const LUTRGB_DEFAULT_RGB24: &str = include_str!("fixtures/f8_out_lutrgb_default_rgb24.hex");
const LUTRGB_EXPR_RGB24: &str = include_str!("fixtures/f8_out_lutrgb_expr_rgb24.hex");
const LUTRGB_RGBA: &str = include_str!("fixtures/f8_out_lutrgb_rgba.hex");

const MM_DEFAULT_YUV420P: &str = include_str!("fixtures/f8_out_mm_default_yuv420p.hex");
const MM_P3_YUV420P: &str = include_str!("fixtures/f8_out_mm_p3_yuv420p.hex");
const MM_P5_YUV420P: &str = include_str!("fixtures/f8_out_mm_p5_yuv420p.hex");
const MM_GBRP: &str = include_str!("fixtures/f8_out_mm_gbrp.hex");

const SB_DEFAULT_YUV420P: &str = include_str!("fixtures/f8_out_sb_default_yuv420p.hex");
const SB_P2_YUV420P: &str = include_str!("fixtures/f8_out_sb_p2_yuv420p.hex");
const SB_MIX_YUV420P: &str = include_str!("fixtures/f8_out_sb_mix_yuv420p.hex");

// ---------------------------------------------------------------- plumbing

fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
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

fn plane_step(d: &PixDesc, p: usize) -> usize {
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        (((d.comp[p.min(3)].depth + 7) / 8).max(1)) as usize
    } else {
        d.max_step[0].max(1) as usize
    }
}

fn frame_size(fmt: i32, w: i32, h: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut size = 0;
    for p in 0..plane_count(d) {
        let (pw, ph) = plane_dims(d, w, h, p);
        size += pw * ph * plane_step(d, p);
    }
    size
}

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(d) {
        let (pw, ph) = plane_dims(d, w, h, p);
        let step = plane_step(d, p);
        let row = pw * step;
        let size = row * ph;
        f.buf[p] = Some(AVBuffer::from_bytes(&raw[off..off + size]));
        f.linesize[p] = row as i32;
        off += size;
    }
    assert_eq!(off, raw.len(), "rawvideo size mismatch");
    f
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let mut out = Vec::new();
    for p in 0..plane_count(d) {
        let (pw, ph) = plane_dims(d, f.width, f.height, p);
        let step = plane_step(d, p);
        let ls = if f.linesize[p] > 0 {
            f.linesize[p] as usize
        } else {
            pw * step
        };
        let data = f.plane(p);
        for r in 0..ph {
            out.extend_from_slice(&data[r * ls..r * ls + pw * step]);
        }
    }
    out
}

fn link(fmt: i32, w: i32, h: i32) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.w = w;
    l.h = h;
    l.format = fmt;
    l.time_base = AVRational::new(1, 25);
    l
}

/// Push every input frame through one filter instance and concatenate.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let size = frame_size(fmt, w, h);
    assert!(size > 0 && raw.len() % size == 0);
    let mut flt = create_filter(spec).expect("create filter");
    let l = link(fmt, w, h);
    flt.configure(&l).expect("configure");
    let mut out = Vec::new();
    for (i, chunk) in raw.chunks(size).enumerate() {
        let mut f = video_frame(fmt, w, h, chunk);
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 25);
        let o = flt.filter_frame(&l, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

/// maskedmerge takes three inputs; mirror the ffmpeg run frame by frame.
fn run_maskedmerge(
    planes: i32,
    fmt: i32,
    w: i32,
    h: i32,
    base: &[u8],
    overlay: &[u8],
    mask: &[u8],
) -> Vec<u8> {
    let size = frame_size(fmt, w, h);
    assert!(size > 0 && base.len() % size == 0);
    assert_eq!(base.len(), overlay.len());
    assert_eq!(base.len(), mask.len());
    let mut flt = MaskedMergeFilter::parse(&format!("planes={planes}")).expect("parse");
    let l = link(fmt, w, h);
    flt.configure(&l).expect("configure");
    let mut out = Vec::new();
    for i in 0..base.len() / size {
        let r = i * size..(i + 1) * size;
        let b = video_frame(fmt, w, h, &base[r.clone()]);
        let o = video_frame(fmt, w, h, &overlay[r.clone()]);
        let m = video_frame(fmt, w, h, &mask[r]);
        let merged = flt.merge_frames(&b, &o, &m).expect("merge_frames");
        out.extend_from_slice(&frame_to_raw(&merged));
    }
    out
}

fn check(name: &str, spec: &str, fmt: i32, w: i32, h: i32, input: &str, expected: &str) {
    let raw = unhex(input);
    let exp = unhex(expected);
    let out = run_video(spec, fmt, w, h, &raw);
    assert_eq!(out.len(), exp.len(), "{name}: output length");
    if out != exp {
        let first = out
            .iter()
            .zip(exp.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{name}: first mismatch at byte {first}: got {:02x}, expected {:02x}",
            out[first], exp[first]
        );
    }
}

fn check_mm(
    name: &str,
    planes: i32,
    fmt: i32,
    base: &str,
    overlay: &str,
    mask: &str,
    expected: &str,
) {
    let b = unhex(base);
    let o = unhex(overlay);
    let m = unhex(mask);
    let exp = unhex(expected);
    let out = run_maskedmerge(planes, fmt, 64, 48, &b, &o, &m);
    assert_eq!(out.len(), exp.len(), "{name}: output length");
    if out != exp {
        let first = out
            .iter()
            .zip(exp.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{name}: first mismatch at byte {first}: got {:02x}, expected {:02x}",
            out[first], exp[first]
        );
    }
}

const W: i32 = 64;
const H: i32 = 48;

// ---------------------------------------------------------------- boxblur

#[test]
fn boxblur_default_yuv420p() {
    check(
        "boxblur default",
        "boxblur",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        BOX_DEFAULT_YUV420P,
    );
}

#[test]
fn boxblur_powers_yuv444p() {
    check(
        "boxblur p3",
        "boxblur=lr=3:lp=1:cr=1:cp=2",
        AV_PIX_FMT_YUV444P,
        W,
        H,
        IN_YUV444P,
        BOX_P3_YUV444P,
    );
}

#[test]
fn boxblur_radius_expr_yuv420p() {
    check(
        "boxblur expr",
        "boxblur=lr='w/8':lp=1",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        BOX_EXPR_YUV420P,
    );
}

#[test]
fn boxblur_gray() {
    check(
        "boxblur gray",
        "boxblur=lr=1:lp=3",
        AV_PIX_FMT_GRAY8,
        W,
        H,
        IN_GRAY,
        BOX_GRAY,
    );
}

#[test]
fn boxblur_gbrp() {
    check(
        "boxblur gbrp",
        "boxblur=lr=2:lp=2:cr=1:cp=1",
        AV_PIX_FMT_GBRP,
        W,
        H,
        IN_GBRP,
        BOX_GBRP,
    );
}

#[test]
fn boxblur_alpha_yuva420p() {
    check(
        "boxblur alpha",
        "boxblur=lr=2:lp=1:ar=3:ap=1",
        AV_PIX_FMT_YUVA420P,
        W,
        H,
        IN_YUVA420P,
        BOX_ALPHA_YUVA420P,
    );
}

// -------------------------------------------------------------------- lut

#[test]
fn lut_default_yuv420p() {
    check(
        "lut default",
        "lut",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        LUT_DEFAULT_YUV420P,
    );
}

#[test]
fn lut_expr_yuv420p() {
    check(
        "lut expr",
        "lut=y='negval':u='val*2':v='maxval-val'",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        LUT_EXPR_YUV420P,
    );
}

#[test]
fn lut_gray() {
    check(
        "lut gray",
        "lut=c0='val/2+16'",
        AV_PIX_FMT_GRAY8,
        W,
        H,
        IN_GRAY,
        LUT_GRAY,
    );
}

#[test]
fn lut_rgb24_packed() {
    check(
        "lut rgb24",
        "lut=r='val/2':b='negval'",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        LUT_RGB24,
    );
}

#[test]
fn lut_yuva420p_alpha() {
    check(
        "lut yuva420p",
        "lut=y='val/2':a='negval'",
        AV_PIX_FMT_YUVA420P,
        W,
        H,
        IN_YUVA420P,
        LUT_YUVA420P,
    );
}

#[test]
fn lut_gray16le() {
    check(
        "lut gray16le",
        "lut=c0='val*2'",
        AV_PIX_FMT_GRAY16LE,
        W,
        H,
        IN_GRAY16LE,
        LUT_GRAY16LE,
    );
}

#[test]
fn lut_yuv420p10le() {
    check(
        "lut yuv420p10le",
        "lut=y='negval':u='val/2'",
        AV_PIX_FMT_YUV420P10LE,
        W,
        H,
        IN_YUV420P10LE,
        LUT_YUV420P10LE,
    );
}

#[test]
fn lut_gamma_funcs_yuv420p() {
    check(
        "lut gamma funcs",
        "lut=y='gammaval(2)':u='gammaval709(2.2)'",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        LUT_GAMMA_YUV420P,
    );
}

#[test]
fn lutrgb_default_rgb24() {
    check(
        "lutrgb default",
        "lutrgb",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        LUTRGB_DEFAULT_RGB24,
    );
}

#[test]
fn lutrgb_expr_rgb24() {
    check(
        "lutrgb expr",
        "lutrgb=r='negval':g='val/2':b='255-val'",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        LUTRGB_EXPR_RGB24,
    );
}

#[test]
fn lutrgb_rgba() {
    check(
        "lutrgb rgba",
        "lutrgb=r='val*0.5':g='255-val':b='clip(val,32,200)':a='negval'",
        AV_PIX_FMT_RGBA,
        W,
        H,
        IN_RGBA,
        LUTRGB_RGBA,
    );
}

// ------------------------------------------------------------- maskedmerge

#[test]
fn maskedmerge_default_yuv420p() {
    check_mm(
        "maskedmerge default",
        0xF,
        AV_PIX_FMT_YUV420P,
        IN_YUV420P,
        IN_MM_OVERLAY,
        IN_MM_MASK,
        MM_DEFAULT_YUV420P,
    );
}

#[test]
fn maskedmerge_planes3_yuv420p() {
    check_mm(
        "maskedmerge planes=3",
        0x3,
        AV_PIX_FMT_YUV420P,
        IN_YUV420P,
        IN_MM_OVERLAY,
        IN_MM_MASK,
        MM_P3_YUV420P,
    );
}

#[test]
fn maskedmerge_planes5_yuv420p() {
    check_mm(
        "maskedmerge planes=5",
        0x5,
        AV_PIX_FMT_YUV420P,
        IN_YUV420P,
        IN_MM_OVERLAY,
        IN_MM_MASK,
        MM_P5_YUV420P,
    );
}

#[test]
fn maskedmerge_gbrp() {
    check_mm(
        "maskedmerge gbrp",
        0x7,
        AV_PIX_FMT_GBRP,
        IN_GBRP,
        IN_MM_OVERLAY_GBRP,
        IN_MM_MASK_GBRP,
        MM_GBRP,
    );
}

// --------------------------------------------------------------- smartblur

#[test]
fn smartblur_default_yuv420p() {
    check(
        "smartblur default",
        "smartblur",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        SB_DEFAULT_YUV420P,
    );
}

#[test]
fn smartblur_p2_yuv420p() {
    check(
        "smartblur p2",
        "smartblur=lr=2:ls=0.5:lt=10",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        SB_P2_YUV420P,
    );
}

#[test]
fn smartblur_mix_yuv420p() {
    check(
        "smartblur mix",
        "smartblur=lr=1.5:ls=-0.3:lt=-5:cr=2.5:cs=0.7:ct=7",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        SB_MIX_YUV420P,
    );
}
