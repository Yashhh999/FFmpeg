//! Oracle differential for the filters6 filters
//! (fade / drawbox / vignette / colorbalance).
//!
//! Fixtures under `tests/fixtures/` (`f6_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w57d_filters6`:
//!
//! * input: `testsrc=size=64x48:rate=25:duration=0.2` (5 frames) converted to
//!   yuv420p / yuv444p / rgb24 / rgba / gray / gbrp / gbrp10le rawvideo;
//! * reference: the same 5 frames through `-cpuflags 0 -vf <filter>` to
//!   rawvideo of the same pixel format. Every encode/decode uses
//!   `-cpuflags 0` so the x86 SIMD variants cannot diverge from the C
//!   reference the port follows.
//!
//! All comparisons are byte-exact. Hex is decoded at test time so the tests
//! are standalone (no ffmpeg needed).

use rustmpeg_filter::filters6::create_filter;
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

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

const IN_YUV420P: &str = include_str!("fixtures/f6_in_yuv420p.hex");
const IN_YUVA420P: &str = include_str!("fixtures/f6_in_yuva420p.hex");
const IN_YUV444P: &str = include_str!("fixtures/f6_in_yuv444p.hex");
const IN_RGB24: &str = include_str!("fixtures/f6_in_rgb24.hex");
const IN_RGBA: &str = include_str!("fixtures/f6_in_rgba.hex");
const IN_GRAY: &str = include_str!("fixtures/f6_in_gray.hex");
const IN_GBRP: &str = include_str!("fixtures/f6_in_gbrp.hex");
const IN_GBRP10: &str = include_str!("fixtures/f6_in_gbrp10le.hex");

const FADE_DEFAULT_YUV420P: &str = include_str!("fixtures/f6_out_fade_default_yuv420p.hex");
const FADE_OUT_SF1_N3_YUV420P: &str =
    include_str!("fixtures/f6_out_fade_out_sf1_n3_yuv420p.hex");
const FADE_TIME_YUV420P: &str = include_str!("fixtures/f6_out_fade_time_yuv420p.hex");
const FADE_RED_RGB24: &str = include_str!("fixtures/f6_out_fade_red_rgb24.hex");
const FADE_BLACK_RGB24: &str = include_str!("fixtures/f6_out_fade_black_rgb24.hex");
const FADE_ALPHA_RGBA: &str = include_str!("fixtures/f6_out_fade_alpha_rgba.hex");
const FADE_YUV444P: &str = include_str!("fixtures/f6_out_fade_yuv444p.hex");
const FADE_ALPHA_YUVA420P: &str = include_str!("fixtures/f6_out_fade_alpha_yuva420p.hex");
const FADE_RED_RGBA: &str = include_str!("fixtures/f6_out_fade_red_rgba.hex");
const FADE_BOTH_YUV420P: &str = include_str!("fixtures/f6_out_fade_both_yuv420p.hex");

const DRAWBOX_DEFAULT_YUV420P: &str =
    include_str!("fixtures/f6_out_drawbox_default_yuv420p.hex");
const DRAWBOX_RED05_YUV420P: &str =
    include_str!("fixtures/f6_out_drawbox_red05_yuv420p.hex");
const DRAWBOX_FILL_YUV420P: &str = include_str!("fixtures/f6_out_drawbox_fill_yuv420p.hex");
const DRAWBOX_EXPR_YUV420P: &str = include_str!("fixtures/f6_out_drawbox_expr_yuv420p.hex");
const DRAWBOX_INVERT_YUV420P: &str =
    include_str!("fixtures/f6_out_drawbox_invert_yuv420p.hex");
const DRAWBOX_GREEN_RGB24: &str = include_str!("fixtures/f6_out_drawbox_green_rgb24.hex");
const DRAWBOX_REPLACE_RGBA: &str =
    include_str!("fixtures/f6_out_drawbox_replace_rgba.hex");
const DRAWBOX_REPLACE_YUVA420P: &str =
    include_str!("fixtures/f6_out_drawbox_replace_yuva420p.hex");
const DRAWBOX_NEGATIVE_YUV420P: &str =
    include_str!("fixtures/f6_out_drawbox_negative_yuv420p.hex");
const DRAWBOX_EXPR2_YUV420P: &str =
    include_str!("fixtures/f6_out_drawbox_expr2_yuv420p.hex");

const VIGNETTE_DEFAULT_YUV420P: &str =
    include_str!("fixtures/f6_out_vignette_default_yuv420p.hex");
const VIGNETTE_BACKWARD_YUV420P: &str =
    include_str!("fixtures/f6_out_vignette_backward_yuv420p.hex");
const VIGNETTE_NODITHER_RGB24: &str =
    include_str!("fixtures/f6_out_vignette_nodither_rgb24.hex");
const VIGNETTE_DEFAULT_RGB24: &str =
    include_str!("fixtures/f6_out_vignette_default_rgb24.hex");
const VIGNETTE_DEFAULT_GRAY: &str = include_str!("fixtures/f6_out_vignette_default_gray.hex");
const VIGNETTE_EVALFRAME_YUV420P: &str =
    include_str!("fixtures/f6_out_vignette_evalframe_yuv420p.hex");
const VIGNETTE_ASPECT_YUV420P: &str =
    include_str!("fixtures/f6_out_vignette_aspect_yuv420p.hex");

const CB_DEFAULT_GBRP: &str = include_str!("fixtures/f6_out_cb_default_gbrp.hex");
const CB_ALL_GBRP: &str = include_str!("fixtures/f6_out_cb_all_gbrp.hex");
const CB_ALL_RGB24: &str = include_str!("fixtures/f6_out_cb_all_rgb24.hex");
const CB_PL_GBRP: &str = include_str!("fixtures/f6_out_cb_pl_gbrp.hex");
const CB_RGBA: &str = include_str!("fixtures/f6_out_cb_rgba.hex");
const CB_10BIT_GBRP10: &str = include_str!("fixtures/f6_out_cb_10bit_gbrp10le.hex");
const CB_PL_RGB24: &str = include_str!("fixtures/f6_out_cb_pl_rgb24.hex");
const CB_EXTREME_GBRP: &str = include_str!("fixtures/f6_out_cb_extreme_gbrp.hex");

// ---------------------------------------------------------------- plumbing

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

fn plane_step(d: &rustmpeg_util::PixDesc, p: usize) -> usize {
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

/// Push every input frame through one filter instance (state must persist,
/// e.g. fade's frame counter and vignette's dither seed) and concatenate.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let size = frame_size(fmt, w, h);
    assert!(size > 0 && raw.len() % size == 0);
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 25);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, chunk) in raw.chunks(size).enumerate() {
        let mut f = video_frame(fmt, w, h, chunk);
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 25);
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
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

const W: i32 = 64;
const H: i32 = 48;

// ---------------------------------------------------------------- fade

#[test]
fn fade_default_yuv420p() {
    check("fade default", "fade", AV_PIX_FMT_YUV420P, W, H, IN_YUV420P, FADE_DEFAULT_YUV420P);
}

#[test]
fn fade_out_start_frame_yuv420p() {
    check(
        "fade out sf1 n3",
        "fade=out:start_frame=1:nb_frames=3",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        FADE_OUT_SF1_N3_YUV420P,
    );
}

#[test]
fn fade_time_based_yuv420p() {
    check(
        "fade time",
        "fade=in:start_time=0.04:duration=0.12",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        FADE_TIME_YUV420P,
    );
}

#[test]
fn fade_color_rgb24() {
    check(
        "fade red",
        "fade=in:0:25:color=red",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        FADE_RED_RGB24,
    );
}

#[test]
fn fade_black_rgb24() {
    check(
        "fade black rgb",
        "fade=out:0:25",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        FADE_BLACK_RGB24,
    );
}

#[test]
fn fade_alpha_rgba() {
    check(
        "fade alpha",
        "fade=in:0:25:alpha=1",
        AV_PIX_FMT_RGBA,
        W,
        H,
        IN_RGBA,
        FADE_ALPHA_RGBA,
    );
}

#[test]
fn fade_yuv444p() {
    check(
        "fade yuv444p",
        "fade=in:1:4",
        AV_PIX_FMT_YUV444P,
        W,
        H,
        IN_YUV444P,
        FADE_YUV444P,
    );
}

#[test]
fn fade_alpha_yuva420p() {
    check(
        "fade alpha yuva",
        "fade=in:0:25:alpha=1",
        AV_PIX_FMT_YUVA420P,
        W,
        H,
        IN_YUVA420P,
        FADE_ALPHA_YUVA420P,
    );
}

#[test]
fn fade_color_rgba() {
    check(
        "fade red rgba",
        "fade=in:0:25:color=red",
        AV_PIX_FMT_RGBA,
        W,
        H,
        IN_RGBA,
        FADE_RED_RGBA,
    );
}

#[test]
fn fade_start_frame_and_time_yuv420p() {
    check(
        "fade both",
        "fade=in:start_frame=1:start_time=0.04:duration=0.12",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        FADE_BOTH_YUV420P,
    );
}

/// gray is not accepted by upstream fade (ffmpeg converts it to yuv420p
/// first), so there is no byte-exact oracle: verify the documented luma
/// formula and per-frame factor sequence instead.
#[test]
fn fade_gray_matches_luma_formula() {
    let raw = unhex(IN_GRAY);
    let out = run_video("fade", AV_PIX_FMT_GRAY8, W, H, &raw);
    let size = (W * H) as usize;
    assert_eq!(out.len(), raw.len());
    for (i, frame) in out.chunks(size).enumerate() {
        let factor = ((i as i32) * (65536 / 25)).clamp(0, 65535) as u32;
        for (j, &v) in frame.iter().enumerate() {
            let src = raw[i * size + j] as u32;
            let expected = ((src * factor + 32768) >> 16) as u8;
            assert_eq!(v, expected, "frame {i} byte {j}");
        }
    }
}

// ---------------------------------------------------------------- drawbox

#[test]
fn drawbox_default_yuv420p() {
    check("drawbox default", "drawbox", AV_PIX_FMT_YUV420P, W, H, IN_YUV420P, DRAWBOX_DEFAULT_YUV420P);
}

#[test]
fn drawbox_blend_yuv420p() {
    check(
        "drawbox red@0.5",
        "drawbox=x=5:y=6:w=20:h=15:color=red@0.5:t=3",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_RED05_YUV420P,
    );
}

#[test]
fn drawbox_fill_yuv420p() {
    check(
        "drawbox fill",
        "drawbox=x=10:y=8:w=30:h=20:color=yellow:t=fill",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_FILL_YUV420P,
    );
}

#[test]
fn drawbox_expr_yuv420p() {
    check(
        "drawbox expr",
        "drawbox=x=iw/4:y=ih/4:w=iw/2:h=ih/2:color=blue@0.7:t=2",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_EXPR_YUV420P,
    );
}

#[test]
fn drawbox_full_expr_yuv420p() {
    check(
        "drawbox full expr",
        "drawbox=x=if(gt(iw,40),10,5):y=max(2,ih/5):w=iw-x-3:h=min(40,ih-4):color=orange@0.4:t=2*2",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_EXPR2_YUV420P,
    );
}

#[test]
fn drawbox_invert_yuv420p() {
    check(
        "drawbox invert",
        "drawbox=x=1:y=1:w=20:h=20:color=invert:t=2",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_INVERT_YUV420P,
    );
}

#[test]
fn drawbox_rgb24() {
    check(
        "drawbox rgb24",
        "drawbox=x=3:y=4:w=40:h=30:color=green:t=2",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        DRAWBOX_GREEN_RGB24,
    );
}

#[test]
fn drawbox_replace_rgba() {
    check(
        "drawbox replace",
        "drawbox=x=2:y=3:w=30:h=20:color=red@0.5:t=4:replace=1",
        AV_PIX_FMT_RGBA,
        W,
        H,
        IN_RGBA,
        DRAWBOX_REPLACE_RGBA,
    );
}

#[test]
fn drawbox_replace_yuva420p() {
    check(
        "drawbox replace yuva",
        "drawbox=x=2:y=3:w=30:h=20:color=red@0.5:t=4:replace=1",
        AV_PIX_FMT_YUVA420P,
        W,
        H,
        IN_YUVA420P,
        DRAWBOX_REPLACE_YUVA420P,
    );
}

#[test]
fn drawbox_negative_clipping_yuv420p() {
    check(
        "drawbox negative",
        "drawbox=x=-5:y=-3:w=30:h=20:color=red:t=2",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        DRAWBOX_NEGATIVE_YUV420P,
    );
}

// ---------------------------------------------------------------- vignette

#[test]
fn vignette_default_yuv420p() {
    check("vignette default", "vignette", AV_PIX_FMT_YUV420P, W, H, IN_YUV420P, VIGNETTE_DEFAULT_YUV420P);
}

#[test]
fn vignette_backward_yuv420p() {
    check(
        "vignette backward",
        "vignette=angle=PI/4:x0=20:y0=10:mode=backward",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        VIGNETTE_BACKWARD_YUV420P,
    );
}

#[test]
fn vignette_nodither_rgb24() {
    check(
        "vignette nodither rgb",
        "vignette=a=0.3:dither=0",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        VIGNETTE_NODITHER_RGB24,
    );
}

#[test]
fn vignette_default_rgb24() {
    check(
        "vignette default rgb",
        "vignette",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        VIGNETTE_DEFAULT_RGB24,
    );
}

#[test]
fn vignette_default_gray() {
    check(
        "vignette gray",
        "vignette",
        AV_PIX_FMT_GRAY8,
        W,
        H,
        IN_GRAY,
        VIGNETTE_DEFAULT_GRAY,
    );
}

#[test]
fn vignette_eval_frame_yuv420p() {
    check(
        "vignette eval frame",
        "vignette=eval=frame:a=PI/6",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        VIGNETTE_EVALFRAME_YUV420P,
    );
}

#[test]
fn vignette_aspect_yuv420p() {
    check(
        "vignette aspect",
        "vignette=aspect=2",
        AV_PIX_FMT_YUV420P,
        W,
        H,
        IN_YUV420P,
        VIGNETTE_ASPECT_YUV420P,
    );
}

// ------------------------------------------------------------ colorbalance

#[test]
fn colorbalance_default_gbrp() {
    check("colorbalance default", "colorbalance", AV_PIX_FMT_GBRP, W, H, IN_GBRP, CB_DEFAULT_GBRP);
}

#[test]
fn colorbalance_all_gbrp() {
    check(
        "colorbalance all gbrp",
        "colorbalance=rs=0.3:gs=-0.2:bs=0.1:rm=0.2:gm=0.1:bm=-0.3:rh=-0.1:gh=0.2:bh=0.15",
        AV_PIX_FMT_GBRP,
        W,
        H,
        IN_GBRP,
        CB_ALL_GBRP,
    );
}

#[test]
fn colorbalance_all_rgb24() {
    check(
        "colorbalance all rgb24",
        "colorbalance=rs=0.3:gs=-0.2:bs=0.1:rm=0.2:gm=0.1:bm=-0.3:rh=-0.1:gh=0.2:bh=0.15",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        CB_ALL_RGB24,
    );
}

#[test]
fn colorbalance_preserve_lightness_gbrp() {
    check(
        "colorbalance pl",
        "colorbalance=rs=0.5:rm=0.5:rh=0.5:pl=1",
        AV_PIX_FMT_GBRP,
        W,
        H,
        IN_GBRP,
        CB_PL_GBRP,
    );
}

#[test]
fn colorbalance_rgba() {
    check(
        "colorbalance rgba",
        "colorbalance=rs=0.2:gs=0.2:bs=0.2:pl=1",
        AV_PIX_FMT_RGBA,
        W,
        H,
        IN_RGBA,
        CB_RGBA,
    );
}

#[test]
fn colorbalance_extreme_gbrp() {
    check(
        "colorbalance extreme",
        "colorbalance=rs=1:gs=-1:bs=1:rm=-1:gm=1:bm=-1:rh=1:gh=-1:bh=1",
        AV_PIX_FMT_GBRP,
        W,
        H,
        IN_GBRP,
        CB_EXTREME_GBRP,
    );
}

#[test]
fn colorbalance_preserve_lightness_rgb24() {
    check(
        "colorbalance pl rgb24",
        "colorbalance=rs=0.5:rm=0.5:rh=0.5:pl=1",
        AV_PIX_FMT_RGB24,
        W,
        H,
        IN_RGB24,
        CB_PL_RGB24,
    );
}

#[test]
fn colorbalance_10bit_gbrp() {
    check(
        "colorbalance 10bit",
        "colorbalance=rs=0.3:gm=0.2:bh=-0.25",
        AV_PIX_FMT_GBRP10LE,
        W,
        H,
        IN_GBRP10,
        CB_10BIT_GBRP10,
    );
}
