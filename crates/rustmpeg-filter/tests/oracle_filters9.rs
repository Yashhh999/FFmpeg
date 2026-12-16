//! Oracle differential for the filters9 filters (rotate, perspective,
//! curves, blend).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w59_filters9` from pinned lavfi
//! sources at 64x48, rate 1, 3 frames, every run with `-cpuflags 0` and
//! `-f rawvideo`. The port follows the C scalar code; `-cpuflags 0` disables
//! the x86 SIMD paths so no scalar-vs-SIMD difference can leak into the
//! reference.
//!
//! Inputs (`-f lavfi -i ... -frames:v 3 ... -f rawvideo in.raw`):
//!
//! * `in_yuv420p`: `testsrc2=size=64x48:rate=1`, `-pix_fmt yuv420p`
//! * `in_rgb24`: same source, `-vf format=rgb24`
//! * `in_gbrp`: same source, `-pix_fmt gbrp`
//! * `in_rgba`: `smptebars=size=64x48:rate=1`,
//!   `-vf format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='(X*3+Y*5)'`
//! * `in_gbrap`: `testsrc2`, `format=gbrap` plus the same `geq` alpha
//! * `in2_yuv420p` / `in2_gbrp`: `gradients=size=64x48:rate=1:seed=7:speed=0`
//! * `in2_gbrap`: `gradients=...:seed=9:speed=0`, `format=gbrap`, `geq`
//!   alpha `(X*7+Y*2)`
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`)
//! and apply the matching `-vf` (or, for blend,
//! `-filter_complex "[0:v][1:v]blend=...")`. Rawvideo time base is 1/1, so
//! `t` = frame index (mirrored by the test harness).
//!
//! * `rotate`: default (angle 0, simple path), `angle=PI/4`,
//!   `angle=0.3:bilinear=0`, `angle=n*0.2`, `angle=0.5:fillcolor=red` on
//!   rgb24, `angle=PI/2:out_w=ih:out_h=iw`.
//! * `perspective`: default, corner set (linear), `interpolation=cubic`,
//!   `sense=destination`, `eval=frame:x0=10+in`.
//! * `curves`: default identity, `preset=vintage`,
//!   `red='0/0 0.5/0.8 1/1':green='0/0.2 1/0.9'`,
//!   `master='0/0 0.3/0.8 1/1':red='0/0 1/0.5'`, `all=...` on GBRP,
//!   `preset=negative` on RGBA (alpha copied).
//! * `blend`: two rawvideo inputs mirrored exactly here; per-plane modes
//!   (addition/addition128/multiply, screen/overlay/darken,
//!   lighten/difference/xor, burn/dodge/vividlight,
//!   hardlight/hardmix/pinlight, geometric/interpolate/harmonic,
//!   phoenix/reflect/glow), `all_mode=average` with per-component
//!   opacity, `all_mode=multiply`/`screen` on GBRP, `difference`/`xor` with
//!   `all_opacity` on GBRAP (alpha plane included), and the default
//!   (normal, opacity 1) / opacity 0 copy-top paths.
//!
//! All comparisons are byte-exact.

use rustmpeg_filter::filters9::{create_filter, BlendFilter};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, AVRational};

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
fixture!(in_yuv420p, "f9_in_yuv420p.hex");
fixture!(in_rgb24, "f9_in_rgb24.hex");
fixture!(in_rgba, "f9_in_rgba.hex");
fixture!(in2_yuv420p, "f9_in2_yuv420p.hex");
fixture!(in_gbrp, "f9_in_gbrp.hex");
fixture!(in2_gbrp, "f9_in2_gbrp.hex");
fixture!(in_gbrap, "f9_in_gbrap.hex");
fixture!(in2_gbrap, "f9_in2_gbrap.hex");
// rotate
fixture!(rot_default, "f9_rot_default_yuv420p.hex");
fixture!(rot_pi4, "f9_rot_pi4_yuv420p.hex");
fixture!(rot_nearest, "f9_rot_nearest_yuv420p.hex");
fixture!(rot_n, "f9_rot_n_yuv420p.hex");
fixture!(rot_red_rgb24, "f9_rot_red_rgb24.hex");
fixture!(rot_swap, "f9_rot_swap_yuv420p.hex");
fixture!(rot_bbox, "f9_rot_bbox_yuv420p.hex");
// perspective
fixture!(persp_default, "f9_persp_default_yuv420p.hex");
fixture!(persp_linear, "f9_persp_linear_yuv420p.hex");
fixture!(persp_cubic, "f9_persp_cubic_yuv420p.hex");
fixture!(persp_dest, "f9_persp_dest_yuv420p.hex");
fixture!(persp_evalframe, "f9_persp_evalframe_yuv420p.hex");
// curves
fixture!(curves_default, "f9_curves_default_rgb24.hex");
fixture!(curves_vintage, "f9_curves_vintage_rgb24.hex");
fixture!(curves_rg, "f9_curves_rg_rgb24.hex");
fixture!(curves_master, "f9_curves_master_rgb24.hex");
fixture!(curves_all_gbrp, "f9_curves_all_gbrp.hex");
fixture!(curves_negative_rgba, "f9_curves_negative_rgba.hex");
// blend
fixture!(blend_modes_a, "f9_blend_modes_a_yuv420p.hex");
fixture!(blend_modes_b, "f9_blend_modes_b_yuv420p.hex");
fixture!(blend_modes_c, "f9_blend_modes_c_yuv420p.hex");
fixture!(blend_modes_i, "f9_blend_modes_i_yuv420p.hex");
fixture!(blend_modes_j, "f9_blend_modes_j_yuv420p.hex");
fixture!(blend_modes_k, "f9_blend_modes_k_yuv420p.hex");
fixture!(blend_modes_l, "f9_blend_modes_l_yuv420p.hex");
fixture!(blend_average_opacity, "f9_blend_average_opacity_yuv420p.hex");
fixture!(blend_multiply_gbrp, "f9_blend_multiply_gbrp.hex");
fixture!(blend_screen_opacity_gbrp, "f9_blend_screen_opacity_gbrp.hex");
fixture!(blend_difference_gbrap, "f9_blend_difference_gbrap.hex");
fixture!(blend_xor_opacity_gbrap, "f9_blend_xor_opacity_gbrap.hex");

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

fn plane_step(d: &rustmpeg_util::PixDesc, p: usize) -> usize {
    let mut step = 1usize;
    for i in 0..d.nb_components.max(0) as usize {
        if d.comp[i].plane as usize == p {
            step = step.max(d.comp[i].step as usize);
        }
    }
    step
}

fn frame_bytes(fmt: i32, w: i32, h: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut n = 0;
    for p in 0..plane_count(&d) {
        let (pw, ph) = plane_dims(&d, w, h, p);
        n += pw * ph * plane_step(&d, p);
    }
    n
}

/// Build a frame from tightly-packed rawvideo bytes (plane order).
fn video_frame(fmt: i32, w: i32, h: i32, raw: &[u8]) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (pw, ph) = plane_dims(&d, w, h, p);
        let step = plane_step(&d, p);
        let row = pw * step;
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
    raw.chunks(n)
        .map(|c| video_frame(fmt, w, h, c))
        .collect()
}

/// Concatenate planes (respecting linesize) back into rawvideo bytes.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let d = av_pix_fmt_desc_get(f.format).expect("pixdesc");
    let mut out = Vec::new();
    for p in 0..plane_count(&d) {
        let (pw, ph) = plane_dims(&d, f.width, f.height, p);
        let step = plane_step(&d, p);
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

/// Run a single-input filter over every frame of the stream (same instance,
/// pts = frame index, time base 1/1) and concatenate the outputs.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 1);
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

/// Run a two-input blend over the paired frames of both streams.
fn run_blend(args: &str, fmt: i32, w: i32, h: i32, top: &[u8], bottom: &[u8]) -> Vec<u8> {
    let mut flt = BlendFilter::parse(args).expect("parse blend");
    let tops = frames_from_raw(fmt, w, h, top);
    let bottoms = frames_from_raw(fmt, w, h, bottom);
    assert_eq!(tops.len(), bottoms.len());
    let mut out = Vec::new();
    for (i, (mut t, mut b)) in tops.into_iter().zip(bottoms).enumerate() {
        t.pts = i as i64;
        b.pts = i as i64;
        t.time_base = AVRational::new(1, 1);
        b.time_base = AVRational::new(1, 1);
        let o = flt.filter_pair(&t, &b).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

// ------------------------------------------------------------------ rotate

#[test]
fn oracle_rotate_default_yuv420p() {
    // angle 0 with unchanged dimensions: simple_rotate identity path
    assert_eq!(
        run_video("rotate", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        rot_default()
    );
}

#[test]
fn oracle_rotate_pi4_bilinear_yuv420p() {
    assert_eq!(
        run_video("rotate=angle=PI/4", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        rot_pi4()
    );
}

#[test]
fn oracle_rotate_nearest_yuv420p() {
    assert_eq!(
        run_video(
            "rotate=angle=0.3:bilinear=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        rot_nearest()
    );
}

#[test]
fn oracle_rotate_angle_n_yuv420p() {
    // the angle expression depends on the frame number
    assert_eq!(
        run_video("rotate=angle=n*0.2", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        rot_n()
    );
}

#[test]
fn oracle_rotate_fillcolor_rgb24() {
    assert_eq!(
        run_video(
            "rotate=angle=0.5:fillcolor=red",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        rot_red_rgb24()
    );
}

#[test]
fn oracle_rotate_swap_dims_yuv420p() {
    // angle PI/2 with swapped output size: the transposing fast path
    assert_eq!(
        run_video(
            "rotate=angle=PI/2:out_w=ih:out_h=iw",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        rot_swap()
    );
}

#[test]
fn oracle_rotate_bbox_size_yuv420p() {
    // out_w/out_h expressions call rotw()/roth(); odd output dimensions
    assert_eq!(
        run_video(
            "rotate=angle=PI/4:out_w=rotw(PI/4):out_h=roth(PI/4)",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        rot_bbox()
    );
}

// ------------------------------------------------------------- perspective
#[test]
fn oracle_perspective_default_yuv420p() {
    assert_eq!(
        run_video("perspective", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        persp_default()
    );
}

#[test]
fn oracle_perspective_linear_yuv420p() {
    assert_eq!(
        run_video(
            "perspective=x0=10:y0=5:x1=50:y1=2:x2=4:y2=40:x3=60:y3=44",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        persp_linear()
    );
}

#[test]
fn oracle_perspective_cubic_yuv420p() {
    assert_bytes_eq(
        "perspective cubic",
        &run_video(
            "perspective=interpolation=cubic:x0=10:y0=5:x1=50:y1=2:x2=4:y2=40:x3=60:y3=44",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &persp_cubic(),
    );
}

#[test]
fn oracle_perspective_destination_yuv420p() {
    assert_eq!(
        run_video(
            "perspective=sense=destination:x0=10:y0=5:x1=50:y1=2:x2=4:y2=40:x3=60:y3=44",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        persp_dest()
    );
}

#[test]
fn oracle_perspective_eval_frame_yuv420p() {
    // `in` is the (1-based) frame counter
    assert_eq!(
        run_video(
            "perspective=eval=frame:x0=10+in:y0=5:x1=50:y1=2:x2=4:y2=40:x3=60:y3=44",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        persp_evalframe()
    );
}

// ------------------------------------------------------------------ curves

#[test]
fn oracle_curves_default_rgb24() {
    // no points: identity LUT for every component
    assert_eq!(
        run_video("curves", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        curves_default()
    );
}

#[test]
fn oracle_curves_preset_vintage_rgb24() {
    assert_eq!(
        run_video("curves=preset=vintage", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        curves_vintage()
    );
}

#[test]
fn oracle_curves_red_green_points_rgb24() {
    assert_eq!(
        run_video(
            "curves=red='0/0 0.5/0.8 1/1':green='0/0.2 1/0.9'",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        curves_rg()
    );
}

#[test]
fn oracle_curves_master_postmap_rgb24() {
    // master is applied on top of the per-component LUTs
    assert_bytes_eq(
        "curves master",
        &run_video(
            "curves=master='0/0 0.3/0.8 1/1':red='0/0 1/0.5'",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24(),
        ),
        &curves_master(),
    );
}

#[test]
fn oracle_curves_all_gbrp() {
    // `all` fills the unset components; GBRP plane order is G,B,R
    assert_eq!(
        run_video(
            "curves=all='0/0.2 0.5/0.5 1/0.8'",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        curves_all_gbrp()
    );
}

#[test]
fn oracle_curves_preset_negative_rgba() {
    // alpha is copied through untouched
    assert_eq!(
        run_video(
            "curves=preset=negative",
            rustmpeg_util::av_pix_fmt_from_name("rgba").unwrap(),
            64,
            48,
            &in_rgba()
        ),
        curves_negative_rgba()
    );
}

// ------------------------------------------------------------------- blend

#[test]
fn oracle_blend_default_copies_top_yuv420p() {
    // default mode=normal, opacity=1: ff_blend_init selects blend_copytop
    assert_eq!(
        run_blend("", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p(), &in2_yuv420p()),
        in_yuv420p()
    );
}

#[test]
fn oracle_blend_zero_opacity_copies_top_yuv420p() {
    // opacity 0 with a non-normal mode: ff_blend_init selects copytop
    assert_eq!(
        run_blend(
            "all_mode=addition:all_opacity=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        in_yuv420p()
    );
}

#[test]
fn oracle_blend_plane_modes_yuv420p() {
    // c0=addition, c1=addition128, c2=multiply
    assert_eq!(
        run_blend(
            "c0_mode=addition:c1_mode=addition128:c2_mode=multiply",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_a()
    );
}

#[test]
fn oracle_blend_plane_modes_b_yuv420p() {
    // c0=screen, c1=overlay, c2=darken
    assert_eq!(
        run_blend(
            "c0_mode=screen:c1_mode=overlay:c2_mode=darken",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_b()
    );
}

#[test]
fn oracle_blend_plane_modes_c_yuv420p() {
    // c0=lighten, c1=difference, c2=xor
    assert_eq!(
        run_blend(
            "c0_mode=lighten:c1_mode=difference:c2_mode=xor",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_c()
    );
}

#[test]
fn oracle_blend_average_opacity_yuv420p() {
    // all_mode=average with per-component opacities
    assert_eq!(
        run_blend(
            "all_mode=average:c0_opacity=0.5:c1_opacity=0.25",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_average_opacity()
    );
}

#[test]
fn oracle_blend_multiply_gbrp() {
    assert_eq!(
        run_blend(
            "all_mode=multiply",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp(),
            &in2_gbrp()
        ),
        blend_multiply_gbrp()
    );
}

#[test]
fn oracle_blend_screen_opacity_gbrp() {
    assert_eq!(
        run_blend(
            "all_mode=screen:all_opacity=0.75",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp(),
            &in2_gbrp()
        ),
        blend_screen_opacity_gbrp()
    );
}

#[test]
fn oracle_blend_difference_gbrap() {
    // all four planes (alpha included) go through the mode
    assert_eq!(
        run_blend(
            "all_mode=difference",
            rustmpeg_util::av_pix_fmt_from_name("gbrap").unwrap(),
            64,
            48,
            &in_gbrap(),
            &in2_gbrap()
        ),
        blend_difference_gbrap()
    );
}

#[test]
fn oracle_blend_xor_opacity_gbrap() {
    assert_eq!(
        run_blend(
            "all_mode=xor:all_opacity=0.6",
            rustmpeg_util::av_pix_fmt_from_name("gbrap").unwrap(),
            64,
            48,
            &in_gbrap(),
            &in2_gbrap()
        ),
        blend_xor_opacity_gbrap()
    );
}
#[test]
fn oracle_blend_plane_modes_i_yuv420p() {
    // c0=burn, c1=dodge, c2=vividlight
    assert_eq!(
        run_blend(
            "c0_mode=burn:c1_mode=dodge:c2_mode=vividlight",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_i()
    );
}

#[test]
fn oracle_blend_plane_modes_j_yuv420p() {
    // c0=hardlight, c1=hardmix, c2=pinlight
    assert_eq!(
        run_blend(
            "c0_mode=hardlight:c1_mode=hardmix:c2_mode=pinlight",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_j()
    );
}

#[test]
fn oracle_blend_plane_modes_k_yuv420p() {
    // c0=geometric, c1=interpolate, c2=harmonic (float / libm modes)
    assert_eq!(
        run_blend(
            "c0_mode=geometric:c1_mode=interpolate:c2_mode=harmonic",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_k()
    );
}

#[test]
fn oracle_blend_plane_modes_l_yuv420p() {
    // c0=phoenix, c1=reflect, c2=glow
    assert_eq!(
        run_blend(
            "c0_mode=phoenix:c1_mode=reflect:c2_mode=glow",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
            &in2_yuv420p()
        ),
        blend_modes_l()
    );
}