//! Oracle differential for the filters10 filters (copy, setdar/setsar,
//! avgblur, chromakey/chromahold, colorkey/colorhold).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w60_filters10` from pinned
//! lavfi sources at 64x48, rate 1, 3 frames (the large gray input is 256x256,
//! one frame), every run with `-cpuflags 0 -filter_threads 1` and
//! `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1` forces
//! a single slice job (see the chromakey note below).
//!
//! Inputs (`-f lavfi -i testsrc2=size=64x48:rate=1 -frames:v 3 ... -f rawvideo`):
//!
//! * `in_yuv420p`: `-pix_fmt yuv420p`
//! * `in_rgb24`: `-vf format=rgb24`
//! * `in_gbrp` / `in_yuva420p` / `in_yuva444p` / `in_rgba` / `in_bgra` /
//!   `in_argb` / `in_abgr` / `in_yuv420p10le`: matching `-pix_fmt`
//! * `in_gray256`: `testsrc2=size=256x256:rate=1`, `-pix_fmt gray`, 1 frame
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s WxH -r 1`)
//! and apply the matching `-vf`. Rawvideo time base is 1/1, so `t` = frame
//! index (mirrored by the harness).
//!
//! * `copy`: identity on yuv420p, rgb24, gbrp and yuv420p10le.
//! * `avgblur`: defaults, `sizeX=3:sizeY=2`, `sizeX=5:planes=1`,
//!   `sizeX=3:sizeY=2:planes=6`, `planes=0`, `sizeX=2:sizeY=3` on GBRP and the
//!   clamped/slow-path `sizeX=1024:sizeY=1024` on the 256x256 gray frame.
//! * `chromakey`: `color=green:similarity=0.2:blend=0.1`,
//!   `yuv=1:color=0x4080C0:similarity=0.05`, `color=red:similarity=0.1`,
//!   defaults on YUVA444P; `chromahold=color=green:similarity=0.2:blend=0.1`.
//! * `colorkey`: `color=red:similarity=0.1:blend=0.2` on RGBA, `color=green`
//!   on BGRA, defaults on ARGB, `color=blue:similarity=0.05:blend=0.5` on
//!   ABGR; `colorhold=color=red:similarity=0.1:blend=0.2`.
//! * `setdar`/`setsar`: no pixel change; the metadata the C writes to the
//!   output link is checked against ffprobe (`sample_aspect_ratio` /
//!   `display_aspect_ratio`) via [`rustmpeg_filter::filters10::AspectFilter`]
//!   accessors, since this port's `AVFrame`/`Link` have no SAR field.
//!
//! All rawvideo comparisons are byte-exact (`assert_eq` on the whole stream).
//!
//! Note: the C chromakey slice reuses its 3x3 neighbour arrays across pixels
//! and memsets them once per slice, so its output at slice boundaries depends
//! on the thread count. The oracle is generated single-threaded and the port
//! runs one whole-frame slice, matching it.

use rustmpeg_filter::filters10::{
    AspectFilter, AspectKind, AvgBlurFilter, ChromaKeyFilter, ColorKeyFilter, create_filter,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational, av_pix_fmt_desc_get};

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
fixture!(in_yuv420p, "f10_in_yuv420p.hex");
fixture!(in_rgb24, "f10_in_rgb24.hex");
fixture!(in_gbrp, "f10_in_gbrp.hex");
fixture!(in_yuva420p, "f10_in_yuva420p.hex");
fixture!(in_yuva444p, "f10_in_yuva444p.hex");
fixture!(in_rgba, "f10_in_rgba.hex");
fixture!(in_bgra, "f10_in_bgra.hex");
fixture!(in_argb, "f10_in_argb.hex");
fixture!(in_abgr, "f10_in_abgr.hex");
fixture!(in_yuv420p10le, "f10_in_yuv420p10le.hex");
fixture!(in_gray256, "f10_in_gray256.hex");
// copy
fixture!(copy_yuv420p, "f10_copy_yuv420p.hex");
fixture!(copy_rgb24, "f10_copy_rgb24.hex");
fixture!(copy_gbrp, "f10_copy_gbrp.hex");
fixture!(copy_yuv420p10le, "f10_copy_yuv420p10le.hex");
// avgblur
fixture!(avgblur_default, "f10_avgblur_default_yuv420p.hex");
fixture!(avgblur_3x2, "f10_avgblur_3x2_yuv420p.hex");
fixture!(avgblur_planes_luma, "f10_avgblur_planes_luma_yuv420p.hex");
fixture!(
    avgblur_planes_chroma,
    "f10_avgblur_planes_chroma_yuv420p.hex"
);
fixture!(avgblur_planes_none, "f10_avgblur_planes_none_yuv420p.hex");
fixture!(avgblur_2x3_gbrp, "f10_avgblur_2x3_gbrp.hex");
fixture!(avgblur_slow_gray256, "f10_avgblur_slow_gray256.hex");
// chromakey / chromahold
fixture!(
    chromakey_green_blend,
    "f10_chromakey_green_blend_yuva420p.hex"
);
fixture!(chromakey_yuv, "f10_chromakey_yuv_yuva420p.hex");
fixture!(chromakey_sim_red, "f10_chromakey_sim_red_yuva420p.hex");
fixture!(chromakey_default, "f10_chromakey_default_yuva444p.hex");
fixture!(chromahold_green, "f10_chromahold_green_yuv420p.hex");
// colorkey / colorhold
fixture!(colorkey_red_blend, "f10_colorkey_red_blend_rgba.hex");
fixture!(colorhold_red, "f10_colorhold_red_rgba.hex");
fixture!(colorkey_green_bgra, "f10_colorkey_green_bgra.hex");
fixture!(colorkey_default_argb, "f10_colorkey_default_argb.hex");
fixture!(colorkey_blue_abgr, "f10_colorkey_blue_abgr.hex");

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
    raw.chunks(n).map(|c| video_frame(fmt, w, h, c)).collect()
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

// ------------------------------------------------------------------- copy

#[test]
fn oracle_copy_yuv420p() {
    assert_eq!(
        run_video("copy", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        copy_yuv420p()
    );
}

#[test]
fn oracle_copy_rgb24() {
    assert_eq!(
        run_video("copy", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        copy_rgb24()
    );
}

#[test]
fn oracle_copy_gbrp() {
    assert_eq!(
        run_video("copy", AV_PIX_FMT_GBRP, 64, 48, &in_gbrp()),
        copy_gbrp()
    );
}

#[test]
fn oracle_copy_yuv420p10le() {
    // copy is depth agnostic: it only moves bytes
    assert_eq!(
        run_video("copy", AV_PIX_FMT_YUV420P10LE, 64, 48, &in_yuv420p10le()),
        copy_yuv420p10le()
    );
}

// ---------------------------------------------------------------- avgblur

#[test]
fn oracle_avgblur_default_yuv420p() {
    // sizeX=1, sizeY=0 -> radiusV = radius
    assert_eq!(
        run_video("avgblur", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        avgblur_default()
    );
}

#[test]
fn oracle_avgblur_3x2_yuv420p() {
    assert_eq!(
        run_video(
            "avgblur=sizeX=3:sizeY=2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        avgblur_3x2()
    );
}

#[test]
fn oracle_avgblur_planes_luma_yuv420p() {
    // planes=1: only plane 0 filtered, chroma copied
    assert_eq!(
        run_video(
            "avgblur=sizeX=5:planes=1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        avgblur_planes_luma()
    );
}

#[test]
fn oracle_avgblur_planes_chroma_yuv420p() {
    // planes=6: U and V filtered, luma copied
    assert_eq!(
        run_video(
            "avgblur=sizeX=3:sizeY=2:planes=6",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        avgblur_planes_chroma()
    );
}

#[test]
fn oracle_avgblur_planes_none_yuv420p() {
    // planes=0: every plane is copied unchanged
    assert_eq!(
        run_video(
            "avgblur=planes=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        avgblur_planes_none()
    );
    assert_eq!(avgblur_planes_none(), in_yuv420p());
}

#[test]
fn oracle_avgblur_2x3_gbrp() {
    assert_eq!(
        run_video(
            "avgblur=sizeX=2:sizeY=3",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        avgblur_2x3_gbrp()
    );
}

#[test]
fn oracle_avgblur_slow_gray256() {
    // 256x256 gray: radius/radiusV clamp to 128 and max*area exceeds the C
    // LUT, exercising the "slow" template and the clamping.
    assert_eq!(
        run_video(
            "avgblur=sizeX=1024:sizeY=1024",
            AV_PIX_FMT_GRAY8,
            256,
            256,
            &in_gray256()
        ),
        avgblur_slow_gray256()
    );
}

#[test]
fn avgblur_slow_path_selection() {
    // 256x256 gray with the maximum sizes clamps to radius 128, so
    // max*area = 256*257*257 exceeds the C LUT (the "slow" template).
    let mut flt = AvgBlurFilter::parse("sizeX=1024:sizeY=1024").unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 256;
    link.h = 256;
    link.format = AV_PIX_FMT_GRAY8;
    flt.configure(&link).unwrap();
    assert!(flt.slow_path());

    // small windows stay in the LUT template
    let mut flt = AvgBlurFilter::parse("").unwrap();
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P;
    flt.configure(&link).unwrap();
    assert!(!flt.slow_path());
}

#[test]
fn avgblur_rejects_unported_depth() {
    // 10-bit formats are in the upstream pix_fmts list but the 16-bit
    // template instantiation is not ported.
    let mut flt = AvgBlurFilter::parse("sizeX=2").unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P10LE;
    assert!(flt.configure(&link).is_err());
    // packed rgb24 is not in the upstream list either
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_err());
}

// -------------------------------------------------------------- chromakey

#[test]
fn oracle_chromakey_green_blend_yuva420p() {
    assert_eq!(
        run_video(
            "chromakey=color=green:similarity=0.2:blend=0.1",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        chromakey_green_blend()
    );
}

#[test]
fn oracle_chromakey_yuv_yuva420p() {
    // yuv=1: G/B of the color are used directly as U/V
    assert_eq!(
        run_video(
            "chromakey=yuv=1:color=0x4080C0:similarity=0.05",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        chromakey_yuv()
    );
}

#[test]
fn oracle_chromakey_sim_red_yuva420p() {
    assert_bytes_eq(
        "chromakey red",
        &run_video(
            "chromakey=color=red:similarity=0.1",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p(),
        ),
        &chromakey_sim_red(),
    );
}

#[test]
fn oracle_chromakey_default_yuva444p() {
    assert_eq!(
        run_video("chromakey", AV_PIX_FMT_YUVA444P, 64, 48, &in_yuva444p()),
        chromakey_default()
    );
}

#[test]
fn oracle_chromahold_green_yuv420p() {
    assert_eq!(
        run_video(
            "chromahold=color=green:similarity=0.2:blend=0.1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        chromahold_green()
    );
}

#[test]
fn chromakey_format_negotiation() {
    // YUVA formats only for chromakey; chromahold also takes plain YUV.
    let mut flt = ChromaKeyFilter::parse("", false).unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUVA420P;
    assert!(flt.configure(&link).is_ok());

    let mut flt = ChromaKeyFilter::parse("", true).unwrap();
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());
}

// ---------------------------------------------------------------- colorkey

#[test]
fn oracle_colorkey_red_blend_rgba() {
    assert_eq!(
        run_video(
            "colorkey=color=red:similarity=0.1:blend=0.2",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        colorkey_red_blend()
    );
}

#[test]
fn oracle_colorhold_red_rgba() {
    assert_eq!(
        run_video(
            "colorhold=color=red:similarity=0.1:blend=0.2",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        colorhold_red()
    );
}

#[test]
fn oracle_colorkey_green_bgra() {
    // default similarity 0.01, blend 0 -> hard threshold
    assert_eq!(
        run_video("colorkey=color=green", AV_PIX_FMT_BGRA, 64, 48, &in_bgra()),
        colorkey_green_bgra()
    );
}

#[test]
fn oracle_colorkey_default_argb() {
    // default color black
    assert_eq!(
        run_video("colorkey", AV_PIX_FMT_ARGB, 64, 48, &in_argb()),
        colorkey_default_argb()
    );
}

#[test]
fn oracle_colorkey_blue_abgr() {
    assert_eq!(
        run_video(
            "colorkey=color=blue:similarity=0.05:blend=0.5",
            AV_PIX_FMT_ABGR,
            64,
            48,
            &in_abgr()
        ),
        colorkey_blue_abgr()
    );
}

#[test]
fn colorkey_format_negotiation() {
    let mut flt = ColorKeyFilter::parse("", false).unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_GBRP;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_RGBA;
    assert!(flt.configure(&link).is_ok());
}

// ------------------------------------------------------------------ aspect
//
// Oracle (ffprobe on `testsrc2=size=64x48:rate=1,<chain>`, ffmpeg 9.1):
//
//   setdar=16/9            SAR 4:3   DAR 16:9
//   setdar=16/9:max=10     SAR 27:20 DAR 9:5
//   setdar=dar=4\:3        SAR 1:1   DAR 4:3   (av_parse_ratio path)
//   setdar                SAR 1:1   DAR 4:3
//   setdar=w/h            SAR 1:1   DAR 4:3
//   setsar=4/3            SAR 4:3   DAR 16:9
//   setsar=16/9:max=10    SAR 9:5   DAR 12:5
//   format=yuv422p,setsar=hsub/vsub   SAR 2:1  DAR 8:3
//   setsar=4/3,setsar=sar*2          SAR 8:3  DAR 32:9
//   setsar               SAR N/A (0:1)
//   setsar=4/3,setdar=dar           SAR 4:3  DAR 16:9
//   setdar=r=5/4                   SAR 15:16 DAR 5:4
//   setsar=ratio=3/2               SAR 3:2

fn aspect(
    spec: &str,
    kind: AspectKind,
    w: i32,
    h: i32,
    fmt: i32,
    input_sar: Option<AVRational>,
) -> (AVRational, AVRational) {
    let mut f = AspectFilter::parse(spec, kind).unwrap();
    if let Some(sar) = input_sar {
        f.set_input_sar(sar);
    }
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    f.configure(&link).unwrap();
    (f.sar(), f.dar())
}

fn r(n: i32, d: i32) -> AVRational {
    AVRational::new(n, d)
}

#[test]
fn oracle_setdar_16_9() {
    assert_eq!(
        aspect("16/9", AspectKind::Setdar, 64, 48, AV_PIX_FMT_YUV420P, None),
        (r(4, 3), r(16, 9))
    );
}

#[test]
fn oracle_setdar_max() {
    assert_eq!(
        aspect(
            "16/9:max=10",
            AspectKind::Setdar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            None
        ),
        (r(27, 20), r(9, 5))
    );
}

#[test]
fn oracle_setdar_parse_ratio_fallback() {
    // "dar=4\:3": the expression fails on ':' and av_parse_ratio handles it
    assert_eq!(
        aspect(
            "dar=4\\:3",
            AspectKind::Setdar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            None
        ),
        (r(1, 1), r(4, 3))
    );
}

#[test]
fn oracle_setdar_default() {
    // ratio "0" -> dar {0,1}: output SAR 1/1, log dar keeps raw {w,h}
    assert_eq!(
        aspect("", AspectKind::Setdar, 64, 48, AV_PIX_FMT_YUV420P, None),
        (r(1, 1), r(64, 48))
    );
}

#[test]
fn oracle_setdar_w_over_h() {
    assert_eq!(
        aspect("w/h", AspectKind::Setdar, 64, 48, AV_PIX_FMT_YUV420P, None),
        (r(1, 1), r(4, 3))
    );
}

#[test]
fn oracle_setsar_4_3() {
    assert_eq!(
        aspect("4/3", AspectKind::Setsar, 64, 48, AV_PIX_FMT_YUV420P, None),
        (r(4, 3), r(16, 9))
    );
}

#[test]
fn oracle_setsar_max() {
    assert_eq!(
        aspect(
            "16/9:max=10",
            AspectKind::Setsar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            None
        ),
        (r(9, 5), r(12, 5))
    );
}

#[test]
fn oracle_setsar_hsub_vsub_yuv422p() {
    assert_eq!(
        aspect(
            "hsub/vsub",
            AspectKind::Setsar,
            64,
            48,
            AV_PIX_FMT_YUV422P,
            None
        ),
        (r(2, 1), r(8, 3))
    );
}

#[test]
fn oracle_setsar_chain_input_sar() {
    // second setsar sees the first one's 4/3 as inlink SAR: sar*2 = 8/3
    let (sar1, _) = aspect("4/3", AspectKind::Setsar, 64, 48, AV_PIX_FMT_YUV420P, None);
    assert_eq!(
        aspect(
            "sar*2",
            AspectKind::Setsar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            Some(sar1)
        ),
        (r(8, 3), r(32, 9))
    );
}

#[test]
fn oracle_setsar_default() {
    // "0" -> SAR {0,1} (ffprobe prints N/A); log dar is w/h
    assert_eq!(
        aspect("", AspectKind::Setsar, 64, 48, AV_PIX_FMT_YUV420P, None),
        (r(0, 1), r(4, 3))
    );
}

#[test]
fn oracle_setdar_dar_variable() {
    // setdar=dar with inlink SAR 4/3: dar var = (w/h)*sar = 16/9
    let (sar, _) = aspect(
        "dar",
        AspectKind::Setdar,
        64,
        48,
        AV_PIX_FMT_YUV420P,
        Some(r(4, 3)),
    );
    assert_eq!(sar, r(4, 3));
}

#[test]
fn oracle_setdar_r_alias() {
    assert_eq!(
        aspect(
            "r=5/4",
            AspectKind::Setdar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            None
        ),
        (r(15, 16), r(5, 4))
    );
}

#[test]
fn oracle_setsar_ratio_alias() {
    assert_eq!(
        aspect(
            "ratio=3/2",
            AspectKind::Setsar,
            64,
            48,
            AV_PIX_FMT_YUV420P,
            None
        ),
        (r(3, 2), r(2, 1))
    );
}

#[test]
fn aspect_filter_frame_is_identity() {
    // The C only sets frame->sample_aspect_ratio; pixels pass through.
    let mut f = AspectFilter::parse("16/9", AspectKind::Setdar).unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P;
    f.configure(&link).unwrap();
    let raw = in_yuv420p();
    let frame = video_frame(
        AV_PIX_FMT_YUV420P,
        64,
        48,
        &raw[..frame_bytes(AV_PIX_FMT_YUV420P, 64, 48)],
    );
    let out = f.filter_frame(&link, frame).unwrap();
    assert_eq!(
        frame_to_raw(&out),
        raw[..frame_bytes(AV_PIX_FMT_YUV420P, 64, 48)]
    );
}

#[test]
fn create_filter_names() {
    for spec in [
        "copy",
        "setdar=16/9",
        "setsar=4/3",
        "avgblur=sizeX=2",
        "chromakey",
        "chromahold",
        "colorkey",
        "colorhold",
    ] {
        let f = create_filter(spec).unwrap_or_else(|_| panic!("{spec}"));
        assert!(!f.name().is_empty());
    }
    assert!(create_filter("nope").is_err());
    assert!(create_filter("copy=1").is_err());
}
