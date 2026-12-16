//! Oracle differential for the filters14 filters (despill, elbg, entropy,
//! epx, fillborders).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w63_filters14` from pinned
//! lavfi sources at 64x48 (epx inputs 32x24), rate 1, 2 or 3 frames, every
//! run with `-cpuflags 0 -filter_threads 1` and `-f rawvideo`. `-cpuflags 0`
//! disables the x86 SIMD paths so the scalar C reference is what the port is
//! compared against; `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`-f lavfi -i testsrc2=size=WxH:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`): `in_yuv420p`, `in_yuv444p`, `in_gray`, `in_rgb24`,
//! `in_bgr24`, `in_gbrp`, `in_rgba`, `in_argb`, `in_abgr`, `in_bgra`,
//! `in_yuva444p`, `in32_rgba`, `in32_bgra`, `in32_argb`, `in32_abgr`,
//! `in_yuv410p`, `in_yuva420p`. The `yuvj*` runs reuse the matching `yuv*`
//! raw bytes (identical layout).
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s WxH -r 1`)
//! and apply the matching `-vf` chain. All rawvideo comparisons are
//! byte-exact (`assert_eq` on the whole stream / [`assert_bytes_eq`] with a
//! first-mismatch report).
//!
//! `entropy` is metadata-only, so its oracle is the `metadata=mode=print`
//! key/value text (`lavfi.entropy.*` lines, ASCII hex fixtures); the pixels
//! are additionally checked to pass through unchanged.
//!
//! `elbg` with `pal8=1` emits a PAL8 rawvideo stream (index plane plus the
//! 1024-byte palette). For `codebook_length=8` only the first 8 palette
//! entries are defined upstream (the rest is uninitialized memory, stable but
//! meaningless), so that fixture is compared plane+8 entries; the 256-entry
//! run compares the whole palette.

use rustmpeg_filter::filters14::{create_stream_filter, EntropyFilter, StreamFilter};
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
fixture!(in_yuv420p, "f14_in_yuv420p.hex");
fixture!(in_yuv444p, "f14_in_yuv444p.hex");
fixture!(in_gray, "f14_in_gray.hex");
fixture!(in_rgb24, "f14_in_rgb24.hex");
fixture!(in_bgr24, "f14_in_bgr24.hex");
fixture!(in_gbrp, "f14_in_gbrp.hex");
fixture!(in_rgba, "f14_in_rgba.hex");
fixture!(in_argb, "f14_in_argb.hex");
fixture!(in_abgr, "f14_in_abgr.hex");
fixture!(in_bgra, "f14_in_bgra.hex");
fixture!(in_yuva444p, "f14_in_yuva444p.hex");
fixture!(in32_rgba, "f14_in32_rgba.hex");
fixture!(in32_bgra, "f14_in32_bgra.hex");
fixture!(in32_argb, "f14_in32_argb.hex");
fixture!(in32_abgr, "f14_in32_abgr.hex");
fixture!(in_yuv410p, "f14_in_yuv410p.hex");
fixture!(in_yuva420p, "f14_in_yuva420p.hex");
fixture!(in_yuv440p, "f14_in_yuv440p.hex");
fixture!(in_yuv411p, "f14_in_yuv411p.hex");
fixture!(in_yuv422p, "f14_in_yuv422p.hex");

// despill
fixture!(ds_rgba_default, "f14_ds_rgba_default.hex");
fixture!(ds_rgba_blue, "f14_ds_rgba_blue.hex");
fixture!(ds_rgba_scales, "f14_ds_rgba_scales.hex");
fixture!(ds_rgba_alpha, "f14_ds_rgba_alpha.hex");
fixture!(ds_rgba_mix1, "f14_ds_rgba_mix1.hex");
fixture!(ds_argb_blue, "f14_ds_argb_blue.hex");
fixture!(ds_abgr_default, "f14_ds_abgr_default.hex");
fixture!(ds_bgra_pos, "f14_ds_bgra_pos.hex");

// epx
fixture!(ep_rgba_n3, "f14_ep_rgba_n3.hex");
fixture!(ep_rgba_n2, "f14_ep_rgba_n2.hex");
fixture!(ep_bgra_n3, "f14_ep_bgra_n3.hex");
fixture!(ep_argb_n2, "f14_ep_argb_n2.hex");
fixture!(ep_abgr_n3, "f14_ep_abgr_n3.hex");

// fillborders
fixture!(fb_smear, "f14_fb_smear.hex");
fixture!(fb_smear_pos, "f14_fb_smear_pos.hex");
fixture!(fb_mirror, "f14_fb_mirror.hex");
fixture!(fb_fixed_red, "f14_fb_fixed_red.hex");
fixture!(fb_fixed_default, "f14_fb_fixed_default.hex");
fixture!(fb_reflect, "f14_fb_reflect.hex");
fixture!(fb_wrap, "f14_fb_wrap.hex");
fixture!(fb_fade, "f14_fb_fade.hex");
fixture!(fb_margins, "f14_fb_margins.hex");
fixture!(fb_gbrp_fixed, "f14_fb_gbrp_fixed.hex");
fixture!(fb_gray_smear, "f14_fb_gray_smear.hex");
fixture!(fb_yuva444_mirror, "f14_fb_yuva444_mirror.hex");
fixture!(fb_chroma, "f14_fb_chroma.hex");
fixture!(fb_yuv410_wrap, "f14_fb_yuv410_wrap.hex");
fixture!(fb_yuva420_margins, "f14_fb_yuva420_margins.hex");
fixture!(fb_yuv411p_smear, "f14_fb_yuv411p_smear.hex");
fixture!(fb_yuv440p_wrap, "f14_fb_yuv440p_wrap.hex");

// elbg
fixture!(el_rgb24_default, "f14_el_rgb24_default.hex");
fixture!(el_rgb24_l16_s4, "f14_el_rgb24_l16_s4.hex");
fixture!(el_rgb24_l2, "f14_el_rgb24_l2.hex");
fixture!(el_rgb24_pos, "f14_el_rgb24_pos.hex");
fixture!(el_rgba_alpha, "f14_el_rgba_alpha.hex");
fixture!(el_rgba_noalpha, "f14_el_rgba_noalpha.hex");
fixture!(el_bgr24, "f14_el_bgr24.hex");
fixture!(el_pal8_8, "f14_el_pal8_8.hex");
fixture!(el_pal8_256, "f14_el_pal8_256.hex");
fixture!(el_argb, "f14_el_argb.hex");
fixture!(el_abgr, "f14_el_abgr.hex");
fixture!(el_bgra, "f14_el_bgra.hex");
fixture!(el_l1, "f14_el_l1.hex");

// entropy metadata text
fixture!(en_yuv420p_normal, "f14_en_yuv420p_normal.hex");
fixture!(en_yuv420p_diff, "f14_en_yuv420p_diff.hex");
fixture!(en_yuv444p_diff, "f14_en_yuv444p_diff.hex");
fixture!(en_gbrp_normal, "f14_en_gbrp_normal.hex");
fixture!(en_gray_diff, "f14_en_gray_diff.hex");
fixture!(en_yuv440p_normal, "f14_en_yuv440p_normal.hex");
fixture!(en_yuv411p_diff, "f14_en_yuv411p_diff.hex");
fixture!(en_yuv422p_normal, "f14_en_yuv422p_normal.hex");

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

/// Same as [`video_frame`] but with `pad` bytes of garbage at the end of
/// every row (linesize > active width), like ffmpeg's aligned buffers.
fn video_frame_padded(fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> AVFrame {
    let d = av_pix_fmt_desc_get(fmt).expect("pixdesc");
    let linesizes = av_image_fill_linesizes(fmt, w).expect("linesizes");
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let mut off = 0usize;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let active = linesizes[p] as usize;
        let row = active + pad;
        let mut data = vec![0x7Fu8; row * ph];
        for r in 0..ph {
            data[r * row..r * row + active]
                .copy_from_slice(&raw[off + r * active..off + (r + 1) * active]);
        }
        f.buf[p] = Some(AVBuffer::from_bytes(&data));
        f.linesize[p] = row as i32;
        off += active * ph;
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

// ------------------------------------------------------- stream driver

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    link
}

fn run_stream_frames(spec: &str, fmt: i32, frames: Vec<AVFrame>) -> Vec<u8> {
    let mut flt = create_stream_filter(spec).expect("create filter");
    let link = link_for(
        fmt,
        frames.first().map_or(0, |f| f.width),
        frames.first().map_or(0, |f| f.height),
    );
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames.into_iter().enumerate() {
        f.pts = i as i64;
        f.time_base = link.time_base;
        for o in flt.push_frame(&link, f).expect("push_frame") {
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    for o in flt.flush(&link).expect("flush") {
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

/// Feed a whole rawvideo stream through a filters14 filter, concatenating
/// the output streams.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    run_stream_frames(spec, fmt, frames_from_raw(fmt, w, h, raw))
}

fn run_video_padded(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> Vec<u8> {
    let n = frame_bytes(fmt, w, h);
    let frames: Vec<AVFrame> = raw
        .chunks(n)
        .map(|c| video_frame_padded(fmt, w, h, c, pad))
        .collect();
    run_stream_frames(spec, fmt, frames)
}

fn text_of(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).expect("utf8 fixture")
}

/// Run the entropy filter directly (its metadata lives on the struct) and
/// return the pass-through stream plus the metadata lines it recorded.
/// `args` is the filter argument string (`mode=...`), without the name.
fn run_entropy(args: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> (Vec<u8>, String) {
    let mut flt = EntropyFilter::parse(args).expect("create filter");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        f.pts = i as i64;
        for o in flt.push_frame(&link, f).expect("push_frame") {
            out.extend_from_slice(&frame_to_raw(&o));
        }
    }
    assert!(flt.flush(&link).expect("flush").is_empty());
    let text: String = flt
        .metadata
        .iter()
        .map(|(k, v)| format!("{k}={v}\n"))
        .collect();
    (out, text)
}

/// Run elbg with `pal8=1`, returning per frame `index plane ++ first
/// pal_bytes palette bytes`.
fn run_elbg_pal8(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8], pal_bytes: usize) -> Vec<u8> {
    let mut flt = create_stream_filter(spec).expect("create filter");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(fmt, w, h, raw).into_iter().enumerate() {
        f.pts = i as i64;
        for o in flt.push_frame(&link, f).expect("push_frame") {
            assert_eq!(o.format, AV_PIX_FMT_PAL8);
            let idx = o.plane(0);
            let iw = o.width as usize;
            let ih = o.height as usize;
            for y in 0..ih {
                out.extend_from_slice(&idx[y * iw..(y + 1) * iw]);
            }
            out.extend_from_slice(&o.plane(1)[..pal_bytes]);
        }
    }
    out
}

/// Trim an oracle PAL8 rawvideo stream to `index plane ++ pal_bytes` per
/// frame so it can be compared with [`run_elbg_pal8`].
fn trim_pal8(raw: &[u8], w: usize, h: usize, pal_bytes: usize) -> Vec<u8> {
    let frame = w * h + 1024;
    assert_eq!(raw.len() % frame, 0, "pal8 stream not frame aligned");
    let mut out = Vec::new();
    for f in raw.chunks(frame) {
        out.extend_from_slice(&f[..w * h]);
        out.extend_from_slice(&f[w * h..w * h + pal_bytes]);
    }
    out
}

#[test]
fn padded_linesize_matches_tight() {
    // Real ffmpeg buffers are aligned; linesize > width must not change the
    // active pixels.
    for (spec, fmt, raw) in [
        ("despill=type=blue:mix=0.25", AV_PIX_FMT_RGBA, in_rgba()),
        (
            "elbg=codebook_length=8:nb_steps=2:seed=3",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
        ),
        (
            "fillborders=left=3:right=2:top=1:bottom=4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        (
            "fillborders=left=2:right=2:top=2:bottom=2:mode=wrap",
            AV_PIX_FMT_GRAY8,
            in_gray(),
        ),
        ("entropy", AV_PIX_FMT_YUV420P, in_yuv420p()),
    ] {
        let tight = run_video(spec, fmt, 64, 48, &raw);
        for pad in [1usize, 7, 16] {
            assert_bytes_eq(
                &format!("{spec} pad={pad}"),
                &run_video_padded(spec, fmt, 64, 48, &raw, pad),
                &tight,
            );
        }
    }
}

// ----------------------------------------------------------------- despill

#[test]
fn oracle_ds_default() {
    assert_bytes_eq(
        "ds default rgba",
        &run_video("despill", AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
        &ds_rgba_default(),
    );
    // the default type is the named constant `green`
    assert_bytes_eq(
        "ds type=green",
        &run_video("despill=type=green", AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
        &ds_rgba_default(),
    );
    assert_bytes_eq(
        "ds default abgr",
        &run_video("despill", AV_PIX_FMT_ABGR, 64, 48, &in_abgr()),
        &ds_abgr_default(),
    );
}

#[test]
fn oracle_ds_options() {
    for (spec, want, name) in [
        (
            "despill=type=blue:mix=0.3:expand=0.4",
            ds_rgba_blue(),
            "blue",
        ),
        (
            "despill=red=0.5:green=-0.5:blue=0.25:brightness=0.1",
            ds_rgba_scales(),
            "scales",
        ),
        ("despill=alpha=1", ds_rgba_alpha(), "alpha"),
        ("despill=mix=1:expand=1", ds_rgba_mix1(), "mix1"),
    ] {
        assert_bytes_eq(
            &format!("ds {name}"),
            &run_video(spec, AV_PIX_FMT_RGBA, 64, 48, &in_rgba()),
            &want,
        );
    }
}

#[test]
fn oracle_ds_formats_and_positional() {
    assert_bytes_eq(
        "ds argb",
        &run_video("despill=type=blue", AV_PIX_FMT_ARGB, 64, 48, &in_argb()),
        &ds_argb_blue(),
    );
    assert_bytes_eq(
        "ds bgra positional",
        &run_video("despill=blue:0.25", AV_PIX_FMT_BGRA, 64, 48, &in_bgra()),
        &ds_bgra_pos(),
    );
}

// --------------------------------------------------------------------- epx

#[test]
fn oracle_ep_default() {
    let got = run_video("epx", AV_PIX_FMT_RGBA, 32, 24, &in32_rgba());
    assert_bytes_eq("ep rgba n3", &got, &ep_rgba_n3());
    // two input frames, each scaled 3x
    assert_eq!(got.len(), 2 * 32 * 3 * 24 * 3 * 4);
}

#[test]
fn oracle_ep_n2() {
    assert_bytes_eq(
        "ep rgba n2",
        &run_video("epx=n=2", AV_PIX_FMT_RGBA, 32, 24, &in32_rgba()),
        &ep_rgba_n2(),
    );
    assert_bytes_eq(
        "ep argb n2",
        &run_video("epx=n=2", AV_PIX_FMT_ARGB, 32, 24, &in32_argb()),
        &ep_argb_n2(),
    );
    // positional shorthand: the first option is `n`
    assert_bytes_eq(
        "ep rgba positional",
        &run_video("epx=2", AV_PIX_FMT_RGBA, 32, 24, &in32_rgba()),
        &ep_rgba_n2(),
    );
}

#[test]
fn oracle_ep_formats() {
    assert_bytes_eq(
        "ep bgra n3",
        &run_video("epx", AV_PIX_FMT_BGRA, 32, 24, &in32_bgra()),
        &ep_bgra_n3(),
    );
    assert_bytes_eq(
        "ep abgr n3",
        &run_video("epx", AV_PIX_FMT_ABGR, 32, 24, &in32_abgr()),
        &ep_abgr_n3(),
    );
}

// -------------------------------------------------------------- fillborders

#[test]
fn oracle_fb_smear() {
    assert_bytes_eq(
        "fb smear",
        &run_video(
            "fillborders=left=3:top=2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &fb_smear(),
    );
    assert_bytes_eq(
        "fb smear positional",
        &run_video("fillborders=3:2", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &fb_smear_pos(),
    );
    // chroma borders are shifted (left=7 -> chroma left=3, top=3 -> 1)
    assert_bytes_eq(
        "fb chroma",
        &run_video(
            "fillborders=left=7:right=5:top=3:bottom=5",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &fb_chroma(),
    );
}

#[test]
fn oracle_fb_modes() {
    for (spec, want, name) in [
        (
            "fillborders=left=5:right=4:top=3:bottom=6:mode=mirror",
            fb_mirror(),
            "mirror",
        ),
        (
            "fillborders=left=3:top=2:mode=fixed",
            fb_fixed_default(),
            "fixed default",
        ),
        (
            "fillborders=left=3:right=2:top=4:bottom=1:mode=fixed:color=red",
            fb_fixed_red(),
            "fixed red",
        ),
        (
            "fillborders=left=3:right=4:top=2:bottom=5:mode=reflect",
            fb_reflect(),
            "reflect",
        ),
        (
            "fillborders=left=9:right=7:top=5:bottom=3:mode=wrap",
            fb_wrap(),
            "wrap",
        ),
        (
            "fillborders=left=8:right=6:top=4:bottom=2:mode=fade:color=0x40a0c0",
            fb_fade(),
            "fade",
        ),
        (
            "fillborders=left=3:right=5:top=2:bottom=4:mode=margins",
            fb_margins(),
            "margins",
        ),
    ] {
        assert_bytes_eq(
            &format!("fb {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
            &want,
        );
    }
}

#[test]
fn oracle_fb_formats() {
    for (spec, fmt, w, h, raw, want, name) in [
        (
            "fillborders=left=2:right=3:top=1:bottom=2:mode=fixed:color=0x112233",
            AV_PIX_FMT_GBRP,
            64,
            48,
            in_gbrp(),
            fb_gbrp_fixed(),
            "gbrp fixed",
        ),
        (
            "fillborders=left=5:right=3:top=4:bottom=2",
            AV_PIX_FMT_GRAY8,
            64,
            48,
            in_gray(),
            fb_gray_smear(),
            "gray smear",
        ),
        (
            "fillborders=left=4:right=2:top=3:bottom=1:mode=mirror",
            AV_PIX_FMT_YUVA444P,
            64,
            48,
            in_yuva444p(),
            fb_yuva444_mirror(),
            "yuva444 mirror",
        ),
        (
            "fillborders=left=8:right=8:top=8:bottom=8:mode=wrap",
            AV_PIX_FMT_YUV410P,
            64,
            48,
            in_yuv410p(),
            fb_yuv410_wrap(),
            "yuv410 wrap",
        ),
        (
            "fillborders=left=3:right=3:top=2:bottom=2:mode=margins",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            in_yuva420p(),
            fb_yuva420_margins(),
            "yuva420 margins",
        ),
        (
            "fillborders=left=5:right=3:top=2:bottom=2",
            AV_PIX_FMT_YUV411P,
            64,
            48,
            in_yuv411p(),
            fb_yuv411p_smear(),
            "yuv411p smear",
        ),
        (
            "fillborders=left=4:right=4:top=4:bottom=4:mode=wrap",
            AV_PIX_FMT_YUV440P,
            64,
            48,
            in_yuv440p(),
            fb_yuv440p_wrap(),
            "yuv440p wrap",
        ),
    ] {
        assert_bytes_eq(
            &format!("fb {name}"),
            &run_video(spec, fmt, w, h, &raw),
            &want,
        );
    }
}

#[test]
fn fb_zero_borders_is_identity() {
    for mode in [
        "smear", "mirror", "fixed", "reflect", "wrap", "fade", "margins",
    ] {
        let spec = format!("fillborders=mode={mode}");
        assert_bytes_eq(
            &format!("fb zero {mode}"),
            &run_video(&spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
            &in_yuv420p(),
        );
    }
}

// -------------------------------------------------------------------- elbg

#[test]
fn oracle_el_default() {
    assert_bytes_eq(
        "el default rgb24",
        &run_video("elbg=seed=42", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        &el_rgb24_default(),
    );
}

#[test]
fn oracle_el_steps_and_lengths() {
    assert_bytes_eq(
        "el l16 s4",
        &run_video(
            "elbg=codebook_length=16:nb_steps=4:seed=1234",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24(),
        ),
        &el_rgb24_l16_s4(),
    );
    // recursion path: 3072 points > 24 * 2 codebook entries
    assert_bytes_eq(
        "el l2",
        &run_video("elbg=l=2:n=8:s=7", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        &el_rgb24_l2(),
    );
}

#[test]
fn oracle_el_positional() {
    assert_bytes_eq(
        "el positional",
        &run_video("elbg=8:2:99", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        &el_rgb24_pos(),
    );
}

#[test]
fn oracle_el_alpha() {
    assert_bytes_eq(
        "el rgba alpha",
        &run_video(
            "elbg=codebook_length=8:nb_steps=3:seed=99:use_alpha=1",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba(),
        ),
        &el_rgba_alpha(),
    );
    assert_bytes_eq(
        "el rgba noalpha",
        &run_video(
            "elbg=codebook_length=8:nb_steps=3:seed=99",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba(),
        ),
        &el_rgba_noalpha(),
    );
}

#[test]
fn oracle_el_bgr24() {
    assert_bytes_eq(
        "el bgr24",
        &run_video(
            "elbg=codebook_length=8:nb_steps=2:seed=5",
            AV_PIX_FMT_BGR24,
            64,
            48,
            &in_bgr24(),
        ),
        &el_bgr24(),
    );
}

#[test]
fn oracle_el_packed_formats() {
    for (spec, fmt, raw, want, name) in [
        (
            "elbg=codebook_length=6:nb_steps=2:seed=21",
            AV_PIX_FMT_ARGB,
            in_argb(),
            el_argb(),
            "argb",
        ),
        (
            "elbg=codebook_length=6:nb_steps=2:seed=22",
            AV_PIX_FMT_ABGR,
            in_abgr(),
            el_abgr(),
            "abgr",
        ),
        (
            "elbg=codebook_length=6:nb_steps=2:seed=23",
            AV_PIX_FMT_BGRA,
            in_bgra(),
            el_bgra(),
            "bgra",
        ),
    ] {
        assert_bytes_eq(
            &format!("el {name}"),
            &run_video(spec, fmt, 64, 48, &raw),
            &want,
        );
    }
}

#[test]
fn oracle_el_single_entry_codebook() {
    assert_bytes_eq(
        "el l1",
        &run_video(
            "elbg=codebook_length=1:nb_steps=3:seed=1",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24(),
        ),
        &el_l1(),
    );
}

#[test]
fn oracle_el_pal8() {
    let got8 = run_elbg_pal8(
        "elbg=codebook_length=8:nb_steps=2:seed=11:pal8=1",
        AV_PIX_FMT_RGB24,
        64,
        48,
        &in_rgb24(),
        8 * 4,
    );
    assert_bytes_eq("el pal8 8", &got8, &trim_pal8(&el_pal8_8(), 64, 48, 8 * 4));

    let got256 = run_elbg_pal8(
        "elbg=codebook_length=256:nb_steps=1:seed=11:pal8=1",
        AV_PIX_FMT_RGB24,
        64,
        48,
        &in_rgb24(),
        1024,
    );
    assert_bytes_eq(
        "el pal8 256",
        &got256,
        &trim_pal8(&el_pal8_256(), 64, 48, 1024),
    );
}

// ----------------------------------------------------------------- entropy

#[test]
fn oracle_en_yuv420p() {
    for (mode, want, name) in [
        ("normal", en_yuv420p_normal(), "normal"),
        ("diff", en_yuv420p_diff(), "diff"),
    ] {
        let spec = format!("mode={mode}");
        let (pix, meta) = run_entropy(&spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p());
        assert_bytes_eq(&format!("en {name} pixels"), &pix, &in_yuv420p());
        assert_eq!(meta, text_of(&want), "entropy metadata {name}");
    }
    // positional shorthand: the first option is `mode`
    let (_, meta) = run_entropy("diff", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p());
    assert_eq!(meta, text_of(&en_yuv420p_diff()), "entropy positional");
}

#[test]
fn oracle_en_formats() {
    for (spec, fmt, raw, want, name) in [
        (
            "mode=diff",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            en_yuv444p_diff(),
            "yuv444p diff",
        ),
        (
            "",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            en_gbrp_normal(),
            "gbrp normal",
        ),
        (
            "mode=diff",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            en_gray_diff(),
            "gray diff",
        ),
        (
            "",
            AV_PIX_FMT_YUV440P,
            in_yuv440p(),
            en_yuv440p_normal(),
            "yuv440p normal",
        ),
        (
            "mode=diff",
            AV_PIX_FMT_YUV411P,
            in_yuv411p(),
            en_yuv411p_diff(),
            "yuv411p diff",
        ),
        (
            "",
            AV_PIX_FMT_YUV422P,
            in_yuv422p(),
            en_yuv422p_normal(),
            "yuv422p normal",
        ),
    ] {
        let (pix, meta) = run_entropy(spec, fmt, 64, 48, &raw);
        assert_bytes_eq(&format!("en {name} pixels"), &pix, &raw);
        assert_eq!(meta, text_of(&want), "entropy metadata {name}");
    }
}

// ------------------------------------------------------------- graph path

#[test]
fn factory_registers_all_five() {
    for spec in ["despill", "elbg=seed=1", "entropy", "epx", "fillborders"] {
        assert!(
            rustmpeg_filter::filters14::create_filter(spec).is_ok(),
            "{spec}"
        );
        assert!(
            rustmpeg_filter::filters14::create_stream_filter(spec).is_ok(),
            "{spec}"
        );
    }
    assert!(rustmpeg_filter::filters14::create_filter("notafilter").is_err());
    assert!(rustmpeg_filter::filters14::create_filter("despill=bogus=1").is_err());
    assert!(rustmpeg_filter::filters14::create_filter("fillborders=mode=7").is_err());
}

#[test]
fn graph_path_despill() {
    use rustmpeg_filter::filters14::create_filter;
    use rustmpeg_filter::graph::FilterGraph;

    let mut g = FilterGraph::new();
    g.add(
        create_filter("despill=type=blue:mix=0.3:expand=0.4").expect("create"),
        "despill",
    );
    g.config(link_for(AV_PIX_FMT_RGBA, 64, 48)).expect("config");
    let n = 64 * 48 * 4;
    let frame = video_frame(AV_PIX_FMT_RGBA, 64, 48, &in_rgba()[..n]);
    let out = g.push_frame(frame).expect("push");
    assert_bytes_eq("graph despill", &frame_to_raw(&out), &ds_rgba_blue()[..n]);
}

// ------------------------------------------------- yuvj aliases (same bytes)

#[test]
fn yuvj_aliases_match_yuv() {
    // yuvj420p has the same layout as yuv420p; these filters ignore range.
    assert_bytes_eq(
        "fillborders yuvj420p",
        &run_video(
            "fillborders=left=3:top=2",
            AV_PIX_FMT_YUVJ420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &fb_smear(),
    );
    let (_, meta) = run_entropy("", AV_PIX_FMT_YUVJ420P, 64, 48, &in_yuv420p());
    assert_eq!(meta, text_of(&en_yuv420p_normal()));
}

// ------------------------------------------------------- configure errors

#[test]
fn configure_errors() {
    // fillborders: borders bigger than the frame
    let mut flt = create_stream_filter("fillborders=left=40").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)),
        Err(-22)
    );
    // fillborders: reflect needs strictly more than twice the border
    let mut flt = create_stream_filter("fillborders=left=32:mode=reflect").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)),
        Err(-22)
    );
    // fillborders: unsupported (16-bit) format
    let mut flt = create_stream_filter("fillborders").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48)),
        Err(-22)
    );
    // despill: only packed 4-component RGBA formats
    let mut flt = create_stream_filter("despill").expect("create");
    assert_eq!(flt.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48)), Err(-22));
    // epx: same
    let mut flt = create_stream_filter("epx").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P, 64, 48)),
        Err(-22)
    );
    // entropy: 10-bit format is listed upstream but not ported
    let mut flt = create_stream_filter("entropy").expect("create");
    assert_eq!(
        flt.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48)),
        Err(-22)
    );
    // elbg: pal8 output is limited to a 256-entry codebook (checked at init)
    assert!(create_stream_filter("elbg=pal8=1:codebook_length=257").is_err());
    assert!(create_stream_filter("elbg=pal8=1:codebook_length=256").is_ok());
}
