//! Oracle differential for the filters17 filters (midequalizer, mix/tmix,
//! monochrome, neighbor, noise).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w67_filters17` from pinned
//! rawvideo inputs at 64x48, rate 1, every run with `-cpuflags 0
//! -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD
//! paths so the scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`ffmpeg -f lavfi -i SRC=size=64x48:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`): `testsrc2` for `in_t2_*` (N = 1, or 4 for the multi-frame
//! `in_t2_yuv420p_4f`) and `rgbtestsrc` for `in_rg_*`. Filter runs re-read the
//! raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`) and apply the matching
//! `-vf` chain; two-input filters use `-filter_complex "[0:v][1:v]mix=..."` /
//! `"[0:v][1:v]midequalizer=..."` and the three-input mix case
//! `"[0:v]split=2[a][b];[a][b][1:v]mix=inputs=3:weights=1 2 1"`.
//! All rawvideo comparisons are byte-exact.
//!
//! `noise` accepts every planar format whose depth is a multiple of 8; `gray`
//! has no PLANAR flag upstream so it is absent from that list (and from the
//! fixtures). `mix`'s upstream format list is "anything but bitstream/
//! hwaccel/paletted/big-endian"; this port keeps the 8-bit paths only, so
//! the `yuv420p10le` cases below assert the documented configure-time
//! rejection.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters17::{
    MidEqualizerFilter, MixFilter, MonochromeFilter, NeighborFilter, NeighborKind, NoiseFilter,
    TmixFilter, create_filter, create_stream_filter,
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

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_t2_yuv420p, "f17_in_t2_yuv420p.hex");
fixture!(in_t2_yuv420p_4f, "f17_in_t2_yuv420p_4f.hex");
fixture!(in_rg_yuv420p, "f17_in_rg_yuv420p.hex");
fixture!(in_t2_gbrp, "f17_in_t2_gbrp.hex");
fixture!(in_rg_gbrp, "f17_in_rg_gbrp.hex");
fixture!(in_t2_gray, "f17_in_t2_gray.hex");
fixture!(in_t2_rgb24, "f17_in_t2_rgb24.hex");
fixture!(in_rg_rgb24, "f17_in_rg_rgb24.hex");
fixture!(in_t2_yuv444p, "f17_in_t2_yuv444p.hex");
fixture!(in_t2_yuv422p, "f17_in_t2_yuv422p.hex");
fixture!(in_t2_yuva420p, "f17_in_t2_yuva420p.hex");
fixture!(in_t2_yuv410p, "f17_in_t2_yuv410p.hex");
fixture!(in_t2_yuv411p, "f17_in_t2_yuv411p.hex");
fixture!(in_t2_yuv440p, "f17_in_t2_yuv440p.hex");
fixture!(in_t2_yuvj420p, "f17_in_t2_yuvj420p.hex");
fixture!(in_t2_nv12, "f17_in_t2_nv12.hex");

// monochrome
fixture!(mono_default_yuv420p, "f17_mono_default_yuv420p.hex");
fixture!(mono_cb_yuv420p, "f17_mono_cb_yuv420p.hex");
fixture!(mono_cr_yuv420p, "f17_mono_cr_yuv420p.hex");
fixture!(mono_size_yuv420p, "f17_mono_size_yuv420p.hex");
fixture!(mono_high_yuv420p, "f17_mono_high_yuv420p.hex");
fixture!(mono_all_yuv420p, "f17_mono_all_yuv420p.hex");
fixture!(mono_default_yuv444p, "f17_mono_default_yuv444p.hex");
fixture!(mono_default_yuva420p, "f17_mono_default_yuva420p.hex");
fixture!(mono_default_yuv410p, "f17_mono_default_yuv410p.hex");
fixture!(mono_default_yuv411p, "f17_mono_default_yuv411p.hex");
fixture!(mono_default_yuv440p, "f17_mono_default_yuv440p.hex");
fixture!(mono_default_yuvj420p, "f17_mono_default_yuvj420p.hex");

// neighbor
fixture!(nb_er_default_yuv420p, "f17_nb_er_default_yuv420p.hex");
fixture!(nb_er_coord1_thr5, "f17_nb_er_coord1_thr5.hex");
fixture!(nb_er_coord0, "f17_nb_er_coord0.hex");
fixture!(nb_er_thr0, "f17_nb_er_thr0.hex");
fixture!(nb_dl_default_yuv420p, "f17_nb_dl_default_yuv420p.hex");
fixture!(nb_dl_coord170_thr30, "f17_nb_dl_coord170_thr30.hex");
fixture!(nb_df_thr10, "f17_nb_df_thr10.hex");
fixture!(nb_if_thr10, "f17_nb_if_thr10.hex");
fixture!(nb_df_default, "f17_nb_df_default.hex");
fixture!(nb_er_gbrp, "f17_nb_er_gbrp.hex");
fixture!(nb_er_gray, "f17_nb_er_gray.hex");
fixture!(nb_er_yuva420p, "f17_nb_er_yuva420p.hex");
fixture!(nb_df_yuv422p, "f17_nb_df_yuv422p.hex");
fixture!(nb_er_planes_yuva420p, "f17_nb_er_planes_yuva420p.hex");

// noise
fixture!(ns_default_yuv420p, "f17_ns_default_yuv420p.hex");
fixture!(ns_alls20_t_yuv420p, "f17_ns_alls20_t_yuv420p.hex");
fixture!(ns_alls20_u_yuv420p, "f17_ns_alls20_u_yuv420p.hex");
fixture!(ns_alls20_yuv420p, "f17_ns_alls20_yuv420p.hex");
fixture!(ns_alls10_a_yuv420p, "f17_ns_alls10_a_yuv420p.hex");
fixture!(ns_alls10_p_yuv420p, "f17_ns_alls10_p_yuv420p.hex");
fixture!(ns_alls10_ap_yuv420p, "f17_ns_alls10_ap_yuv420p.hex");
fixture!(ns_alls10_tu_yuv420p, "f17_ns_alls10_tu_yuv420p.hex");
fixture!(ns_c0s30_c1s10_c2s20, "f17_ns_c0s30_c1s10_c2s20.hex");
fixture!(ns_c0seed5_c0s15, "f17_ns_c0seed5_c0s15.hex");
fixture!(ns_allseed3_alls20_t, "f17_ns_allseed3_alls20_t.hex");
fixture!(ns_alls20_t_gbrp, "f17_ns_alls20_t_gbrp.hex");
fixture!(ns_alls20_t_yuv444p, "f17_ns_alls20_t_yuv444p.hex");
fixture!(ns_alls20_t_nv12, "f17_ns_alls20_t_nv12.hex");
fixture!(ns_alls20_t_4f_yuv420p, "f17_ns_alls20_t_4f_yuv420p.hex");
fixture!(ns_alls20_4f_yuv420p, "f17_ns_alls20_4f_yuv420p.hex");
fixture!(ns_alls20_a_4f_yuv420p, "f17_ns_alls20_a_4f_yuv420p.hex");

// mix
fixture!(mx_default_yuv420p, "f17_mx_default_yuv420p.hex");
fixture!(mx_w025_075_yuv420p, "f17_mx_w025_075_yuv420p.hex");
fixture!(mx_scale2_yuv420p, "f17_mx_scale2_yuv420p.hex");
fixture!(mx_planes1_yuv420p, "f17_mx_planes1_yuv420p.hex");
fixture!(mx_planes4_yuv420p, "f17_mx_planes4_yuv420p.hex");
fixture!(mx_rgb24, "f17_mx_rgb24.hex");
fixture!(mx_gbrp, "f17_mx_gbrp.hex");
fixture!(mx_gray, "f17_mx_gray.hex");
fixture!(mx_w2_yuv420p, "f17_mx_w2_yuv420p.hex");
fixture!(mx_pipe_yuv420p, "f17_mx_pipe_yuv420p.hex");
fixture!(mx_3in_yuv420p, "f17_mx_3in_yuv420p.hex");

// tmix
fixture!(tx_f3_yuv420p, "f17_tx_f3_yuv420p.hex");
fixture!(tx_f3_w121_yuv420p, "f17_tx_f3_w121_yuv420p.hex");
fixture!(tx_f3_fast_yuv420p, "f17_tx_f3_fast_yuv420p.hex");
fixture!(tx_f2_yuv420p, "f17_tx_f2_yuv420p.hex");
fixture!(tx_f1_yuv420p, "f17_tx_f1_yuv420p.hex");

// midequalizer
fixture!(me_default_yuv420p, "f17_me_default_yuv420p.hex");
fixture!(me_planes1_yuv420p, "f17_me_planes1_yuv420p.hex");
fixture!(me_planes2_yuv420p, "f17_me_planes2_yuv420p.hex");
fixture!(me_planes0_yuv420p, "f17_me_planes0_yuv420p.hex");
fixture!(me_gbrp, "f17_me_gbrp.hex");
fixture!(me_gray, "f17_me_gray.hex");
fixture!(me_yuva420p, "f17_me_yuva420p.hex");
fixture!(me_yuv444p, "f17_me_yuv444p.hex");
fixture!(me_swap_yuv420p, "f17_me_swap_yuv420p.hex");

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

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    link
}

// ------------------------------------------------------- drivers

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

/// Strip the filter name from a `name=args` spec (`parse` takes args only).
fn filter_args(spec: &str) -> &str {
    spec.split_once('=').map_or("", |(_, a)| a)
}

/// `mix` with N rawvideo inputs, one output frame per input frame set.
fn run_mix(spec: &str, fmt: i32, w: i32, h: i32, inputs: &[&[u8]]) -> Vec<u8> {
    let mut flt = MixFilter::parse(filter_args(spec)).expect("parse mix");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames: Vec<Vec<AVFrame>> = inputs
        .iter()
        .map(|raw| frames_from_raw(fmt, w, h, raw))
        .collect();
    let n = frames.iter().map(Vec::len).min().unwrap();
    let mut out = Vec::new();
    for k in 0..n {
        let ins: Vec<AVFrame> = frames.iter().map(|v| v[k].clone_ref()).collect();
        let o = flt.filter_frames(&ins).expect("filter_frames");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

/// `midequalizer` on two rawvideo inputs.
fn run_midequalizer(spec: &str, fmt: i32, w: i32, h: i32, a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut flt = MidEqualizerFilter::parse(filter_args(spec)).expect("parse midequalizer");
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let af = frames_from_raw(fmt, w, h, a);
    let bf = frames_from_raw(fmt, w, h, b);
    assert_eq!(af.len(), bf.len());
    let mut out = Vec::new();
    for (x, y) in af.iter().zip(&bf) {
        let o = flt.filter_pair(x, y).expect("filter_pair");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

// ----------------------------------------------------------- misc checks

#[test]
fn padded_linesize_matches_tight() {
    // Real ffmpeg buffers are aligned; linesize > width must not change the
    // active pixels.
    for (spec, fmt, raw) in [
        ("monochrome=high=0.5", AV_PIX_FMT_YUV420P, in_t2_yuv420p()),
        ("erosion", AV_PIX_FMT_YUV420P, in_t2_yuv420p()),
        ("noise=alls=20:allf=t", AV_PIX_FMT_YUV420P, in_t2_yuv420p()),
        ("noise=alls=20:allf=t", AV_PIX_FMT_GBRP, in_t2_gbrp()),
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

#[test]
fn unsupported_formats_rejected() {
    for fmt in [AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P10LE] {
        let link = link_for(fmt, 64, 48);
        let mut f = MonochromeFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "monochrome {fmt}");
        let mut f = NeighborFilter::parse(NeighborKind::Erosion, "").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "erosion {fmt}");
        let mut f = MidEqualizerFilter::parse("").unwrap();
        assert_eq!(f.configure(&link).unwrap_err(), -22, "midequalizer {fmt}");
    }
    // mix/tmix accept packed 8-bit RGB but not the unported higher-depth path.
    let mut f = MixFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48)).is_ok());
    let mut f = MixFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48))
            .unwrap_err(),
        -22
    );
    let mut f = TmixFilter::parse("frames=2").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48)).is_ok());
    let mut f = TmixFilter::parse("frames=2").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48))
            .unwrap_err(),
        -22
    );
    // noise: only planar formats whose depth is a multiple of 8.
    let mut f = NoiseFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
        -22
    );
    let mut f = NoiseFilter::parse("").unwrap();
    assert_eq!(
        f.configure(&link_for(AV_PIX_FMT_YUV420P10LE, 64, 48))
            .unwrap_err(),
        -22
    );
    let mut f = NoiseFilter::parse("").unwrap();
    assert!(
        f.configure(&link_for(AV_PIX_FMT_GBRP16LE, 64, 48)).is_ok(),
        "noise is byte-wise and accepts depth 16"
    );
    let mut f = NoiseFilter::parse("").unwrap();
    assert!(f.configure(&link_for(AV_PIX_FMT_NV12, 64, 48)).is_ok());
}

// -------------------------------------------------------------- per filter

#[test]
fn oracle_monochrome() {
    for (spec, fmt, raw, want, name) in [
        (
            "monochrome",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_default_yuv420p(),
            "monochrome default yuv420p",
        ),
        (
            "monochrome=cb=0.5",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_cb_yuv420p(),
            "monochrome cb=0.5",
        ),
        (
            "monochrome=cr=-0.5",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_cr_yuv420p(),
            "monochrome cr=-0.5",
        ),
        (
            "monochrome=size=4",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_size_yuv420p(),
            "monochrome size=4",
        ),
        (
            "monochrome=high=0.5",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_high_yuv420p(),
            "monochrome high=0.5",
        ),
        (
            "monochrome=cb=0.7:cr=-0.3:size=2.5:high=0.25",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            mono_all_yuv420p(),
            "monochrome all options",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUV444P,
            in_t2_yuv444p(),
            mono_default_yuv444p(),
            "monochrome yuv444p",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            mono_default_yuva420p(),
            "monochrome yuva420p",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUV410P,
            in_t2_yuv410p(),
            mono_default_yuv410p(),
            "monochrome yuv410p",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUV411P,
            in_t2_yuv411p(),
            mono_default_yuv411p(),
            "monochrome yuv411p",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUV440P,
            in_t2_yuv440p(),
            mono_default_yuv440p(),
            "monochrome yuv440p",
        ),
        (
            "monochrome",
            AV_PIX_FMT_YUVJ420P,
            in_t2_yuvj420p(),
            mono_default_yuvj420p(),
            "monochrome yuvj420p",
        ),
    ] {
        assert_bytes_eq(name, &run_video(spec, fmt, 64, 48, &raw), &want);
    }
}

#[test]
fn oracle_neighbor() {
    for (spec, fmt, raw, want, name) in [
        (
            "erosion",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_er_default_yuv420p(),
            "erosion default",
        ),
        (
            "erosion=coordinates=1:threshold0=5",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_er_coord1_thr5(),
            "erosion coordinates=1 threshold0=5",
        ),
        (
            "erosion=coordinates=0",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_er_coord0(),
            "erosion coordinates=0",
        ),
        (
            "erosion=threshold0=0",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_er_thr0(),
            "erosion threshold0=0",
        ),
        (
            "dilation",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_dl_default_yuv420p(),
            "dilation default",
        ),
        (
            "dilation=coordinates=170:threshold0=30",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_dl_coord170_thr30(),
            "dilation coordinates=170 threshold0=30",
        ),
        (
            "deflate=threshold0=10",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_df_thr10(),
            "deflate threshold0=10",
        ),
        (
            "inflate=threshold0=10",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_if_thr10(),
            "inflate threshold0=10",
        ),
        (
            "deflate",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            nb_df_default(),
            "deflate default",
        ),
        (
            "erosion",
            AV_PIX_FMT_GBRP,
            in_t2_gbrp(),
            nb_er_gbrp(),
            "erosion gbrp",
        ),
        (
            "erosion",
            AV_PIX_FMT_GRAY8,
            in_t2_gray(),
            nb_er_gray(),
            "erosion gray",
        ),
        (
            "erosion",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            nb_er_yuva420p(),
            "erosion yuva420p",
        ),
        (
            "deflate=threshold1=5",
            AV_PIX_FMT_YUV422P,
            in_t2_yuv422p(),
            nb_df_yuv422p(),
            "deflate threshold1=5 yuv422p",
        ),
        (
            "erosion=coordinates=255:threshold0=3:threshold1=7:threshold2=11:threshold3=13",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            nb_er_planes_yuva420p(),
            "erosion per-plane thresholds yuva420p",
        ),
    ] {
        assert_bytes_eq(name, &run_video(spec, fmt, 64, 48, &raw), &want);
    }
}

#[test]
fn oracle_noise() {
    for (spec, fmt, raw, want, name) in [
        (
            "noise",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_default_yuv420p(),
            "noise default (copy)",
        ),
        (
            "noise=alls=20:allf=t",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls20_t_yuv420p(),
            "noise alls=20 allf=t",
        ),
        (
            "noise=alls=20:allf=u",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls20_u_yuv420p(),
            "noise alls=20 allf=u",
        ),
        (
            "noise=alls=20",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls20_yuv420p(),
            "noise alls=20 (gaussian)",
        ),
        (
            "noise=alls=10:allf=a",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls10_a_yuv420p(),
            "noise alls=10 allf=a",
        ),
        (
            "noise=alls=10:allf=p",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls10_p_yuv420p(),
            "noise alls=10 allf=p",
        ),
        (
            "noise=alls=10:allf=a+p",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls10_ap_yuv420p(),
            "noise alls=10 allf=a+p",
        ),
        (
            "noise=alls=10:allf=t+u",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_alls10_tu_yuv420p(),
            "noise alls=10 allf=t+u",
        ),
        (
            "noise=c0s=30:c1s=10:c2s=20",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_c0s30_c1s10_c2s20(),
            "noise per-component strengths",
        ),
        (
            "noise=c0_seed=5:c0s=15",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_c0seed5_c0s15(),
            "noise c0_seed quirk",
        ),
        (
            "noise=all_seed=3:alls=20:allf=t",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            ns_allseed3_alls20_t(),
            "noise all_seed=3",
        ),
        (
            "noise=alls=20:allf=t",
            AV_PIX_FMT_GBRP,
            in_t2_gbrp(),
            ns_alls20_t_gbrp(),
            "noise gbrp",
        ),
        (
            "noise=alls=20:allf=t",
            AV_PIX_FMT_YUV444P,
            in_t2_yuv444p(),
            ns_alls20_t_yuv444p(),
            "noise yuv444p",
        ),
        (
            "noise=alls=20:allf=t",
            AV_PIX_FMT_NV12,
            in_t2_nv12(),
            ns_alls20_t_nv12(),
            "noise nv12 (semi-planar)",
        ),
        (
            "noise=alls=20:allf=t",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p_4f(),
            ns_alls20_t_4f_yuv420p(),
            "noise temporal 4 frames",
        ),
        (
            "noise=alls=20",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p_4f(),
            ns_alls20_4f_yuv420p(),
            "noise non-temporal 4 frames",
        ),
        (
            "noise=alls=20:allf=a",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p_4f(),
            ns_alls20_a_4f_yuv420p(),
            "noise averaged 4 frames",
        ),
    ] {
        assert_bytes_eq(name, &run_video(spec, fmt, 64, 48, &raw), &want);
    }
}

#[test]
fn oracle_mix() {
    for (spec, fmt, inputs, want, name) in [
        (
            "mix",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_default_yuv420p(),
            "mix default",
        ),
        (
            "mix=weights=0.25 0.75",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_w025_075_yuv420p(),
            "mix weights=0.25 0.75",
        ),
        (
            "mix=scale=2",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_scale2_yuv420p(),
            "mix scale=2",
        ),
        (
            "mix=planes=1",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_planes1_yuv420p(),
            "mix planes=1",
        ),
        (
            "mix=planes=4",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_planes4_yuv420p(),
            "mix planes=4",
        ),
        (
            "mix=weights=0.75 0.25",
            AV_PIX_FMT_RGB24,
            vec![in_t2_rgb24(), in_rg_rgb24()],
            mx_rgb24(),
            "mix rgb24",
        ),
        (
            "mix",
            AV_PIX_FMT_GBRP,
            vec![in_t2_gbrp(), in_rg_gbrp()],
            mx_gbrp(),
            "mix gbrp",
        ),
        (
            "mix=weights=1 3",
            AV_PIX_FMT_GRAY8,
            vec![in_t2_gray(), in_t2_gray()],
            mx_gray(),
            "mix gray",
        ),
        (
            "mix=weights=2",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_w2_yuv420p(),
            "mix weights=2",
        ),
        (
            "mix=weights=1|2",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_rg_yuv420p()],
            mx_pipe_yuv420p(),
            "mix weights=1|2",
        ),
        (
            "mix=inputs=3:weights=1 2 1",
            AV_PIX_FMT_YUV420P,
            vec![in_t2_yuv420p(), in_t2_yuv420p(), in_rg_yuv420p()],
            mx_3in_yuv420p(),
            "mix inputs=3",
        ),
    ] {
        let refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        assert_bytes_eq(name, &run_mix(spec, fmt, 64, 48, &refs), &want);
    }
}

#[test]
fn oracle_tmix() {
    for (spec, want, name) in [
        ("tmix=frames=3", tx_f3_yuv420p(), "tmix frames=3"),
        ("tmix=frames=3:weights=1 2 1", tx_f3_w121_yuv420p(), "tmix weights=1 2 1"),
        ("tmix=frames=3:weights=1 1 1", tx_f3_fast_yuv420p(), "tmix fast path"),
        ("tmix=frames=2", tx_f2_yuv420p(), "tmix frames=2"),
        ("tmix=frames=1", tx_f1_yuv420p(), "tmix frames=1"),
    ] {
        assert_bytes_eq(
            name,
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_t2_yuv420p_4f()),
            &want,
        );
    }
}

#[test]
fn oracle_midequalizer() {
    for (spec, fmt, a, b, want, name) in [
        (
            "midequalizer",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            in_rg_yuv420p(),
            me_default_yuv420p(),
            "midequalizer default",
        ),
        (
            "midequalizer=planes=1",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            in_rg_yuv420p(),
            me_planes1_yuv420p(),
            "midequalizer planes=1",
        ),
        (
            "midequalizer=planes=2",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            in_rg_yuv420p(),
            me_planes2_yuv420p(),
            "midequalizer planes=2",
        ),
        (
            "midequalizer=planes=0",
            AV_PIX_FMT_YUV420P,
            in_t2_yuv420p(),
            in_rg_yuv420p(),
            me_planes0_yuv420p(),
            "midequalizer planes=0",
        ),
        (
            "midequalizer",
            AV_PIX_FMT_GBRP,
            in_t2_gbrp(),
            in_rg_gbrp(),
            me_gbrp(),
            "midequalizer gbrp",
        ),
        (
            "midequalizer",
            AV_PIX_FMT_GRAY8,
            in_t2_gray(),
            in_t2_gray(),
            me_gray(),
            "midequalizer gray",
        ),
        (
            "midequalizer",
            AV_PIX_FMT_YUVA420P,
            in_t2_yuva420p(),
            in_t2_yuva420p(),
            me_yuva420p(),
            "midequalizer yuva420p",
        ),
        (
            "midequalizer=planes=3",
            AV_PIX_FMT_YUV444P,
            in_t2_yuv444p(),
            in_t2_yuv444p(),
            me_yuv444p(),
            "midequalizer planes=3 yuv444p",
        ),
        (
            "midequalizer",
            AV_PIX_FMT_YUV420P,
            in_rg_yuv420p(),
            in_t2_yuv420p(),
            me_swap_yuv420p(),
            "midequalizer swapped inputs",
        ),
    ] {
        assert_bytes_eq(name, &run_midequalizer(spec, fmt, 64, 48, &a, &b), &want);
    }
}

#[test]
fn factory_paths_work() {
    // The graph factory and the streaming factory both build the filters.
    let raw = in_t2_yuv420p();
    let frames = frames_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &raw);
    let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
    for spec in ["monochrome", "erosion", "noise=alls=20:allf=t"] {
        let mut f = create_filter(spec).unwrap();
        f.configure(&link).unwrap();
        let out = f.filter_frame(&link, frames[0].clone_ref()).unwrap();
        assert_eq!(out.width, 64);
        assert_eq!(out.height, 48);
    }
    // mix via the stored second input.
    let mut f = create_filter("mix=weights=0.25 0.75").unwrap();
    f.configure(&link).unwrap();
    let second = frames_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &in_rg_yuv420p());
    // Downcast isn't available through the trait object; the direct API is
    // covered by oracle_mix. Just check the factory dispatch.
    let _ = second;
    // tmix through the stream factory.
    let mut f = create_stream_filter("tmix=frames=2").unwrap();
    f.configure(&link).unwrap();
    let outs = f.push_frame(&link, frames[0].clone_ref()).unwrap();
    assert_eq!(outs.len(), 1);
}
