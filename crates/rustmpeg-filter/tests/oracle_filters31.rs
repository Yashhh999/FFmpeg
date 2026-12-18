//! Oracle differential for the filters31 filters (extractplanes/alphaextract,
//! blackdetect, kerndeint, delogo, tiltandshift).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w87_filters31` from pinned
//! rawvideo inputs at 32x24 (except the 32x8 kerndeint boundary case), rate 1
//! (rate 2 for the delogo `t` expression case and one blackdetect case),
//! every run with `-cpuflags 0
//! -filter_threads 1`, `-fps_mode passthrough` and `-f rawvideo` (blackdetect
//! runs at `-loglevel debug` with a null output). `-cpuflags 0` disables the
//! x86 SIMD paths so the scalar C reference is what the port is compared
//! against; `-filter_threads 1` forces a single slice job; `-fps_mode
//! passthrough` keeps timestamps.
//!
//! Every case is a byte-exact comparison of the full rawvideo output stream.
//! The oracle runs were one rawvideo input with `-vf "<chain>"`:
//!
//! * `extractplanes` / `alphaextract`: one plane per run, plus
//!   `-filter_complex "[0:v]extractplanes=y+u+v[oy][ou][ov]"` for the
//!   multi-output ordering.
//! * `blackdetect`: `blackdetect[=opts]`; the expected per-frame
//!   `picture_black_ratio` values and the `black_start/black_end/
//!   black_duration` log lines are embedded as hex-encoded text.
//! * `kerndeint`: `kerndeint[=opts]` over 2 and 6-frame inputs.
//! * `delogo`: `delogo=x=...:y=...:w=...:h=...[show=1]`, expression cases
//!   (`x=4+n`, `x=4+t*2` at rate 2) and a `setsar=2/1` prefix.
//! * `tiltandshift`: `tiltandshift[=opts]` over a 12-frame input.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo` (the
//! blackdetect mix inserts black frames between them).

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::{StreamFilter, run_stream};
use rustmpeg_filter::filters31::{
    BLACKDETECT_ALPHA_FORMATS8, BLACKDETECT_FORMATS8, BlackDetectFilter, DELOGO_FORMATS8,
    DelogoFilter, EXTRACTPLANES_FORMATS8, ExtractPlanesFilter, KERNDEINT_FORMATS8, KerndeintFilter,
    TILTANDSHIFT_FORMATS8, TiltandshiftFilter,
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

macro_rules! text_fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> String {
            String::from_utf8(unhex(include_str!(concat!("fixtures/", $file)))).expect("utf8")
        }
    };
}

// inputs
fixture!(in_yuv420p_2f, "f31_in_yuv420p_2f.hex");
fixture!(in_yuv420p_6f, "f31_in_yuv420p_6f.hex");
fixture!(in_yuv420p_12f, "f31_in_yuv420p_12f.hex");
fixture!(in_yuv420p_32x8_2f, "f31_in_yuv420p_32x8_2f.hex");
fixture!(in_rgb24_2f, "f31_in_rgb24_2f.hex");
fixture!(in_bgr24_2f, "f31_in_bgr24_2f.hex");
fixture!(in_rgba_2f, "f31_in_rgba_2f.hex");
fixture!(in_gray_2f, "f31_in_gray_2f.hex");
fixture!(in_gbrp_2f, "f31_in_gbrp_2f.hex");
fixture!(in_yuva444p_2f, "f31_in_yuva444p_2f.hex");
fixture!(in_yuva420p_2f, "f31_in_yuva420p_2f.hex");
fixture!(in_yuva420p_alpha_mix_4f, "f31_in_yuva420p_alpha_mix_4f.hex");
fixture!(in_yuv410p_2f, "f31_in_yuv410p_2f.hex");
fixture!(in_yuv410p_12f, "f31_in_yuv410p_12f.hex");
fixture!(in_yuv411p_2f, "f31_in_yuv411p_2f.hex");
fixture!(in_yuv422p_2f, "f31_in_yuv422p_2f.hex");
fixture!(in_yuv440p_2f, "f31_in_yuv440p_2f.hex");
fixture!(in_yuv444p_2f, "f31_in_yuv444p_2f.hex");
fixture!(in_yuyv422_2f, "f31_in_yuyv422_2f.hex");
fixture!(in_ya8_2f, "f31_in_ya8_2f.hex");
fixture!(in_yuvj420p_6f, "f31_in_yuvj420p_6f.hex");
fixture!(in_yuvj420p_12f, "f31_in_yuvj420p_12f.hex");
fixture!(in_mix_black_8f, "f31_in_mix_black_8f.hex");
fixture!(in_black_2f, "f31_in_black_2f.hex");

// extractplanes / alphaextract
fixture!(ep_y_yuv420p, "f31_ep_y_yuv420p.hex");
fixture!(ep_u_yuv420p, "f31_ep_u_yuv420p.hex");
fixture!(ep_v_yuv420p, "f31_ep_v_yuv420p.hex");
fixture!(ep_r_rgb24, "f31_ep_r_rgb24.hex");
fixture!(ep_g_rgb24, "f31_ep_g_rgb24.hex");
fixture!(ep_b_rgb24, "f31_ep_b_rgb24.hex");
fixture!(ep_r_bgr24, "f31_ep_r_bgr24.hex");
fixture!(ep_g_bgr24, "f31_ep_g_bgr24.hex");
fixture!(ep_r_rgba, "f31_ep_r_rgba.hex");
fixture!(ep_g_rgba, "f31_ep_g_rgba.hex");
fixture!(ep_b_rgba, "f31_ep_b_rgba.hex");
fixture!(ep_a_rgba, "f31_ep_a_rgba.hex");
fixture!(ep_y_gray, "f31_ep_y_gray.hex");
fixture!(ep_r_gbrp, "f31_ep_r_gbrp.hex");
fixture!(ep_g_gbrp, "f31_ep_g_gbrp.hex");
fixture!(ep_b_gbrp, "f31_ep_b_gbrp.hex");
fixture!(ep_y_yuva444p, "f31_ep_y_yuva444p.hex");
fixture!(ep_u_yuva444p, "f31_ep_u_yuva444p.hex");
fixture!(ep_v_yuva444p, "f31_ep_v_yuva444p.hex");
fixture!(ep_a_yuva444p, "f31_ep_a_yuva444p.hex");
fixture!(ep_y_yuv410p, "f31_ep_y_yuv410p.hex");
fixture!(ep_u_yuv410p, "f31_ep_u_yuv410p.hex");
fixture!(ep_v_yuv410p, "f31_ep_v_yuv410p.hex");
fixture!(ep_y_ya8, "f31_ep_y_ya8.hex");
fixture!(ep_a_ya8, "f31_ep_a_ya8.hex");
fixture!(ep_alphaextract_yuva444p, "f31_ep_alphaextract_yuva444p.hex");
fixture!(ep_comb_yuv420p_oy, "f31_ep_comb_yuv420p_oy.hex");
fixture!(ep_comb_yuv420p_ou, "f31_ep_comb_yuv420p_ou.hex");
fixture!(ep_comb_yuv420p_ov, "f31_ep_comb_yuv420p_ov.hex");
fixture!(ep_comb_rgba_or, "f31_ep_comb_rgba_or.hex");
fixture!(ep_comb_rgba_og, "f31_ep_comb_rgba_og.hex");
fixture!(ep_comb_rgba_ob, "f31_ep_comb_rgba_ob.hex");
fixture!(ep_comb_rgba_oa, "f31_ep_comb_rgba_oa.hex");

// blackdetect (hex-encoded text: per-frame ratios + INFO event lines)
text_fixture!(bd_default, "f31_blackdetect_default.hex");
text_fixture!(bd_d0, "f31_blackdetect_d0.hex");
text_fixture!(bd_d3, "f31_blackdetect_d3.hex");
text_fixture!(bd_picth05, "f31_blackdetect_picth05.hex");
text_fixture!(bd_pixth05, "f31_blackdetect_pixth05.hex");
text_fixture!(bd_pixth0, "f31_blackdetect_pixth0.hex");
text_fixture!(bd_alpha, "f31_blackdetect_alpha.hex");
text_fixture!(bd_yuvj, "f31_blackdetect_yuvj.hex");
text_fixture!(bd_endblack, "f31_blackdetect_endblack.hex");
text_fixture!(bd_rate2, "f31_blackdetect_rate2.hex");

// kerndeint
fixture!(kd_default_yuv420p, "f31_kd_default_yuv420p.hex");
fixture!(kd_thresh0_yuv420p, "f31_kd_thresh0_yuv420p.hex");
fixture!(kd_map_yuv420p, "f31_kd_map_yuv420p.hex");
fixture!(kd_order_yuv420p, "f31_kd_order_yuv420p.hex");
fixture!(kd_sharp_yuv420p, "f31_kd_sharp_yuv420p.hex");
fixture!(kd_twoway_yuv420p, "f31_kd_twoway_yuv420p.hex");
fixture!(kd_sharp_twoway_yuv420p, "f31_kd_sharp_twoway_yuv420p.hex");
fixture!(kd_thresh100_yuv420p, "f31_kd_thresh100_yuv420p.hex");
fixture!(kd_6f_yuv420p, "f31_kd_6f_yuv420p.hex");
fixture!(kd_h8_yuv420p, "f31_kd_h8_yuv420p.hex");
fixture!(kd_default_rgba, "f31_kd_default_rgba.hex");
fixture!(kd_map_rgba, "f31_kd_map_rgba.hex");
fixture!(kd_map_yuyv422, "f31_kd_map_yuyv422.hex");

// delogo
fixture!(dl_default_yuv420p, "f31_dl_default_yuv420p.hex");
fixture!(dl_show_yuv420p, "f31_dl_show_yuv420p.hex");
fixture!(dl_expr_n_yuv420p, "f31_dl_expr_n_yuv420p.hex");
fixture!(dl_expr_t_yuv420p, "f31_dl_expr_t_yuv420p.hex");
fixture!(dl_clamp_yuv420p, "f31_dl_clamp_yuv420p.hex");
fixture!(dl_edge_yuv420p, "f31_dl_edge_yuv420p.hex");
fixture!(dl_big_yuv420p, "f31_dl_big_yuv420p.hex");
fixture!(dl_yuv444p, "f31_dl_yuv444p.hex");
fixture!(dl_yuv422p, "f31_dl_yuv422p.hex");
fixture!(dl_yuv411p, "f31_dl_yuv411p.hex");
fixture!(dl_yuv410p, "f31_dl_yuv410p.hex");
fixture!(dl_yuv440p, "f31_dl_yuv440p.hex");
fixture!(dl_yuva420p, "f31_dl_yuva420p.hex");
fixture!(dl_gray, "f31_dl_gray.hex");
fixture!(dl_sar2_yuv420p, "f31_dl_sar2_yuv420p.hex");

// tiltandshift
fixture!(ts_default, "f31_ts_default.hex");
fixture!(ts_pad24, "f31_ts_pad24.hex");
fixture!(ts_tilt0_pad24, "f31_ts_tilt0_pad24.hex");
fixture!(ts_startblack_pad24, "f31_ts_startblack_pad24.hex");
fixture!(ts_startframe_pad24, "f31_ts_startframe_pad24.hex");
fixture!(ts_endblack_pad24, "f31_ts_endblack_pad24.hex");
fixture!(ts_endframe_pad24, "f31_ts_endframe_pad24.hex");
fixture!(ts_hold5_pad24, "f31_ts_hold5_pad24.hex");
fixture!(
    ts_hold10_startframe_pad24,
    "f31_ts_hold10_startframe_pad24.hex"
);
fixture!(ts_pad32, "f31_ts_pad32.hex");
fixture!(ts_yuv410p_pad24, "f31_ts_yuv410p_pad24.hex");
fixture!(ts_yuvj_endblack, "f31_ts_yuvj_endblack.hex");
fixture!(ts_fullrange_endblack, "f31_ts_fullrange_endblack.hex");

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

/// Run a 1:1 filter over the whole stream.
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
fn run_stream_video<F: StreamFilter + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let frames = tagged_frames(fmt, w, h, raw, &link);
    let out = run_stream(flt, &link, frames).expect("stream");
    let mut bytes = Vec::new();
    for fr in &out {
        bytes.extend_from_slice(&frame_to_raw(fr));
    }
    bytes
}

/// Run an extractplanes instance and collect every output frame's bytes in
/// emission order (input frame order, then output-pad order).
fn run_extract_all(
    flt: &mut ExtractPlanesFilter,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<Vec<u8>> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in tagged_frames(fmt, w, h, raw, &link) {
        for o in flt.push_frame(&link, fr).expect("push") {
            out.push(frame_to_raw(&o));
        }
    }
    out
}

/// Split a rawvideo fixture into per-frame byte chunks.
fn fixture_frames(raw: &[u8], fmt: i32, w: i32, h: i32) -> Vec<Vec<u8>> {
    let n = frame_bytes(fmt, w, h);
    assert_eq!(raw.len() % n, 0);
    raw.chunks(n).map(|c| c.to_vec()).collect()
}

// ------------------------------------------------------------------ tests

#[test]
fn option_ranges_and_defaults() {
    // extractplanes
    let e = ExtractPlanesFilter::parse("").expect("extractplanes");
    assert_eq!(e.requested_planes, 0x10);
    assert_eq!(e.nb_outputs(), 1);
    assert_eq!(e.plane_of_output(0), 0);
    let e = ExtractPlanesFilter::parse("y+u+v").unwrap();
    assert_eq!(e.requested_planes, 0x70);
    assert_eq!(e.nb_outputs(), 3);
    assert_eq!(
        ExtractPlanesFilter::parse("planes=r+g")
            .unwrap()
            .requested_planes,
        3
    );
    assert_eq!(
        ExtractPlanesFilter::parse("planes=255")
            .unwrap()
            .requested_planes,
        255
    );
    assert!(ExtractPlanesFilter::parse("planes=0").is_err());
    assert!(ExtractPlanesFilter::parse("planes=256").is_err());
    assert!(ExtractPlanesFilter::parse("planes=zz").is_err());
    assert!(ExtractPlanesFilter::parse("bogus=1").is_err());
    let a = ExtractPlanesFilter::parse_alpha("").expect("alphaextract");
    assert_eq!(a.requested_planes, 0x08);
    assert_eq!(a.nb_outputs(), 1);
    assert_eq!(a.plane_of_output(0), 3);
    assert!(ExtractPlanesFilter::parse_alpha("x").is_err());

    // blackdetect
    let b = BlackDetectFilter::parse("").expect("blackdetect");
    assert_eq!(
        (
            b.black_min_duration_time,
            b.picture_black_ratio_th,
            b.pixel_black_th,
            b.alpha
        ),
        (2.0, 0.98, 0.10, false)
    );
    let b = BlackDetectFilter::parse("d=1:pic_th=0.5:pix_th=0.25:alpha=1").unwrap();
    assert_eq!(
        (
            b.black_min_duration_time,
            b.picture_black_ratio_th,
            b.pixel_black_th,
            b.alpha
        ),
        (1.0, 0.5, 0.25, true)
    );
    assert_eq!(
        BlackDetectFilter::parse("black_min_duration=3")
            .unwrap()
            .black_min_duration_time,
        3.0
    );
    assert_eq!(
        BlackDetectFilter::parse("picture_black_ratio_th=0.1")
            .unwrap()
            .picture_black_ratio_th,
        0.1
    );
    assert_eq!(
        BlackDetectFilter::parse("pixel_black_th=0.2")
            .unwrap()
            .pixel_black_th,
        0.2
    );
    assert!(BlackDetectFilter::parse("d=-1").is_err());
    assert!(BlackDetectFilter::parse("d=0").is_ok());
    assert!(BlackDetectFilter::parse("pic_th=1").is_ok());
    assert!(BlackDetectFilter::parse("pic_th=1.5").is_err());
    assert!(BlackDetectFilter::parse("pix_th=-0.1").is_err());
    assert!(BlackDetectFilter::parse("pix_th=1").is_ok());
    assert!(BlackDetectFilter::parse("alpha=2").is_err());
    assert!(BlackDetectFilter::parse("bogus=1").is_err());

    // kerndeint
    let k = KerndeintFilter::parse("").expect("kerndeint");
    assert_eq!(
        (k.thresh, k.map, k.order, k.sharp, k.twoway),
        (10, false, false, false, false)
    );
    let k = KerndeintFilter::parse("0:1:1:1:1").unwrap();
    assert_eq!(
        (k.thresh, k.map, k.order, k.sharp, k.twoway),
        (0, true, true, true, true)
    );
    assert!(KerndeintFilter::parse("thresh=255").is_ok());
    assert!(KerndeintFilter::parse("thresh=256").is_err());
    assert!(KerndeintFilter::parse("map=2").is_err());
    assert!(KerndeintFilter::parse("bogus=1").is_err());

    // delogo
    assert!(DelogoFilter::parse("").is_err());
    assert!(DelogoFilter::parse("x=4:y=4:w=8").is_err());
    let d = DelogoFilter::parse("x=4:y=4:w=8:h=8:show=1").expect("delogo");
    assert!(d.show);
    assert_eq!((d.x_expr.as_str(), d.y_expr.as_str()), ("4", "4"));
    // init expands by the band: x-1, y-1, w+2, h+2
    assert_eq!((d.x, d.y, d.w, d.h), (3, 3, 10, 10));
    assert!(DelogoFilter::parse("4:4:8:8").is_ok());
    assert!(DelogoFilter::parse("x=4:y=4:w=8:h=8:show=2").is_err());
    assert!(DelogoFilter::parse("x=bad:y=4:w=8:h=8").is_err());

    // tiltandshift
    let t = TiltandshiftFilter::parse("").expect("tiltandshift");
    assert_eq!((t.tilt, t.start, t.end, t.hold, t.pad), (1, 0, 0, 0, 0));
    let t = TiltandshiftFilter::parse("0:black:frame:7:9").unwrap();
    assert_eq!((t.tilt, t.start, t.end, t.hold, t.pad), (0, 2, 1, 7, 9));
    let t = TiltandshiftFilter::parse("start=none:end=black").unwrap();
    assert_eq!((t.start, t.end), (0, 2));
    // start/end accept the full 0..TILT_OPT_MAX range (3 has no action).
    assert_eq!(TiltandshiftFilter::parse("start=3").unwrap().start, 3);
    assert!(TiltandshiftFilter::parse("tilt=2").is_err());
    assert!(TiltandshiftFilter::parse("start=4").is_err());
    assert!(TiltandshiftFilter::parse("hold=-1").is_err());
    assert!(TiltandshiftFilter::parse("bogus=1").is_err());
}

#[test]
fn configure_errors() {
    // extractplanes: yuv planes on an RGB input and RGB planes on gray
    let mut e = ExtractPlanesFilter::parse("y").unwrap();
    assert!(
        e.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut e = ExtractPlanesFilter::parse("r").unwrap();
    assert!(
        e.configure_input(&link_for(AV_PIX_FMT_GRAY8, 32, 24))
            .is_err()
    );
    let mut e = ExtractPlanesFilter::parse("a").unwrap();
    assert!(
        e.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );
    let mut e = ExtractPlanesFilter::parse("y").unwrap();
    assert!(
        e.configure_input(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    let mut a = ExtractPlanesFilter::parse_alpha("").unwrap();
    assert!(
        a.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );
    assert!(
        a.configure_input(&link_for(AV_PIX_FMT_YUVA444P, 32, 24))
            .is_ok()
    );

    // blackdetect: explicit format lists, 8-bit only
    let mut b = BlackDetectFilter::parse("").unwrap();
    assert!(
        b.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut b = BlackDetectFilter::parse("").unwrap();
    assert!(
        b.configure_input(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    let mut b = BlackDetectFilter::parse("alpha=1").unwrap();
    assert!(
        b.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );

    // kerndeint: explicit pixel format list and minimum chroma height
    let mut k = KerndeintFilter::parse("").unwrap();
    assert!(
        k.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut k = KerndeintFilter::parse("").unwrap();
    assert!(
        k.configure_input(&link_for(AV_PIX_FMT_YUV444P, 32, 24))
            .is_err()
    );
    let mut k = KerndeintFilter::parse("").unwrap();
    assert!(
        k.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 6))
            .is_err()
    );
    let mut k = KerndeintFilter::parse("").unwrap();
    assert!(
        k.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 8))
            .is_ok()
    );

    // delogo: the expanded area must fit the frame
    let mut d = DelogoFilter::parse("x=0:y=4:w=8:h=8").unwrap();
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );
    let mut d = DelogoFilter::parse("x=4:y=4:w=8:h=8").unwrap();
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_ok()
    );
    let mut d = DelogoFilter::parse("x=4:y=4:w=8:h=8").unwrap();
    assert!(
        d.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );

    // tiltandshift: explicit pixel format list
    let mut t = TiltandshiftFilter::parse("").unwrap();
    assert!(
        t.configure_input(&link_for(AV_PIX_FMT_GRAY8, 32, 24))
            .is_err()
    );
    let mut t = TiltandshiftFilter::parse("").unwrap();
    assert!(
        t.configure_input(&link_for(AV_PIX_FMT_YUV444P10LE, 32, 24))
            .is_err()
    );
    let mut t = TiltandshiftFilter::parse("start=black").unwrap();
    assert!(
        t.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_ok()
    );
    assert_eq!(t.hold, 32); // start != none and hold == 0 -> hold = w
}

#[test]
fn accepted_pixel_formats() {
    // Guard: every name in the upstream-derived lists must be a real
    // descriptor in this crate's table (aliases such as GRAY8A -> "ya8").
    let lists: &[&[&str]] = &[
        EXTRACTPLANES_FORMATS8,
        BLACKDETECT_FORMATS8,
        BLACKDETECT_ALPHA_FORMATS8,
        KERNDEINT_FORMATS8,
        DELOGO_FORMATS8,
        TILTANDSHIFT_FORMATS8,
    ];
    for list in lists {
        for name in *list {
            assert!(
                (0..AV_PIX_FMT_NB).any(|f| av_pix_fmt_desc_get(f).is_some_and(|d| d.name == *name)),
                "unknown descriptor name {name}"
            );
        }
    }
    assert!(EXTRACTPLANES_FORMATS8.contains(&"ya8"));

    for fmt in 0..AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let is8 = d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;

        // extractplanes: build a request that covers every available plane.
        let mut req: i64 = 0;
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            req |= 0x01 | 0x02 | 0x04;
        } else {
            req |= 0x10;
            if d.nb_components > 2 {
                req |= 0x20 | 0x40;
            }
        }
        if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            req |= 0x08;
        }
        let mut e = ExtractPlanesFilter::parse(&format!("planes={req}")).expect("extractplanes");
        let want_e = EXTRACTPLANES_FORMATS8.contains(&d.name) && is8;
        assert_eq!(
            e.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_e,
            "extractplanes {}",
            d.name
        );

        let mut b = BlackDetectFilter::parse("").expect("blackdetect");
        let want_b = BLACKDETECT_FORMATS8.contains(&d.name) && is8;
        assert_eq!(
            b.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_b,
            "blackdetect {}",
            d.name
        );
        let mut ba = BlackDetectFilter::parse("alpha=1").expect("blackdetect alpha");
        let want_ba = BLACKDETECT_ALPHA_FORMATS8.contains(&d.name) && is8;
        assert_eq!(
            ba.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_ba,
            "blackdetect alpha {}",
            d.name
        );

        let mut k = KerndeintFilter::parse("").expect("kerndeint");
        let want_k = KERNDEINT_FORMATS8.contains(&d.name);
        assert_eq!(
            k.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_k,
            "kerndeint {}",
            d.name
        );

        let mut dl = DelogoFilter::parse("x=4:y=4:w=8:h=8").expect("delogo");
        let want_dl = DELOGO_FORMATS8.contains(&d.name);
        assert_eq!(
            dl.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_dl,
            "delogo {}",
            d.name
        );

        let mut t = TiltandshiftFilter::parse("").expect("tiltandshift");
        let want_t = TILTANDSHIFT_FORMATS8.contains(&d.name);
        assert_eq!(
            t.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_t,
            "tiltandshift {}",
            d.name
        );
    }
}

#[test]
fn timestamp_string() {
    use rustmpeg_filter::filters31::ts_time_string;
    let tb = AVRational::new(1, 1);
    assert_eq!(ts_time_string(0, tb), "0");
    assert_eq!(ts_time_string(1, tb), "1");
    assert_eq!(ts_time_string(-3, tb), "-3");
    assert_eq!(ts_time_string(rustmpeg_util::AV_NOPTS_VALUE, tb), "NOPTS");
    let tb2 = AVRational::new(1, 2);
    assert_eq!(ts_time_string(1, tb2), "0.5");
    assert_eq!(ts_time_string(3, tb2), "1.5");
    let tb25 = AVRational::new(1, 25);
    assert_eq!(ts_time_string(1, tb25), "0.04");
    assert_eq!(ts_time_string(25, tb25), "1");
}

#[test]
fn oracle_extractplanes() {
    // (request, format, w, h, input, expected single-plane output)
    let cases: &[(&str, i32, i32, i32, Vec<u8>, Vec<u8>)] = &[
        (
            "y",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            ep_y_yuv420p(),
        ),
        (
            "u",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            ep_u_yuv420p(),
        ),
        (
            "v",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            ep_v_yuv420p(),
        ),
        ("r", AV_PIX_FMT_RGB24, 32, 24, in_rgb24_2f(), ep_r_rgb24()),
        ("g", AV_PIX_FMT_RGB24, 32, 24, in_rgb24_2f(), ep_g_rgb24()),
        ("b", AV_PIX_FMT_RGB24, 32, 24, in_rgb24_2f(), ep_b_rgb24()),
        ("r", AV_PIX_FMT_BGR24, 32, 24, in_bgr24_2f(), ep_r_bgr24()),
        ("g", AV_PIX_FMT_BGR24, 32, 24, in_bgr24_2f(), ep_g_bgr24()),
        ("r", AV_PIX_FMT_RGBA, 32, 24, in_rgba_2f(), ep_r_rgba()),
        ("g", AV_PIX_FMT_RGBA, 32, 24, in_rgba_2f(), ep_g_rgba()),
        ("b", AV_PIX_FMT_RGBA, 32, 24, in_rgba_2f(), ep_b_rgba()),
        ("a", AV_PIX_FMT_RGBA, 32, 24, in_rgba_2f(), ep_a_rgba()),
        ("y", AV_PIX_FMT_GRAY8, 32, 24, in_gray_2f(), ep_y_gray()),
        ("r", AV_PIX_FMT_GBRP, 32, 24, in_gbrp_2f(), ep_r_gbrp()),
        ("g", AV_PIX_FMT_GBRP, 32, 24, in_gbrp_2f(), ep_g_gbrp()),
        ("b", AV_PIX_FMT_GBRP, 32, 24, in_gbrp_2f(), ep_b_gbrp()),
        (
            "y",
            AV_PIX_FMT_YUVA444P,
            32,
            24,
            in_yuva444p_2f(),
            ep_y_yuva444p(),
        ),
        (
            "u",
            AV_PIX_FMT_YUVA444P,
            32,
            24,
            in_yuva444p_2f(),
            ep_u_yuva444p(),
        ),
        (
            "v",
            AV_PIX_FMT_YUVA444P,
            32,
            24,
            in_yuva444p_2f(),
            ep_v_yuva444p(),
        ),
        (
            "a",
            AV_PIX_FMT_YUVA444P,
            32,
            24,
            in_yuva444p_2f(),
            ep_a_yuva444p(),
        ),
        (
            "y",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p_2f(),
            ep_y_yuv410p(),
        ),
        (
            "u",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p_2f(),
            ep_u_yuv410p(),
        ),
        (
            "v",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p_2f(),
            ep_v_yuv410p(),
        ),
        // ya8 is the descriptor name of AV_PIX_FMT_GRAY8A; the `a` request
        // reads component 3 of a 2-byte pixel exactly like the C (an upstream
        // quirk: the map entry is 3, not the alpha byte offset 1).
        ("y", AV_PIX_FMT_YA8, 32, 24, in_ya8_2f(), ep_y_ya8()),
        ("a", AV_PIX_FMT_YA8, 32, 24, in_ya8_2f(), ep_a_ya8()),
    ];
    for (i, (req, fmt, w, h, input, want)) in cases.iter().enumerate() {
        let mut f = ExtractPlanesFilter::parse(req).expect("parse");
        let got = run_extract_all(&mut f, *fmt, *w, *h, input);
        assert_eq!(got.len(), 2, "case {i}: one output per input frame");
        let flat: Vec<u8> = got.concat();
        assert_bytes_eq(&format!("extractplanes case {i} ({req})"), &flat, want);
    }

    // alphaextract shares vf_extractplanes.c's context.
    let mut a = ExtractPlanesFilter::parse_alpha("").expect("alphaextract");
    let got = run_extract_all(&mut a, AV_PIX_FMT_YUVA444P, 32, 24, &in_yuva444p_2f());
    assert_eq!(got.len(), 2);
    assert_bytes_eq("alphaextract", &got.concat(), &ep_alphaextract_yuva444p());
}

#[test]
fn oracle_extractplanes_multi_output() {
    // y+u+v on yuv420p: per input frame the filter emits out0, out1, out2 in
    // that order; each must equal the single-plane oracle run frame by frame.
    let mut f = ExtractPlanesFilter::parse("y+u+v").unwrap();
    let got = run_extract_all(&mut f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_2f());
    let want = [
        fixture_frames(&ep_comb_yuv420p_oy(), AV_PIX_FMT_GRAY8, 32, 24),
        fixture_frames(&ep_comb_yuv420p_ou(), AV_PIX_FMT_GRAY8, 16, 12),
        fixture_frames(&ep_comb_yuv420p_ov(), AV_PIX_FMT_GRAY8, 16, 12),
    ];
    assert_eq!(got.len(), 6);
    for fr in 0..2 {
        for o in 0..3 {
            assert_bytes_eq(
                &format!("extractplanes y+u+v frame {fr} out {o}"),
                &got[fr * 3 + o],
                &want[o][fr],
            );
        }
    }

    // r+g+b+a on rgba.
    let mut f = ExtractPlanesFilter::parse("r+g+b+a").unwrap();
    let got = run_extract_all(&mut f, AV_PIX_FMT_RGBA, 32, 24, &in_rgba_2f());
    let want = [
        fixture_frames(&ep_comb_rgba_or(), AV_PIX_FMT_GRAY8, 32, 24),
        fixture_frames(&ep_comb_rgba_og(), AV_PIX_FMT_GRAY8, 32, 24),
        fixture_frames(&ep_comb_rgba_ob(), AV_PIX_FMT_GRAY8, 32, 24),
        fixture_frames(&ep_comb_rgba_oa(), AV_PIX_FMT_GRAY8, 32, 24),
    ];
    assert_eq!(got.len(), 8);
    for fr in 0..2 {
        for o in 0..4 {
            assert_bytes_eq(
                &format!("extractplanes r+g+b+a frame {fr} out {o}"),
                &got[fr * 4 + o],
                &want[o][fr],
            );
        }
    }

    // The single-output graph path returns only the first extracted plane.
    let mut f = ExtractPlanesFilter::parse("y+u+v").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).expect("configure");
    let fr = tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_2f(), &link).remove(0);
    let o = f.filter_frame(&link, fr).expect("filter_frame");
    assert_bytes_eq(
        "extractplanes graph path first output",
        &frame_to_raw(&o),
        &fixture_frames(&ep_y_yuv420p(), AV_PIX_FMT_GRAY8, 32, 24)[0],
    );
}

fn parse_bd(text: &str) -> (Vec<String>, Vec<String>) {
    let mut ratios = Vec::new();
    let mut events = Vec::new();
    for line in text.lines() {
        if let Some(r) = line.strip_prefix("ratio ") {
            ratios.push(r.to_string());
        } else if let Some(e) = line.strip_prefix("event ") {
            events.push(e.to_string());
        }
    }
    (ratios, events)
}

/// Run blackdetect over a raw stream and compare the recorded ratios and
/// interval log lines with the oracle text fixture.
fn check_blackdetect(
    name: &str,
    mut flt: BlackDetectFilter,
    fmt: i32,
    w: i32,
    h: i32,
    tb: AVRational,
    raw: &[u8],
    want_text: &str,
) {
    let mut link = link_for(fmt, w, h);
    link.time_base = tb;
    flt.configure(&link).expect("configure");
    let frames = tagged_frames(fmt, w, h, raw, &link);
    let mut bytes = Vec::new();
    for fr in frames {
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    flt.flush(&link).expect("flush");
    // metadata-only: the frames pass through untouched
    assert_bytes_eq(&format!("{name} passthrough"), &bytes, raw);

    let (want_ratios, want_events) = parse_bd(want_text);
    let got_ratios: Vec<String> = flt.ratios.iter().map(|r| format!("{r:.6}")).collect();
    assert_eq!(got_ratios, want_ratios, "{name} ratios");
    let got_events: Vec<String> = flt
        .events
        .iter()
        .map(|e| e.log_line(link.time_base))
        .collect();
    assert_eq!(got_events, want_events, "{name} events");
}

#[test]
fn oracle_blackdetect() {
    check_blackdetect(
        "default",
        *BlackDetectFilter::parse("").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_default(),
    );
    check_blackdetect(
        "d0",
        *BlackDetectFilter::parse("d=0").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_d0(),
    );
    check_blackdetect(
        "d3",
        *BlackDetectFilter::parse("d=3").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_d3(),
    );
    check_blackdetect(
        "picth05",
        *BlackDetectFilter::parse("pic_th=0.5").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_picth05(),
    );
    check_blackdetect(
        "pixth05",
        *BlackDetectFilter::parse("pix_th=0.5").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_pixth05(),
    );
    check_blackdetect(
        "pixth0",
        *BlackDetectFilter::parse("pix_th=0").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_mix_black_8f(),
        &bd_pixth0(),
    );
    check_blackdetect(
        "alpha",
        *BlackDetectFilter::parse("alpha=1:d=0").unwrap(),
        AV_PIX_FMT_YUVA420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_yuva420p_alpha_mix_4f(),
        &bd_alpha(),
    );
    check_blackdetect(
        "yuvj",
        *BlackDetectFilter::parse("d=0").unwrap(),
        AV_PIX_FMT_YUVJ420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_yuvj420p_6f(),
        &bd_yuvj(),
    );
    check_blackdetect(
        "endblack",
        *BlackDetectFilter::parse("d=0").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 1),
        &in_black_2f(),
        &bd_endblack(),
    );
    // Time base 1/2 exercises the fractional av_ts_make_time_string output.
    check_blackdetect(
        "rate2",
        *BlackDetectFilter::parse("d=0.5").unwrap(),
        AV_PIX_FMT_YUV420P,
        32,
        24,
        AVRational::new(1, 2),
        &in_mix_black_8f(),
        &bd_rate2(),
    );
}

#[test]
fn oracle_kerndeint() {
    // (args, format, w, h, input, expected)
    let cases: &[(&str, i32, i32, i32, Vec<u8>, Vec<u8>)] = &[
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_default_yuv420p(),
        ),
        (
            "thresh=0",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_thresh0_yuv420p(),
        ),
        (
            "map=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_map_yuv420p(),
        ),
        (
            "order=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_order_yuv420p(),
        ),
        (
            "sharp=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_sharp_yuv420p(),
        ),
        (
            "twoway=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_twoway_yuv420p(),
        ),
        (
            "sharp=1:twoway=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_sharp_twoway_yuv420p(),
        ),
        (
            "thresh=100",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_2f(),
            kd_thresh100_yuv420p(),
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_6f(),
            kd_6f_yuv420p(),
        ),
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            8,
            in_yuv420p_32x8_2f(),
            kd_h8_yuv420p(),
        ),
        ("", AV_PIX_FMT_RGBA, 32, 24, in_rgba_2f(), kd_default_rgba()),
        (
            "map=1",
            AV_PIX_FMT_RGBA,
            32,
            24,
            in_rgba_2f(),
            kd_map_rgba(),
        ),
        (
            "map=1",
            AV_PIX_FMT_YUYV422,
            32,
            24,
            in_yuyv422_2f(),
            kd_map_yuyv422(),
        ),
    ];
    for (i, (args, fmt, w, h, input, want)) in cases.iter().enumerate() {
        let mut f = KerndeintFilter::parse(args).expect("parse");
        let got = run_video(&mut *f, *fmt, *w, *h, input);
        assert_bytes_eq(&format!("kerndeint case {i} ({args})"), &got, want);
    }
}

#[test]
fn oracle_delogo() {
    // (args, format, w, h, rate, input, expected, sar)
    let cases: &[(&str, i32, i32, i32, i32, Vec<u8>, Vec<u8>, AVRational)] = &[
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_default_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8:show=1",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_show_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4+n:y=4:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_expr_n_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4+t*2:y=4:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            2,
            in_yuv420p_2f(),
            dl_expr_t_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=2-n:y=2-n:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_clamp_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=22:y=14:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_edge_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=2:y=2:w=28:h=20",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_big_yuv420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            1,
            in_yuv444p_2f(),
            dl_yuv444p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV422P,
            32,
            24,
            1,
            in_yuv422p_2f(),
            dl_yuv422p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV411P,
            32,
            24,
            1,
            in_yuv411p_2f(),
            dl_yuv411p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            1,
            in_yuv410p_2f(),
            dl_yuv410p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV440P,
            32,
            24,
            1,
            in_yuv440p_2f(),
            dl_yuv440p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUVA420P,
            32,
            24,
            1,
            in_yuva420p_2f(),
            dl_yuva420p(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_GRAY8,
            32,
            24,
            1,
            in_gray_2f(),
            dl_gray(),
            AVRational::new(0, 1),
        ),
        (
            "x=4:y=4:w=8:h=8",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            1,
            in_yuv420p_2f(),
            dl_sar2_yuv420p(),
            AVRational::new(2, 1),
        ),
    ];
    for (i, (args, fmt, w, h, rate, input, want, sar)) in cases.iter().enumerate() {
        let mut f = DelogoFilter::parse(args).expect("parse");
        let mut link = link_for(*fmt, *w, *h);
        link.time_base = AVRational::new(1, *rate);
        f.configure(&link).expect("configure");
        let mut bytes = Vec::new();
        for mut fr in tagged_frames(*fmt, *w, *h, input, &link) {
            fr.sample_aspect_ratio = *sar;
            // The ffmpeg CLI hands delogo a shared (non-writable) frame, so
            // the C takes its out-of-place path; keep a second reference.
            let _shared = fr.clone_ref();
            let o = f.filter_frame(&link, fr).expect("filter_frame");
            bytes.extend_from_slice(&frame_to_raw(&o));
        }
        assert_bytes_eq(&format!("delogo case {i} ({args})"), &bytes, want);
    }

    // Direct (writable frame) path: the C's in-place branch. On this content
    // it agrees with the out-of-place oracle output (checked by compiling the
    // upstream apply_delogo standalone); the port keeps the exact in-place
    // read/write order.
    let mut f = DelogoFilter::parse("x=4:y=4:w=8:h=8:show=1").unwrap();
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for fr in tagged_frames(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_2f(), &link) {
        assert!(fr.is_writable());
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    assert_bytes_eq("delogo direct show", &bytes, &dl_show_yuv420p());
}

#[test]
fn oracle_tiltandshift() {
    // (args, format, w, h, input, expected)
    let cases: &[(&str, i32, i32, i32, Vec<u8>, Vec<u8>)] = &[
        (
            "",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_default(),
        ),
        (
            "pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_pad24(),
        ),
        (
            "tilt=0:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_tilt0_pad24(),
        ),
        (
            "start=black:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_startblack_pad24(),
        ),
        (
            "start=frame:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_startframe_pad24(),
        ),
        (
            "end=black:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_endblack_pad24(),
        ),
        (
            "end=frame:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_endframe_pad24(),
        ),
        (
            "hold=5:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_hold5_pad24(),
        ),
        (
            "hold=10:start=frame:pad=24",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_hold10_startframe_pad24(),
        ),
        (
            "pad=32",
            AV_PIX_FMT_YUV420P,
            32,
            24,
            in_yuv420p_12f(),
            ts_pad32(),
        ),
        (
            "pad=24",
            AV_PIX_FMT_YUV410P,
            32,
            24,
            in_yuv410p_12f(),
            ts_yuv410p_pad24(),
        ),
        (
            "end=black:pad=24",
            AV_PIX_FMT_YUVJ420P,
            32,
            24,
            in_yuvj420p_12f(),
            ts_yuvj_endblack(),
        ),
    ];
    for (i, (args, fmt, w, h, input, want)) in cases.iter().enumerate() {
        let mut f = TiltandshiftFilter::parse(args).expect("parse");
        let got = run_stream_video(&mut *f, *fmt, *w, *h, input);
        assert_bytes_eq(&format!("tiltandshift case {i} ({args})"), &got, want);
    }

    // Link color range = JPEG (oracle: `setrange=range=full` prefix).
    let mut f = TiltandshiftFilter::parse("end=black:pad=24").expect("parse");
    f.color_range = 2;
    let got = run_stream_video(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_12f());
    assert_bytes_eq("tiltandshift full range", &got, &ts_fullrange_endblack());
}
