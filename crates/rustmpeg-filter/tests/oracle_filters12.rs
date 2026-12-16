//! Oracle differential for the filters12 filters (colorchannelmixer,
//! colorcontrast, colorcorrect, colorize, colortemperature).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w62_filters12` from pinned
//! lavfi sources at 64x48, rate 1, 3 frames, every run with `-cpuflags 0
//! -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD
//! paths so the scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`-f lavfi -i testsrc2=size=64x48:rate=1 -frames:v 3 -pix_fmt F
//! -f rawvideo`): `in_yuv420p`, `in_yuv422p`, `in_yuv444p`, `in_yuv440p`,
//! `in_yuv410p`, `in_yuva420p`, `in_rgb24`, `in_bgr24`, `in_rgba`, `in_gbrp`,
//! `in_gbrap`, `in_rgb0`, `in_0rgb`. The `yuvj*` runs reuse the matching
//! `yuv*` raw bytes (identical layout).
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`)
//! and apply the matching `-vf` chain. All rawvideo comparisons are
//! byte-exact (`assert_eq` on the whole stream / [`assert_bytes_eq`] with a
//! first-mismatch report).

use rustmpeg_filter::filters12::create_filter;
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
fixture!(in_yuv420p, "f12_in_yuv420p.hex");
fixture!(in_yuv422p, "f12_in_yuv422p.hex");
fixture!(in_yuv444p, "f12_in_yuv444p.hex");
fixture!(in_yuv440p, "f12_in_yuv440p.hex");
fixture!(in_yuv410p, "f12_in_yuv410p.hex");
fixture!(in_yuv411p, "f12_in_yuv411p.hex");
fixture!(in_yuva420p, "f12_in_yuva420p.hex");
fixture!(in_rgb24, "f12_in_rgb24.hex");
fixture!(in_bgr24, "f12_in_bgr24.hex");
fixture!(in_rgba, "f12_in_rgba.hex");
fixture!(in_gbrp, "f12_in_gbrp.hex");
fixture!(in_gbrap, "f12_in_gbrap.hex");
fixture!(in_rgb0, "f12_in_rgb0.hex");
fixture!(in_0rgb, "f12_in_0rgb.hex");

// colorchannelmixer
fixture!(ccm_default_gbrp, "f12_ccm_default_gbrp.hex");
fixture!(ccm_mix_rgb24, "f12_ccm_mix_rgb24.hex");
fixture!(ccm_mix_gbrp, "f12_ccm_mix_gbrp.hex");
fixture!(ccm_cross_rgba, "f12_ccm_cross_rgba.hex");
fixture!(ccm_cross_gbrap, "f12_ccm_cross_gbrap.hex");
fixture!(ccm_pc_lum_rgb24, "f12_ccm_pc_lum_rgb24.hex");
fixture!(ccm_pc_max_rgb24, "f12_ccm_pc_max_rgb24.hex");
fixture!(ccm_pc_nrm_gbrp, "f12_ccm_pc_nrm_gbrp.hex");
fixture!(ccm_pc_pwr_rgb24, "f12_ccm_pc_pwr_rgb24.hex");
fixture!(ccm_pc_avg_rgba, "f12_ccm_pc_avg_rgba.hex");
fixture!(ccm_pc_sum_rgb24, "f12_ccm_pc_sum_rgb24.hex");
fixture!(ccm_bgr24, "f12_ccm_bgr24.hex");
fixture!(ccm_rgb0, "f12_ccm_rgb0.hex");
fixture!(ccm_0rgb, "f12_ccm_0rgb.hex");

// colorcontrast
fixture!(cc_default_rgb24, "f12_cc_default_rgb24.hex");
fixture!(cc_mix_rgb24, "f12_cc_mix_rgb24.hex");
fixture!(cc_mix_gbrp, "f12_cc_mix_gbrp.hex");
fixture!(cc_pl_rgb24, "f12_cc_pl_rgb24.hex");
fixture!(cc_bgr24, "f12_cc_bgr24.hex");
fixture!(cc_rgba, "f12_cc_rgba.hex");
fixture!(cc_weights0_rgb24, "f12_cc_weights0_rgb24.hex");

// colorcorrect
fixture!(ccorr_default_yuv420p, "f12_ccorr_default_yuv420p.hex");
fixture!(ccorr_spots_yuv420p, "f12_ccorr_spots_yuv420p.hex");
fixture!(ccorr_sat_yuv420p, "f12_ccorr_sat_yuv420p.hex");
fixture!(ccorr_satneg_yuv444p, "f12_ccorr_satneg_yuv444p.hex");
fixture!(ccorr_avg_yuv420p, "f12_ccorr_avg_yuv420p.hex");
fixture!(ccorr_minmax_yuv420p, "f12_ccorr_minmax_yuv420p.hex");
fixture!(ccorr_median_yuv420p, "f12_ccorr_median_yuv420p.hex");
fixture!(ccorr_422, "f12_ccorr_422.hex");
fixture!(ccorr_440, "f12_ccorr_440.hex");
fixture!(ccorr_411, "f12_ccorr_411.hex");
fixture!(ccorr_yuva, "f12_ccorr_yuva.hex");

// colorize
fixture!(cz_default_yuv420p, "f12_cz_default_yuv420p.hex");
fixture!(cz_mix_yuv420p, "f12_cz_mix_yuv420p.hex");
fixture!(cz_444_mix0, "f12_cz_444_mix0.hex");
fixture!(cz_410, "f12_cz_410.hex");
fixture!(cz_440, "f12_cz_440.hex");
fixture!(cz_411, "f12_cz_411.hex");
fixture!(cz_yuva, "f12_cz_yuva.hex");
fixture!(cz_yuvj444, "f12_cz_yuvj444.hex");

// colortemperature
fixture!(ct_default_rgb24, "f12_ct_default_rgb24.hex");
fixture!(ct_8000_mix_rgb24, "f12_ct_8000_mix_rgb24.hex");
fixture!(ct_1000_rgb24, "f12_ct_1000_rgb24.hex");
fixture!(ct_40000_rgb24, "f12_ct_40000_rgb24.hex");
fixture!(ct_gbrp, "f12_ct_gbrp.hex");
fixture!(ct_pl_gbrp, "f12_ct_pl_gbrp.hex");
fixture!(ct_rgba, "f12_ct_rgba.hex");
fixture!(ct_gbrap, "f12_ct_gbrap.hex");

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

/// [`run_video`] with padded input linesizes.
fn run_video_padded(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> Vec<u8> {
    let mut flt = create_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = w;
    link.h = h;
    link.format = fmt;
    link.time_base = AVRational::new(1, 1);
    flt.configure(&link).expect("configure");
    let n = frame_bytes(fmt, w, h);
    let mut out = Vec::new();
    for (i, chunk) in raw.chunks(n).enumerate() {
        let mut f = video_frame_padded(fmt, w, h, chunk, pad);
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 1);
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    out
}

#[test]
fn padded_linesize_matches_tight() {
    // Input frames in the oracle are tightly packed; also exercise filters
    // with linesize > width (ffmpeg's real buffers are aligned).
    for (spec, fmt, raw) in [
        (
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
        ),
        (
            "colorchannelmixer=pc=lum:pa=0.7:rr=0.5",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
        ),
        (
            "colorcontrast=rc=0.3:gm=0.1:by=-0.2:rcw=0.5:gmw=0.3:byw=0.2",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
        ),
        (
            "colorcorrect=rl=0.2:bl=-0.1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        (
            "colorcorrect=analyze=average",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        ("colorize=hue=120:mix=0.8", AV_PIX_FMT_YUV420P, in_yuv420p()),
        (
            "colortemperature=temperature=8000:mix=0.5",
            AV_PIX_FMT_RGB24,
            in_rgb24(),
        ),
        (
            "colortemperature=temperature=3000:pl=0.5",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
        ),
    ] {
        let tight = run_video(spec, fmt, 64, 48, &raw);
        for pad in [1usize, 7, 16] {
            assert_eq!(
                run_video_padded(spec, fmt, 64, 48, &raw, pad),
                tight,
                "{spec} pad={pad}"
            );
        }
    }
}

// --------------------------------------------------- colorchannelmixer

#[test]
fn oracle_ccm_default_gbrp() {
    assert_eq!(
        run_video("colorchannelmixer", AV_PIX_FMT_GBRP, 64, 48, &in_gbrp()),
        ccm_default_gbrp()
    );
    // the identity matrix copies every plane
    assert_eq!(ccm_default_gbrp(), in_gbrp());
}

#[test]
fn oracle_ccm_mix_rgb24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ccm_mix_rgb24()
    );
}

#[test]
fn oracle_ccm_mix_gbrp() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        ccm_mix_gbrp()
    );
}

#[test]
fn oracle_ccm_cross_rgba() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rg=0.3:br=-0.5:gb=1.1:ra=0.2:ga=0.4:ba=-0.1:aa=0.8",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        ccm_cross_rgba()
    );
}

#[test]
fn oracle_ccm_cross_gbrap() {
    assert_bytes_eq(
        "ccm cross gbrap",
        &run_video(
            "colorchannelmixer=rg=0.3:br=-0.5:gb=1.1:ra=0.2:ga=0.4:ba=-0.1:aa=0.8",
            AV_PIX_FMT_GBRAP,
            64,
            48,
            &in_gbrap(),
        ),
        &ccm_cross_gbrap(),
    );
}

#[test]
fn oracle_ccm_pc_lum_rgb24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:rb=0.2:gr=0.1:pc=lum:pa=0.7",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ccm_pc_lum_rgb24()
    );
}

#[test]
fn oracle_ccm_pc_max_rgb24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:pc=max:pa=0.5",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ccm_pc_max_rgb24()
    );
}

#[test]
fn oracle_ccm_pc_nrm_gbrp() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=1.1:gg=0.6:bb=0.9:pc=nrm:pa=0.8",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        ccm_pc_nrm_gbrp()
    );
}

#[test]
fn oracle_ccm_pc_pwr_rgb24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:pc=pwr:pa=0.6",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ccm_pc_pwr_rgb24()
    );
}

#[test]
fn oracle_ccm_pc_avg_rgba() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:pc=avg:pa=0.4",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        ccm_pc_avg_rgba()
    );
}

#[test]
fn oracle_ccm_pc_sum_rgb24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:pc=sum:pa=0.9",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ccm_pc_sum_rgb24()
    );
}

#[test]
fn oracle_ccm_bgr24() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:rg=0.25",
            AV_PIX_FMT_BGR24,
            64,
            48,
            &in_bgr24()
        ),
        ccm_bgr24()
    );
}

#[test]
fn oracle_ccm_rgb0() {
    // the unused X byte is carried over from the input (the C keeps it in
    // the writable-frame path; the oracle confirms it byte-exactly)
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=0.5:gg=0.7:bb=1.2:ra=0.3:aa=0.5",
            rustmpeg_util::av_pix_fmt_from_name("rgb0").unwrap(),
            64,
            48,
            &in_rgb0()
        ),
        ccm_rgb0()
    );
}

#[test]
fn oracle_ccm_0rgb() {
    assert_eq!(
        run_video(
            "colorchannelmixer=rr=-0.5:gg=1.5:bb=0.25",
            AV_PIX_FMT_0RGB,
            64,
            48,
            &in_0rgb()
        ),
        ccm_0rgb()
    );
}

// ------------------------------------------------------- colorcontrast

#[test]
fn oracle_cc_default_rgb24() {
    assert_eq!(
        run_video("colorcontrast", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        cc_default_rgb24()
    );
    // zero weights: the PROCESS loop never runs
    assert_eq!(cc_default_rgb24(), in_rgb24());
}

#[test]
fn oracle_cc_mix_rgb24() {
    assert_eq!(
        run_video(
            "colorcontrast=rc=0.3:gm=0.1:by=-0.2:rcw=0.5:gmw=0.3:byw=0.2",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        cc_mix_rgb24()
    );
}

#[test]
fn oracle_cc_mix_gbrp() {
    assert_eq!(
        run_video(
            "colorcontrast=rc=0.3:gm=0.1:by=-0.2:rcw=0.5:gmw=0.3:byw=0.2",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        cc_mix_gbrp()
    );
}

#[test]
fn oracle_cc_pl_rgb24() {
    assert_eq!(
        run_video(
            "colorcontrast=rc=0.5:gm=-0.5:by=0.3:rcw=0.4:gmw=0.4:byw=0.2:pl=0.7",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        cc_pl_rgb24()
    );
}

#[test]
fn oracle_cc_bgr24() {
    assert_eq!(
        run_video(
            "colorcontrast=rc=-0.4:gm=0.2:by=0.1:rcw=0.6:gmw=0.2:byw=0.2",
            AV_PIX_FMT_BGR24,
            64,
            48,
            &in_bgr24()
        ),
        cc_bgr24()
    );
}

#[test]
fn oracle_cc_rgba() {
    assert_eq!(
        run_video(
            "colorcontrast=rc=0.2:gm=0.3:by=0.4:rcw=0.3:gmw=0.3:byw=0.3",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        cc_rgba()
    );
}

#[test]
fn oracle_cc_weights0_rgb24() {
    // contrasts without weights: pass-through
    assert_eq!(
        run_video(
            "colorcontrast=rc=0.3:gm=0.1:by=0.5",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        cc_weights0_rgb24()
    );
    assert_eq!(cc_weights0_rgb24(), in_rgb24());
}

// -------------------------------------------------------- colorcorrect

#[test]
fn oracle_ccorr_default_yuv420p() {
    assert_eq!(
        run_video("colorcorrect", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        ccorr_default_yuv420p()
    );
}

#[test]
fn oracle_ccorr_spots_yuv420p() {
    assert_eq!(
        run_video(
            "colorcorrect=rl=0.2:bl=-0.1:rh=-0.3:bh=0.4",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        ccorr_spots_yuv420p()
    );
}

#[test]
fn oracle_ccorr_sat_yuv420p() {
    assert_eq!(
        run_video(
            "colorcorrect=saturation=1.5",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        ccorr_sat_yuv420p()
    );
}

#[test]
fn oracle_ccorr_satneg_yuv444p() {
    assert_eq!(
        run_video(
            "colorcorrect=saturation=-2:rl=0.1",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p()
        ),
        ccorr_satneg_yuv444p()
    );
}

#[test]
fn oracle_ccorr_avg_yuv420p() {
    assert_eq!(
        run_video(
            "colorcorrect=analyze=average",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        ccorr_avg_yuv420p()
    );
}

#[test]
fn oracle_ccorr_minmax_yuv420p() {
    assert_eq!(
        run_video(
            "colorcorrect=analyze=minmax",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        ccorr_minmax_yuv420p()
    );
}

#[test]
fn oracle_ccorr_median_yuv420p() {
    assert_eq!(
        run_video(
            "colorcorrect=analyze=median",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        ccorr_median_yuv420p()
    );
}

#[test]
fn oracle_ccorr_422() {
    assert_eq!(
        run_video(
            "colorcorrect=rl=0.1:bl=0.2:analyze=average",
            AV_PIX_FMT_YUV422P,
            64,
            48,
            &in_yuv422p()
        ),
        ccorr_422()
    );
}

#[test]
fn oracle_ccorr_440() {
    // chroma_w = 1, chroma_h = 2
    assert_eq!(
        run_video(
            "colorcorrect=rh=0.5:analyze=minmax",
            AV_PIX_FMT_YUV440P,
            64,
            48,
            &in_yuv440p()
        ),
        ccorr_440()
    );
}

#[test]
fn oracle_ccorr_411() {
    // chroma_w = 4, chroma_h = 1
    assert_eq!(
        run_video(
            "colorcorrect=saturation=0.5",
            AV_PIX_FMT_YUV411P,
            64,
            48,
            &in_yuv411p()
        ),
        ccorr_411()
    );
}

#[test]
fn oracle_ccorr_yuva() {
    // alpha is not touched by colorcorrect
    assert_eq!(
        run_video(
            "colorcorrect=rl=0.3:analyze=median",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        ccorr_yuva()
    );
}

// ------------------------------------------------------------- colorize

#[test]
fn oracle_cz_default_yuv420p() {
    assert_eq!(
        run_video("colorize", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        cz_default_yuv420p()
    );
}

#[test]
fn oracle_cz_mix_yuv420p() {
    assert_eq!(
        run_video(
            "colorize=hue=120:saturation=0.5:lightness=0.2:mix=0.8",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cz_mix_yuv420p()
    );
}

#[test]
fn oracle_cz_444_mix0() {
    // mix=0 replaces luma by the target color's luma and the chroma planes
    // by its U/V
    assert_bytes_eq(
        "colorize 444 mix0",
        &run_video(
            "colorize=hue=300:saturation=1:lightness=0.5:mix=0",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p(),
        ),
        &cz_444_mix0(),
    );
}

#[test]
fn oracle_cz_410() {
    assert_eq!(
        run_video(
            "colorize=hue=45:saturation=0.3:lightness=0.8:mix=0.5",
            AV_PIX_FMT_YUV410P,
            64,
            48,
            &in_yuv410p()
        ),
        cz_410()
    );
}

#[test]
fn oracle_cz_440() {
    assert_eq!(
        run_video(
            "colorize=hue=200:saturation=0.9:lightness=0.1",
            AV_PIX_FMT_YUV440P,
            64,
            48,
            &in_yuv440p()
        ),
        cz_440()
    );
}

#[test]
fn oracle_cz_411() {
    assert_eq!(
        run_video(
            "colorize=hue=359:saturation=0.1:lightness=0.9:mix=0.25",
            AV_PIX_FMT_YUV411P,
            64,
            48,
            &in_yuv411p()
        ),
        cz_411()
    );
}

#[test]
fn oracle_cz_yuva() {
    assert_eq!(
        run_video(
            "colorize=hue=60:saturation=0.5:lightness=0.5",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        cz_yuva()
    );
}

#[test]
fn oracle_cz_yuvj444() {
    assert_eq!(
        run_video(
            "colorize=hue=180",
            AV_PIX_FMT_YUVJ444P,
            64,
            48,
            &in_yuv444p()
        ),
        cz_yuvj444()
    );
}

// ------------------------------------------------------ colortemperature

#[test]
fn oracle_ct_default_rgb24() {
    assert_eq!(
        run_video("colortemperature", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
        ct_default_rgb24()
    );
}

#[test]
fn oracle_ct_8000_mix_rgb24() {
    assert_eq!(
        run_video(
            "colortemperature=temperature=8000:mix=0.5",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ct_8000_mix_rgb24()
    );
}

#[test]
fn oracle_ct_1000_rgb24() {
    // lower bound: kelvin = 10, the log branch and rgb[2] = 0
    assert_eq!(
        run_video(
            "colortemperature=temperature=1000",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ct_1000_rgb24()
    );
}

#[test]
fn oracle_ct_40000_rgb24() {
    // upper bound: the pow branch
    assert_eq!(
        run_video(
            "colortemperature=temperature=40000",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24()
        ),
        ct_40000_rgb24()
    );
}

#[test]
fn oracle_ct_gbrp() {
    assert_eq!(
        run_video(
            "colortemperature=temperature=9000:mix=0.25",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        ct_gbrp()
    );
}

#[test]
fn oracle_ct_pl_gbrp() {
    assert_eq!(
        run_video(
            "colortemperature=temperature=3000:pl=0.5",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        ct_pl_gbrp()
    );
}

#[test]
fn oracle_ct_rgba() {
    assert_eq!(
        run_video(
            "colortemperature=temperature=5000",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba()
        ),
        ct_rgba()
    );
}

#[test]
fn oracle_ct_gbrap() {
    assert_eq!(
        run_video(
            "colortemperature=temperature=12000:pl=0.3",
            AV_PIX_FMT_GBRAP,
            64,
            48,
            &in_gbrap()
        ),
        ct_gbrap()
    );
}

// ------------------------------------------------------------ negotiation

#[test]
fn format_negotiation_rejects_unlisted() {
    let mut flt = create_filter("colorchannelmixer").unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_ok());

    // 16-bit and float formats are listed upstream but not ported
    for spec in ["colorchannelmixer", "colorcontrast", "colortemperature"] {
        let mut flt = create_filter(spec).unwrap();
        link.format = rustmpeg_util::av_pix_fmt_from_name("rgb48le").unwrap();
        assert!(flt.configure(&link).is_err(), "{spec} rgb48le");
        link.format = rustmpeg_util::av_pix_fmt_from_name("gbrapf32le").unwrap();
        assert!(flt.configure(&link).is_err(), "{spec} gbrapf32le");
    }

    let mut flt = create_filter("colorcorrect").unwrap();
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());
    link.format = AV_PIX_FMT_YUV420P10LE;
    assert!(flt.configure(&link).is_err());

    let mut flt = create_filter("colorize").unwrap();
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());
}

#[test]
fn accepted_pixel_formats() {
    // 8-bit subset of each upstream pix_fmts[] list.
    let cases: &[(&str, &[&str])] = &[
        (
            "colorchannelmixer",
            &[
                "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0",
                "gbrp", "gbrap",
            ],
        ),
        (
            "colorcontrast",
            &[
                "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0",
                "gbrp", "gbrap",
            ],
        ),
        (
            "colortemperature",
            &[
                "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0",
                "gbrp", "gbrap",
            ],
        ),
        (
            "colorcorrect",
            &[
                "yuv420p", "yuv422p", "yuv440p", "yuv411p", "yuv444p", "yuva420p", "yuva422p",
                "yuva444p", "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p",
            ],
        ),
        (
            "colorize",
            &[
                "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
                "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
            ],
        ),
    ];
    for (spec, names) in cases {
        for name in *names {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name)
                .unwrap_or_else(|| panic!("unknown format {name}"));
            let mut flt = create_filter(spec).unwrap();
            let mut link = Link::new(MEDIA_VIDEO);
            link.w = 64;
            link.h = 48;
            link.format = fmt;
            assert!(flt.configure(&link).is_ok(), "{spec} {name}");
        }
    }
}
