//! Oracle differential for the filters13 filters (colorlevels, deblock,
//! dedot, deflicker, dejudder).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w63_filters13` from pinned
//! lavfi sources at 64x48, rate 1, 3 or 6 frames, every run with `-cpuflags 0
//! -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD
//! paths so the scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`-f lavfi -i testsrc2=size=64x48:rate=1 -frames:v N -pix_fmt F
//! -f rawvideo`): `in_yuv420p`, `in_yuv420p_6f`, `in_yuv444p`, `in_yuva420p`,
//! `in_yuva420p_6f`, `in_rgb24`, `in_rgba`, `in_rgb0`, `in_gbrp`, `in_gbrap`,
//! `in_gray`, `in_gray_6f`, `in_yuv411p`, `in_yuv440p`. The `yuvj*` runs reuse
//! the matching `yuv*` raw bytes (identical layout).
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`)
//! and apply the matching `-vf` chain. All rawvideo comparisons are
//! byte-exact (`assert_eq` on the whole stream / [`assert_bytes_eq`] with a
//! first-mismatch report).
//!
//! `dejudder` only rewrites timestamps, so its oracle is the framecrc PTS
//! list (`setpts=N+floor(N/2)` 2:3-juddered input at 1/24, output at
//! 1/144), embedded as little-endian i64 hex; its pixels are checked to pass
//! through unchanged.

use rustmpeg_filter::filters13::create_stream_filter;
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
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

/// Little-endian i64 list (for timestamp fixtures).
fn unhex_i64(s: &str) -> Vec<i64> {
    unhex(s)
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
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

macro_rules! fixture_i64 {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<i64> {
            unhex_i64(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_yuv420p, "f13_in_yuv420p.hex");
fixture!(in_yuv420p_6f, "f13_in_yuv420p_6f.hex");
fixture!(in_yuv444p, "f13_in_yuv444p.hex");
fixture!(in_yuva420p, "f13_in_yuva420p.hex");
fixture!(in_yuva420p_6f, "f13_in_yuva420p_6f.hex");
fixture!(in_rgb24, "f13_in_rgb24.hex");
fixture!(in_rgba, "f13_in_rgba.hex");
fixture!(in_rgb0, "f13_in_rgb0.hex");
fixture!(in_gbrp, "f13_in_gbrp.hex");
fixture!(in_gbrap, "f13_in_gbrap.hex");
fixture!(in_gray, "f13_in_gray.hex");
fixture!(in_gray_6f, "f13_in_gray_6f.hex");
fixture!(in_yuv411p, "f13_in_yuv411p.hex");
fixture!(in_yuv440p, "f13_in_yuv440p.hex");
fixture!(dejudder_in, "f13_dejudder_in.hex");

// colorlevels
fixture!(cl_rgb24_default, "f13_cl_rgb24_default.hex");
fixture!(cl_rgb24_ranges, "f13_cl_rgb24_ranges.hex");
fixture!(cl_rgb24_negscan, "f13_cl_rgb24_negscan.hex");
fixture!(cl_rgb24_preserve_lum, "f13_cl_rgb24_preserve_lum.hex");
fixture!(cl_rgb24_preserve_max, "f13_cl_rgb24_preserve_max.hex");
fixture!(cl_rgb24_preserve_avg, "f13_cl_rgb24_preserve_avg.hex");
fixture!(cl_rgb24_preserve_sum, "f13_cl_rgb24_preserve_sum.hex");
fixture!(cl_rgb24_preserve_nrm, "f13_cl_rgb24_preserve_nrm.hex");
fixture!(cl_rgb24_preserve_pwr, "f13_cl_rgb24_preserve_pwr.hex");
fixture!(cl_rgba_all, "f13_cl_rgba_all.hex");
fixture!(cl_rgb0, "f13_cl_rgb0.hex");
fixture!(cl_gbrp_ranges, "f13_cl_gbrp_ranges.hex");
fixture!(cl_gbrp_preserve_nrm, "f13_cl_gbrp_preserve_nrm.hex");
fixture!(cl_gbrap_alpha, "f13_cl_gbrap_alpha.hex");

// deblock
fixture!(db_default, "f13_db_default.hex");
fixture!(db_weak, "f13_db_weak.hex");
fixture!(db_block4, "f13_db_block4.hex");
fixture!(db_block16, "f13_db_block16.hex");
fixture!(db_thresholds, "f13_db_thresholds.hex");
fixture!(db_planes_luma, "f13_db_planes_luma.hex");
fixture!(db_planes_chroma, "f13_db_planes_chroma.hex");
fixture!(db_planes_none, "f13_db_planes_none.hex");
fixture!(db_gbrp, "f13_db_gbrp.hex");
fixture!(db_gray, "f13_db_gray.hex");
fixture!(db_yuva, "f13_db_yuva.hex");
fixture!(db_yuv411p, "f13_db_yuv411p.hex");
fixture!(db_yuv440p, "f13_db_yuv440p.hex");

// dedot
fixture!(dd_default, "f13_dd_default.hex");
fixture!(dd_dotcrawl, "f13_dd_dotcrawl.hex");
fixture!(dd_rainbows, "f13_dd_rainbows.hex");
fixture!(dd_m0, "f13_dd_m0.hex");
fixture!(dd_thresholds, "f13_dd_thresholds.hex");
fixture!(dd_444, "f13_dd_444.hex");
fixture!(dd_6f, "f13_dd_6f.hex");

// deflicker
fixture!(df_default_3f, "f13_df_default_3f.hex");
fixture!(df_s2_6f, "f13_df_s2_6f.hex");
fixture!(df_s3_6f, "f13_df_s3_6f.hex");
fixture!(df_s5_6f, "f13_df_s5_6f.hex");
fixture!(df_gm_6f, "f13_df_gm_6f.hex");
fixture!(df_hm_6f, "f13_df_hm_6f.hex");
fixture!(df_qm_6f, "f13_df_qm_6f.hex");
fixture!(df_cm_6f, "f13_df_cm_6f.hex");
fixture!(df_pm_6f, "f13_df_pm_6f.hex");
fixture!(df_median_6f, "f13_df_median_6f.hex");
fixture!(df_bypass_6f, "f13_df_bypass_6f.hex");
fixture!(df_yuva_6f, "f13_df_yuva_6f.hex");
fixture!(df_gray_6f, "f13_df_gray_6f.hex");

// dejudder timestamps
fixture_i64!(dejudder_in_pts, "f13_dejudder_in_pts.hex");
fixture_i64!(dejudder_c2_pts, "f13_dejudder_c2_pts.hex");
fixture_i64!(dejudder_c3_pts, "f13_dejudder_c3_pts.hex");
fixture_i64!(dejudder_c4_pts, "f13_dejudder_c4_pts.hex");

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

// ------------------------------------------------------- stream driver

/// Feed a whole stream through a filters13 filter through its exact-mirror
/// [`StreamFilter`] API (push + flush) and concatenate the outputs.
/// `pts` seeds the input timestamps (empty = frame index); the returned
/// vector holds the output timestamps in emission order.
fn run_stream(
    spec: &str,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    pts: &[i64],
    tb: AVRational,
) -> (Vec<u8>, Vec<i64>) {
    run_stream_frames(
        spec,
        fmt,
        w,
        h,
        frames_from_raw(fmt, w, h, raw),
        pts,
        tb,
    )
}

fn run_stream_frames(
    spec: &str,
    _fmt: i32,
    _w: i32,
    _h: i32,
    frames: Vec<AVFrame>,
    pts: &[i64],
    tb: AVRational,
) -> (Vec<u8>, Vec<i64>) {
    let mut flt = create_stream_filter(spec).expect("create filter");
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = frames.first().map_or(0, |f| f.width);
    link.h = frames.first().map_or(0, |f| f.height);
    link.format = frames.first().map_or(-1, |f| f.format);
    link.time_base = tb;
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    let mut out_pts = Vec::new();
    for (i, mut f) in frames.into_iter().enumerate() {
        f.pts = if pts.is_empty() { i as i64 } else { pts[i] };
        f.time_base = tb;
        for o in flt.push_frame(&link, f).expect("push_frame") {
            out.extend_from_slice(&frame_to_raw(&o));
            out_pts.push(o.pts);
        }
    }
    for o in flt.flush(&link).expect("flush") {
        out.extend_from_slice(&frame_to_raw(&o));
        out_pts.push(o.pts);
    }
    (out, out_pts)
}

/// [`run_stream`] for pixel-exact filters, returning the raw output stream.
fn run_video(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    run_stream(spec, fmt, w, h, raw, &[], AVRational::new(1, 1)).0
}

/// [`run_video`] with padded input linesizes.
fn run_video_padded(spec: &str, fmt: i32, w: i32, h: i32, raw: &[u8], pad: usize) -> Vec<u8> {
    let frames: Vec<AVFrame> = {
        let n = frame_bytes(fmt, w, h);
        raw.chunks(n)
            .map(|c| video_frame_padded(fmt, w, h, c, pad))
            .collect()
    };
    run_stream_frames(spec, fmt, w, h, frames, &[], AVRational::new(1, 1)).0
}

#[test]
fn padded_linesize_matches_tight() {
    // Input frames in the oracle are tightly packed; also exercise filters
    // with linesize > width (ffmpeg's real buffers are aligned).
    for (spec, fmt, raw) in [
        ("colorlevels=rimin=0.1:gimin=0.2:bimin=0.05", AV_PIX_FMT_RGB24, in_rgb24()),
        ("colorlevels=preserve=nrm:rimin=0.05:gimin=0.1", AV_PIX_FMT_GBRP, in_gbrp()),
        ("deblock", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("deblock=filter=weak:block=4", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("dedot", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("deflicker=s=2", AV_PIX_FMT_YUV420P, in_yuv420p()),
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

// ------------------------------------------------------------ colorlevels

#[test]
fn oracle_cl_rgb24_default() {
    let got = run_video("colorlevels", AV_PIX_FMT_RGB24, 64, 48, &in_rgb24());
    assert_bytes_eq("cl default rgb24", &got, &cl_rgb24_default());
    // identity ranges leave the frame untouched
    assert_bytes_eq("cl default rgb24 identity", &got, &in_rgb24());
}

#[test]
fn oracle_cl_rgb24_ranges() {
    assert_bytes_eq(
        "cl ranges rgb24",
        &run_video(
            "colorlevels=rimin=0.1:gimin=0.2:bimin=0.05:rimax=0.9:gimax=0.85:bimax=0.8:romin=0.1:romax=0.9:gomin=0.15:gomax=0.8:bomin=0.2:bomax=0.95",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24(),
        ),
        &cl_rgb24_ranges(),
    );
}

#[test]
fn oracle_cl_rgb24_negscan() {
    // negative black/white points switch to the automatic frame scan
    assert_bytes_eq(
        "cl negscan rgb24",
        &run_video(
            "colorlevels=rimin=-0.3:gimax=-0.2:bimin=-0.1",
            AV_PIX_FMT_RGB24,
            64,
            48,
            &in_rgb24(),
        ),
        &cl_rgb24_negscan(),
    );
}

#[test]
fn oracle_cl_rgb24_preserve() {
    for (mode, want) in [
        ("lum", cl_rgb24_preserve_lum()),
        ("max", cl_rgb24_preserve_max()),
        ("avg", cl_rgb24_preserve_avg()),
        ("sum", cl_rgb24_preserve_sum()),
        ("nrm", cl_rgb24_preserve_nrm()),
        ("pwr", cl_rgb24_preserve_pwr()),
    ] {
        let spec = format!(
            "colorlevels=rimin=0.05:gimin=0.1:bimin=0.15:rimax=0.85:gimax=0.9:bimax=0.8:preserve={mode}"
        );
        assert_bytes_eq(
            &format!("cl preserve {mode}"),
            &run_video(&spec, AV_PIX_FMT_RGB24, 64, 48, &in_rgb24()),
            &want,
        );
    }
}

#[test]
fn oracle_cl_rgba_all() {
    assert_bytes_eq(
        "cl rgba all",
        &run_video(
            "colorlevels=rimin=0.1:aimin=0.2:rimax=0.9:aimax=0.8:romin=0.05:aomin=0.1:romax=0.95:aomax=0.7",
            AV_PIX_FMT_RGBA,
            64,
            48,
            &in_rgba(),
        ),
        &cl_rgba_all(),
    );
}

#[test]
fn oracle_cl_rgb0() {
    let got = run_video(
        "colorlevels=rimin=0.1:gimin=0.2:bimin=0.05:rimax=0.9:gimax=0.85:bimax=0.8:aimin=0.4:aomax=0.6",
        rustmpeg_util::av_pix_fmt_from_name("rgb0").unwrap(),
        64,
        48,
        &in_rgb0(),
    );
    assert_bytes_eq("cl rgb0", &got, &cl_rgb0());
    // rgb0 has 3 components: the aimin/aomax options are ignored and the X
    // byte is left untouched.
    let input = in_rgb0();
    for i in (3..input.len()).step_by(4) {
        assert_eq!(got[i], input[i], "X byte at {i}");
    }
}

#[test]
fn oracle_cl_gbrp() {
    assert_bytes_eq(
        "cl gbrp ranges",
        &run_video(
            "colorlevels=rimin=0.1:gimin=0.2:bimin=0.05:rimax=0.9:gimax=0.85:bimax=0.8:romin=0.1:romax=0.9:gomin=0.15:gomax=0.8:bomin=0.2:bomax=0.95",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp(),
        ),
        &cl_gbrp_ranges(),
    );
    assert_bytes_eq(
        "cl gbrp preserve nrm",
        &run_video(
            "colorlevels=rimin=0.05:gimin=0.1:bimin=0.15:rimax=0.85:gimax=0.9:bimax=0.8:preserve=nrm",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp(),
        ),
        &cl_gbrp_preserve_nrm(),
    );
}

#[test]
fn oracle_cl_gbrap_alpha() {
    assert_bytes_eq(
        "cl gbrap alpha",
        &run_video(
            "colorlevels=rimin=0.1:aimin=0.2:rimax=0.9:aimax=0.8:romin=0.05:aomin=0.1:romax=0.95:aomax=0.7",
            AV_PIX_FMT_GBRAP,
            64,
            48,
            &in_gbrap(),
        ),
        &cl_gbrap_alpha(),
    );
}

// ---------------------------------------------------------------- deblock

#[test]
fn oracle_db_default() {
    let got = run_video("deblock", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p());
    assert_bytes_eq("db default", &got, &db_default());
}

#[test]
fn oracle_db_weak() {
    assert_bytes_eq(
        "db weak",
        &run_video("deblock=filter=weak", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &db_weak(),
    );
}

#[test]
fn oracle_db_blocks() {
    assert_bytes_eq(
        "db block4",
        &run_video("deblock=block=4", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &db_block4(),
    );
    assert_bytes_eq(
        "db block16",
        &run_video("deblock=block=16", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &db_block16(),
    );
}

#[test]
fn oracle_db_thresholds() {
    assert_bytes_eq(
        "db thresholds",
        &run_video(
            "deblock=alpha=0.2:beta=0.1:gamma=0.1:delta=0.1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &db_thresholds(),
    );
}

#[test]
fn oracle_db_planes() {
    for (spec, want, name) in [
        ("deblock=planes=1", db_planes_luma(), "luma"),
        ("deblock=planes=6", db_planes_chroma(), "chroma"),
        ("deblock=planes=0", db_planes_none(), "none"),
    ] {
        assert_bytes_eq(
            &format!("db planes {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
            &want,
        );
    }
    // no plane selected: pass-through
    assert_eq!(db_planes_none(), in_yuv420p());
}

#[test]
fn oracle_db_formats() {
    assert_bytes_eq(
        "db gbrp",
        &run_video("deblock", AV_PIX_FMT_GBRP, 64, 48, &in_gbrp()),
        &db_gbrp(),
    );
    assert_bytes_eq(
        "db gray",
        &run_video("deblock", AV_PIX_FMT_GRAY8, 64, 48, &in_gray()),
        &db_gray(),
    );
    assert_bytes_eq(
        "db yuva420p",
        &run_video("deblock", AV_PIX_FMT_YUVA420P, 64, 48, &in_yuva420p()),
        &db_yuva(),
    );
    assert_bytes_eq(
        "db yuv411p",
        &run_video("deblock", AV_PIX_FMT_YUV411P, 64, 48, &in_yuv411p()),
        &db_yuv411p(),
    );
    assert_bytes_eq(
        "db yuv440p",
        &run_video("deblock", AV_PIX_FMT_YUV440P, 64, 48, &in_yuv440p()),
        &db_yuv440p(),
    );
}

// ------------------------------------------------------------------ dedot

#[test]
fn oracle_dd_default() {
    assert_bytes_eq(
        "dd default",
        &run_video("dedot", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &dd_default(),
    );
}

#[test]
fn oracle_dd_modes() {
    for (spec, want, name) in [
        ("dedot=m=dotcrawl", dd_dotcrawl(), "dotcrawl"),
        ("dedot=m=rainbows", dd_rainbows(), "rainbows"),
        ("dedot=m=0", dd_m0(), "m0"),
    ] {
        assert_bytes_eq(
            &format!("dd {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
            &want,
        );
    }
    // m=0 is a pure pass-through (frame delay aside)
    assert_eq!(dd_m0(), in_yuv420p());
}

#[test]
fn oracle_dd_thresholds() {
    assert_bytes_eq(
        "dd thresholds",
        &run_video(
            "dedot=lt=0.2:tl=0.3:tc=0.1:ct=0.05",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &dd_thresholds(),
    );
}

#[test]
fn oracle_dd_444() {
    assert_bytes_eq(
        "dd 444",
        &run_video("dedot", AV_PIX_FMT_YUV444P, 64, 48, &in_yuv444p()),
        &dd_444(),
    );
}

#[test]
fn oracle_dd_6f() {
    assert_bytes_eq(
        "dd 6f",
        &run_video("dedot", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_6f()),
        &dd_6f(),
    );
}

// -------------------------------------------------------------- deflicker

#[test]
fn oracle_df_default_3f() {
    // fewer frames than `size`: the window is zero-padded at EOF
    assert_bytes_eq(
        "df default 3f",
        &run_video("deflicker", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        &df_default_3f(),
    );
}

#[test]
fn oracle_df_sizes() {
    for (spec, want, name) in [
        ("deflicker=s=2", df_s2_6f(), "s2"),
        ("deflicker=s=3", df_s3_6f(), "s3"),
        ("deflicker", df_s5_6f(), "s5"),
    ] {
        assert_bytes_eq(
            &format!("df {name}"),
            &run_video(spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_6f()),
            &want,
        );
    }
}

#[test]
fn oracle_df_modes() {
    for (mode, want) in [
        ("gm", df_gm_6f()),
        ("hm", df_hm_6f()),
        ("qm", df_qm_6f()),
        ("cm", df_cm_6f()),
        ("pm", df_pm_6f()),
        ("median", df_median_6f()),
    ] {
        let spec = format!("deflicker=m={mode}");
        assert_bytes_eq(
            &format!("df mode {mode}"),
            &run_video(&spec, AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_6f()),
            &want,
        );
    }
}

#[test]
fn oracle_df_bypass() {
    let got = run_video("deflicker=bypass=1", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p_6f());
    assert_bytes_eq("df bypass", &got, &df_bypass_6f());
    assert_bytes_eq("df bypass identity", &got, &in_yuv420p_6f());
}

#[test]
fn oracle_df_formats() {
    assert_bytes_eq(
        "df yuva420p",
        &run_video("deflicker=s=3", AV_PIX_FMT_YUVA420P, 64, 48, &in_yuva420p_6f()),
        &df_yuva_6f(),
    );
    assert_bytes_eq(
        "df gray",
        &run_video("deflicker=s=3", AV_PIX_FMT_GRAY8, 64, 48, &in_gray_6f()),
        &df_gray_6f(),
    );
}

// --------------------------------------------------------------- dejudder

#[test]
fn oracle_dejudder_pts() {
    let raw = dejudder_in();
    let pts = dejudder_in_pts();
    assert_eq!(pts.len() * 4608, raw.len());
    let tb = AVRational::new(1, 24);
    for (cycle, want) in [
        (2, dejudder_c2_pts()),
        (3, dejudder_c3_pts()),
        (4, dejudder_c4_pts()),
    ] {
        let spec = format!("dejudder=cycle={cycle}");
        let (_, got) = run_stream(&spec, AV_PIX_FMT_YUV420P, 64, 48, &raw, &pts, tb);
        assert_eq!(got, want, "dejudder cycle={cycle}");
    }
}

#[test]
fn oracle_dejudder_pixels_pass_through() {
    let raw = dejudder_in();
    let pts = dejudder_in_pts();
    let tb = AVRational::new(1, 24);
    let (got, _) = run_stream("dejudder=cycle=3", AV_PIX_FMT_YUV420P, 64, 48, &raw, &pts, tb);
    assert_bytes_eq("dejudder pixels", &got, &raw);
}

// ------------------------------------------------- yuvj aliases (same bytes)

#[test]
fn yuvj_aliases_match_yuv() {
    // yuvj420p has the same layout as yuv420p; these filters ignore range.
    assert_bytes_eq(
        "deblock yuvj420p",
        &run_video("deblock", AV_PIX_FMT_YUVJ420P, 64, 48, &in_yuv420p()),
        &db_default(),
    );
    assert_bytes_eq(
        "dedot yuvj420p",
        &run_video("dedot", AV_PIX_FMT_YUVJ420P, 64, 48, &in_yuv420p()),
        &dd_default(),
    );
    assert_bytes_eq(
        "deflicker yuvj420p",
        &run_video("deflicker=s=3", AV_PIX_FMT_YUVJ420P, 64, 48, &in_yuv420p_6f()),
        &df_s3_6f(),
    );
}

