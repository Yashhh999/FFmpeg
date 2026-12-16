//! Oracle differential for the filters11 filters (convolution + the
//! prewitt/sobel/roberts/kirsch/scharr operators, colormatrix, deband,
//! bilateral, chromashift/rgbashift).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w61_filters11` from pinned
//! lavfi sources at 64x48, rate 1, 3 frames, every run with `-cpuflags 0
//! -filter_threads 1` and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD
//! paths so the scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job.
//!
//! Inputs (`-f lavfi -i testsrc2=size=64x48:rate=1 -frames:v 3 -pix_fmt F
//! -f rawvideo`): `in_yuv420p`, `in_yuv444p`, `in_yuv422p`, `in_uyvy422`,
//! `in_gbrp`, `in_gray`, `in_yuva444p`, `in_yuva420p`.
//!
//! Filter runs re-read the raw input (`-f rawvideo -pix_fmt F -s 64x48 -r 1`)
//! and apply the matching `-vf` chain. All rawvideo comparisons are
//! byte-exact (`assert_eq` on the whole stream / [`assert_bytes_eq`] with a
//! first-mismatch report).

use rustmpeg_filter::filters11::{create_filter, ColorMatrixFilter, AVCOL_SPC_BT709};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_VIDEO};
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
fixture!(in_yuv420p, "f11_in_yuv420p.hex");
fixture!(in_yuv444p, "f11_in_yuv444p.hex");
fixture!(in_yuv422p, "f11_in_yuv422p.hex");
fixture!(in_uyvy422, "f11_in_uyvy422.hex");
fixture!(in_gbrp, "f11_in_gbrp.hex");
fixture!(in_gray, "f11_in_gray.hex");
fixture!(in_yuva444p, "f11_in_yuva444p.hex");
fixture!(in_yuva420p, "f11_in_yuva420p.hex");
fixture!(in_gbrap, "f11_in_gbrap.hex");

// convolution
fixture!(conv_default, "f11_conv_default.hex");
fixture!(conv_rdiv1, "f11_conv_rdiv1.hex");
fixture!(conv_sharpen, "f11_conv_sharpen.hex");
fixture!(conv_perplane, "f11_conv_perplane.hex");
fixture!(conv_row, "f11_conv_row.hex");
fixture!(conv_column, "f11_conv_column.hex");
fixture!(conv_5x5, "f11_conv_5x5.hex");
fixture!(conv_7x7, "f11_conv_7x7.hex");
fixture!(conv_pipe, "f11_conv_pipe.hex");
fixture!(conv_gbrp, "f11_conv_gbrp.hex");
fixture!(conv_gray, "f11_conv_gray.hex");
fixture!(conv_yuva444p, "f11_conv_yuva444p.hex");
fixture!(conv_pos, "f11_conv_pos.hex");
fixture!(conv_prewitt, "f11_conv_prewitt.hex");
fixture!(conv_sobel, "f11_conv_sobel.hex");
fixture!(conv_roberts, "f11_conv_roberts.hex");
fixture!(conv_kirsch, "f11_conv_kirsch.hex");
fixture!(conv_scharr, "f11_conv_scharr.hex");

// colormatrix
fixture!(cm_601_709, "f11_cm_601_709.hex");
fixture!(cm_709_601, "f11_cm_709_601.hex");
fixture!(cm_240_fcc, "f11_cm_240_fcc.hex");
fixture!(cm_2020_470, "f11_cm_2020_470.hex");
fixture!(cm_470bg_709, "f11_cm_470bg_709.hex");
fixture!(cm_170_2020, "f11_cm_170_2020.hex");
fixture!(cm_num, "f11_cm_num.hex");
fixture!(cm_444, "f11_cm_444.hex");
fixture!(cm_422, "f11_cm_422.hex");
fixture!(cm_uyvy, "f11_cm_uyvy.hex");
fixture!(cm_setparams, "f11_cm_setparams.hex");

// deband
fixture!(db_default, "f11_db_default.hex");
fixture!(db_thr, "f11_db_thr.hex");
fixture!(db_range32, "f11_db_range32.hex");
fixture!(db_range_neg, "f11_db_range_neg.hex");
fixture!(db_dir1, "f11_db_dir1.hex");
fixture!(db_dir_neg, "f11_db_dir_neg.hex");
fixture!(db_blur0, "f11_db_blur0.hex");
fixture!(db_alias, "f11_db_alias.hex");
fixture!(db_mix, "f11_db_mix.hex");
fixture!(db_coupling_gbrp, "f11_db_coupling_gbrp.hex");
fixture!(db_coupling_yuva444p, "f11_db_coupling_yuva444p.hex");
fixture!(db_gray, "f11_db_gray.hex");
fixture!(db_yuva420p, "f11_db_yuva420p.hex");

// bilateral
fixture!(bl_default, "f11_bl_default.hex");
fixture!(bl_2_01, "f11_bl_2_01.hex");
fixture!(bl_all, "f11_bl_all.hex");
fixture!(bl_chroma, "f11_bl_chroma.hex");
fixture!(bl_none, "f11_bl_none.hex");
fixture!(bl_gbrp, "f11_bl_gbrp.hex");
fixture!(bl_gray, "f11_bl_gray.hex");
fixture!(bl_yuva, "f11_bl_yuva.hex");

// chromashift / rgbashift
fixture!(cs_h, "f11_cs_h.hex");
fixture!(cs_v, "f11_cs_v.hex");
fixture!(cs_wrap_h, "f11_cs_wrap_h.hex");
fixture!(cs_wrap_v, "f11_cs_wrap_v.hex");
fixture!(cs_default, "f11_cs_default.hex");
fixture!(cs_pos, "f11_cs_pos.hex");
fixture!(cs_444, "f11_cs_444.hex");
fixture!(rs_gbrp, "f11_rs_gbrp.hex");
fixture!(rs_wrap_gbrp, "f11_rs_wrap_gbrp.hex");
fixture!(rs_wrap_gbrap, "f11_rs_wrap_gbrap.hex");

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
            "convolution=0mode=row:0m='1 2 3 2 1'",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        (
            "convolution=0mode=column:0m='1 2 3 2 1'",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        (
            "convolution=0m='0 1 0 1 4 1 0 1 0'",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        ("chromashift=cbh=2:crh=-1", AV_PIX_FMT_YUV420P, in_yuv420p()),
        (
            "bilateral=sigmaS=2:sigmaR=0.1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
        ),
        ("deband=range=8", AV_PIX_FMT_YUV420P, in_yuv420p()),
        ("colormatrix=bt601:bt709", AV_PIX_FMT_YUV422P, in_yuv422p()),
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

// ------------------------------------------------------------ convolution

#[test]
fn oracle_conv_default() {
    assert_eq!(
        run_video("convolution", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        conv_default()
    );
    // identity matrices: all planes copied
    assert_eq!(conv_default(), in_yuv420p());
}

#[test]
fn oracle_conv_rdiv1() {
    // explicit rdiv=1 keeps the identity matrix on the copy path
    assert_eq!(
        run_video(
            "convolution=0rdiv=1:1rdiv=1:2rdiv=1:3rdiv=1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_rdiv1()
    );
}

#[test]
fn oracle_conv_sharpen() {
    assert_bytes_eq(
        "convolution sharpen",
        &run_video(
            "convolution=0m='0 -1 0 -1 5 -1 0 -1 0':1m='0 -1 0 -1 5 -1 0 -1 0':2m='0 -1 0 -1 5 -1 0 -1 0'",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p(),
        ),
        &conv_sharpen(),
    );
}

#[test]
fn oracle_conv_perplane() {
    assert_eq!(
        run_video(
            "convolution=0m='1 2 1 2 4 2 1 2 1':0rdiv=0.0625:1m='0 1 0 1 0 1 0 1 0':1rdiv=0.25:1bias=5:2m='-1 -1 -1 -1 8 -1 -1 -1 -1':2bias=2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_perplane()
    );
}

#[test]
fn oracle_conv_row() {
    assert_eq!(
        run_video(
            "convolution=0mode=row:0m='1 2 3 2 1'",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_row()
    );
}

#[test]
fn oracle_conv_column() {
    assert_eq!(
        run_video(
            "convolution=0mode=column:0m='1 2 3 2 1'",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_column()
    );
}

#[test]
fn oracle_conv_5x5() {
    assert_eq!(
        run_video(
            "convolution=0m='1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1':0rdiv=0.04",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_5x5()
    );
}

#[test]
fn oracle_conv_7x7() {
    assert_eq!(
        run_video(
            "convolution=0m='0 0 1 1 1 0 0 0 1 1 2 1 1 0 1 1 3 4 3 1 1 1 2 4 5 4 2 1 1 1 3 4 3 1 1 0 1 1 2 1 1 0 0 0 1 1 1 0 0':0rdiv=0.01",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_7x7()
    );
}

#[test]
fn oracle_conv_pipe() {
    // '|' is a matrix separator like ' '
    assert_eq!(
        run_video(
            "convolution=0m='0|1|0|1|5|1|0|1|0'",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_pipe()
    );
}

#[test]
fn oracle_conv_gbrp() {
    assert_eq!(
        run_video(
            "convolution=0m='0 1 0 1 4 1 0 1 0':1m='1 0 1 0 0 0 1 0 1':2m='1 1 1 1 1 1 1 1 1':2rdiv=0.1111111",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        conv_gbrp()
    );
}

#[test]
fn oracle_conv_gray() {
    assert_eq!(
        run_video(
            "convolution=0m='1 1 1 1 1 1 1 1 1':0rdiv=0.1111111",
            AV_PIX_FMT_GRAY8,
            64,
            48,
            &in_gray()
        ),
        conv_gray()
    );
}

#[test]
fn oracle_conv_yuva444p() {
    assert_eq!(
        run_video(
            "convolution=0m='0 0 0 0 1 0 0 0 0':3m='1 1 1 1 1 1 1 1 1':3rdiv=0.1111111",
            AV_PIX_FMT_YUVA444P,
            64,
            48,
            &in_yuva444p()
        ),
        conv_yuva444p()
    );
}

#[test]
fn oracle_conv_pos() {
    // four positional matrix strings (shorthand order 0m 1m 2m 3m ...)
    assert_eq!(
        run_video(
            "convolution=0 0 0 0 1 0 0 0 0:0 0 0 0 1 0 0 0 0:0 0 0 0 1 0 0 0 0:0 0 0 0 1 0 0 0 0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_pos()
    );
}

#[test]
fn oracle_conv_prewitt() {
    assert_eq!(
        run_video(
            "prewitt=planes=7:scale=0.5:delta=10",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_prewitt()
    );
}

#[test]
fn oracle_conv_sobel() {
    assert_eq!(
        run_video("sobel", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        conv_sobel()
    );
}

#[test]
fn oracle_conv_roberts() {
    assert_eq!(
        run_video(
            "roberts=planes=1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_roberts()
    );
}

#[test]
fn oracle_conv_kirsch() {
    assert_eq!(
        run_video(
            "kirsch=planes=15:scale=0.5",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_kirsch()
    );
}

#[test]
fn oracle_conv_scharr() {
    assert_eq!(
        run_video(
            "scharr=planes=6:scale=2:delta=-20",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        conv_scharr()
    );
}

// ------------------------------------------------------------- colormatrix

#[test]
fn oracle_cm_601_709() {
    assert_eq!(
        run_video(
            "colormatrix=bt601:bt709",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_601_709()
    );
}

#[test]
fn oracle_cm_709_601() {
    assert_eq!(
        run_video(
            "colormatrix=bt709:bt601",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_709_601()
    );
}

#[test]
fn oracle_cm_240_fcc() {
    assert_eq!(
        run_video(
            "colormatrix=smpte240m:fcc",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_240_fcc()
    );
}

#[test]
fn oracle_cm_2020_470() {
    assert_eq!(
        run_video(
            "colormatrix=bt2020:bt470",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_2020_470()
    );
}

#[test]
fn oracle_cm_470bg_709() {
    assert_eq!(
        run_video(
            "colormatrix=bt470bg:bt709",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_470bg_709()
    );
}

#[test]
fn oracle_cm_170_2020() {
    assert_eq!(
        run_video(
            "colormatrix=smpte170m:bt2020",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cm_170_2020()
    );
}

#[test]
fn oracle_cm_num() {
    // numeric enum values instead of preset names
    assert_eq!(
        run_video("colormatrix=2:0", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        cm_num()
    );
}

#[test]
fn oracle_cm_444() {
    assert_eq!(
        run_video(
            "colormatrix=bt601:bt709",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p()
        ),
        cm_444()
    );
}

#[test]
fn oracle_cm_422() {
    assert_eq!(
        run_video(
            "colormatrix=bt709:fcc",
            AV_PIX_FMT_YUV422P,
            64,
            48,
            &in_yuv422p()
        ),
        cm_422()
    );
}

#[test]
fn oracle_cm_uyvy() {
    assert_eq!(
        run_video(
            "colormatrix=bt601:bt709",
            AV_PIX_FMT_UYVY422,
            64,
            48,
            &in_uyvy422()
        ),
        cm_uyvy()
    );
}

/// `src` unset: the C falls back to `in->colorspace`. The shared AVFrame has
/// no colorspace field, so it is supplied through the filter accessor; the
/// oracle chain was `setparams=colorspace=bt470bg,colormatrix=dst=bt709`.
#[test]
fn oracle_cm_setparams() {
    let mut flt = ColorMatrixFilter::parse("dst=bt709").expect("parse");
    flt.set_input_colorspace(5); // AVCOL_SPC_BT470BG
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_YUV420P;
    link.time_base = AVRational::new(1, 1);
    flt.configure(&link).expect("configure");
    let mut out = Vec::new();
    for (i, mut f) in frames_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p())
        .into_iter()
        .enumerate()
    {
        f.pts = i as i64;
        f.time_base = AVRational::new(1, 1);
        let o = flt.filter_frame(&link, f).expect("filter_frame");
        out.extend_from_slice(&frame_to_raw(&o));
    }
    assert_eq!(out, cm_setparams());
    assert_eq!(flt.out_colorspace(), AVCOL_SPC_BT709);
}

#[test]
fn colormatrix_requires_src_and_dst() {
    assert!(ColorMatrixFilter::parse("").is_err());
    assert!(ColorMatrixFilter::parse("bt601").is_err());
    assert!(ColorMatrixFilter::parse("bt601:bt601").is_err());
    assert!(ColorMatrixFilter::parse("bt601:bt709").is_ok());
}

// ---------------------------------------------------------------- deband

#[test]
fn oracle_db_default() {
    assert_eq!(
        run_video("deband", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        db_default()
    );
}

#[test]
fn oracle_db_thr() {
    assert_eq!(
        run_video(
            "deband=1thr=0.05:2thr=0.1:3thr=0.03:4thr=0.2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_thr()
    );
}

#[test]
fn oracle_db_range32() {
    assert_eq!(
        run_video("deband=range=32", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        db_range32()
    );
}

#[test]
fn oracle_db_range_neg() {
    // negative range: distance is -range for every pixel
    assert_eq!(
        run_video(
            "deband=range=-20",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_range_neg()
    );
}

#[test]
fn oracle_db_dir1() {
    assert_eq!(
        run_video(
            "deband=direction=1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_dir1()
    );
}

#[test]
fn oracle_db_dir_neg() {
    // negative direction: angle is -direction, only the distance is random
    assert_eq!(
        run_video(
            "deband=direction=-1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_dir_neg()
    );
}

#[test]
fn oracle_db_blur0() {
    assert_eq!(
        run_video("deband=blur=0", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        db_blur0()
    );
}

#[test]
fn oracle_db_alias() {
    // r/d/b aliases
    assert_eq!(
        run_video(
            "deband=r=8:d=0.5:b=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_alias()
    );
}

#[test]
fn oracle_db_mix() {
    assert_eq!(
        run_video(
            "deband=1thr=0.2:range=5:direction=-0.5:blur=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        db_mix()
    );
}

#[test]
fn oracle_db_coupling_gbrp() {
    assert_eq!(
        run_video("deband=coupling=1", AV_PIX_FMT_GBRP, 64, 48, &in_gbrp()),
        db_coupling_gbrp()
    );
}

#[test]
fn oracle_db_coupling_yuva444p() {
    assert_eq!(
        run_video(
            "deband=coupling=1:1thr=0.1:4thr=0.3",
            AV_PIX_FMT_YUVA444P,
            64,
            48,
            &in_yuva444p()
        ),
        db_coupling_yuva444p()
    );
}

#[test]
fn oracle_db_gray() {
    assert_eq!(
        run_video("deband", AV_PIX_FMT_GRAY8, 64, 48, &in_gray()),
        db_gray()
    );
}

#[test]
fn oracle_db_yuva420p() {
    assert_eq!(
        run_video(
            "deband=2thr=0.1:4thr=0.05",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        db_yuva420p()
    );
}

// -------------------------------------------------------------- bilateral

#[test]
fn oracle_bl_default() {
    assert_eq!(
        run_video("bilateral", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        bl_default()
    );
}

#[test]
fn oracle_bl_2_01() {
    assert_eq!(
        run_video(
            "bilateral=sigmaS=2:sigmaR=0.1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        bl_2_01()
    );
}

#[test]
fn oracle_bl_all() {
    assert_eq!(
        run_video(
            "bilateral=sigmaS=0.5:sigmaR=0.05:planes=15",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        bl_all()
    );
}

#[test]
fn oracle_bl_chroma() {
    assert_eq!(
        run_video(
            "bilateral=planes=6",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        bl_chroma()
    );
}

#[test]
fn oracle_bl_none() {
    assert_eq!(
        run_video(
            "bilateral=planes=0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        bl_none()
    );
    assert_eq!(bl_none(), in_yuv420p());
}

#[test]
fn oracle_bl_gbrp() {
    assert_eq!(
        run_video(
            "bilateral=sigmaS=1:sigmaR=0.2:planes=7",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        bl_gbrp()
    );
}

#[test]
fn oracle_bl_gray() {
    assert_eq!(
        run_video("bilateral", AV_PIX_FMT_GRAY8, 64, 48, &in_gray()),
        bl_gray()
    );
}

#[test]
fn oracle_bl_yuva() {
    assert_eq!(
        run_video(
            "bilateral=sigmaS=3:planes=15",
            AV_PIX_FMT_YUVA420P,
            64,
            48,
            &in_yuva420p()
        ),
        bl_yuva()
    );
}

// ------------------------------------------------------------- chromashift

#[test]
fn oracle_cs_h() {
    assert_eq!(
        run_video(
            "chromashift=cbh=2:crh=-1",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cs_h()
    );
}

#[test]
fn oracle_cs_v() {
    assert_eq!(
        run_video(
            "chromashift=cbv=3:crv=-2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cs_v()
    );
}

#[test]
fn oracle_cs_wrap_h() {
    assert_eq!(
        run_video(
            "chromashift=edge=wrap:cbh=5:crh=3",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cs_wrap_h()
    );
}

#[test]
fn oracle_cs_wrap_v() {
    assert_eq!(
        run_video(
            "chromashift=edge=wrap:cbv=-1:crv=2",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cs_wrap_v()
    );
}

#[test]
fn oracle_cs_default() {
    assert_eq!(
        run_video("chromashift", AV_PIX_FMT_YUV420P, 64, 48, &in_yuv420p()),
        cs_default()
    );
    // zero shifts: plane 0/1/2 all copied
    assert_eq!(cs_default(), in_yuv420p());
}

#[test]
fn oracle_cs_pos() {
    // positional: cbh cbv crh crv edge
    assert_eq!(
        run_video(
            "chromashift=2:-1:1:0",
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &in_yuv420p()
        ),
        cs_pos()
    );
}

#[test]
fn oracle_cs_444() {
    assert_eq!(
        run_video(
            "chromashift=cbh=1:crv=2",
            AV_PIX_FMT_YUV444P,
            64,
            48,
            &in_yuv444p()
        ),
        cs_444()
    );
}

#[test]
fn oracle_rs_gbrp() {
    assert_eq!(
        run_video(
            "rgbashift=rh=2:gv=-1:bh=1",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        rs_gbrp()
    );
}

#[test]
fn oracle_rs_wrap_gbrp() {
    assert_eq!(
        run_video(
            "rgbashift=edge=wrap:rh=-3:rv=2:gh=1:gv=-2:bh=4:bv=1",
            AV_PIX_FMT_GBRP,
            64,
            48,
            &in_gbrp()
        ),
        rs_wrap_gbrp()
    );
}

#[test]
fn oracle_rs_wrap_gbrap_alpha() {
    // alpha plane in the wrap path (the C uses x for the vertical shift)
    assert_eq!(
        run_video(
            "rgbashift=edge=wrap:ah=2:av=1:rh=1",
            AV_PIX_FMT_GBRAP,
            64,
            48,
            &in_gbrap()
        ),
        rs_wrap_gbrap()
    );
}

// ------------------------------------------------------------ negotiation

#[test]
fn format_negotiation_rejects_unlisted() {
    let mut flt = create_filter("deband").unwrap();
    let mut link = Link::new(MEDIA_VIDEO);
    link.w = 64;
    link.h = 48;
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());

    // coupling only accepts formats without chroma subsampling
    let mut flt = create_filter("deband=coupling=1").unwrap();
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_GBRP;
    assert!(flt.configure(&link).is_ok());

    // 16-bit formats are listed upstream but not ported
    let mut flt = create_filter("deband").unwrap();
    link.format = AV_PIX_FMT_YUV420P10LE;
    assert!(flt.configure(&link).is_err());

    let mut flt = create_filter("bilateral").unwrap();
    link.format = AV_PIX_FMT_RGB24;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P10LE;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());

    let mut flt = create_filter("chromashift").unwrap();
    link.format = AV_PIX_FMT_GBRP;
    assert!(flt.configure(&link).is_err());
    let mut flt = create_filter("rgbashift").unwrap();
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_GBRP;
    assert!(flt.configure(&link).is_ok());

    let mut flt = create_filter("colormatrix=bt601:bt709").unwrap();
    link.format = AV_PIX_FMT_GBRP;
    assert!(flt.configure(&link).is_err());
    link.format = AV_PIX_FMT_YUV420P;
    assert!(flt.configure(&link).is_ok());

    let mut flt = create_filter("convolution").unwrap();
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
            "convolution",
            &[
                "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p",
                "yuva420p", "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p",
                "gbrp", "gbrap", "gray",
            ],
        ),
        (
            "deband",
            &[
                "gray", "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p",
                "yuvj444p", "yuvj422p", "yuvj420p", "yuvj411p", "yuvj440p", "yuva420p", "yuva422p",
                "yuva444p", "gbrp", "gbrap",
            ],
        ),
        (
            "bilateral",
            &[
                "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p",
                "yuva420p", "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p",
                "gbrp", "gbrap", "gray",
            ],
        ),
        (
            "chromashift",
            &[
                "yuva444p", "yuva422p", "yuva420p", "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p",
                "yuvj411p", "yuv444p", "yuv440p", "yuv422p", "yuv420p", "yuv411p", "yuv410p",
            ],
        ),
        ("rgbashift", &["gbrp", "gbrap"]),
        (
            "colormatrix=bt601:bt709",
            &["yuv444p", "yuv422p", "yuv420p", "uyvy422"],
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

    // coupling restricts deband to formats without chroma subsampling
    for name in ["yuv444p", "yuvj444p", "yuva444p", "gbrp", "gbrap"] {
        let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
        let mut flt = create_filter("deband=coupling=1").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 64;
        link.h = 48;
        link.format = fmt;
        assert!(flt.configure(&link).is_ok(), "coupling {name}");
    }

    // 9..16-bit instantiations are not ported: reject the listed formats
    for spec in ["convolution", "deband", "bilateral", "chromashift"] {
        for name in ["yuv420p10le", "yuv444p16le", "gray16le"] {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            let mut flt = create_filter(spec).unwrap();
            let mut link = Link::new(MEDIA_VIDEO);
            link.w = 64;
            link.h = 48;
            link.format = fmt;
            assert!(flt.configure(&link).is_err(), "{spec} {name}");
        }
    }
}

#[test]
fn create_filter_names() {
    for spec in [
        "convolution",
        "prewitt",
        "sobel",
        "roberts",
        "kirsch",
        "scharr",
        "colormatrix=bt601:bt709",
        "deband",
        "bilateral",
        "chromashift",
        "rgbashift",
    ] {
        let f = create_filter(spec).unwrap_or_else(|_| panic!("{spec}"));
        assert!(!f.name().is_empty());
    }
    assert!(create_filter("nope").is_err());
    assert!(create_filter("deband=bogus=1").is_err());
}
