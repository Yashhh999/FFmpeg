//! Oracle differential for the filters30 filters (fieldorder, framestep,
//! lagfun, maskfun, removegrain).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w86_filters30` from pinned
//! rawvideo inputs at 32x24 (the h <= 2 fieldorder input is 32x2), rate 1,
//! every run with `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough`
//! and `-f rawvideo`. `-cpuflags 0` disables the x86 SIMD paths so the
//! scalar C reference is what the port is compared against;
//! `-filter_threads 1` forces a single slice job; `-fps_mode passthrough`
//! keeps timestamps.
//!
//! Every case is a byte-exact comparison of the full rawvideo output stream.
//! The oracle runs were one rawvideo input with `-vf "<chain>"`:
//!
//! * `fieldorder`: `setfield=bff,fieldorder`, `setfield=tff,fieldorder=bff`,
//!   ... (the Rust test sets the same interlaced/tff frame flags the
//!   `setfield` oracle prefix sets).
//! * `framestep`: `framestep`, `framestep=2`, ... on a 6-frame input.
//! * `lagfun`: `lagfun`, `lagfun=decay=...:planes=...`.
//! * `maskfun`: `maskfun`, `maskfun=low=...:high=...:sum=...`.
//! * `removegrain`: `removegrain=m0=...` for every mode 1..24 and the
//!   multi-plane cases.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=1 -frames:v N -pix_fmt F -f rawvideo`.

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::run_stream;
use rustmpeg_filter::filters30::{
    FieldOrderFilter, FrameStepFilter, LagfunFilter, MaskfunFilter, RemoveGrainFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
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
fixture!(in_yuv420p, "f30_in_yuv420p.hex");
fixture!(in_yuv420p_6f, "f30_in_yuv420p_6f.hex");
fixture!(in_yuv444p, "f30_in_yuv444p.hex");
fixture!(in_yuv422p, "f30_in_yuv422p.hex");
fixture!(in_yuv411p, "f30_in_yuv411p.hex");
fixture!(in_rgb24, "f30_in_rgb24.hex");
fixture!(in_rgb24_h2, "f30_in_rgb24_h2.hex");
fixture!(in_gbrp, "f30_in_gbrp.hex");
fixture!(in_gray, "f30_in_gray.hex");
fixture!(in_yuva444p, "f30_in_yuva444p.hex");
fixture!(in_yuva420p, "f30_in_yuva420p.hex");
fixture!(in_yuv410p, "f30_in_yuv410p.hex");
fixture!(in_yuvj420p, "f30_in_yuvj420p.hex");
fixture!(in_yuv440p, "f30_in_yuv440p.hex");

// fieldorder
fixture!(
    fieldorder_default_bff_in_yuv444p,
    "f30_fieldorder_default_bff_in_yuv444p.hex"
);
fixture!(
    fieldorder_default_tff_in_yuv444p,
    "f30_fieldorder_default_tff_in_yuv444p.hex"
);
fixture!(
    fieldorder_bff_bff_in_yuv444p,
    "f30_fieldorder_bff_bff_in_yuv444p.hex"
);
fixture!(
    fieldorder_bff_tff_in_yuv444p,
    "f30_fieldorder_bff_tff_in_yuv444p.hex"
);
fixture!(
    fieldorder_tff_tff_in_yuv444p,
    "f30_fieldorder_tff_tff_in_yuv444p.hex"
);
fixture!(
    fieldorder_tff_bff_in_yuv444p,
    "f30_fieldorder_tff_bff_in_yuv444p.hex"
);
fixture!(fieldorder_bff_yuv422p, "f30_fieldorder_bff_yuv422p.hex");
fixture!(fieldorder_tff_yuv411p, "f30_fieldorder_tff_yuv411p.hex");
fixture!(fieldorder_bff_rgb24, "f30_fieldorder_bff_rgb24.hex");
fixture!(fieldorder_tff_rgb24, "f30_fieldorder_tff_rgb24.hex");
fixture!(fieldorder_bff_gbrp, "f30_fieldorder_bff_gbrp.hex");
fixture!(fieldorder_bff_gray, "f30_fieldorder_bff_gray.hex");
fixture!(fieldorder_bff_yuva444p, "f30_fieldorder_bff_yuva444p.hex");
fixture!(fieldorder_bff_rgb24_h2, "f30_fieldorder_bff_rgb24_h2.hex");
fixture!(fieldorder_tff_rgb24_h2, "f30_fieldorder_tff_rgb24_h2.hex");
fixture!(
    fieldorder_progressive_yuv444p,
    "f30_fieldorder_progressive_yuv444p.hex"
);

// framestep
fixture!(framestep_default_yuv420p, "f30_framestep_default_yuv420p.hex");
fixture!(framestep_2_yuv420p, "f30_framestep_2_yuv420p.hex");
fixture!(framestep_3_yuv420p, "f30_framestep_3_yuv420p.hex");
fixture!(framestep_5_yuv420p, "f30_framestep_5_yuv420p.hex");
fixture!(framestep_10_yuv420p, "f30_framestep_10_yuv420p.hex");
fixture!(framestep_2_rgb24, "f30_framestep_2_rgb24.hex");

// lagfun
fixture!(lagfun_default_yuv420p, "f30_lagfun_default_yuv420p.hex");
fixture!(lagfun_decay05_yuv420p, "f30_lagfun_decay05_yuv420p.hex");
fixture!(lagfun_decay0_yuv420p, "f30_lagfun_decay0_yuv420p.hex");
fixture!(lagfun_decay1_yuv420p, "f30_lagfun_decay1_yuv420p.hex");
fixture!(lagfun_planes1_yuv420p, "f30_lagfun_planes1_yuv420p.hex");
fixture!(lagfun_planes2_yuv420p, "f30_lagfun_planes2_yuv420p.hex");
fixture!(lagfun_planes4_yuv420p, "f30_lagfun_planes4_yuv420p.hex");
fixture!(lagfun_planes0_yuv420p, "f30_lagfun_planes0_yuv420p.hex");
fixture!(lagfun_default_gray, "f30_lagfun_default_gray.hex");
fixture!(lagfun_default_gbrp, "f30_lagfun_default_gbrp.hex");
fixture!(lagfun_default_yuv444p, "f30_lagfun_default_yuv444p.hex");
fixture!(lagfun_default_yuv410p, "f30_lagfun_default_yuv410p.hex");
fixture!(lagfun_default_yuvj420p, "f30_lagfun_default_yuvj420p.hex");
fixture!(lagfun_default_yuv440p, "f30_lagfun_default_yuv440p.hex");
fixture!(lagfun_pos_yuv420p, "f30_lagfun_pos_yuv420p.hex");

// maskfun
fixture!(maskfun_default_yuv420p, "f30_maskfun_default_yuv420p.hex");
fixture!(maskfun_sum65535_yuv420p, "f30_maskfun_sum65535_yuv420p.hex");
fixture!(
    maskfun_low50_high100_yuv420p,
    "f30_maskfun_low50_high100_yuv420p.hex"
);
fixture!(maskfun_planes1_yuv420p, "f30_maskfun_planes1_yuv420p.hex");
fixture!(maskfun_fill200_yuv420p, "f30_maskfun_fill200_yuv420p.hex");
fixture!(maskfun_fill300_yuv420p, "f30_maskfun_fill300_yuv420p.hex");
fixture!(maskfun_sum65535_yuv444p, "f30_maskfun_sum65535_yuv444p.hex");
fixture!(maskfun_sum65535_gbrp, "f30_maskfun_sum65535_gbrp.hex");
fixture!(maskfun_sum65535_gray, "f30_maskfun_sum65535_gray.hex");
fixture!(maskfun_planes8_yuva420p, "f30_maskfun_planes8_yuva420p.hex");
fixture!(maskfun_sum65535_yuv410p, "f30_maskfun_sum65535_yuv410p.hex");
fixture!(maskfun_low0_high0_yuv420p, "f30_maskfun_low0_high0_yuv420p.hex");

// removegrain
fixture!(removegrain_m1_yuv420p, "f30_removegrain_m1_yuv420p.hex");
fixture!(removegrain_m2_yuv420p, "f30_removegrain_m2_yuv420p.hex");
fixture!(removegrain_m3_yuv420p, "f30_removegrain_m3_yuv420p.hex");
fixture!(removegrain_m4_yuv420p, "f30_removegrain_m4_yuv420p.hex");
fixture!(removegrain_m5_yuv420p, "f30_removegrain_m5_yuv420p.hex");
fixture!(removegrain_m6_yuv420p, "f30_removegrain_m6_yuv420p.hex");
fixture!(removegrain_m7_yuv420p, "f30_removegrain_m7_yuv420p.hex");
fixture!(removegrain_m8_yuv420p, "f30_removegrain_m8_yuv420p.hex");
fixture!(removegrain_m9_yuv420p, "f30_removegrain_m9_yuv420p.hex");
fixture!(removegrain_m10_yuv420p, "f30_removegrain_m10_yuv420p.hex");
fixture!(removegrain_m11_yuv420p, "f30_removegrain_m11_yuv420p.hex");
fixture!(removegrain_m12_yuv420p, "f30_removegrain_m12_yuv420p.hex");
fixture!(removegrain_m13_yuv420p, "f30_removegrain_m13_yuv420p.hex");
fixture!(removegrain_m14_yuv420p, "f30_removegrain_m14_yuv420p.hex");
fixture!(removegrain_m15_yuv420p, "f30_removegrain_m15_yuv420p.hex");
fixture!(removegrain_m16_yuv420p, "f30_removegrain_m16_yuv420p.hex");
fixture!(removegrain_m17_yuv420p, "f30_removegrain_m17_yuv420p.hex");
fixture!(removegrain_m18_yuv420p, "f30_removegrain_m18_yuv420p.hex");
fixture!(removegrain_m19_yuv420p, "f30_removegrain_m19_yuv420p.hex");
fixture!(removegrain_m20_yuv420p, "f30_removegrain_m20_yuv420p.hex");
fixture!(removegrain_m21_yuv420p, "f30_removegrain_m21_yuv420p.hex");
fixture!(removegrain_m22_yuv420p, "f30_removegrain_m22_yuv420p.hex");
fixture!(removegrain_m23_yuv420p, "f30_removegrain_m23_yuv420p.hex");
fixture!(removegrain_m24_yuv420p, "f30_removegrain_m24_yuv420p.hex");
fixture!(removegrain_mix_yuv444p, "f30_removegrain_mix_yuv444p.hex");
fixture!(removegrain_skip_yuv444p, "f30_removegrain_skip_yuv444p.hex");
fixture!(removegrain_m22_gbrp, "f30_removegrain_m22_gbrp.hex");
fixture!(removegrain_m6_gray, "f30_removegrain_m6_gray.hex");
fixture!(removegrain_m9_yuv410p, "f30_removegrain_m9_yuv410p.hex");
fixture!(removegrain_m24m1_yuva420p, "f30_removegrain_m24m1_yuva420p.hex");
fixture!(
    removegrain_m171819_yuv422p,
    "f30_removegrain_m171819_yuv422p.hex"
);
fixture!(removegrain_m1_13_yuv420p, "f30_removegrain_m1_13_yuv420p.hex");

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

/// Run 1:1 filters over the whole stream, tagging every input frame with
/// `flags`.
fn run_video_flags<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
    flags: i32,
) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    flt.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for mut fr in tagged_frames(fmt, w, h, raw, &link) {
        fr.flags = flags;
        let o = flt.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
    }
    bytes
}

fn run_video<F: FilterInstance + ?Sized>(
    flt: &mut F,
    fmt: i32,
    w: i32,
    h: i32,
    raw: &[u8],
) -> Vec<u8> {
    run_video_flags(flt, fmt, w, h, raw, 0)
}

/// Run a stream filter (possibly many outputs per input) and flush at EOF.
fn run_stream_video<F: rustmpeg_filter::filters15::StreamFilter + ?Sized>(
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

// ------------------------------------------------------------------ tests

#[test]
fn option_ranges_and_defaults() {
    // fieldorder
    assert_eq!(FieldOrderFilter::parse("").expect("fieldorder").dst_tff, 1);
    assert_eq!(FieldOrderFilter::parse("bff").unwrap().dst_tff, 0);
    assert_eq!(FieldOrderFilter::parse("tff").unwrap().dst_tff, 1);
    assert_eq!(FieldOrderFilter::parse("order=0").unwrap().dst_tff, 0);
    assert!(FieldOrderFilter::parse("order=2").is_err());
    assert!(FieldOrderFilter::parse("order=-1").is_err());
    assert!(FieldOrderFilter::parse("order=foo").is_err());
    assert!(FieldOrderFilter::parse("bogus=1").is_err());

    // framestep
    assert_eq!(FrameStepFilter::parse("").expect("framestep").frame_step, 1);
    assert_eq!(FrameStepFilter::parse("3").unwrap().frame_step, 3);
    assert_eq!(FrameStepFilter::parse("step=2").unwrap().frame_step, 2);
    assert_eq!(
        FrameStepFilter::parse("step=2147483647").unwrap().frame_step,
        i32::MAX
    );
    assert!(FrameStepFilter::parse("0").is_err());
    assert!(FrameStepFilter::parse("step=-1").is_err());
    assert!(FrameStepFilter::parse("step=2147483648").is_err());
    assert!(FrameStepFilter::parse("bogus=1").is_err());

    // lagfun
    let l = LagfunFilter::parse("").expect("lagfun");
    assert_eq!((l.decay, l.planes), (0.95, 15));
    let l = LagfunFilter::parse("0.5:3").expect("lagfun pos");
    assert_eq!((l.decay, l.planes), (0.5, 3));
    assert!(LagfunFilter::parse("decay=0").is_ok());
    assert!(LagfunFilter::parse("decay=1").is_ok());
    assert!(LagfunFilter::parse("decay=1.1").is_err());
    assert!(LagfunFilter::parse("decay=-0.1").is_err());
    assert!(LagfunFilter::parse("planes=15").is_ok());
    assert!(LagfunFilter::parse("planes=16").is_err());
    assert!(LagfunFilter::parse("bogus=1").is_err());

    // maskfun
    let m = MaskfunFilter::parse("").expect("maskfun");
    assert_eq!(
        (m.low, m.high, m.planes, m.fill, m.sum),
        (10, 10, 15, 0, 10)
    );
    let m = MaskfunFilter::parse("1:2:3:4:5").expect("maskfun pos");
    assert_eq!((m.low, m.high, m.planes, m.fill, m.sum), (1, 2, 3, 4, 5));
    assert!(MaskfunFilter::parse("low=65535").is_ok());
    assert!(MaskfunFilter::parse("low=65536").is_err());
    assert!(MaskfunFilter::parse("high=-1").is_err());
    assert!(MaskfunFilter::parse("planes=16").is_err());
    assert!(MaskfunFilter::parse("fill=65535").is_ok());
    assert!(MaskfunFilter::parse("sum=65536").is_err());
    assert!(MaskfunFilter::parse("bogus=1").is_err());

    // removegrain
    assert_eq!(RemoveGrainFilter::parse("").expect("rg").mode, [0, 0, 0, 0]);
    assert_eq!(
        RemoveGrainFilter::parse("1:2:3:4").unwrap().mode,
        [1, 2, 3, 4]
    );
    assert_eq!(
        RemoveGrainFilter::parse("m0=24:m2=13").unwrap().mode,
        [24, 0, 13, 0]
    );
    assert!(RemoveGrainFilter::parse("m0=25").is_err());
    assert!(RemoveGrainFilter::parse("m1=-1").is_err());
    assert!(RemoveGrainFilter::parse("m4=1").is_err());
    assert!(RemoveGrainFilter::parse("bogus=1").is_err());
}

#[test]
fn configure_errors() {
    // fieldorder: vertically sub-sampled chroma is not offered upstream
    let mut f = FieldOrderFilter::parse("").expect("fieldorder");
    assert!(
        f.configure_input(&link_for(AV_PIX_FMT_YUV420P, 32, 24))
            .is_err()
    );
    let mut f = FieldOrderFilter::parse("").expect("fieldorder");
    assert!(
        f.configure_input(&link_for(AV_PIX_FMT_YUV410P, 32, 24))
            .is_err()
    );
    for fmt in [
        AV_PIX_FMT_YUV444P,
        AV_PIX_FMT_YUV422P,
        AV_PIX_FMT_YUV411P,
        AV_PIX_FMT_RGB24,
        AV_PIX_FMT_GBRP,
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_YUVA444P,
    ] {
        let mut f = FieldOrderFilter::parse("").expect("fieldorder");
        assert!(f.configure_input(&link_for(fmt, 32, 24)).is_ok(), "{fmt}");
    }

    // lagfun: explicit format list + 8-bit only
    let mut l = LagfunFilter::parse("").expect("lagfun");
    assert!(
        l.configure_output(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut l = LagfunFilter::parse("").expect("lagfun");
    assert!(
        l.configure_output(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    for fmt in [
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_GBRP,
        AV_PIX_FMT_YUV410P,
        AV_PIX_FMT_YUVJ420P,
    ] {
        let mut l = LagfunFilter::parse("").expect("lagfun");
        assert!(l.configure_output(&link_for(fmt, 32, 24)).is_ok(), "{fmt}");
    }

    // maskfun: explicit format list + 8-bit only
    let mut m = MaskfunFilter::parse("").expect("maskfun");
    assert!(
        m.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    let mut m = MaskfunFilter::parse("").expect("maskfun");
    assert!(
        m.configure_input(&link_for(AV_PIX_FMT_YUV420P10LE, 32, 24))
            .is_err()
    );
    for fmt in [
        AV_PIX_FMT_YUV420P,
        AV_PIX_FMT_GRAY8,
        AV_PIX_FMT_GBRP,
        AV_PIX_FMT_YUVA420P,
        AV_PIX_FMT_YUV410P,
    ] {
        let mut m = MaskfunFilter::parse("").expect("maskfun");
        assert!(m.configure_input(&link_for(fmt, 32, 24)).is_ok(), "{fmt}");
    }

    // removegrain: 8-bit list only
    let mut r = RemoveGrainFilter::parse("").expect("rg");
    assert!(
        r.configure_input(&link_for(AV_PIX_FMT_RGB24, 32, 24))
            .is_err()
    );
    for fmt in [AV_PIX_FMT_YUV420P, AV_PIX_FMT_GRAY8, AV_PIX_FMT_GBRAP, AV_PIX_FMT_YUV410P] {
        let mut r = RemoveGrainFilter::parse("").expect("rg");
        assert!(r.configure_input(&link_for(fmt, 32, 24)).is_ok(), "{fmt}");
    }
}

#[test]
fn accepted_pixel_formats() {
    use rustmpeg_filter::filters30::{
        LAGFUN_FORMATS8, MASKFUN_FORMATS8, REMOVEGRAIN_FORMATS8,
    };
    // Every descriptor in the crate's table: the configure-time decision must
    // match the upstream list/predicate (8-bit path only for lagfun/maskfun).
    for fmt in 0..AV_PIX_FMT_NB {
        let Some(d) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let mut fo = FieldOrderFilter::parse("").expect("fieldorder");
        let want_fo = d.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE)
            == 0
            && d.flags & AV_PIX_FMT_FLAG_BITSTREAM == 0
            && d.nb_components > 0
            && d.log2_chroma_h == 0;
        assert_eq!(
            fo.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_fo,
            "fieldorder {}",
            d.name
        );

        let mut lf = LagfunFilter::parse("").expect("lagfun");
        let want_lf =
            LAGFUN_FORMATS8.contains(&d.name) && d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;
        assert_eq!(
            lf.configure_output(&link_for(fmt, 32, 24)).is_ok(),
            want_lf,
            "lagfun {}",
            d.name
        );

        let mut mf = MaskfunFilter::parse("").expect("maskfun");
        let want_mf =
            MASKFUN_FORMATS8.contains(&d.name) && d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0;
        assert_eq!(
            mf.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_mf,
            "maskfun {}",
            d.name
        );

        let mut rg = RemoveGrainFilter::parse("").expect("rg");
        let want_rg = REMOVEGRAIN_FORMATS8.contains(&d.name);
        assert_eq!(
            rg.configure_input(&link_for(fmt, 32, 24)).is_ok(),
            want_rg,
            "removegrain {}",
            d.name
        );
    }
    let fmts = FieldOrderFilter::supported_formats();
    assert!(fmts.contains(&AV_PIX_FMT_YUV444P));
    assert!(fmts.contains(&AV_PIX_FMT_YUV422P));
    assert!(!fmts.contains(&AV_PIX_FMT_YUV420P));
    assert!(!fmts.contains(&AV_PIX_FMT_PAL8));
}

#[test]
fn oracle_fieldorder() {
    for (args, fmt, w, h, input, want, flags) in [
        (
            "",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_default_bff_in_yuv444p(),
            frame_flag::INTERLACED,
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_default_tff_in_yuv444p(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "bff",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_bff_bff_in_yuv444p(),
            frame_flag::INTERLACED,
        ),
        (
            "bff",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_bff_tff_in_yuv444p(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "tff",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_tff_tff_in_yuv444p(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "tff",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_tff_bff_in_yuv444p(),
            frame_flag::INTERLACED,
        ),
        (
            "bff",
            AV_PIX_FMT_YUV422P,
            32,
            24,
            in_yuv422p(),
            fieldorder_bff_yuv422p(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "",
            AV_PIX_FMT_YUV411P,
            32,
            24,
            in_yuv411p(),
            fieldorder_tff_yuv411p(),
            frame_flag::INTERLACED,
        ),
        (
            "bff",
            AV_PIX_FMT_RGB24,
            32,
            24,
            in_rgb24(),
            fieldorder_bff_rgb24(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "tff",
            AV_PIX_FMT_RGB24,
            32,
            24,
            in_rgb24(),
            fieldorder_tff_rgb24(),
            frame_flag::INTERLACED,
        ),
        (
            "bff",
            AV_PIX_FMT_GBRP,
            32,
            24,
            in_gbrp(),
            fieldorder_bff_gbrp(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "bff",
            AV_PIX_FMT_GRAY8,
            32,
            24,
            in_gray(),
            fieldorder_bff_gray(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "bff",
            AV_PIX_FMT_YUVA444P,
            32,
            24,
            in_yuva444p(),
            fieldorder_bff_yuva444p(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "bff",
            AV_PIX_FMT_RGB24,
            32,
            2,
            in_rgb24_h2(),
            fieldorder_bff_rgb24_h2(),
            frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST,
        ),
        (
            "tff",
            AV_PIX_FMT_RGB24,
            32,
            2,
            in_rgb24_h2(),
            fieldorder_tff_rgb24_h2(),
            frame_flag::INTERLACED,
        ),
        (
            "",
            AV_PIX_FMT_YUV444P,
            32,
            24,
            in_yuv444p(),
            fieldorder_progressive_yuv444p(),
            0,
        ),
    ] {
        let mut f = FieldOrderFilter::parse(args).expect("parse");
        let got = run_video_flags(&mut *f, fmt, w, h, &input, flags);
        assert_bytes_eq(&format!("fieldorder {args} {fmt}"), &got, &want);
    }
}

#[test]
fn fieldorder_nonwritable_path() {
    // Sharing the plane buffers makes av_frame_is_writable false: the C then
    // allocates a new output frame and reads from the input frame. The tff
    // direction is used because it is the one where the C's in-place pass
    // (the CLI oracle) and the out-of-place pass are identical: the bottom
    // direction reads a row that the in-place pass has already shifted, so
    // its last line differs by construction (an upstream aliasing artifact,
    // not a port deviation).
    let fmt = AV_PIX_FMT_YUV444P;
    let link = link_for(fmt, 32, 24);
    let mut f = FieldOrderFilter::parse("tff").expect("parse");
    f.configure(&link).expect("configure");
    let mut bytes = Vec::new();
    for mut fr in tagged_frames(fmt, 32, 24, &in_yuv444p(), &link) {
        fr.flags = frame_flag::INTERLACED | frame_flag::TOP_FIELD_FIRST;
        let keep = fr.clone();
        assert!(!fr.is_writable());
        let o = f.filter_frame(&link, fr).expect("filter_frame");
        bytes.extend_from_slice(&frame_to_raw(&o));
        drop(keep);
    }
    assert_bytes_eq(
        "fieldorder non-writable",
        &bytes,
        &fieldorder_tff_tff_in_yuv444p(),
    );
}

#[test]
fn oracle_framestep() {
    for (args, input, want) in [
        ("", in_yuv420p_6f(), framestep_default_yuv420p()),
        ("2", in_yuv420p_6f(), framestep_2_yuv420p()),
        ("3", in_yuv420p_6f(), framestep_3_yuv420p()),
        ("5", in_yuv420p_6f(), framestep_5_yuv420p()),
        ("10", in_yuv420p_6f(), framestep_10_yuv420p()),
    ] {
        let mut f = FrameStepFilter::parse(args).expect("parse");
        let got = run_stream_video(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &input);
        assert_bytes_eq(&format!("framestep {args}"), &got, &want);
    }
    let mut f = FrameStepFilter::parse("2").expect("parse");
    let got = run_stream_video(&mut *f, AV_PIX_FMT_RGB24, 32, 24, &in_rgb24());
    assert_bytes_eq("framestep 2 rgb24", &got, &framestep_2_rgb24());
}

#[test]
fn oracle_lagfun() {
    for (args, fmt, input, want) in [
        ("", AV_PIX_FMT_YUV420P, in_yuv420p(), lagfun_default_yuv420p()),
        (
            "decay=0.5",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_decay05_yuv420p(),
        ),
        (
            "decay=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_decay0_yuv420p(),
        ),
        (
            "decay=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_decay1_yuv420p(),
        ),
        (
            "planes=1",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_planes1_yuv420p(),
        ),
        (
            "planes=2",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_planes2_yuv420p(),
        ),
        (
            "planes=4",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_planes4_yuv420p(),
        ),
        (
            "planes=0",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            lagfun_planes0_yuv420p(),
        ),
        ("", AV_PIX_FMT_GRAY8, in_gray(), lagfun_default_gray()),
        ("", AV_PIX_FMT_GBRP, in_gbrp(), lagfun_default_gbrp()),
        ("", AV_PIX_FMT_YUV444P, in_yuv444p(), lagfun_default_yuv444p()),
        ("", AV_PIX_FMT_YUV410P, in_yuv410p(), lagfun_default_yuv410p()),
        ("", AV_PIX_FMT_YUVJ420P, in_yuvj420p(), lagfun_default_yuvj420p()),
        ("", AV_PIX_FMT_YUV440P, in_yuv440p(), lagfun_default_yuv440p()),
        ("0.25:1", AV_PIX_FMT_YUV420P, in_yuv420p(), lagfun_pos_yuv420p()),
    ] {
        let mut f = LagfunFilter::parse(args).expect("parse");
        let got = run_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(&format!("lagfun {args} {fmt}"), &got, &want);
    }
}

#[test]
fn oracle_maskfun() {
    for (args, fmt, input, want) in [
        (
            "",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_default_yuv420p(),
        ),
        (
            "sum=65535",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_sum65535_yuv420p(),
        ),
        (
            "low=50:high=100:sum=65535",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_low50_high100_yuv420p(),
        ),
        (
            "planes=1:sum=65535",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_planes1_yuv420p(),
        ),
        (
            "fill=200",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_fill200_yuv420p(),
        ),
        (
            "fill=300",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_fill300_yuv420p(),
        ),
        (
            "sum=65535",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            maskfun_sum65535_yuv444p(),
        ),
        (
            "sum=65535",
            AV_PIX_FMT_GBRP,
            in_gbrp(),
            maskfun_sum65535_gbrp(),
        ),
        (
            "sum=65535",
            AV_PIX_FMT_GRAY8,
            in_gray(),
            maskfun_sum65535_gray(),
        ),
        (
            "sum=65535:planes=8",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            maskfun_planes8_yuva420p(),
        ),
        (
            "sum=65535",
            AV_PIX_FMT_YUV410P,
            in_yuv410p(),
            maskfun_sum65535_yuv410p(),
        ),
        (
            "low=0:high=0:sum=65535",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            maskfun_low0_high0_yuv420p(),
        ),
    ] {
        let mut f = MaskfunFilter::parse(args).expect("parse");
        let got = run_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(&format!("maskfun {args} {fmt}"), &got, &want);
    }
}

#[test]
fn oracle_removegrain() {
    for (args, fmt, input, want) in [
        ("m0=1", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m1_yuv420p()),
        ("m0=2", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m2_yuv420p()),
        ("m0=3", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m3_yuv420p()),
        ("m0=4", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m4_yuv420p()),
        ("m0=5", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m5_yuv420p()),
        ("m0=6", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m6_yuv420p()),
        ("m0=7", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m7_yuv420p()),
        ("m0=8", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m8_yuv420p()),
        ("m0=9", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m9_yuv420p()),
        ("m0=10", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m10_yuv420p()),
        ("m0=11", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m11_yuv420p()),
        ("m0=12", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m12_yuv420p()),
        ("m0=13", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m13_yuv420p()),
        ("m0=14", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m14_yuv420p()),
        ("m0=15", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m15_yuv420p()),
        ("m0=16", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m16_yuv420p()),
        ("m0=17", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m17_yuv420p()),
        ("m0=18", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m18_yuv420p()),
        ("m0=19", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m19_yuv420p()),
        ("m0=20", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m20_yuv420p()),
        ("m0=21", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m21_yuv420p()),
        ("m0=22", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m22_yuv420p()),
        ("m0=23", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m23_yuv420p()),
        ("m0=24", AV_PIX_FMT_YUV420P, in_yuv420p(), removegrain_m24_yuv420p()),
        (
            "m0=1:m1=5:m2=13",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            removegrain_mix_yuv444p(),
        ),
        (
            "m0=14:m1=15:m2=16",
            AV_PIX_FMT_YUV444P,
            in_yuv444p(),
            removegrain_skip_yuv444p(),
        ),
        ("m0=22", AV_PIX_FMT_GBRP, in_gbrp(), removegrain_m22_gbrp()),
        ("m0=6", AV_PIX_FMT_GRAY8, in_gray(), removegrain_m6_gray()),
        ("m0=9", AV_PIX_FMT_YUV410P, in_yuv410p(), removegrain_m9_yuv410p()),
        (
            "m0=24:m3=1",
            AV_PIX_FMT_YUVA420P,
            in_yuva420p(),
            removegrain_m24m1_yuva420p(),
        ),
        (
            "m0=17:m1=18:m2=19",
            AV_PIX_FMT_YUV422P,
            in_yuv422p(),
            removegrain_m171819_yuv422p(),
        ),
        (
            "m1=13",
            AV_PIX_FMT_YUV420P,
            in_yuv420p(),
            removegrain_m1_13_yuv420p(),
        ),
    ] {
        let mut f = RemoveGrainFilter::parse(args).expect("parse");
        let got = run_video(&mut *f, fmt, 32, 24, &input);
        assert_bytes_eq(&format!("removegrain {args} {fmt}"), &got, &want);
    }
}
