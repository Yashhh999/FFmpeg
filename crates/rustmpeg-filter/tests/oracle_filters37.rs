//! Oracle differential for the filters37 filters (nlmeans, framerate, bwdif,
//! qp, ccrepack).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w93_filters37` from pinned
//! rawvideo inputs at 32x24 (rate 5, 8 frames), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! `-vf` chain. `-cpuflags 0` disables the x86 SIMD paths so the scalar C
//! reference is what the port is compared against; `-filter_threads 1`
//! forces a single slice job; `-fps_mode passthrough` keeps timestamps.
//!
//! Pixel-filter cases compare the full rawvideo output stream byte-exactly.
//! Metadata-only cases (qp side data printed by showinfo, ccrepack's A53 CC
//! side data) are compared value by value.
//!
//! Inputs were produced by `ffmpeg -f lavfi -i
//! testsrc2=size=32x24:rate=5 -frames:v 8 -pix_fmt F -f rawvideo`.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters15::StreamFilter;
use rustmpeg_filter::filters37::{
    BwdifFilter, CCFifo, CcRepackFilter, FramerateFilter, NLMeansFilter, QpFilter,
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

// inputs (testsrc2)
fixture!(in_yuv420p_8f, "f37_in_yuv420p_8f.hex");
fixture!(in_gbrp_8f, "f37_in_gbrp_8f.hex");
fixture!(in_gray_8f, "f37_in_gray_8f.hex");

// nlmeans
fixture!(nl_s1_yuv420p, "f37_nl_s1_yuv420p.hex");
fixture!(nl_s3p5r7_yuv420p, "f37_nl_s3p5r7_yuv420p.hex");
fixture!(nl_s2_gbrp, "f37_nl_s2_gbrp.hex");
fixture!(nl_chroma_yuv420p, "f37_nl_chroma_yuv420p.hex");
fixture!(nl_gray, "f37_nl_gray.hex");

// framerate
fixture!(in_scene_8f, "f37_in_scene_8f.hex");
fixture!(fr_10, "f37_fr_10.hex");
fixture!(fr_10_full, "f37_fr_10_full.hex");
fixture!(fr_4, "f37_fr_4.hex");
fixture!(fr_10_noscd, "f37_fr_10_noscd.hex");
fixture!(fr_10_scene, "f37_fr_10_scene.hex");
fixture!(fr_7, "f37_fr_7.hex");

// bwdif
fixture!(bw_default, "f37_bw_default.hex");
fixture!(bw_sf, "f37_bw_sf.hex");
fixture!(bw_sf_tff, "f37_bw_sf_tff.hex");
fixture!(bw_sf_bff, "f37_bw_sf_bff.hex");
fixture!(bw_deint_interlaced, "f37_bw_deint_interlaced.hex");
fixture!(bw_gray_sf, "f37_bw_gray_sf.hex");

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
    link.time_base = AVRational::new(1, 5);
    link
}

/// Run a 1:1 filter over a rawvideo stream, returning the output stream.
fn run_1to1(f: &mut dyn FilterInstance, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let of = f.filter_frame(&link, fr).expect("filter_frame");
        out.extend(frame_to_raw(&of));
    }
    out
}

/// Split a concatenated rawvideo stream into frames, assigning the sequential
/// pts the rawvideo demuxer produces (0,1,2,... in the stream time base).
fn frames_from_raw_pts(fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<AVFrame> {
    let mut v = frames_from_raw(fmt, w, h, raw);
    for (i, f) in v.iter_mut().enumerate() {
        f.pts = i as i64;
        f.duration = 1;
    }
    v
}

/// Run a stateful stream filter over a rawvideo stream and concatenate.
fn run_stream<F: StreamFilter>(f: &mut F, fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<u8> {
    let link = link_for(fmt, w, h);
    f.configure(&link).expect("configure");
    let mut out = Vec::new();
    for fr in frames_from_raw_pts(fmt, w, h, raw) {
        for of in f.push_frame(&link, fr).expect("push_frame") {
            out.extend(frame_to_raw(&of));
        }
    }
    for of in f.flush(&link).expect("flush") {
        out.extend(frame_to_raw(&of));
    }
    out
}

// ================================================================== nlmeans

#[test]
fn nlmeans_default_yuv420p() {
    let mut f = NLMeansFilter::parse("").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans default", &got, &nl_s1_yuv420p());
}

#[test]
fn nlmeans_s3_p5_r7_yuv420p() {
    let mut f = NLMeansFilter::parse("s=3:p=5:r=7").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans s=3 p=5 r=7", &got, &nl_s3p5r7_yuv420p());
}

#[test]
fn nlmeans_s2_gbrp() {
    let mut f = NLMeansFilter::parse("s=2").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GBRP, 32, 24, &in_gbrp_8f());
    assert_bytes_eq("nlmeans s=2 gbrp", &got, &nl_s2_gbrp());
}

#[test]
fn nlmeans_chroma_options_yuv420p() {
    let mut f = NLMeansFilter::parse("s=1:p=3:pc=5:r=5:rc=9").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans chroma options", &got, &nl_chroma_yuv420p());
}

#[test]
fn nlmeans_gray8() {
    let mut f = NLMeansFilter::parse("s=1.5:p=3:r=5").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    assert_bytes_eq("nlmeans gray8", &got, &nl_gray());
}

#[test]
fn nlmeans_option_parsing() {
    assert!(NLMeansFilter::parse("s=0.5").is_err());
    assert!(NLMeansFilter::parse("s=31").is_err());
    assert!(NLMeansFilter::parse("p=100").is_err());
    assert!(NLMeansFilter::parse("r=-1").is_err());
    assert!(NLMeansFilter::parse("nope=1").is_err());
    let f = NLMeansFilter::parse("2:5:3:9:7").unwrap();
    assert_eq!(f.sigma, 2.0);
    assert_eq!(f.patch_size, 5);
    assert_eq!(f.patch_size_uv, 3);
    assert_eq!(f.research_size, 9);
    assert_eq!(f.research_size_uv, 7);
}

// ================================================================ framerate

#[test]
fn framerate_upsample_10() {
    let mut f = FramerateFilter::parse("fps=10").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10", &got, &fr_10());
}

#[test]
fn framerate_upsample_10_full_interp() {
    let mut f = FramerateFilter::parse("fps=10:interp_start=0:interp_end=255").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10 full", &got, &fr_10_full());
}

#[test]
fn framerate_downsample_4() {
    let mut f = FramerateFilter::parse("fps=4").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=4", &got, &fr_4());
}

#[test]
fn framerate_10_no_scd() {
    let mut f = FramerateFilter::parse("fps=10:flags=0").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=10 flags=0", &got, &fr_10_noscd());
}

#[test]
fn framerate_10_scene_change() {
    let mut f = FramerateFilter::parse("fps=10").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_scene_8f());
    assert_bytes_eq("framerate fps=10 scene", &got, &fr_10_scene());
}

#[test]
fn framerate_7() {
    let mut f = FramerateFilter::parse("fps=7").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("framerate fps=7", &got, &fr_7());
}

#[test]
fn framerate_option_parsing() {
    assert!(FramerateFilter::parse("fps=0").is_err());
    assert!(FramerateFilter::parse("interp_start=256").is_err());
    assert!(FramerateFilter::parse("scene=101").is_err());
    assert!(FramerateFilter::parse("flags=nope").is_err());
    let f = FramerateFilter::parse("30000/1001:3:200:10:scd").unwrap();
    assert_eq!(f.dest_frame_rate, AVRational::new(30000, 1001));
    assert_eq!(f.interp_start, 3);
    assert_eq!(f.interp_end, 200);
    assert_eq!(f.scene_score, 10.0);
    assert_eq!(f.flags, 1);
}

// ==================================================================== bwdif

#[test]
fn bwdif_default_send_field() {
    let mut f = BwdifFilter::parse("").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif default", &got, &bw_default());
}

#[test]
fn bwdif_send_frame() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame", &got, &bw_sf());
}

#[test]
fn bwdif_send_frame_tff() {
    let mut f = BwdifFilter::parse("mode=send_frame:parity=tff").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame tff", &got, &bw_sf_tff());
}

#[test]
fn bwdif_send_frame_bff() {
    let mut f = BwdifFilter::parse("mode=send_frame:parity=bff").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif send_frame bff", &got, &bw_sf_bff());
}

#[test]
fn bwdif_deint_interlaced_passthrough() {
    let mut f = BwdifFilter::parse("deint=interlaced").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("bwdif deint=interlaced", &got, &bw_deint_interlaced());
    assert_bytes_eq(
        "bwdif deint=interlaced equals input",
        &got,
        &in_yuv420p_8f(),
    );
}

#[test]
fn bwdif_gray_send_frame() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_GRAY8, 32, 24, &in_gray_8f());
    assert_bytes_eq("bwdif gray send_frame", &got, &bw_gray_sf());
}

#[test]
fn bwdif_option_parsing() {
    assert!(BwdifFilter::parse("mode=2").is_err());
    assert!(BwdifFilter::parse("parity=2").is_err());
    assert!(BwdifFilter::parse("deint=2").is_err());
    assert!(BwdifFilter::parse("nope=1").is_err());
    let f = BwdifFilter::parse("send_field:bff:interlaced").unwrap();
    assert_eq!(f.mode, 1);
    assert_eq!(f.parity, 1);
    assert_eq!(f.deint, 1);
}

// ====================================================================== qp

text_fixture!(qp_1, "f37_qp_1.txt.hex");
text_fixture!(qp_2, "f37_qp_2.txt.hex");
text_fixture!(qp_3, "f37_qp_3.txt.hex");
text_fixture!(qp_4, "f37_qp_4.txt.hex");
text_fixture!(qp_5, "f37_qp_5.txt.hex");
text_fixture!(qp_6, "f37_qp_6.txt.hex");
text_fixture!(qp_7, "f37_qp_7.txt.hex");
text_fixture!(qp_8, "f37_qp_8.txt.hex");

/// `vf_showinfo.c:dump_video_enc_params()` for one side data entry.
fn dump_vep(data: &[u8]) -> String {
    let rdi = |off: usize| i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
    let rdu = |off: usize| u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
    let mut s = format!("Video encoding parameters: type {}; ", rdi(24));
    let qp = rdi(28);
    if qp != 0 {
        s.push_str(&format!("qp={qp}; "));
    }
    for plane in 0..4 {
        for acdc in 0..2 {
            let d = rdi(32 + (plane * 2 + acdc) * 4);
            if d != 0 {
                s.push_str(&format!("delta_qp[{plane}][{acdc}]={d}; "));
            }
        }
    }
    let nb = rdu(0);
    if nb != 0 {
        s.push_str(&format!("{nb} blocks; "));
    }
    s
}

fn run_qp_chain(args: &[&str], fmt: i32, w: i32, h: i32, raw: &[u8]) -> Vec<String> {
    let link = link_for(fmt, w, h);
    let mut chain: Vec<QpFilter> = args
        .iter()
        .map(|a| *QpFilter::parse(a).expect("parse"))
        .collect();
    for f in chain.iter_mut() {
        f.configure(&link).expect("configure");
    }
    let mut lines = Vec::new();
    for fr in frames_from_raw(fmt, w, h, raw) {
        let mut cur = fr;
        for f in chain.iter_mut() {
            cur = f.filter_frame(&link, cur).expect("filter_frame");
        }
        for sd in &cur.side_data {
            if sd.type_ == 19 {
                lines.push(dump_vep(sd.data()));
            }
        }
    }
    lines
}

fn assert_qp(args: &[&str], want: &str) {
    let got = run_qp_chain(args, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f()).join("\n");
    assert_eq!(got, want.trim_end_matches('\n'));
}

#[test]
fn qp_const() {
    assert_qp(&["qp=3"], &qp_1());
}

#[test]
fn qp_expr_qp() {
    assert_qp(&["qp=qp*2+1"], &qp_2());
}

#[test]
fn qp_expr_xy() {
    assert_qp(&["qp=x+y"], &qp_3());
}

#[test]
fn qp_chain_xy() {
    assert_qp(&["qp=5", "qp=qp+x"], &qp_4());
}

#[test]
fn qp_chain_qp() {
    assert_qp(&["qp=5", "qp=qp+1"], &qp_5());
}

#[test]
fn qp_expr_if() {
    assert_qp(&["qp=if(gte(qp,0),qp,7)"], &qp_6());
}

#[test]
fn qp_expr_max() {
    assert_qp(&["qp=max(qp,0)"], &qp_7());
}

#[test]
fn qp_expr_x() {
    assert_qp(&["qp=x"], &qp_8());
}

#[test]
fn qp_option_parsing() {
    assert!(QpFilter::parse("nope=1").is_err());
    let f = QpFilter::parse("qp=x+y").unwrap();
    assert_eq!(f.qp_expr_str.as_deref(), Some("x+y"));
    let f = QpFilter::parse("").unwrap();
    assert!(f.qp_expr_str.is_none());
}

#[test]
fn qp_per_mb_deltas() {
    // The per-MB deltas are not printed by showinfo; verify the literal
    // expression result: delta = x + y for every 16x16 block.
    let got = run_qp_chain(&["qp=x+y"], AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_eq!(got[0], "Video encoding parameters: type 2; 4 blocks; ");
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    let mut f = QpFilter::parse("qp=x+y").unwrap();
    f.configure(&link).unwrap();
    let fr = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f()).remove(0);
    let out = f.filter_frame(&link, fr).unwrap();
    let sd = out.side_data.iter().find(|s| s.type_ == 19).unwrap();
    let data = sd.data();
    let blk = |i: usize| {
        let off = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize
            + i * u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize
            + 16;
        i32::from_le_bytes(data[off..off + 4].try_into().unwrap())
    };
    // qstride = 2, h = 2: deltas are x + y.
    for y in 0..2 {
        for x in 0..2 {
            assert_eq!(blk((y * 2 + x) as usize), x as i32 + y as i32);
        }
    }
}

// ================================================================ ccrepack

#[test]
fn ccrepack_passthrough_yuv420p() {
    // The oracle run at rate 5 is in the FIFO passthrough mode (5/1 is not a
    // rate in cc_lookup_vals): ffmpeg -vf ccrepack emits the input stream
    // unchanged (verified: same MD5 as the input rawvideo).
    let mut f = CcRepackFilter::parse("").unwrap();
    f.frame_rate = AVRational::new(5, 1);
    let raw = in_yuv420p_8f();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &raw);
    assert_bytes_eq("ccrepack passthrough", &got, &raw);
}

#[test]
fn ccfifo_lookup_and_inject() {
    let mut c = CCFifo::new(AVRational::new(30, 1));
    assert_eq!(c.expected_cc_count, 20);
    assert_eq!(c.expected_608, 2);
    assert_eq!(c.passthrough, 0);
    assert_eq!(c.getoutputsize(), 60);

    // 2x 608, one valid 708, one invalid 708.
    let data = [
        0x04, 0x11, 0x21, 0x01, 0x12, 0x22, 0x06, 0x13, 0x23, 0x03, 0x14, 0x24,
    ];
    c.extractbytes(&data, data.len());
    assert_eq!(c.cc_detected, 1);

    let mut out = [0u8; 60];
    assert_eq!(c.injectbytes(&mut out, 60), 0);
    assert_eq!(&out[0..3], &[0x04, 0x11, 0x21]);
    assert_eq!(&out[3..6], &[0x01, 0x12, 0x22]);
    assert_eq!(&out[6..9], &[0x06, 0x13, 0x23]);
    for i in 3..20 {
        assert_eq!(&out[i * 3..i * 3 + 3], &[0xfa, 0x00, 0x00]);
    }

    // Second injection: the queues are empty, everything is 708 padding.
    let mut out = [0u8; 60];
    assert_eq!(c.injectbytes(&mut out, 60), 0);
    for i in 0..20 {
        assert_eq!(&out[i * 3..i * 3 + 3], &[0xfa, 0x00, 0x00]);
    }
}

#[test]
fn ccfifo_rates() {
    let c = CCFifo::new(AVRational::new(30, 1));
    assert_eq!((c.expected_cc_count, c.expected_608), (20, 2));
    let c = CCFifo::new(AVRational::new(60000, 1001));
    assert_eq!((c.expected_cc_count, c.expected_608), (10, 1));
    let c = CCFifo::new(AVRational::new(5, 1));
    assert_eq!(c.passthrough, 1);
    assert_eq!(c.getoutputsize(), 0);
}

#[test]
fn ccrepack_fifo_frames() {
    let mut f = CcRepackFilter::parse("").unwrap();
    f.frame_rate = AVRational::new(30, 1);
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();

    let mut fr = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f()).remove(0);
    let cc = [
        0x04, 0x11, 0x21, 0x01, 0x12, 0x22, 0x06, 0x13, 0x23, 0x03, 0x14, 0x24,
    ];
    {
        let sd = rustmpeg_util::av_frame_new_side_data(&mut fr, 1, cc.len()).unwrap();
        sd.buf.as_mut_slice().copy_from_slice(&cc);
    }
    let out = f.filter_frame(&link, fr).unwrap();
    let a53: Vec<_> = out.side_data.iter().filter(|s| s.type_ == 1).collect();
    assert_eq!(a53.len(), 1, "old A53 removed, new one injected");
    assert_eq!(a53[0].size(), 60);
    assert_eq!(
        &a53[0].data()[0..9],
        &[0x04, 0x11, 0x21, 0x01, 0x12, 0x22, 0x06, 0x13, 0x23]
    );
    assert_eq!(&a53[0].data()[9..12], &[0xfa, 0x00, 0x00]);
}

#[test]
fn ccrepack_passthrough_keeps_side_data() {
    let mut f = CcRepackFilter::parse("").unwrap();
    f.frame_rate = AVRational::new(5, 1);
    let link = link_for(AV_PIX_FMT_YUV420P, 32, 24);
    f.configure(&link).unwrap();
    let mut fr = frames_from_raw(AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f()).remove(0);
    {
        let sd = rustmpeg_util::av_frame_new_side_data(&mut fr, 1, 6).unwrap();
        sd.buf
            .as_mut_slice()
            .copy_from_slice(&[0x04, 0x11, 0x21, 0x01, 0x12, 0x22]);
    }
    let out = f.filter_frame(&link, fr).unwrap();
    let a53: Vec<_> = out.side_data.iter().filter(|s| s.type_ == 1).collect();
    assert_eq!(a53.len(), 1);
    assert_eq!(a53[0].size(), 6);
}

#[test]
fn ccrepack_option_parsing() {
    assert!(CcRepackFilter::parse("").is_ok());
    assert!(CcRepackFilter::parse("nope=1").is_err());
}

// ------------------------------------------------- extra edge-case oracle

fixture!(in_o30x20, "f37_in_o30x20.hex");
fixture!(nl_odd, "f37_nl_odd.hex");
fixture!(nl_p0r0, "f37_nl_p0r0.hex");
fixture!(bw_odd, "f37_bw_odd.hex");
fixture!(in_o30x19, "f37_in_o30x19.hex");
fixture!(fr_odd, "f37_fr_odd.hex");

#[test]
fn nlmeans_odd_30x20() {
    let mut f = NLMeansFilter::parse("s=2:p=4:r=6").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 30, 20, &in_o30x20());
    assert_bytes_eq("nlmeans odd 30x20", &got, &nl_odd());
}

#[test]
fn nlmeans_p0_r0() {
    let mut f = NLMeansFilter::parse("s=1:p=0:r=0").unwrap();
    let got = run_1to1(&mut *f, AV_PIX_FMT_YUV420P, 32, 24, &in_yuv420p_8f());
    assert_bytes_eq("nlmeans p=0 r=0", &got, &nl_p0r0());
}

#[test]
fn bwdif_odd_30x20() {
    let mut f = BwdifFilter::parse("mode=send_frame").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 30, 20, &in_o30x20());
    assert_bytes_eq("bwdif odd 30x20", &got, &bw_odd());
}

#[test]
fn framerate_odd_30x19() {
    let mut f = FramerateFilter::parse("fps=10").unwrap();
    let got = run_stream(&mut *f, AV_PIX_FMT_YUV420P, 30, 19, &in_o30x19());
    assert_bytes_eq("framerate odd 30x19", &got, &fr_odd());
}
