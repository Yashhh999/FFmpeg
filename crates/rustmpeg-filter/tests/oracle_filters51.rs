//! Oracle differential for the filters51 filters (metadata, sidedata, setpts,
//! settb, perms).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w157_filters51` from pinned
//! rawvideo inputs (testsrc2, 64x48, rate 5, 6 frames, yuv420p/rgb24/gray),
//! every run with `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough`
//! and an explicit `-vf` chain.
//!
//! * Pixel-filter cases compare the full rawvideo output stream
//!   byte-exactly (metadata select/delete, sidedata select/delete and perms
//!   all forward the payload untouched; the expected stream is the subset of
//!   input frames the C filter would forward).
//! * `setpts`/`settb` change metadata only: the expected PTS/duration/timebase
//!   values are compared exactly, extracted from the oracle's `framemd5`
//!   output (`-enc_time_base filter` for settb so the muxer keeps the filter
//!   timebase).
//! * `metadata` print output and `perms` verbose logs are compared as exact
//!   log text (the task's "metadata filters: compare log values" path).
//! * `perms` replays the exact input-writability sequence the oracle pipeline
//!   produced (decoder/encoder buffer sharing makes some input frames
//!   read-only); given the same inputs, the mode logic and the seeded LFG
//!   must produce the same log lines.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters51::{
    METADATA_PRINT, MetadataFilter, PermsFilter, SIDEDATA_DELETE, SetPtsFilter, SetTbFilter,
    SideDataFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVFrame, AVRational, av_frame_clone, av_frame_get_side_data, av_frame_is_writable,
    av_frame_new_side_data, av_pix_fmt_desc_get, frame_side_data,
};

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
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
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

// ------------------------------------------------------------------ plumbing

fn nb_planes(fmt: i32) -> usize {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let mut n = 1usize;
    for c in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(c.plane as usize + 1);
    }
    n
}

/// Active (w, h) of plane `p`, matching av_pix_fmt_desc_get geometry.
fn plane_dims(fmt: i32, w: i32, h: i32, p: usize) -> (usize, usize) {
    let d = av_pix_fmt_desc_get(fmt).unwrap();
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let mut pw = w as usize;
    let mut ph = h as usize;
    if p > 0 && !alpha {
        pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
    }
    (pw, ph)
}

/// Active row bytes of plane `p` (packed formats included).
fn plane_rowbytes(fmt: i32, w: i32, p: usize) -> usize {
    rustmpeg_util::av_image_get_linesize(fmt, w, p).unwrap() as usize
}

/// Build an allocated frame and copy compact input planes into it.
fn frame_from_raw(raw: &[u8], fmt: i32, w: i32, h: i32) -> AVFrame {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    assert_eq!(rustmpeg_util::av_frame_get_buffer(&mut f, 0), 0);
    let mut off = 0usize;
    for p in 0..nb_planes(fmt) {
        let (pw, ph) = plane_dims(fmt, w, h, p);
        let row = plane_rowbytes(fmt, w, p);
        let _ = pw;
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            f.plane_mut(p)[y * ls..y * ls + row].copy_from_slice(&raw[off..off + row]);
            off += row;
        }
    }
    assert_eq!(off, raw.len());
    f
}

/// Compact the active area of every plane.
fn frame_to_raw(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let mut out = Vec::new();
    for p in 0..nb_planes(fmt) {
        let (_pw, ph) = plane_dims(fmt, f.width, f.height, p);
        let row = plane_rowbytes(fmt, f.width, p);
        let ls = f.linesize[p] as usize;
        for y in 0..ph {
            out.extend_from_slice(&f.plane(p)[y * ls..y * ls + row]);
        }
    }
    out
}

fn link_for(fmt: i32, w: i32, h: i32) -> Link {
    let mut l = Link::new(MEDIA_VIDEO);
    l.format = fmt;
    l.w = w;
    l.h = h;
    l.time_base = AVRational::new(1, 5);
    l
}

/// Split a compact multi-frame stream into frames of `fsz` bytes with
/// pts = 0, 1, 2, ... and duration = 1 (the rawvideo CLI timestamps).
fn frames_from_raw(raw: &[u8], fmt: i32, w: i32, h: i32, fsz: usize) -> Vec<AVFrame> {
    raw.chunks(fsz)
        .enumerate()
        .map(|(i, chunk)| {
            let mut f = frame_from_raw(chunk, fmt, w, h);
            f.pts = i as i64;
            f.duration = 1;
            f
        })
        .collect()
}

// ------------------------------------------------------------------ inputs

fixture!(in_yuv420p, "f51_in_yuv420p_64x48_6f.hex");
fixture!(in_rgb24, "f51_in_rgb24_64x48_6f.hex");
fixture!(in_gray, "f51_in_gray_64x48_6f.hex");

const W: i32 = 64;
const H: i32 = 48;

fn yuv420p_size() -> usize {
    W as usize * H as usize * 3 / 2
}
fn rgb24_size() -> usize {
    (W * H * 3) as usize
}
fn gray_size() -> usize {
    (W * H) as usize
}

fn input_frames(fmt: i32) -> Vec<AVFrame> {
    match fmt {
        AV_PIX_FMT_YUV420P => frames_from_raw(&in_yuv420p(), fmt, W, H, yuv420p_size()),
        AV_PIX_FMT_RGB24 => frames_from_raw(&in_rgb24(), fmt, W, H, rgb24_size()),
        AV_PIX_FMT_GRAY8 => frames_from_raw(&in_gray(), fmt, W, H, gray_size()),
        _ => unreachable!(),
    }
}

fn input_raw(fmt: i32) -> Vec<u8> {
    match fmt {
        AV_PIX_FMT_YUV420P => in_yuv420p(),
        AV_PIX_FMT_RGB24 => in_rgb24(),
        AV_PIX_FMT_GRAY8 => in_gray(),
        _ => unreachable!(),
    }
}

fn raw_of(frames: &[AVFrame]) -> Vec<u8> {
    frames.iter().flat_map(frame_to_raw).collect()
}

// ------------------------------------------------------------------ setpts

fixture!(sp_add, "f51_sp_add.txt.hex");
fixture!(sp_nfr, "f51_sp_nfr.txt.hex");
fixture!(sp_prev, "f51_sp_prev.txt.hex");
fixture!(sp_strip, "f51_sp_strip.txt.hex");
fixture!(sp_rgb, "f51_sp_rgb.txt.hex");
fixture!(sp_gray, "f51_sp_gray.txt.hex");

fn run_setpts(args: &str, fmt: i32) -> (String, Vec<AVFrame>) {
    let link = link_for(fmt, W, H);
    let mut f = SetPtsFilter::parse(args).unwrap();
    f.frame_rate = Some(AVRational::new(5, 1));
    f.configure(&link).unwrap();
    let mut out = Vec::new();
    for fr in input_frames(fmt) {
        out.push(f.filter_frame(&link, fr).unwrap());
    }
    let mut txt = String::new();
    for fr in &out {
        txt.push_str(&format!("pts={} dur={}\n", fr.pts, fr.duration));
    }
    (txt, out)
}

fn text_of(fixture: &[u8]) -> String {
    String::from_utf8(fixture.to_vec()).unwrap()
}

#[test]
fn setpts_oracle() {
    let (t, out) = run_setpts("expr=PTS+2/TB", AV_PIX_FMT_YUV420P);
    assert_eq!(t, text_of(&sp_add()));
    // Pixel payload is untouched.
    assert_bytes_eq(
        "sp_add_pixels",
        &raw_of(&out),
        &input_raw(AV_PIX_FMT_YUV420P),
    );

    let (t, _) = run_setpts("expr=(N+1)/FR/TB", AV_PIX_FMT_YUV420P);
    assert_eq!(t, text_of(&sp_nfr()));

    let (t, _) = run_setpts(
        "expr=if(isnan(PREV_OUTPTS),PTS,PREV_OUTPTS+1/TB)",
        AV_PIX_FMT_YUV420P,
    );
    assert_eq!(t, text_of(&sp_prev()));

    let (t, _) = run_setpts("expr=PTS+1:strip_fps=1", AV_PIX_FMT_YUV420P);
    assert_eq!(t, text_of(&sp_strip()));

    let (t, _) = run_setpts("expr=PTS+1/TB", AV_PIX_FMT_RGB24);
    assert_eq!(t, text_of(&sp_rgb()));

    let (t, _) = run_setpts("expr=N*2", AV_PIX_FMT_GRAY8);
    assert_eq!(t, text_of(&sp_gray()));
}

#[test]
fn setpts_vars() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let mut f = SetPtsFilter::parse("expr=PTS").unwrap();
    f.frame_rate = Some(AVRational::new(5, 1));
    f.configure(&link).unwrap();
    for fr in input_frames(AV_PIX_FMT_YUV420P) {
        f.filter_frame(&link, fr).unwrap();
    }
    assert_eq!(f.var("N"), Some(6.0));
    assert_eq!(f.var("STARTPTS"), Some(0.0));
    assert_eq!(f.var("PREV_INPTS"), Some(5.0));
    assert_eq!(f.var("PREV_OUTPTS"), Some(5.0));
    assert_eq!(f.var("TB"), Some(0.2));
    assert_eq!(f.var("FR"), Some(5.0));
    assert_eq!(f.var("FRAME_RATE"), Some(5.0));
}

#[test]
fn setpts_nopts_and_interlaced() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let mut f = SetPtsFilter::parse("expr=PTS").unwrap();
    f.configure(&link).unwrap();
    let mut fr = frame_from_raw(&in_yuv420p()[..yuv420p_size()], AV_PIX_FMT_YUV420P, W, H);
    fr.pts = rustmpeg_util::AV_NOPTS_VALUE;
    let out = f.filter_frame(&link, fr).unwrap();
    assert_eq!(out.pts, rustmpeg_util::AV_NOPTS_VALUE);

    // INTERLACED: 1 for flagged frames, 0 otherwise.
    let mut f = SetPtsFilter::parse("expr=INTERLACED").unwrap();
    f.configure(&link).unwrap();
    let mut fr = frame_from_raw(&in_yuv420p()[..yuv420p_size()], AV_PIX_FMT_YUV420P, W, H);
    fr.flags = rustmpeg_util::frame_flag::INTERLACED;
    assert_eq!(f.filter_frame(&link, fr).unwrap().pts, 1);
    let fr = frame_from_raw(&in_yuv420p()[..yuv420p_size()], AV_PIX_FMT_YUV420P, W, H);
    assert_eq!(f.filter_frame(&link, fr).unwrap().pts, 0);
}

#[test]
fn setpts_option_errors() {
    assert!(SetPtsFilter::parse("bogus=1").is_err());
    assert!(SetPtsFilter::parse("strip_fps=2").is_err());
    // AV_OPT_TYPE_BOOL accepts the exact strings true/false.
    assert!(SetPtsFilter::parse("strip_fps=true").unwrap().strip_fps);
    assert!(!SetPtsFilter::parse("strip_fps=false").unwrap().strip_fps);
    assert!(
        MetadataFilter::parse("mode=print:direct=true")
            .unwrap()
            .direct
    );
}

// ------------------------------------------------------------------- settb

fixture!(st_third, "f51_st_third.txt.hex");
fixture!(st_intb2, "f51_st_intb2.txt.hex");
fixture!(st_avtb, "f51_st_avtb.txt.hex");
fixture!(st_tb25, "f51_st_tb25.txt.hex");
fixture!(st_gray, "f51_st_gray.txt.hex");

fn run_settb(args: &str, fmt: i32) -> String {
    let link = link_for(fmt, W, H);
    let mut f = SetTbFilter::parse(args).unwrap();
    f.configure(&link).unwrap();
    let mut txt = format!("tb={}/{}\n", f.out_tb.num, f.out_tb.den);
    for fr in input_frames(fmt) {
        let out = f.filter_frame(&link, fr).unwrap();
        txt.push_str(&format!("pts={} dur={}\n", out.pts, out.duration));
    }
    txt
}

#[test]
fn settb_oracle() {
    assert_eq!(
        run_settb("expr=1/3", AV_PIX_FMT_YUV420P),
        text_of(&st_third())
    );
    assert_eq!(
        run_settb("expr=intb*2", AV_PIX_FMT_YUV420P),
        text_of(&st_intb2())
    );
    assert_eq!(
        run_settb("expr=AVTB*1000", AV_PIX_FMT_YUV420P),
        text_of(&st_avtb())
    );
    assert_eq!(run_settb("tb=2/5", AV_PIX_FMT_YUV420P), text_of(&st_tb25()));
    assert_eq!(
        run_settb("expr=intb/2", AV_PIX_FMT_GRAY8),
        text_of(&st_gray())
    );
}

#[test]
fn settb_default_and_errors() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let mut f = SetTbFilter::parse("").unwrap();
    f.configure(&link).unwrap();
    assert_eq!(f.out_tb, AVRational::new(1, 5));

    let mut f = SetTbFilter::parse("expr=0").unwrap();
    assert_eq!(f.configure(&link), Err(-22));

    let mut f = SetTbFilter::parse("expr=nan").unwrap();
    assert_eq!(f.configure(&link), Err(-22));

    assert!(SetTbFilter::parse("nope=1").is_err());
}

// ---------------------------------------------------------------- metadata

fixture!(md_sel_eq, "f51_md_sel_eq.hex");
fixture!(md_sel_ne, "f51_md_sel_ne.hex");
fixture!(md_sel_less, "f51_md_sel_less.hex");
fixture!(md_sel_greater, "f51_md_sel_greater.hex");
fixture!(md_sel_starts, "f51_md_sel_starts.hex");
fixture!(md_sel_ends, "f51_md_sel_ends.hex");
fixture!(md_sel_ends_neg, "f51_md_sel_ends_neg.hex");
fixture!(md_expr_true, "f51_md_expr_true.hex");
fixture!(md_expr_false, "f51_md_expr_false.hex");
fixture!(md_expr_frameval, "f51_md_expr_frameval.hex");
fixture!(md_sel_eq_garbage, "f51_md_sel_eq_garbage.hex");
fixture!(md_sel_rgb, "f51_md_sel_rgb.hex");
fixture!(md_sel_gray, "f51_md_sel_gray.hex");

fn run_metadata_chain(args: &[&str], fmt: i32) -> (Vec<AVFrame>, String) {
    let link = link_for(fmt, W, H);
    let mut filters: Vec<Box<MetadataFilter>> = args
        .iter()
        .map(|a| MetadataFilter::parse(a).unwrap())
        .collect();
    let mut out = Vec::new();
    for fr in input_frames(fmt) {
        let mut cur = Some(fr);
        for f in filters.iter_mut() {
            let Some(frame) = cur.take() else { break };
            if let Ok(next) = f.filter_frame(&link, frame) {
                cur = Some(next);
            }
        }
        if let Some(f) = cur {
            out.push(f);
        }
    }
    let mut logs = String::new();
    for f in &filters {
        for l in &f.logs {
            logs.push_str(l);
        }
    }
    (out, logs)
}

#[test]
fn metadata_select_oracle() {
    let cases: [(&str, &str, fn() -> Vec<u8>); 9] = [
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=5:function=equal",
            md_sel_eq,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=6:function=equal",
            md_sel_ne,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=10:function=less",
            md_sel_less,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=10:function=greater",
            md_sel_greater,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=3:function=expr:expr=gte(VALUE1\\,VALUE2)",
            md_expr_true,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=9:function=expr:expr=gte(VALUE1\\,VALUE2)",
            md_expr_false,
        ),
        (
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=10:function=expr:expr=eq(FRAMEVAL*2\\,USERVAL)",
            md_expr_frameval,
        ),
        ("mode=add:key=num:value=5", "mode=select:key=num", md_sel_eq),
        (
            "mode=add:key=num:value=5abc",
            "mode=select:key=num:value=5:function=equal",
            md_sel_eq_garbage,
        ),
    ];
    for (add, sel, want) in cases {
        let (out, _) = run_metadata_chain(&[add, sel], AV_PIX_FMT_YUV420P);
        assert_bytes_eq(sel, &raw_of(&out), &want());
    }
}

#[test]
fn metadata_string_compare_oracle() {
    let add = "mode=add:key=s:value=hello";
    let (out, _) = run_metadata_chain(
        &[add, "mode=select:key=s:value=he:function=starts_with"],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("starts", &raw_of(&out), &md_sel_starts());

    let (out, _) = run_metadata_chain(
        &[add, "mode=select:key=s:value=lo:function=ends_with"],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("ends", &raw_of(&out), &md_sel_ends());

    let (out, _) = run_metadata_chain(
        &[add, "mode=select:key=s:value=xx:function=ends_with"],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("ends_neg", &raw_of(&out), &md_sel_ends_neg());
}

#[test]
fn metadata_formats() {
    let (out, _) = run_metadata_chain(
        &[
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=5:function=equal",
        ],
        AV_PIX_FMT_RGB24,
    );
    assert_bytes_eq("sel_rgb", &raw_of(&out), &md_sel_rgb());

    let (out, _) = run_metadata_chain(
        &[
            "mode=add:key=num:value=5",
            "mode=select:key=num:value=5:function=equal",
        ],
        AV_PIX_FMT_GRAY8,
    );
    assert_bytes_eq("sel_gray", &raw_of(&out), &md_sel_gray());
}

fixture!(md_print_all, "f51_md_print_all.txt.hex");
fixture!(md_print_all2, "f51_md_print_all2.txt.hex");
fixture!(md_print_delete_all, "f51_md_print_delete_all.txt.hex");
fixture!(md_print_key, "f51_md_print_key.txt.hex");
fixture!(md_modify, "f51_md_modify.txt.hex");
fixture!(md_add_existing, "f51_md_add_existing.txt.hex");
fixture!(md_delete, "f51_md_delete.txt.hex");
fixture!(md_delete_value_neq, "f51_md_delete_value_neq.txt.hex");
fixture!(md_delete_value_eq, "f51_md_delete_value_eq.txt.hex");
fixture!(md_print_func, "f51_md_print_func.txt.hex");

#[test]
fn metadata_print_oracle() {
    let cases: [(&[&str], fn() -> Vec<u8>); 10] = [
        (&["mode=add:key=foo:value=bar", "mode=print"], md_print_all),
        (
            &[
                "mode=add:key=foo:value=bar",
                "mode=add:key=baz:value=qux",
                "mode=print",
            ],
            md_print_all2,
        ),
        (
            &[
                "mode=add:key=foo:value=bar",
                "mode=add:key=baz:value=qux",
                "mode=delete",
                "mode=print",
            ],
            md_print_delete_all,
        ),
        (
            &["mode=add:key=num:value=5", "mode=print:key=num"],
            md_print_key,
        ),
        (
            &[
                "mode=add:key=foo:value=bar",
                "mode=modify:key=foo:value=baz",
                "mode=print:key=foo",
            ],
            md_modify,
        ),
        (
            &[
                "mode=add:key=foo:value=bar",
                "mode=add:key=foo:value=baz",
                "mode=print:key=foo",
            ],
            md_add_existing,
        ),
        (
            &[
                "mode=add:key=foo:value=bar",
                "mode=delete:key=foo",
                "mode=print:key=foo",
            ],
            md_delete,
        ),
        (
            &[
                "mode=add:key=num:value=5",
                "mode=delete:key=num:value=6:function=equal",
                "mode=print:key=num",
            ],
            md_delete_value_neq,
        ),
        (
            &[
                "mode=add:key=num:value=5",
                "mode=delete:key=num:value=5:function=equal",
                "mode=print:key=num",
            ],
            md_delete_value_eq,
        ),
        (
            &[
                "mode=add:key=s:value=hello",
                "mode=print:key=s:value=he:function=starts_with",
            ],
            md_print_func,
        ),
    ];
    for (chain, want) in cases {
        let (_, logs) = run_metadata_chain(chain, AV_PIX_FMT_YUV420P);
        assert_eq!(logs, text_of(&want()), "chain {chain:?}");
    }
}

#[test]
fn metadata_print_nopts_and_file() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    // NOPTS formatting of av_ts2str/av_ts2timestr.
    let mut f = MetadataFilter::parse("mode=print").unwrap();
    let mut fr = frame_from_raw(&in_yuv420p()[..yuv420p_size()], AV_PIX_FMT_YUV420P, W, H);
    fr.pts = rustmpeg_util::AV_NOPTS_VALUE;
    rustmpeg_util::av_dict_set(&mut fr.metadata, Some("foo"), Some("bar"), 0);
    f.filter_frame(&link, fr).unwrap();
    assert_eq!(
        f.logs.concat(),
        "frame:0    pts:NOPTS   pts_time:NOPTS\nfoo=bar\n"
    );

    // `file` output: buffered by default, flushed when the filter is dropped.
    let path = std::env::temp_dir().join(format!("f51_md_file_{}.txt", std::process::id()));
    let p = path.to_string_lossy().replace('\\', "/");
    // ':' inside a filter argument must be escaped (graphparser).
    let arg = format!("mode=print:file={}", p.replace(":/", "\\:/"));
    {
        let mut f = MetadataFilter::parse(&arg).unwrap();
        for mut fr in input_frames(AV_PIX_FMT_YUV420P) {
            rustmpeg_util::av_dict_set(&mut fr.metadata, Some("foo"), Some("bar"), 0);
            f.filter_frame(&link, fr).unwrap();
        }
        assert!(f.logs.is_empty());
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(text.starts_with("frame:0    pts:0       pts_time:0\n"));
    assert_eq!(text.matches("pts_time:").count(), 6);
}

#[test]
fn metadata_option_errors() {
    assert!(MetadataFilter::parse("mode=select").is_err());
    assert!(MetadataFilter::parse("mode=add:key=k").is_err());
    assert!(MetadataFilter::parse("mode=add:key=k:value=v").is_ok());
    assert!(MetadataFilter::parse("mode=print").is_ok());
    assert!(MetadataFilter::parse("mode=delete").is_ok());
    assert!(MetadataFilter::parse("mode=select:key=k:function=expr").is_err());
    assert!(MetadataFilter::parse("mode=select:key=k:function=bogus").is_err());
    assert!(MetadataFilter::parse("mode=9:key=k").is_err());
    // Positional shorthand maps to the first option of each unique offset.
    assert_eq!(MetadataFilter::parse("print").unwrap().mode, METADATA_PRINT);
    assert_eq!(MetadataFilter::parse("4").unwrap().mode, METADATA_PRINT);
    assert_eq!(
        SideDataFilter::parse("delete").unwrap().mode,
        SIDEDATA_DELETE
    );
    assert_eq!(PermsFilter::parse("ro").unwrap().mode, 1);
    assert_eq!(SetTbFilter::parse("1/3").unwrap().tb_expr, "1/3");
    assert_eq!(SetPtsFilter::parse("PTS*2").unwrap().expr_str, "PTS*2");
}

// ---------------------------------------------------------------- sidedata

fixture!(sd_sel_roi, "f51_sd_sel_roi.hex");
fixture!(sd_sel_panscan, "f51_sd_sel_panscan.hex");
fixture!(sd_del_roi, "f51_sd_del_roi.hex");
fixture!(sd_delall, "f51_sd_delall.hex");
fixture!(sd_del_other, "f51_sd_del_other.hex");
fixture!(sd_sel_roi_gray, "f51_sd_sel_roi_gray.hex");

/// Add a REGIONS_OF_INTEREST side data entry (what `addroi` attaches).
fn with_roi(mut f: AVFrame) -> AVFrame {
    {
        let sd = av_frame_new_side_data(&mut f, frame_side_data::REGIONS_OF_INTEREST, 32).unwrap();
        for (i, b) in sd.buf.make_mut().iter_mut().enumerate() {
            *b = i as u8;
        }
    }
    f
}

fn run_sidedata_chain(args: &[&str], fmt: i32) -> Vec<AVFrame> {
    let link = link_for(fmt, W, H);
    let mut filters: Vec<Box<SideDataFilter>> = args
        .iter()
        .map(|a| SideDataFilter::parse(a).unwrap())
        .collect();
    let mut out = Vec::new();
    for fr in input_frames(fmt) {
        let mut cur = Some(with_roi(fr));
        for f in filters.iter_mut() {
            let Some(frame) = cur.take() else { break };
            if let Ok(next) = f.filter_frame(&link, frame) {
                cur = Some(next);
            }
        }
        if let Some(f) = cur {
            out.push(f);
        }
    }
    out
}

#[test]
fn sidedata_oracle() {
    let out = run_sidedata_chain(
        &["mode=select:type=REGIONS_OF_INTEREST"],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("sd_sel_roi", &raw_of(&out), &sd_sel_roi());

    let out = run_sidedata_chain(&["mode=select:type=PANSCAN"], AV_PIX_FMT_YUV420P);
    assert_bytes_eq("sd_sel_panscan", &raw_of(&out), &sd_sel_panscan());

    let out = run_sidedata_chain(
        &[
            "mode=delete:type=REGIONS_OF_INTEREST",
            "mode=select:type=REGIONS_OF_INTEREST",
        ],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("sd_del_roi", &raw_of(&out), &sd_del_roi());

    let out = run_sidedata_chain(
        &["mode=delete", "mode=select:type=REGIONS_OF_INTEREST"],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("sd_delall", &raw_of(&out), &sd_delall());

    let out = run_sidedata_chain(
        &[
            "mode=delete:type=PANSCAN",
            "mode=select:type=REGIONS_OF_INTEREST",
        ],
        AV_PIX_FMT_YUV420P,
    );
    assert_bytes_eq("sd_del_other", &raw_of(&out), &sd_del_other());

    let out = run_sidedata_chain(&["mode=select:type=REGIONS_OF_INTEREST"], AV_PIX_FMT_GRAY8);
    assert_bytes_eq("sd_sel_roi_gray", &raw_of(&out), &sd_sel_roi_gray());
}

#[test]
fn sidedata_keeps_other_types_and_named_constants() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let mut f = SideDataFilter::parse("mode=delete:type=REGIONS_OF_INTEREST").unwrap();
    let mut fr = with_roi(frame_from_raw(
        &in_yuv420p()[..yuv420p_size()],
        AV_PIX_FMT_YUV420P,
        W,
        H,
    ));
    av_frame_new_side_data(&mut fr, frame_side_data::PANSCAN, 8).unwrap();
    let out = f.filter_frame(&link, fr).unwrap();
    assert!(av_frame_get_side_data(&out, frame_side_data::REGIONS_OF_INTEREST).is_none());
    assert!(av_frame_get_side_data(&out, frame_side_data::PANSCAN).is_some());

    // Numeric and named forms of `type` are the same option value.
    let f = SideDataFilter::parse("mode=select:type=15").unwrap();
    assert_eq!(f.type_, frame_side_data::ICC_PROFILE);
    let f = SideDataFilter::parse("mode=select:type=ICC_PROFILE").unwrap();
    assert_eq!(f.type_, 15);

    assert!(SideDataFilter::parse("mode=select").is_err());
    assert!(SideDataFilter::parse("mode=delete").is_ok());
    assert!(SideDataFilter::parse("mode=select:type=-2").is_err());
    assert!(SideDataFilter::parse("mode=bogus:type=1").is_err());
}

// ------------------------------------------------------------------- perms

fixture!(pm_ro_log, "f51_pm_ro.txt.hex");
fixture!(pm_rw_log, "f51_pm_rw.txt.hex");
fixture!(pm_none_log, "f51_pm_none.txt.hex");
fixture!(pm_toggle_log, "f51_pm_toggle.txt.hex");
fixture!(pm_random_log, "f51_pm_random.txt.hex");
fixture!(pm_random_rgb_log, "f51_pm_random_rgb.txt.hex");
fixture!(pm_ro_raw, "f51_pm_ro.hex");
fixture!(pm_random_raw, "f51_pm_random.hex");

/// Replay the oracle's input-writability sequence (parsed from the expected
/// log's `IN -> OUT` lines) and return our log lines.
fn run_perms_replay(args: &str, expected: &str, fmt: i32) -> (Vec<String>, Vec<AVFrame>) {
    let ins: Vec<bool> = expected
        .lines()
        .map(|l| l.split(" -> ").next().unwrap() == "RW")
        .collect();
    let link = link_for(fmt, W, H);
    let mut f = PermsFilter::parse(args).unwrap();
    let frames = input_frames(fmt);
    let mut held: Vec<AVFrame> = Vec::new();
    let mut out = Vec::new();
    for (i, fr) in frames.into_iter().enumerate() {
        let frame = if ins.get(i).copied().unwrap_or(true) {
            fr
        } else {
            // Keep the original alive so the forwarded frame shares its
            // buffers and `av_frame_is_writable()` is false, like the
            // oracle pipeline.
            let clone = av_frame_clone(&fr).unwrap();
            held.push(fr);
            clone
        };
        out.push(f.filter_frame(&link, frame).unwrap());
    }
    (f.logs.clone(), out)
}

#[test]
fn perms_oracle() {
    let cases: [(&str, fn() -> Vec<u8>, i32); 6] = [
        ("mode=ro", pm_ro_log, AV_PIX_FMT_YUV420P),
        ("mode=rw", pm_rw_log, AV_PIX_FMT_YUV420P),
        ("mode=none", pm_none_log, AV_PIX_FMT_YUV420P),
        ("mode=toggle", pm_toggle_log, AV_PIX_FMT_YUV420P),
        ("mode=random:seed=1234", pm_random_log, AV_PIX_FMT_YUV420P),
        ("mode=random:seed=99", pm_random_rgb_log, AV_PIX_FMT_RGB24),
    ];
    for (args, want, fmt) in cases {
        let expected = text_of(&want());
        let (logs, out) = run_perms_replay(args, &expected, fmt);
        assert_eq!(logs.join("\n"), expected, "perms {args}");
        // The payload always passes through untouched.
        assert_bytes_eq(&format!("pm_raw {args}"), &raw_of(&out), &input_raw(fmt));
    }
    // Edge-case raw stream captured for ro/random (the payload is forwarded).
    let expected = text_of(&pm_ro_log());
    let (_, out) = run_perms_replay("mode=ro", &expected, AV_PIX_FMT_YUV420P);
    assert_bytes_eq("pm_ro_raw", &raw_of(&out), &pm_ro_raw());
    let expected = text_of(&pm_random_log());
    let (_, out) = run_perms_replay("mode=random:seed=1234", &expected, AV_PIX_FMT_YUV420P);
    assert_bytes_eq("pm_random_raw", &raw_of(&out), &pm_random_raw());
}

#[test]
fn option_ranges_and_pads() {
    assert!(MetadataFilter::parse("mode=5:key=k").is_err());
    assert!(MetadataFilter::parse("mode=select:key=k:function=7").is_err());
    assert!(SideDataFilter::parse("mode=2:type=1").is_err());
    assert!(PermsFilter::parse("mode=5").is_err());
    assert!(SetPtsFilter::parse("expr=(").is_err());

    let filters: [Box<dyn FilterInstance>; 5] = [
        MetadataFilter::parse("mode=print").unwrap(),
        SideDataFilter::parse("mode=delete").unwrap(),
        SetPtsFilter::parse("").unwrap(),
        SetTbFilter::parse("").unwrap(),
        PermsFilter::parse("mode=ro").unwrap(),
    ];
    for f in &filters {
        assert_eq!(f.inputs().len(), 1);
        assert_eq!(f.outputs().len(), 1);
        assert_eq!(f.inputs()[0].media_type, MEDIA_VIDEO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_VIDEO);
        // Empty format list = any format (ff_video_default_filterpad).
        assert!(f.inputs()[0].formats.is_empty());
        assert!(f.outputs()[0].formats.is_empty());
    }
}

#[test]
fn perms_seed_log_and_options() {
    let f = PermsFilter::parse("mode=random:seed=1234").unwrap();
    assert_eq!(f.seed_log(), "random seed: 0x000004d2");
    assert_eq!(f.seed, 1234);
    assert!(PermsFilter::parse("mode=9").is_err());
    assert!(PermsFilter::parse("seed=-2").is_err());
    assert!(PermsFilter::parse("bogus=1").is_err());
    // seed=-1 draws a random seed like C's av_get_random_seed().
    let f = PermsFilter::parse("").unwrap();
    assert!(f.seed >= 0 && f.seed <= u32::MAX as i64);
}

#[test]
fn perms_writability_paths() {
    let link = link_for(AV_PIX_FMT_YUV420P, W, H);
    let fr = frame_from_raw(&in_yuv420p()[..yuv420p_size()], AV_PIX_FMT_YUV420P, W, H);
    assert_ne!(av_frame_is_writable(&fr), 0);

    // RO input: rw mode makes it writable, none keeps it read-only.
    let held = fr.clone();
    let shared = av_frame_clone(&held).unwrap();
    assert_eq!(av_frame_is_writable(&shared), 0);
    let mut f = PermsFilter::parse("mode=rw").unwrap();
    let out = f.filter_frame(&link, shared).unwrap();
    assert_ne!(av_frame_is_writable(&out), 0);
    assert_eq!(f.logs, vec!["RO -> RW".to_string()]);

    let shared = av_frame_clone(&held).unwrap();
    let mut f = PermsFilter::parse("mode=none").unwrap();
    let out = f.filter_frame(&link, shared).unwrap();
    assert_eq!(av_frame_is_writable(&out), 0);
    assert_eq!(f.logs, vec!["RO -> RO (no-op)".to_string()]);
}
