//! Oracle differential for the filters52 filters (split, interleave, concat,
//! bench, cue).
//!
//! Fixtures under `tests/fixtures/` were generated with system ffmpeg 9.1 in
//! `C:\Users\gupta\AppData\Local\Temp\opencode\w160_filters52` from pinned
//! rawvideo inputs (testsrc2 / testsrc, 64x48, rate 5, 6 frames; a 4-frame
//! testsrc for the shortest-duration cases), every run with
//! `-cpuflags 0 -filter_threads 1`, `-fps_mode passthrough` and an explicit
//! chain:
//!
//! * `split=3[a][b][c];[a][b][c]concat=n=3:v=1:a=0` (payload + pts),
//! * `split=2[a][b];[a][b]concat=n=2:v=1:a=0` on rgb24,
//! * `[0:v][1:v]interleave=n=2` and `...:duration=shortest` (payload + pts),
//! * `[0:v][1:v]concat=n=2:v=1:a=0` (payload + pts),
//! * `bench=action=start,bench=action=stop` (payload; the C log values are
//!   wall-clock times and are covered by unit tests with an injected clock),
//! * `cue` and `cue=preroll=0.4:buffer=0.2` (payload + pts).
//!
//! Every pixel-filter case compares the full rawvideo output stream
//! byte-exactly; timestamp-changing filters additionally compare the exact
//! output pts sequence extracted from the oracle's `framemd5` output with
//! `-enc_time_base filter` (so the muxer keeps the filter timebase).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow,
    clippy::doc_markdown,
    clippy::format_push_string,
    clippy::assert_is_empty
)]

use rustmpeg_filter::filters52::{
    BenchFilter, ConcatFilter, CueFilter, InterleaveFilter, InterleaveOut, SplitFilter, VideoParams,
};
use rustmpeg_filter::graph::{MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_filter::FilterInstance;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVFrame, AVRational};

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
    let d = rustmpeg_util::av_pix_fmt_desc_get(fmt).unwrap();
    let mut n = 1usize;
    for c in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(c.plane as usize + 1);
    }
    n
}

/// Active (w, h) of plane `p`, matching av_pix_fmt_desc_get geometry.
fn plane_dims(fmt: i32, w: i32, h: i32, p: usize) -> (usize, usize) {
    let d = rustmpeg_util::av_pix_fmt_desc_get(fmt).unwrap();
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
        let (_pw, ph) = plane_dims(fmt, w, h, p);
        let row = plane_rowbytes(fmt, w, p);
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

fn raw_of(frames: &[AVFrame]) -> Vec<u8> {
    frames.iter().flat_map(frame_to_raw).collect()
}

/// Oracle pts text: `tb=<num>/<den>` then one pts per line.
fn pts_text(tb: AVRational, pts: &[i64]) -> String {
    let mut s = format!("tb={}/{}\n", tb.num, tb.den);
    for p in pts {
        s.push_str(&format!("{p}\n"));
    }
    s
}

fn text_of(fixture: &[u8]) -> String {
    String::from_utf8(fixture.to_vec()).unwrap()
}

// ------------------------------------------------------------------ inputs

fixture!(in0_yuv, "f52_in0_yuv420p_64x48_6f.hex");
fixture!(in1_yuv, "f52_in1_yuv420p_64x48_6f.hex");
fixture!(in1s_yuv, "f52_in1s_yuv420p_64x48_4f.hex");
fixture!(in0_rgb, "f52_in0_rgb24_64x48_6f.hex");

const W: i32 = 64;
const H: i32 = 48;
const TB: AVRational = AVRational { num: 1, den: 5 };

fn yuv420p_size() -> usize {
    W as usize * H as usize * 3 / 2
}
fn rgb24_size() -> usize {
    (W * H * 3) as usize
}

fn input_frames_yuv0() -> Vec<AVFrame> {
    frames_from_raw(&in0_yuv(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size())
}
fn input_frames_yuv1() -> Vec<AVFrame> {
    frames_from_raw(&in1_yuv(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size())
}
fn input_frames_yuv1s() -> Vec<AVFrame> {
    frames_from_raw(&in1s_yuv(), AV_PIX_FMT_YUV420P, W, H, yuv420p_size())
}

// ------------------------------------------------------------------- split

fixture!(split3_raw, "f52_split3_yuv420p_18f.hex");
fixture!(split3_pts, "f52_split3_pts.txt.hex");
fixture!(split2_rgb_raw, "f52_split2_rgb24_12f.hex");

#[test]
fn split3_concat_oracle() {
    // The oracle chain: split=3[a][b][c];[a][b][c]concat=n=3:v=1:a=0.
    let mut split = SplitFilter::parse("3").unwrap();
    let mut streams: Vec<Vec<AVFrame>> = vec![Vec::new(); 3];
    for fr in input_frames_yuv0() {
        for (i, out) in split.push(fr).unwrap() {
            streams[i].push(out);
        }
    }
    // Every split output is the full input stream, in order.
    for (i, s) in streams.iter().enumerate() {
        assert_bytes_eq(&format!("split out{i}"), &raw_of(s), &in0_yuv());
    }

    let mut concat = ConcatFilter::parse("n=3:v=1").unwrap();
    assert_eq!(concat.out_tb, AVRational::new(1, 1_000_000));
    let mut out = Vec::new();
    for (seg, stream) in streams.iter().enumerate() {
        for fr in stream {
            let (out_no, f) = concat.push(seg, fr.clone(), TB).unwrap().unwrap();
            assert_eq!(out_no, 0);
            out.push(f);
        }
        let _ = concat.eof_input(seg, 6, TB).unwrap();
    }
    assert_bytes_eq("split3 payload", &raw_of(&out), &split3_raw());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(
        pts_text(AVRational::new(1, 1_000_000), &pts),
        text_of(&split3_pts())
    );
}

#[test]
fn split2_rgb24_oracle() {
    let mut split = SplitFilter::parse("2").unwrap();
    let mut streams: Vec<Vec<AVFrame>> = vec![Vec::new(); 2];
    for fr in frames_from_raw(&in0_rgb(), AV_PIX_FMT_RGB24, W, H, rgb24_size()) {
        for (i, out) in split.push(fr).unwrap() {
            streams[i].push(out);
        }
    }
    let all: Vec<AVFrame> = streams.into_iter().flatten().collect();
    assert_bytes_eq("split2 rgb", &raw_of(&all), &split2_rgb_raw());
}

#[test]
fn split_default_outputs_and_audio() {
    let mut split = SplitFilter::parse("").unwrap();
    assert_eq!(split.outputs().len(), 2);
    let mut streams: Vec<Vec<AVFrame>> = vec![Vec::new(); 2];
    for fr in input_frames_yuv0() {
        for (i, out) in split.push(fr).unwrap() {
            streams[i].push(out);
        }
    }
    let mut want = in0_yuv();
    want.extend(in0_yuv());
    assert_bytes_eq("split default", &raw_of(&streams.concat()), &want);

    // The audio half shares the code; pads are audio.
    let a = SplitFilter::parse_audio("3").unwrap();
    assert_eq!(a.name(), "asplit");
    assert_eq!(a.inputs()[0].media_type, MEDIA_AUDIO);
    assert_eq!(a.outputs()[0].media_type, MEDIA_AUDIO);
    assert_eq!(a.outputs().len(), 3);
}

// -------------------------------------------------------------- interleave

fixture!(inter2_raw, "f52_inter2_yuv420p_12f.hex");
fixture!(inter2_pts, "f52_inter2_pts.txt.hex");
fixture!(inter2s_raw, "f52_inter2s_yuv420p_8f.hex");
fixture!(inter2s_pts, "f52_inter2s_pts.txt.hex");
fixture!(inter2l_raw, "f52_inter2l_yuv420p_10f.hex");
fixture!(inter2l_pts, "f52_inter2l_pts.txt.hex");

fn drain_interleave(f: &mut InterleaveFilter) -> Vec<AVFrame> {
    let mut out = Vec::new();
    while let InterleaveOut::Frame(fr) = f.process().unwrap() {
        out.push(fr);
    }
    out
}

#[test]
fn interleave_oracle() {
    let mut f = InterleaveFilter::parse("n=2").unwrap();
    f.in_time_bases = vec![TB; 2];
    for fr in input_frames_yuv0() {
        f.push(0, fr).unwrap();
    }
    for fr in input_frames_yuv1() {
        f.push(1, fr).unwrap();
    }
    f.eof_input(0).unwrap();
    let out = drain_interleave(&mut f);
    assert_bytes_eq("interleave2 payload", &raw_of(&out), &inter2_raw());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(
        pts_text(AVRational::new(1, 1_000_000), &pts),
        text_of(&inter2_pts())
    );
}

#[test]
fn interleave_shortest_oracle() {
    let mut f = InterleaveFilter::parse("n=2:duration=shortest").unwrap();
    f.in_time_bases = vec![TB; 2];
    for fr in input_frames_yuv0() {
        f.push(0, fr).unwrap();
    }
    for fr in input_frames_yuv1s() {
        f.push(1, fr).unwrap();
    }
    f.eof_input(1).unwrap();
    let out = drain_interleave(&mut f);
    assert!(f.out_eof, "shortest duration stops at the first EOF");
    assert_eq!(out.len(), 8);
    assert_bytes_eq("interleave shortest payload", &raw_of(&out), &inter2s_raw());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(
        pts_text(AVRational::new(1, 1_000_000), &pts),
        text_of(&inter2s_pts())
    );
}

#[test]
fn interleave_longest_oracle() {
    // duration=longest keeps emitting input 0's frames after input 1 ended.
    let mut f = InterleaveFilter::parse("n=2:duration=longest").unwrap();
    f.in_time_bases = vec![TB; 2];
    for fr in input_frames_yuv0() {
        f.push(0, fr).unwrap();
    }
    for fr in input_frames_yuv1s() {
        f.push(1, fr).unwrap();
    }
    f.eof_input(1).unwrap();
    let out = drain_interleave(&mut f);
    assert_eq!(out.len(), 10);
    assert_bytes_eq("interleave longest payload", &raw_of(&out), &inter2l_raw());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(
        pts_text(AVRational::new(1, 1_000_000), &pts),
        text_of(&inter2l_pts())
    );
    // Input 0 EOF then ends the stream.
    f.eof_input(0).unwrap();
    assert!(matches!(f.process().unwrap(), InterleaveOut::Eof));
}

#[test]
fn interleave_config_output_sar() {
    let mut f = InterleaveFilter::parse("n=2").unwrap();
    let a = VideoParams::new(64, 48, AVRational::new(1, 1));
    let b = VideoParams::new(64, 48, AVRational::new(2, 1));
    assert_eq!(f.config_output(&[a, b]), Err(-22));
    assert!(f.logs[0].contains("do not match"));
    let mut f = InterleaveFilter::parse("n=2").unwrap();
    assert!(f.config_output(&[a, a]).is_ok());

    let f = InterleaveFilter::parse_audio("").unwrap();
    assert_eq!(f.name(), "ainterleave");
    assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
}

// ------------------------------------------------------------------ concat

fixture!(concat2_raw, "f52_concat2_yuv420p_12f.hex");
fixture!(concat2_pts, "f52_concat2_pts.txt.hex");

#[test]
fn concat_oracle() {
    let mut f = ConcatFilter::parse("n=2:v=1").unwrap();
    let mut out = Vec::new();
    for fr in input_frames_yuv0() {
        let (out_no, f2) = f.push(0, fr, TB).unwrap().unwrap();
        assert_eq!(out_no, 0);
        out.push(f2);
    }
    assert!(f.eof_input(0, 6, TB).unwrap().is_empty());
    for fr in input_frames_yuv1() {
        let (out_no, f2) = f.push(1, fr, TB).unwrap().unwrap();
        assert_eq!(out_no, 0);
        out.push(f2);
    }
    // Last segment: the output status carries delta_ts + rescaled EOF pts.
    assert_eq!(f.eof_input(1, 6, TB).unwrap(), vec![(0, 2_400_000)]);

    assert_bytes_eq("concat payload", &raw_of(&out), &concat2_raw());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(
        pts_text(AVRational::new(1, 1_000_000), &pts),
        text_of(&concat2_pts())
    );
}

#[test]
fn concat_multistream_and_next() {
    let mut f = ConcatFilter::parse("n=2:v=2").unwrap();
    assert_eq!(f.inputs().len(), 4);
    assert_eq!(f.outputs().len(), 2);
    // Input order is per segment: in0:v0, in0:v1, in1:v0, in1:v1.
    assert_eq!(f.inputs()[1].name, "in0:v1");
    assert_eq!(f.inputs()[2].name, "in1:v0");
    assert_eq!(f.outputs()[1].name, "out:v1");

    // "next" flushes the current segment and advances.
    assert!(f.process_command("next").is_ok());
    assert_eq!(f.cur_idx, 2);
    assert!(f.logs.iter().any(|l| l == "Command received: next"));
    // No next segment once the last one is active.
    assert_eq!(f.process_command("next"), Err(-22));
    assert!(f.logs.iter().any(|l| l == "There is no next segment"));
    assert_eq!(f.process_command("bogus"), Err(-38));
}

#[test]
fn concat_formats_and_pads() {
    let f = ConcatFilter::parse("").unwrap();
    assert_eq!(f.inputs()[0].media_type, MEDIA_VIDEO);
    assert_eq!(f.outputs()[0].media_type, MEDIA_VIDEO);
    assert!(f.inputs()[0].formats.is_empty());
    assert!(f.outputs()[0].formats.is_empty());
    // Audio streams are a documented ENOSYS.
    assert_eq!(ConcatFilter::parse("a=1").err(), Some(-38));
    // v=0 is accepted literally.
    let mut f = ConcatFilter::parse("v=0").unwrap();
    assert!(f.inputs().is_empty());
    assert!(f.outputs().is_empty());
    assert_eq!(f.push(0, AVFrame::new(), TB).err(), Some(-22));
}

// ------------------------------------------------------------------- bench

fixture!(bench_raw, "f52_bench_yuv420p_6f.hex");

#[test]
fn bench_oracle_payload() {
    // The oracle chain: bench=action=start,bench=action=stop.
    let mut start = BenchFilter::parse("action=start").unwrap();
    let mut stop = BenchFilter::parse("action=stop").unwrap();
    let mut out = Vec::new();
    for (i, fr) in input_frames_yuv0().into_iter().enumerate() {
        let t = 1_000_000 + i as i64 * 1000;
        let tagged = start.push_at(fr, t);
        out.push(stop.push_at(tagged, t + 500));
    }
    assert_bytes_eq("bench payload", &raw_of(&out), &bench_raw());
    assert_eq!(stop.n, 6);
    assert_eq!(stop.logs.len(), 6);
    assert!(stop.logs[0].starts_with("t:0.000500 avg:0.000500 max:0.000500 min:0.000500"));
}

#[test]
fn bench_audio_variant() {
    let f = BenchFilter::parse_audio("action=stop").unwrap();
    assert_eq!(f.name(), "abench");
    assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
    assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
}

// --------------------------------------------------------------------- cue

fixture!(cue_pts, "f52_cue_pts.txt.hex");
fixture!(cue2_pts, "f52_cue2_pts.txt.hex");

fn run_cue(args: &str) -> Vec<AVFrame> {
    let mut f = CueFilter::parse(args).unwrap();
    f.in_tb = TB;
    f.time_override = Some(10_000_000);
    let mut out = Vec::new();
    for fr in input_frames_yuv0() {
        f.push(fr);
        if let Some(o) = f.process().unwrap() {
            out.push(o);
        }
    }
    out
}

#[test]
fn cue_oracle() {
    let out = run_cue("");
    assert_bytes_eq("cue payload", &raw_of(&out), &in0_yuv());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(pts_text(TB, &pts), text_of(&cue_pts()));

    let out = run_cue("preroll=0.4:buffer=0.2");
    assert_bytes_eq("cue2 payload", &raw_of(&out), &in0_yuv());
    let pts: Vec<i64> = out.iter().map(|f| f.pts).collect();
    assert_eq!(pts_text(TB, &pts), text_of(&cue2_pts()));
}

#[test]
fn cue_audio_variant() {
    let f = CueFilter::parse_audio("").unwrap();
    assert_eq!(f.name(), "acue");
    assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
    assert_eq!(f.outputs()[0].media_type, MEDIA_AUDIO);
}

// ------------------------------------------------------------------ options

#[test]
fn option_ranges_accepted_and_rejected() {
    // Ranges from each AVOption table.
    assert!(SplitFilter::parse("outputs=1").is_ok());
    assert!(SplitFilter::parse("outputs=0").is_err());
    assert!(SplitFilter::parse("outputs=-1").is_err());

    assert!(InterleaveFilter::parse("n=1").is_ok());
    assert!(InterleaveFilter::parse("n=0").is_err());
    assert!(InterleaveFilter::parse("duration=0").is_ok());
    assert!(InterleaveFilter::parse("duration=2").is_ok());
    assert!(InterleaveFilter::parse("duration=3").is_err());

    assert!(ConcatFilter::parse("n=1:v=0:a=0").is_ok());
    assert!(ConcatFilter::parse("n=0").is_err());
    assert!(ConcatFilter::parse("unsafe=true").is_ok());
    assert!(ConcatFilter::parse("unsafe=2").is_err());

    assert!(BenchFilter::parse("action=start").is_ok());
    assert!(BenchFilter::parse("action=1").is_ok());
    assert!(BenchFilter::parse("action=2").is_err());

    assert!(CueFilter::parse("cue=0").is_ok());
    assert!(CueFilter::parse("cue=-1").is_err());
    assert!(CueFilter::parse("preroll=-0.1").is_err());
    assert!(CueFilter::parse("buffer=1.5").is_ok());
    assert!(CueFilter::parse("bogus=1").is_err());
}

#[test]
fn filter_names_and_pads() {
    let video: [Box<dyn FilterInstance>; 3] = [
        SplitFilter::parse("").unwrap(),
        InterleaveFilter::parse("").unwrap(),
        ConcatFilter::parse("").unwrap(),
    ];
    for f in &video {
        assert!(!f.inputs().is_empty());
        assert!(!f.outputs().is_empty());
        assert_eq!(f.inputs()[0].media_type, MEDIA_VIDEO);
        assert_eq!(f.outputs()[0].media_type, MEDIA_VIDEO);
    }
    assert_eq!(video[0].name(), "split");
    assert_eq!(video[1].name(), "interleave");
    assert_eq!(video[2].name(), "concat");
}
