//! Oracle differential for the filters57 filters (deesser, virtualbass,
//! agate, aexciter, crossfeed).
//!
//! Fixtures under `tests/fixtures/` (`f57_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w176_filters57`
//! from a pinned stereo input (44100 Hz, 0.05 s, 2205 samples,
//! `env(t)*(sin(2*PI*440*t)+...)` with a piecewise envelope
//! `0.9/0.02/0.6/0.01` so the gate opens and closes) or a mono variant of the
//! left expression, every run with `-cpuflags 0 -filter_threads 1` and an
//! explicit chain:
//!
//! * `aformat=sample_fmts=<fmt>:channel_layouts=<layout>,<filter>[=<opts>]`
//!   (deesser/virtualbass take `dblp`; agate/aexciter/crossfeed take `dbl`).
//!
//! The packed raw inputs are replayed as 500-sample frames in this test;
//! every fixture was re-checked to be invariant under the input framing
//! (re-running the oracle with `asetnsamples=n=333:p=0` inserted gives the
//! same bytes), so frame boundaries cannot hide a state bug. Every
//! comparison is byte-exact over the full raw stream; no ffmpeg is needed at
//! test time.
//!
//! `crossfeed` block-mode fixtures use block sizes that divide the input
//! length exactly (245/441/735), because upstream's partial final block path
//! reads past the last input frame (see the filter module docs).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters57::{
    AExciterFilter, AGateFilter, CrossfeedFilter, DEESSER_MODE_ESS, DEESSER_MODE_IN,
    DEESSER_MODE_OUT, DeesserFilter, VirtualBassFilter,
};
use rustmpeg_filter::graph::{Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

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

// ------------------------------------------------------------------ inputs

const SR: i32 = 44100;
const FRAME_NS: usize = 500;

fn in_raw() -> Vec<u8> {
    unhex(include_str!("fixtures/f57_in.hex"))
}

fn in_mono() -> Vec<u8> {
    unhex(include_str!("fixtures/f57_in_mono.hex"))
}

fn audio_link(fmt: i32, ch: usize, layout: u64) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = ch as i32;
    l.sample_rate = SR;
    l.channel_layout = layout;
    l.time_base = AVRational::new(1, SR);
    l
}

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * ch * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = if ch == 1 { 4 } else { 3 };
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
    if av_sample_fmt_is_planar(fmt) {
        for c in 0..ch {
            let mut buf = vec![0u8; ns * bps];
            for i in 0..ns {
                let so = (i * ch + c) * bps;
                buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]);
            }
            f.linesize[c] = buf.len() as i32;
            f.buf[c] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = raw[..ns * ch * bps].to_vec();
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    f
}

/// Serialize a frame back to packed (interleaved) little-endian samples.
fn frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ns = f.nb_samples.max(0) as usize;
    let ch = f.channels.max(1) as usize;
    if av_sample_fmt_is_planar(fmt) {
        let mut out = vec![0u8; ns * ch * bps];
        for c in 0..ch {
            let p = f.plane(c);
            for i in 0..ns {
                let dof = (i * ch + c) * bps;
                out[dof..dof + bps].copy_from_slice(&p[i * bps..(i + 1) * bps]);
            }
        }
        out
    } else {
        let p = f.plane(0);
        p[..ns * ch * bps].to_vec()
    }
}

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * ch * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (ch * bps);
            let mut f = frame_from_packed(chunk, fmt, ch, n);
            f.pts = (i * ns) as i64;
            f
        })
        .collect()
}

/// Push a whole stream through a [`FilterInstance`] and pack the output.
fn run_filter(f: &mut dyn FilterInstance, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
    f.configure(link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        let o = f.filter_frame(link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    out
}

/// Like [`run_filter`] but flushes the look-ahead tail of crossfeed.
fn run_crossfeed(f: &mut CrossfeedFilter, link: &Link, frames: Vec<AVFrame>) -> Vec<u8> {
    f.configure(link).unwrap();
    let mut out = Vec::new();
    for fr in frames {
        let o = f.filter_frame(link, fr).unwrap();
        out.extend(frame_to_packed(&o));
    }
    for fr in f.drain() {
        out.extend(frame_to_packed(&fr));
    }
    out
}

// =============================================================== deesser

fn run_deesser(args: &str) -> Vec<u8> {
    let mut f = DeesserFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_raw(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS))
}

fn run_deesser_mono(args: &str) -> Vec<u8> {
    let mut f = DeesserFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 1, 4);
    run_filter(&mut *f, &link, split_frames(&in_mono(), AV_SAMPLE_FMT_DBLP, 1, FRAME_NS))
}

#[test]
fn deesser_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f57_deesser_default.hex")),
        ("i=0.5", "i=0.5", include_str!("fixtures/f57_deesser_i05.hex")),
        ("i=0.9", "i=0.9", include_str!("fixtures/f57_deesser_i09.hex")),
        ("f=0.8", "f=0.8", include_str!("fixtures/f57_deesser_f08.hex")),
        ("i=0.8:m=0.2", "i=0.8:m=0.2", include_str!("fixtures/f57_deesser_im.hex")),
        ("s=i", "s=i", include_str!("fixtures/f57_deesser_in.hex")),
        ("s=e", "s=e", include_str!("fixtures/f57_deesser_ess.hex")),
        (
            "all",
            "i=0.7:m=0.9:f=0.3:s=e",
            include_str!("fixtures/f57_deesser_all.hex"),
        ),
        ("pos", "0.6:0.7:0.4:2", include_str!("fixtures/f57_deesser_pos.hex")),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_deesser(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_deesser_mono("i=0.5"),
        &unhex(include_str!("fixtures/f57_deesser_mono.hex")),
    );
}

#[test]
fn deesser_mode_constants() {
    assert_eq!(DEESSER_MODE_IN, 0);
    assert_eq!(DEESSER_MODE_OUT, 1);
    assert_eq!(DEESSER_MODE_ESS, 2);
}

// ============================================================ virtualbass

fn run_virtualbass(args: &str) -> Vec<u8> {
    let mut f = VirtualBassFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_raw(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS))
}

#[test]
fn virtualbass_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f57_vb_default.hex")),
        ("cutoff=100", "cutoff=100", include_str!("fixtures/f57_vb_cut100.hex")),
        ("cutoff=500", "cutoff=500", include_str!("fixtures/f57_vb_cut500.hex")),
        ("strength=0.5", "strength=0.5", include_str!("fixtures/f57_vb_str05.hex")),
        ("strength=1.5", "strength=1.5", include_str!("fixtures/f57_vb_str15.hex")),
        ("400:2", "400:2", include_str!("fixtures/f57_vb_mix.hex")),
        ("pos", "300:1", include_str!("fixtures/f57_vb_pos.hex")),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_virtualbass(args), &unhex(want));
    }
}

#[test]
fn virtualbass_outputs_2point1() {
    let mut f = VirtualBassFilter::parse("").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    f.configure(&link).unwrap();
    let frames = split_frames(&in_raw(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS);
    let out = f.filter_frame(&link, frames.into_iter().next().unwrap()).unwrap();
    assert_eq!(out.channels, 3);
    assert_eq!(out.channel_layout, 0xB);
    assert_eq!(out.ch_layout.nb_channels, 3);
}

// ================================================================== agate

fn run_agate(args: &str) -> Vec<u8> {
    let mut f = AGateFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_raw(), AV_SAMPLE_FMT_DBL, 2, FRAME_NS))
}

fn run_agate_mono(args: &str) -> Vec<u8> {
    let mut f = AGateFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 1, 4);
    run_filter(&mut *f, &link, split_frames(&in_mono(), AV_SAMPLE_FMT_DBL, 1, FRAME_NS))
}

#[test]
fn agate_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f57_agate_default.hex")),
        ("threshold=0.05", "threshold=0.05", include_str!("fixtures/f57_agate_thr005.hex")),
        ("threshold=0.5", "threshold=0.5", include_str!("fixtures/f57_agate_thr05.hex")),
        ("ratio=10", "ratio=10", include_str!("fixtures/f57_agate_ratio10.hex")),
        ("attack=1:release=10", "attack=1:release=10", include_str!("fixtures/f57_agate_ar.hex")),
        ("mode=upward", "mode=upward", include_str!("fixtures/f57_agate_up.hex")),
        ("detection=peak", "detection=peak", include_str!("fixtures/f57_agate_peak.hex")),
        ("link=maximum", "link=maximum", include_str!("fixtures/f57_agate_max.hex")),
        ("makeup=2", "makeup=2", include_str!("fixtures/f57_agate_makeup.hex")),
        ("knee=8", "knee=8", include_str!("fixtures/f57_agate_knee8.hex")),
        ("range=1", "range=1", include_str!("fixtures/f57_agate_range.hex")),
        ("level_sc=0.5", "level_sc=0.5", include_str!("fixtures/f57_agate_lvlsc.hex")),
        (
            "pos",
            "1:1:0.2:0.3:4:5:50:2:3:0:1:2",
            include_str!("fixtures/f57_agate_pos.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_agate(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_agate_mono("threshold=0.05"),
        &unhex(include_str!("fixtures/f57_agate_mono.hex")),
    );
}

/// `level_sc` is accepted but `agate` never reads it (only `sidechaingate`
/// does): the output is identical to the default.
#[test]
fn agate_level_sc_is_unused() {
    assert_eq!(run_agate("level_sc=0.5"), run_agate(""));
}

// =============================================================== aexciter

fn run_aexciter(args: &str) -> Vec<u8> {
    let mut f = AExciterFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_raw(), AV_SAMPLE_FMT_DBL, 2, FRAME_NS))
}

fn run_aexciter_mono(args: &str) -> Vec<u8> {
    let mut f = AExciterFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 1, 4);
    run_filter(&mut *f, &link, split_frames(&in_mono(), AV_SAMPLE_FMT_DBL, 1, FRAME_NS))
}

#[test]
fn aexciter_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f57_aexc_default.hex")),
        ("drive=1", "drive=1", include_str!("fixtures/f57_aexc_drive1.hex")),
        ("blend=5", "blend=5", include_str!("fixtures/f57_aexc_blend5.hex")),
        ("freq=2000", "freq=2000", include_str!("fixtures/f57_aexc_freq2000.hex")),
        ("ceil=12000", "ceil=12000", include_str!("fixtures/f57_aexc_ceil12000.hex")),
        ("amount=4", "amount=4", include_str!("fixtures/f57_aexc_amount4.hex")),
        ("listen=1", "listen=1", include_str!("fixtures/f57_aexc_listen.hex")),
        (
            "level_in=2:level_out=0.5",
            "level_in=2:level_out=0.5",
            include_str!("fixtures/f57_aexc_levels.hex"),
        ),
        (
            "pos",
            "2:0.5:2:5:3:3000:15000:1",
            include_str!("fixtures/f57_aexc_pos.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_aexciter(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_aexciter_mono("drive=2"),
        &unhex(include_str!("fixtures/f57_aexc_mono.hex")),
    );
}

// ============================================================== crossfeed

fn run_crossfeed_args(args: &str) -> Vec<u8> {
    let mut f = CrossfeedFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 2, 3);
    run_crossfeed(&mut f, &link, split_frames(&in_raw(), AV_SAMPLE_FMT_DBL, 2, FRAME_NS))
}

#[test]
fn crossfeed_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f57_xf_default.hex")),
        ("strength=0.8", "strength=0.8", include_str!("fixtures/f57_xf_str08.hex")),
        ("range=0", "range=0", include_str!("fixtures/f57_xf_range0.hex")),
        ("slope=0.1", "slope=0.1", include_str!("fixtures/f57_xf_slope01.hex")),
        (
            "levels",
            "level_in=0.5:level_out=0.5",
            include_str!("fixtures/f57_xf_levels.hex"),
        ),
        (
            "pos",
            "0.6:0.2:0.3:0.7:0.8:0",
            include_str!("fixtures/f57_xf_pos.hex"),
        ),
        ("block=245", "block_size=245", include_str!("fixtures/f57_xf_blk245.hex")),
        ("block=441", "block_size=441", include_str!("fixtures/f57_xf_blk441.hex")),
        (
            "block=735+opts",
            "block_size=735:strength=0.8:range=0.2",
            include_str!("fixtures/f57_xf_blk735s.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_crossfeed_args(args), &unhex(want));
    }
}
