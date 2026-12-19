//! Oracle differential for the filters58 filters (acrusher, asubboost,
//! alimiter, mcompand, drmeter).
//!
//! Fixtures under `tests/fixtures/` (`f58_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w180_filters58`
//! from `aevalsrc` stereo/mono expressions (44100 Hz, 0.05 s = 2205 samples,
//! or 0.1 s for drmeter so several analysis blocks complete), every run with
//! `-cpuflags 0 -filter_threads 1 -fps_mode passthrough` and an explicit
//! chain:
//!
//! * `aformat=sample_fmts=<fmt>:channel_layouts=<layout>,<filter>[=<opts>]`
//!   (`acrusher`/`alimiter` take `dbl`, `asubboost`/`mcompand` take `dblp`,
//!   `drmeter` takes `fltp`/`flt`).
//!
//! The packed raw inputs are replayed as 1024-sample frames (the default
//! `aevalsrc` framing) in this test. Frame boundaries are irrelevant for
//! `acrusher`, `asubboost`, `alimiter` and `drmeter`, and for `mcompand`
//! they are only observable in the partial last frame: upstream shares
//! `Crossover.pos` between the channels of a band while `previous[]` is per
//! channel, so a frame whose length is not a multiple of the ring size
//! reads the mirrored ring out of phase (full frames are invariant). The
//! fixtures therefore pin the oracle framing. Every comparison is
//! byte-exact over the full raw stream; no ffmpeg is needed at test time.
//!
//! `drmeter` passes the samples through untouched: the test checks both the
//! raw stream and the `av_log` values (rendered with C `%g`, compared with
//! the oracle's stderr text).

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::FilterInstance;
use rustmpeg_filter::filters58::{
    ACRUSHER_MODE_LOG, ACrusherFilter, ALimiterFilter, ASubBoostFilter, DRMeterFilter,
    MCompandFilter,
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
const FRAME_NS: usize = 1024;

fn in_dbl() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_dbl.hex"))
}
fn in_dblp() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_dblp.hex"))
}
fn in_dbl_mono() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_dbl_mono.hex"))
}
fn in_dblp_mono() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_dblp_mono.hex"))
}
fn in_fltp_long() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_fltp_long.hex"))
}
fn in_flt_long() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_flt_long.hex"))
}
fn in_fltp_mono_long() -> Vec<u8> {
    unhex(include_str!("fixtures/f58_in_fltp_mono_long.hex"))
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

fn layout_of(ch: usize) -> u64 {
    if ch == 1 { 4 } else { 3 }
}

// =============================================================== acrusher

fn run_acrusher(args: &str) -> Vec<u8> {
    let mut f = ACrusherFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, 2, FRAME_NS))
}

fn run_acrusher_mono(args: &str) -> Vec<u8> {
    let mut f = ACrusherFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 1, 4);
    run_filter(&mut *f, &link, split_frames(&in_dbl_mono(), AV_SAMPLE_FMT_DBL, 1, FRAME_NS))
}

#[test]
fn acrusher_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f58_acr_default.hex")),
        ("bits=2", "bits=2", include_str!("fixtures/f58_acr_bits2.hex")),
        ("bits=16", "bits=16", include_str!("fixtures/f58_acr_bits16.hex")),
        ("mix=0", "mix=0", include_str!("fixtures/f58_acr_mix0.hex")),
        ("mode=log", "mode=log", include_str!("fixtures/f58_acr_log.hex")),
        (
            "log-all",
            "mode=log:bits=4:mix=0.8:aa=0.25:dc=1.5",
            include_str!("fixtures/f58_acr_log_all.hex"),
        ),
        ("dc=2:aa=0", "dc=2:aa=0", include_str!("fixtures/f58_acr_dc2_aa0.hex")),
        ("aa=1", "aa=1", include_str!("fixtures/f58_acr_aa1.hex")),
        (
            "samples=10",
            "samples=10",
            include_str!("fixtures/f58_acr_samples10.hex"),
        ),
        (
            "lfo",
            "lfo=1:lforate=5:lforange=50",
            include_str!("fixtures/f58_acr_lfo.hex"),
        ),
        (
            "lfo2",
            "lfo=1:samples=20:lforate=0.5:lforange=100",
            include_str!("fixtures/f58_acr_lfo2.hex"),
        ),
        (
            "pos",
            "2:3:5:0.25:1:1.5:0.75:4:0:10:2",
            include_str!("fixtures/f58_acr_pos.hex"),
        ),
        (
            "levels",
            "level_in=2:level_out=0.5",
            include_str!("fixtures/f58_acr_levels.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_acrusher(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_acrusher_mono("bits=4"),
        &unhex(include_str!("fixtures/f58_acr_mono.hex")),
    );
}

#[test]
fn acrusher_mode_constants() {
    assert_eq!(ACRUSHER_MODE_LOG, 1);
    assert_eq!(ACrusherFilter::parse("mode=log").unwrap().mode, ACRUSHER_MODE_LOG);
}

// =============================================================== asubboost

fn run_asubboost(args: &str) -> Vec<u8> {
    let mut f = ASubBoostFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    run_filter(&mut *f, &link, split_frames(&in_dblp(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS))
}

fn run_asubboost_mono(args: &str) -> Vec<u8> {
    let mut f = ASubBoostFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 1, 4);
    run_filter(&mut *f, &link, split_frames(&in_dblp_mono(), AV_SAMPLE_FMT_DBLP, 1, FRAME_NS))
}

#[test]
fn asubboost_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f58_asb_default.hex")),
        ("cutoff=50", "cutoff=50", include_str!("fixtures/f58_asb_cut50.hex")),
        ("cutoff=900", "cutoff=900", include_str!("fixtures/f58_asb_cut900.hex")),
        ("boost=12", "boost=12", include_str!("fixtures/f58_asb_boost12.hex")),
        ("decay=0.5", "decay=0.5", include_str!("fixtures/f58_asb_decay05.hex")),
        ("feedback=0.5", "feedback=0.5", include_str!("fixtures/f58_asb_fb05.hex")),
        ("delay=1", "delay=1", include_str!("fixtures/f58_asb_delay1.hex")),
        ("delay=100", "delay=100", include_str!("fixtures/f58_asb_delay100.hex")),
        ("slope=1e-4", "slope=0.0001", include_str!("fixtures/f58_asb_slope.hex")),
        (
            "dry/wet",
            "dry=0.5:wet=0.5",
            include_str!("fixtures/f58_asb_drywet.hex"),
        ),
        ("channels=FL", "channels=FL", include_str!("fixtures/f58_asb_ch_fl.hex")),
        (
            "channels=mono",
            "channels=mono",
            include_str!("fixtures/f58_asb_ch_mono.hex"),
        ),
        (
            "pos",
            "0.5:0.5:3:0.2:0.5:200:0.7:30:all",
            include_str!("fixtures/f58_asb_pos.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_asubboost(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_asubboost_mono(""),
        &unhex(include_str!("fixtures/f58_asb_mono.hex")),
    );
}

/// `channels=mono` excludes both stereo channels: the output equals the input.
#[test]
fn asubboost_bypass_all() {
    assert_eq!(run_asubboost("channels=mono"), in_dblp());
}

// ================================================================ alimiter

fn run_alimiter(args: &str) -> Vec<u8> {
    let mut f = ALimiterFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 2, 3);
    let mut out = run_filter(
        &mut *f,
        &link,
        split_frames(&in_dbl(), AV_SAMPLE_FMT_DBL, 2, FRAME_NS),
    );
    for fr in f.drain() {
        out.extend(frame_to_packed(&fr));
    }
    out
}

fn run_alimiter_mono(args: &str) -> Vec<u8> {
    let mut f = ALimiterFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBL, 1, 4);
    let mut out = run_filter(
        &mut *f,
        &link,
        split_frames(&in_dbl_mono(), AV_SAMPLE_FMT_DBL, 1, FRAME_NS),
    );
    for fr in f.drain() {
        out.extend(frame_to_packed(&fr));
    }
    out
}

#[test]
fn alimiter_oracle() {
    let cases: &[(&str, &str, &str)] = &[
        ("default", "", include_str!("fixtures/f58_alm_default.hex")),
        ("limit=0.5", "limit=0.5", include_str!("fixtures/f58_alm_limit05.hex")),
        ("limit=0.1", "limit=0.1", include_str!("fixtures/f58_alm_limit01.hex")),
        ("attack=0.1", "attack=0.1", include_str!("fixtures/f58_alm_attack01.hex")),
        ("attack=80", "attack=80", include_str!("fixtures/f58_alm_attack80.hex")),
        ("release=1", "release=1", include_str!("fixtures/f58_alm_rel1.hex")),
        (
            "release=8000",
            "release=8000",
            include_str!("fixtures/f58_alm_rel8000.hex"),
        ),
        ("level=0", "level=0", include_str!("fixtures/f58_alm_nolevel.hex")),
        ("asc=1", "asc=1", include_str!("fixtures/f58_alm_asc.hex")),
        (
            "asc=1:asc_level=0.7",
            "asc=1:asc_level=0.7",
            include_str!("fixtures/f58_alm_asc07.hex"),
        ),
        ("latency=1", "latency=1", include_str!("fixtures/f58_alm_lat.hex")),
        (
            "latency=1:limit=0.3",
            "latency=1:limit=0.3",
            include_str!("fixtures/f58_alm_lat_limit.hex"),
        ),
        (
            "levels",
            "level_in=2:level_out=0.5",
            include_str!("fixtures/f58_alm_levels.hex"),
        ),
        (
            "pos",
            "2:0.5:0.4:2:20:1:0.3:1:0",
            include_str!("fixtures/f58_alm_pos.hex"),
        ),
    ];
    for (name, args, want) in cases {
        assert_bytes_eq(name, &run_alimiter(args), &unhex(want));
    }
    assert_bytes_eq(
        "mono",
        &run_alimiter_mono(""),
        &unhex(include_str!("fixtures/f58_alm_mono.hex")),
    );
}

// ================================================================ mcompand

fn mcp_args(a: &str) -> String {
    format!("args='{a}'")
}

fn run_mcompand_hex(args: &str, want: &str) {
    let mut f = MCompandFilter::parse(args).unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 2, 3);
    let got = run_filter(
        &mut *f,
        &link,
        split_frames(&in_dblp(), AV_SAMPLE_FMT_DBLP, 2, FRAME_NS),
    );
    assert_bytes_eq(args, &got, &unhex(want));
}

#[test]
fn mcompand_oracle() {
    run_mcompand_hex("", include_str!("fixtures/f58_mcp_default.hex"));
    run_mcompand_hex(
        &mcp_args("0.005,0.1 6 -47/-40,-34/-34,-17/-33 0"),
        include_str!("fixtures/f58_mcp_one.hex"),
    );
    run_mcompand_hex(
        &mcp_args(
            "0.005,0.1 6 -47/-40,-34/-34,-17/-33 1000 | 0.003,0.05 6 -47/-40,-34/-34,-17/-33 5000",
        ),
        include_str!("fixtures/f58_mcp_two.hex"),
    );
    run_mcompand_hex(
        &mcp_args(
            "0.005,0.1 6 -47/-40,-34/-34,-17/-33 1000 0.01 | 0.003,0.05 6 -47/-40,-34/-34,-17/-33 5000 0.005",
        ),
        include_str!("fixtures/f58_mcp_delay.hex"),
    );
    run_mcompand_hex(
        &mcp_args("0.005,0.1 6 -47/-40,-34/-34,-17/-33 1000 0.01 5 3"),
        include_str!("fixtures/f58_mcp_vol.hex"),
    );
    run_mcompand_hex(
        &mcp_args("0.005,0.1 6 -47/-40,-34/-34,-17/-33 0 0.005"),
        include_str!("fixtures/f58_mcp_zero.hex"),
    );
    run_mcompand_hex(
        &mcp_args("0.01,0.2 4 -30/-20,-10/-10,0/-5 2000"),
        include_str!("fixtures/f58_mcp_curve.hex"),
    );
}

#[test]
fn mcompand_mono() {
    let mut f = MCompandFilter::parse("").unwrap();
    let link = audio_link(AV_SAMPLE_FMT_DBLP, 1, 4);
    let got = run_filter(
        &mut *f,
        &link,
        split_frames(&in_dblp_mono(), AV_SAMPLE_FMT_DBLP, 1, FRAME_NS),
    );
    assert_bytes_eq("mono", &got, &unhex(include_str!("fixtures/f58_mcp_mono.hex")));
}

// ================================================================== drmeter

fn run_drmeter(
    args: &str,
    raw: &[u8],
    fmt: i32,
    ch: usize,
) -> (Vec<u8>, Vec<String>) {
    let mut f = DRMeterFilter::parse(args).unwrap();
    let link = audio_link(fmt, ch, layout_of(ch));
    let out = run_filter(&mut *f, &link, split_frames(raw, fmt, ch, FRAME_NS));
    let lines = f.stats_lines();
    (out, lines)
}

fn expect_lines(name: &str, got: &[String], want: &[&str]) {
    assert_eq!(got.len(), want.len(), "{name}: line count {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g, w, "{name}: log line");
    }
}

#[test]
fn drmeter_oracle() {
    // length=3: no window ever completes -> upstream prints nan.
    let (out, lines) = run_drmeter("", &in_fltp_long(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq(
        "default",
        &out,
        &unhex(include_str!("fixtures/f58_drm_default.hex")),
    );
    expect_lines(
        "default",
        &lines,
        &[
            "Channel 1: DR: nan",
            "Channel 2: DR: nan",
            "Overall DR: nan",
        ],
    );

    let (out, lines) = run_drmeter("length=0.012", &in_fltp_long(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq(
        "length=0.012",
        &out,
        &unhex(include_str!("fixtures/f58_drm_l012.hex")),
    );
    expect_lines(
        "length=0.012",
        &lines,
        &[
            "Channel 1: DR: 0.029556",
            "Channel 2: DR: 0.31319",
            "Overall DR: 0.171373",
        ],
    );

    let (out, lines) = run_drmeter("length=0.03", &in_fltp_long(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq(
        "length=0.03",
        &out,
        &unhex(include_str!("fixtures/f58_drm_l03.hex")),
    );
    expect_lines(
        "length=0.03",
        &lines,
        &[
            "Channel 1: DR: 0",
            "Channel 2: DR: 0.410609",
            "Overall DR: 0.205304",
        ],
    );

    // length=0.01 divides 4410 samples exactly: every block is complete and
    // the leftover sample count is 0 -> upstream prints "No data".
    let (out, lines) = run_drmeter("length=0.01", &in_fltp_long(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq(
        "length=0.01",
        &out,
        &unhex(include_str!("fixtures/f58_drm_l01.hex")),
    );
    expect_lines(
        "length=0.01",
        &lines,
        &["No data, dynamic range not measurable"],
    );

    // Packed float32 input.
    let (out, lines) = run_drmeter("length=0.012", &in_flt_long(), AV_SAMPLE_FMT_FLT, 2);
    assert_bytes_eq(
        "flt",
        &out,
        &unhex(include_str!("fixtures/f58_drm_flt.hex")),
    );
    expect_lines(
        "flt",
        &lines,
        &[
            "Channel 1: DR: 0.029556",
            "Channel 2: DR: 0.31319",
            "Overall DR: 0.171373",
        ],
    );

    // Mono.
    let (out, lines) = run_drmeter("length=0.012", &in_fltp_mono_long(), AV_SAMPLE_FMT_FLTP, 1);
    assert_bytes_eq(
        "mono",
        &out,
        &unhex(include_str!("fixtures/f58_drm_mono.hex")),
    );
    expect_lines("mono", &lines, &["Channel 1: DR: 0.717975", "Overall DR: 0.717975"]);
}





