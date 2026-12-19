//! Filter batch 56: aemphasis, atilt, acontrast, stereotools and
//! silencedetect (wave-171).
//!
//! Clean-room ports of `libavfilter/af_aemphasis.c`
//! (`CONFIG_AEMPHASIS_FILTER`), `libavfilter/af_atilt.c`
//! (`CONFIG_ATILT_FILTER`), `libavfilter/af_acontrast.c`
//! (`CONFIG_ACONTRAST_FILTER`), `libavfilter/af_stereotools.c`
//! (`CONFIG_STEREOTOOLS_FILTER`) and `libavfilter/af_silencedetect.c`
//! (`CONFIG_SILENCEDETECT_FILTER`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `aemphasis`, `atilt`, `acontrast`,
//! `stereotools` and `silencedetect`. All are deterministic scalar C once
//! `-cpuflags 0` disables SIMD and `-filter_threads 1` forces a single job;
//! none needs a GPU, an external library, a neural-network backend or a
//! codec. Every source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `aemphasis`:
//!   - `level_in` (double, default 1, range 0..64).
//!   - `level_out` (double, default 1, range 0..64).
//!   - `mode` (int, default `reproduction`=0, range 0..1, unit `mode`):
//!     `reproduction`=0, `production`=1.
//!   - `type` (int, default `cd`=4, range 0..8, unit `type`): `col`=0,
//!     `emi`=1, `bsi`=2, `riaa`=3, `cd`=4, `50fm`=5, `75fm`=6, `50kf`=7,
//!     `75kf`=8.
//!   - Positional: `level_in level_out mode type`.
//! * `atilt`:
//!   - `freq` (double, default 10000, range 20..192000).
//!   - `slope` (double, default 0, range -1..1).
//!   - `width` (double, default 1000, range 100..10000).
//!   - `order` (int, default 5, range 2..30).
//!   - `level` (double, default 1, range 0..4).
//!   - Positional: `freq slope width order level`.
//! * `acontrast`:
//!   - `contrast` (float, default 33, range 0..100).
//!   - Positional: `contrast`.
//! * `stereotools`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `level_out` (double, default 1, range 0.015625..64).
//!   - `balance_in` (double, default 0, range -1..1).
//!   - `balance_out` (double, default 0, range -1..1).
//!   - `softclip` (bool, default 0), `mutel` (bool, default 0),
//!     `muter` (bool, default 0), `phasel` (bool, default 0),
//!     `phaser` (bool, default 0).
//!   - `mode` (int, default `lr>lr`=0, range 0..10, unit `mode`):
//!     `lr>lr`=0, `lr>ms`=1, `ms>lr`=2, `lr>ll`=3, `lr>rr`=4, `lr>l+r`=5,
//!     `lr>rl`=6, `ms>ll`=7, `ms>rr`=8, `ms>rl`=9, `lr>l-r`=10.
//!   - `slev` (double, default 1, range 0.015625..64).
//!   - `sbal` (double, default 0, range -1..1).
//!   - `mlev` (double, default 1, range 0.015625..64).
//!   - `mpan` (double, default 0, range -1..1).
//!   - `base` (double, default 0, range -1..1).
//!   - `delay` (double, default 0, range -20..20).
//!   - `sclevel` (double, default 1, range 1..100).
//!   - `phase` (double, default 0, range 0..360).
//!   - `bmode_in` (int, default `balance`=0, range 0..2, unit `bmode`):
//!     `balance`=0, `amplitude`=1, `power`=2.
//!   - `bmode_out` (int, same unit, default `balance`=0, range 0..2).
//!   - Positional: all 20 non-const options in table order.
//! * `silencedetect`:
//!   - `n` / `noise` (double, default 0.001, range 0..DBL_MAX).
//!   - `d` / `duration` (duration, default 2 s, range 0..24 h).
//!   - `mono` / `m` (bool, default 0).
//!   - Positional: `n duration mono` (aliases share one offset).
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, named unit constants are accepted before the numeric form and
//! `AV_OPT_TYPE_DURATION` goes through `av_parse_time(..., duration=1)`.
//!
//! # Accepted formats
//!
//! * `aemphasis`: `AV_SAMPLE_FMT_DBLP` only (`FILTER_SINGLE_SAMPLEFMT`).
//! * `atilt`: `AV_SAMPLE_FMT_FLTP`, `AV_SAMPLE_FMT_DBLP`.
//! * `acontrast`: `AV_SAMPLE_FMT_FLT`, `AV_SAMPLE_FMT_FLTP`,
//!   `AV_SAMPLE_FMT_DBL`, `AV_SAMPLE_FMT_DBLP`.
//! * `stereotools`: `AV_SAMPLE_FMT_DBL` and `AV_CHANNEL_LAYOUT_STEREO` only
//!   (`query_formats` advertises exactly those lists).
//! * `silencedetect`: `AV_SAMPLE_FMT_DBL`, `DBLP`, `FLT`, `FLTP`, `S32`,
//!   `S32P`, `S16`, `S16P`, any channel count.
//!
//! The sample-format and channel-count constraints are advertised on the
//! [`FilterPad`] lists; a mismatching frame is rejected with `EINVAL` (the
//! C graph would have auto-inserted `aformat`/`aresample`, which is the
//! CLI's job in this crate too).
//!
//! # Port notes / limits
//!
//! * `aemphasis` allocates its 4-double-per-channel scratch state
//!   (`s->w`) zeroed on configure and keeps it across frames; the two
//!   biquads (RIAA-style `r1` and the 21 kHz brickwall) run in the exact C
//!   order, including the in-place second stage for types 0..6. Types 7/8
//!   (`50kf`/`75kf`) use the high-shelf branch and skip the brickwall, as
//!   upstream. The C `default:` label shares the RIAA case, so types 7/8
//!   still compute the RIAA `i/j/k` values; they are never read afterwards,
//!   and the port does the same.
//! * `atilt` keeps `2*30` samples of state per channel, stored in the
//!   *input sample type* exactly like C (`float` for FLTP, `double` for
//!   DBLP): the FLTP path does every arithmetic operation in `f32` with
//!   coefficients cast to `float`, the DBLP path in `f64`.
//! * `acontrast` evaluates `sinf`/`sin` on the C formulas; the `float`
//!   paths cast the `M_PI_2` product through `float` exactly like the C
//!   assignment to `float d`.
//! * `stereotools` keeps the power-of-two-free delay buffer
//!   (`FFALIGN((sr + 9)/10, 2)` doubles) and write position across frames;
//!   the delay is truncated to an even sample count
//!   (`(int)(sr * fabs(delay)/1000)`), and the read index wraps with C
//!   `%`. `inv_atan_shape`, `phase_cos_coef` and `phase_sin_coef` are
//!   computed once per configure, like `config_input`.
//! * [`SilenceDetectFilter`] is metadata-only: the frame is forwarded
//!   untouched, per-frame `lavfi.silence_*` metadata entries are set, and
//!   the INFO strings are accumulated in
//!   [`SilenceDetectFilter::log_lines`]. `drain` (also run from `uninit`)
//!   reproduces the end-of-stream flush that reports a still-open silence.
//!   Timestamps are formatted with a literal port of
//!   `av_ts_make_time_string2`, including its trailing-trim quirk.
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `stereotools` exposes the `ctx->is_disabled`
//!   pass-through as a plain [`StereoToolsFilter::disabled`] boolean; the
//!   other four have no disabled path upstream.
//! * Option values are parsed as plain decimal numbers plus the named unit
//!   constants; the full `av_expr` grammar that `opt.c` accepts for numeric
//!   values (e.g. `order=2+3`) is not implemented, consistent with the rest
//!   of this crate.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//! * Channel counts above 8 are supported through `AVFrame.extended_buf`
//!   for planar formats, matching C `extended_data`.
//!
//! # Skipped template paths
//!
//! None of the five sources has a template or per-architecture DSP file:
//! every one is scalar C and `-cpuflags 0` changes nothing (there is no
//! `x86/`, `aarch64/` or `*_template.c` companion for any of them). The
//! skipped upstream code is framework-level only:
//!
//! * all five: `query_formats` negotiation (advertised as pad lists),
//!   `ff_filter_execute` slice threading (channels are split across jobs;
//!   one job is byte-identical), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_aemphasis.c`, `af_atilt.c`, `af_acontrast.c`, `af_stereotools.c`:
//!   the `av_frame_is_writable` dance is ported with the same in-place
//!   decision (a fresh frame is processed in place, a shared one is copied).
//! * `af_silencedetect.c`: `av_frame_ref`/metadata dictionary plumbing is
//!   modelled with the crate's `AVDictionary`; the `uninit` flush is
//!   [`SilenceDetectFilter::drain`].

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal,
    clippy::module_name_repetitions,
    clippy::needless_borrow,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::suboptimal_flops,
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::neg_multiply,
    clippy::assign_op_pattern,
    clippy::manual_midpoint,
    clippy::unnecessary_literal_bound
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
    AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32P,
    av_get_bytes_per_sample, av_sample_fmt_is_planar,
};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_dict_set, av_frame_is_writable, av_parse_time, av_rescale,
    av_rescale_q,
};
use std::f64::consts::PI;

const EINVAL: i32 = -22;
const INT64_MIN: i64 = i64::MIN;

// ------------------------------------------------------------------ args
//
// Filter argument syntax: `key=value` pairs separated by ':' plus the
// positional shorthand of `ff_filter_opt_parse` (walks the AVOption table by
// unique offset).

/// Split a filter argument string on ':' outside quotes (graphparser-style).
fn split_segments(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in args.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => {
                in_single = !in_single;
                cur.push(c);
            }
            '"' if !in_single => {
                in_double = !in_double;
                cur.push(c);
            }
            ':' if !in_single && !in_double => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() || !out.is_empty() {
        out.push(cur);
    }
    out
}

fn strip_quotes(s: &str) -> String {
    let mut t = s.trim();
    loop {
        let b = t.as_bytes();
        if b.len() >= 2
            && ((b[0] == b'\'' && b[b.len() - 1] == b'\'')
                || (b[0] == b'"' && b[b.len() - 1] == b'"'))
        {
            t = t[1..t.len() - 1].trim();
        } else {
            return t.to_string();
        }
    }
}

/// `key=value`, split on the first '=' outside quotes.
fn segment_kv(seg: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, c) in seg.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '=' if !in_single && !in_double => {
                let key = seg[..i].trim();
                let valid = !key.is_empty()
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
                if valid {
                    return Some((key.to_string(), seg[i + 1..].to_string()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

/// `AV_OPT_TYPE_INT` value parsing: `opt.c` range-checks the parsed double
/// and then stores `llrint(value)`.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_FLOAT`: range-check the double, then store as float.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// C `strtol(s, &end, 10)` requiring the whole (trimmed) string to be
/// consumed; returns `None` otherwise.
fn strtol_base10(s: &str) -> Option<i64> {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut any = false;
    let mut v: i128 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        any = true;
        v = v.saturating_mul(10).saturating_add(i128::from(b[i] - b'0'));
        i += 1;
    }
    if !any || i != b.len() {
        return None;
    }
    let v = if neg { -v } else { v };
    Some(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

/// `AV_OPT_TYPE_BOOL` via `opt.c:set_string_bool` (9.1): `auto`, the
/// true/false name sets, else a full-string base-10 integer, then the
/// AVOption range check ([0,1] for every bool in this batch).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let n: i64 = if t == "auto" {
        -1
    } else if matches!(t, "true" | "y" | "yes" | "enable" | "enabled" | "on") {
        1
    } else if matches!(t, "false" | "n" | "no" | "disable" | "disabled" | "off") {
        0
    } else {
        strtol_base10(t).ok_or(EINVAL)?
    };
    if !(0..=1).contains(&n) {
        return Err(EINVAL);
    }
    Ok(n != 0)
}

/// `AV_OPT_TYPE_DURATION`: `av_parse_time(value, duration = 1)` microseconds,
/// then the AVOption range check (`opt.c` returns ERANGE; this crate maps
/// option range failures to EINVAL).
fn parse_duration_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let mut v = 0i64;
    if av_parse_time(&mut v, &strip_quotes(s), true) < 0 {
        return Err(EINVAL);
    }
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_INT` with a unit's named constants.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:ff_filter_opt_parse`.
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    let mut no_more_shorthand = false;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            if !no_more_shorthand {
                pos += 1;
            }
            continue;
        }
        let (key, val) = if let Some((k, v)) = segment_kv(&seg) {
            no_more_shorthand = true;
            (k, v)
        } else {
            if no_more_shorthand {
                return Err(EINVAL);
            }
            let k = *positional.get(pos).ok_or(EINVAL)?;
            pos += 1;
            (k.to_string(), strip_quotes(&seg))
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ------------------------------------------------------------- C helpers

fn ffmax(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

fn ffmin(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

/// `av_q2d`.
fn av_q2d(a: AVRational) -> f64 {
    f64::from(a.num) / f64::from(a.den)
}

/// `av_ts_make_time_string2` (libavutil/timestamp.c), including the
/// upstream trailing-trim quirk (`buf[0]` instead of `buf[last]`) and the
/// 32-byte `snprintf` cap.
fn ts_time_string(ts: i64, tb: AVRational) -> String {
    if ts == rustmpeg_util::AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = av_q2d(tb) * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        (-log + 5.0) as i32
    } else {
        6
    };
    let mut buf: Vec<u8> = format!("{:.*}", precision.max(0) as usize, val).into_bytes();
    buf.truncate(31);
    let mut last = buf.len().saturating_sub(1);
    while last > 0 && buf[last] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last] != b'f' && (buf[last] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    String::from_utf8_lossy(&buf[..=last]).into_owned()
}

// ---------------------------------------------------------- audio frames

fn bps_of(fmt: i32) -> usize {
    av_get_bytes_per_sample(fmt).max(0) as usize
}

fn fmt_planar(fmt: i32) -> bool {
    av_sample_fmt_is_planar(fmt)
}

fn channels_of(f: &AVFrame, link: &Link) -> usize {
    if f.channels > 0 {
        f.channels as usize
    } else if link.channels > 0 {
        link.channels as usize
    } else {
        0
    }
}

fn sample_rate_of(f: &AVFrame, link: &Link) -> i32 {
    if f.sample_rate > 0 {
        f.sample_rate
    } else {
        link.sample_rate
    }
}

fn tb_of(f: &AVFrame, link: &Link) -> AVRational {
    if f.time_base.den != 0 {
        f.time_base
    } else {
        link.time_base
    }
}

/// Link/format parameters an audio output frame is allocated with
/// (`ff_get_audio_buffer(outlink, nb_samples)`).
#[derive(Clone, Copy, Debug)]
struct AudioParams {
    format: i32,
    channels: usize,
    channel_layout: u64,
    sample_rate: i32,
    time_base: AVRational,
}

impl AudioParams {
    fn from_frame(frame: &AVFrame, link: &Link) -> Self {
        Self {
            format: frame.format,
            channels: channels_of(frame, link),
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(frame, link),
            time_base: tb_of(frame, link),
        }
    }

    /// Allocate a zeroed audio frame of `ns` samples (the local
    /// `ff_get_audio_buffer`: `av_samples_set_silence` after allocation).
    fn alloc(&self, ns: usize) -> AVFrame {
        let bps = bps_of(self.format);
        let mut out = AVFrame::new();
        out.format = self.format;
        out.channels = self.channels as i32;
        out.channel_layout = self.channel_layout;
        out.sample_rate = self.sample_rate;
        out.time_base = self.time_base;
        out.nb_samples = ns as i32;
        if fmt_planar(self.format) {
            for ch in 0..self.channels {
                let buf = vec![0u8; ns * bps];
                if ch < 8 {
                    out.linesize[ch] = buf.len() as i32;
                    out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
                } else {
                    out.extended_buf.push(AVBuffer::from_bytes(&buf));
                    out.extended_data_offset.push(0);
                }
            }
        } else {
            let buf = vec![0u8; ns * self.channels * bps];
            out.linesize[0] = buf.len() as i32;
            out.buf[0] = Some(AVBuffer::from_bytes(&buf));
        }
        out
    }
}

/// `av_frame_copy_props` subset for audio frames.
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.pkt_duration = src.pkt_duration;
    dst.duration = src.duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.channel_layout = src.channel_layout;
    dst.ch_layout = src.ch_layout.clone();
    dst.sample_rate = src.sample_rate;
    dst.channels = src.channels;
    dst.format = src.format;
    dst.metadata = src.metadata.clone();
}

fn read_i16(s: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([s[i * 2], s[i * 2 + 1]])
}

fn read_i32(s: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_f32(s: &mut [u8], i: usize, v: f32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
}

fn read_f64(s: &[u8], i: usize) -> f64 {
    f64::from_le_bytes([
        s[i * 8],
        s[i * 8 + 1],
        s[i * 8 + 2],
        s[i * 8 + 3],
        s[i * 8 + 4],
        s[i * 8 + 5],
        s[i * 8 + 6],
        s[i * 8 + 7],
    ])
}

fn write_f64(s: &mut [u8], i: usize, v: f64) {
    s[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
}

// ============================================================== aemphasis

/// `mode` unit constants (af_aemphasis.c).
pub const AEMPHASIS_MODE_REPRODUCTION: i64 = 0;
pub const AEMPHASIS_MODE_PRODUCTION: i64 = 1;
/// `type` unit constants (af_aemphasis.c).
pub const AEMPHASIS_TYPE_COL: i64 = 0;
pub const AEMPHASIS_TYPE_EMI: i64 = 1;
pub const AEMPHASIS_TYPE_BSI: i64 = 2;
pub const AEMPHASIS_TYPE_RIAA: i64 = 3;
pub const AEMPHASIS_TYPE_CD: i64 = 4;
pub const AEMPHASIS_TYPE_50FM: i64 = 5;
pub const AEMPHASIS_TYPE_75FM: i64 = 6;
pub const AEMPHASIS_TYPE_50KF: i64 = 7;
pub const AEMPHASIS_TYPE_75KF: i64 = 8;

#[derive(Clone, Copy, Debug, Default)]
struct BiquadCoeffs {
    a0: f64,
    a1: f64,
    a2: f64,
    b1: f64,
    b2: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct RiaaCurve {
    r1: BiquadCoeffs,
    brickw: BiquadCoeffs,
    use_brickw: bool,
}

/// `biquad_process()`: direct-form-II transposed biquad over `ns` samples.
fn biquad_process(
    bq: &BiquadCoeffs,
    dst: &mut [u8],
    src: &[u8],
    ns: usize,
    w: &mut [f64],
    level_in: f64,
    level_out: f64,
) {
    let (a0, a1, a2, b1, b2) = (bq.a0, bq.a1, bq.a2, bq.b1, bq.b2);
    let mut w1 = w[0];
    let mut w2 = w[1];
    for i in 0..ns {
        let n = read_f64(src, i) * level_in;
        let tmp = n - w1 * b1 - w2 * b2;
        let out = tmp * a0 + w1 * a1 + w2 * a2;
        w2 = w1;
        w1 = tmp;
        write_f64(dst, i, out * level_out);
    }
    w[0] = w1;
    w[1] = w2;
}

/// `set_highshelf_rbj()`.
fn set_highshelf_rbj(bq: &mut BiquadCoeffs, freq: f64, q: f64, peak: f64, sr: f64) {
    let a = peak.sqrt();
    let w0 = freq * 2.0 * PI / sr;
    let alpha = w0.sin() / (2.0 * q);
    let cw0 = w0.cos();
    let tmp = 2.0 * a.sqrt() * alpha;
    bq.a0 = a * ((a + 1.0) + (a - 1.0) * cw0 + tmp);
    bq.a1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw0);
    bq.a2 = a * ((a + 1.0) + (a - 1.0) * cw0 - tmp);
    let b0 = (a + 1.0) - (a - 1.0) * cw0 + tmp;
    bq.b1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw0);
    bq.b2 = (a + 1.0) - (a - 1.0) * cw0 - tmp;
    let ib0 = 1.0 / b0;
    bq.b1 *= ib0;
    bq.b2 *= ib0;
    bq.a0 *= ib0;
    bq.a1 *= ib0;
    bq.a2 *= ib0;
}

/// `set_lp_rbj()`.
fn set_lp_rbj(bq: &mut BiquadCoeffs, fc: f64, q: f64, sr: f64, gain: f64) {
    let omega = 2.0 * PI * fc / sr;
    let sn = omega.sin();
    let cs = omega.cos();
    let alpha = sn / (2.0 * q);
    let inv = 1.0 / (1.0 + alpha);

    // C: bq->a2 = bq->a0 = gain * inv * (1.0 - cs) * 0.5;
    let v = gain * inv * (1.0 - cs) * 0.5;
    bq.a2 = v;
    bq.a0 = v;
    bq.a1 = bq.a0 + bq.a0;
    bq.b1 = -2.0 * cs * inv;
    bq.b2 = (1.0 - alpha) * inv;
}

/// `freq_gain()`: magnitude response at `freq`.
fn freq_gain(c: &BiquadCoeffs, freq: f64, sr: f64) -> f64 {
    let freq = freq * 2.0 * PI / sr;
    let zr = freq.cos();
    let zi = -freq.sin();
    let num =
        (c.a0 + c.a1 * zr + c.a2 * (zr * zr - zi * zi)).hypot(c.a1 * zi + 2.0 * c.a2 * zr * zi);
    let den =
        (1.0 + c.b1 * zr + c.b2 * (zr * zr - zi * zi)).hypot(c.b1 * zi + 2.0 * c.b2 * zr * zi);
    num / den
}

/// `af_aemphasis.c` - audio emphasis / de-emphasis filter bank.
pub struct AEmphasisFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0..64).
    pub level_in: f64,
    /// `level_out` (default 1, 0..64).
    pub level_out: f64,
    /// `mode` (default `reproduction`=0, 0..1).
    pub mode: i64,
    /// `type` (default `cd`=4, 0..8).
    pub type_: i64,
    rc: RiaaCurve,
    /// `s->w`: four doubles per channel (two biquad states each).
    w: Vec<f64>,
    channels: usize,
    configured: bool,
}

impl AEmphasisFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            level_in: 1.0,
            level_out: 1.0,
            mode: AEMPHASIS_MODE_REPRODUCTION,
            type_: AEMPHASIS_TYPE_CD,
            rc: RiaaCurve::default(),
            w: Vec::new(),
            channels: 0,
            configured: false,
        };
        walk_opts(
            args,
            &["level_in", "level_out", "mode", "type"],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.0, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.0, 64.0)?,
                    "mode" => {
                        f.mode = parse_int_named(
                            val,
                            &[
                                ("reproduction", AEMPHASIS_MODE_REPRODUCTION),
                                ("production", AEMPHASIS_MODE_PRODUCTION),
                            ],
                            0.0,
                            1.0,
                        )?
                    }
                    "type" => {
                        f.type_ = parse_int_named(
                            val,
                            &[
                                ("col", AEMPHASIS_TYPE_COL),
                                ("emi", AEMPHASIS_TYPE_EMI),
                                ("bsi", AEMPHASIS_TYPE_BSI),
                                ("riaa", AEMPHASIS_TYPE_RIAA),
                                ("cd", AEMPHASIS_TYPE_CD),
                                ("50fm", AEMPHASIS_TYPE_50FM),
                                ("75fm", AEMPHASIS_TYPE_75FM),
                                ("50kf", AEMPHASIS_TYPE_50KF),
                                ("75kf", AEMPHASIS_TYPE_75KF),
                            ],
                            0.0,
                            8.0,
                        )?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let channels = link.channels.max(0) as usize;
        if channels == 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.w = vec![0.0; 4 * channels];
        self.config_input(link.sample_rate);
        self.configured = true;
        Ok(())
    }

    /// `config_input()` without the frame allocation.
    fn config_input(&mut self, sample_rate: i32) {
        let sr = f64::from(sample_rate);
        let (mut i, mut j, mut k): (f64, f64, f64);
        match self.type_ {
            0 => {
                i = 100.0;
                j = 500.0;
                k = 1590.0;
            }
            1 => {
                i = 70.0;
                j = 500.0;
                k = 2500.0;
            }
            2 => {
                i = 50.0;
                j = 353.0;
                k = 3180.0;
            }
            3 => {
                let (tau1, tau2, tau3) = (0.003180, 0.000318, 0.000075);
                i = 1.0 / (2.0 * PI * tau1);
                j = 1.0 / (2.0 * PI * tau2);
                k = 1.0 / (2.0 * PI * tau3);
            }
            4 => {
                let (tau1, tau2, tau3) = (0.000050, 0.000015, 0.0000001);
                i = 1.0 / (2.0 * PI * tau1);
                j = 1.0 / (2.0 * PI * tau2);
                k = 1.0 / (2.0 * PI * tau3);
            }
            5 => {
                let tau1 = 0.000050;
                let tau2 = tau1 / 20.0;
                let tau3 = tau1 / 50.0;
                i = 1.0 / (2.0 * PI * tau1);
                j = 1.0 / (2.0 * PI * tau2);
                k = 1.0 / (2.0 * PI * tau3);
            }
            6 => {
                let tau1 = 0.000075;
                let tau2 = tau1 / 20.0;
                let tau3 = tau1 / 50.0;
                i = 1.0 / (2.0 * PI * tau1);
                j = 1.0 / (2.0 * PI * tau2);
                k = 1.0 / (2.0 * PI * tau3);
            }
            _ => {
                // C's `default:` label shares the RIAA case body; types 7/8
                // compute these but never read them.
                let (tau1, tau2, tau3) = (0.003180, 0.000318, 0.000075);
                i = 1.0 / (2.0 * PI * tau1);
                j = 1.0 / (2.0 * PI * tau2);
                k = 1.0 / (2.0 * PI * tau3);
            }
        }

        i *= 2.0 * PI;
        j *= 2.0 * PI;
        k *= 2.0 * PI;

        let t = 1.0 / sr;

        if self.type_ == 7 || self.type_ == 8 {
            let tau = if self.type_ == 7 { 0.000050 } else { 0.000075 };
            let f = 1.0 / (2.0 * PI * tau);
            let nyq = sr * 0.5;
            let gain = (1.0 + nyq * nyq / (f * f)).sqrt();
            let cfreq = ((gain - 1.0) * f * f).sqrt();
            let mut q = 1.0;
            if self.type_ == 8 {
                q = (sr / 3269.0 + 19.5).powf(-0.25);
            }
            if self.type_ == 7 {
                q = (sr / 4750.0 + 19.5).powf(-0.25);
            }
            if self.mode == AEMPHASIS_MODE_REPRODUCTION {
                set_highshelf_rbj(&mut self.rc.r1, cfreq, q, 1.0 / gain, sr);
            } else {
                set_highshelf_rbj(&mut self.rc.r1, cfreq, q, gain, sr);
            }
            self.rc.use_brickw = false;
        } else {
            self.rc.use_brickw = true;
            let (a0, a1, a2, b1, b2);
            if self.mode == AEMPHASIS_MODE_REPRODUCTION {
                let g = 1.0 / (4.0 + 2.0 * i * t + 2.0 * k * t + i * k * t * t);
                a0 = (2.0 * t + j * t * t) * g;
                a1 = (2.0 * j * t * t) * g;
                a2 = (-2.0 * t + j * t * t) * g;
                b1 = (-8.0 + 2.0 * i * k * t * t) * g;
                b2 = (4.0 - 2.0 * i * t - 2.0 * k * t + i * k * t * t) * g;
            } else {
                let g = 1.0 / (2.0 * t + j * t * t);
                a0 = (4.0 + 2.0 * i * t + 2.0 * k * t + i * k * t * t) * g;
                a1 = (-8.0 + 2.0 * i * k * t * t) * g;
                a2 = (4.0 - 2.0 * i * t - 2.0 * k * t + i * k * t * t) * g;
                b1 = (2.0 * j * t * t) * g;
                b2 = (-2.0 * t + j * t * t) * g;
            }

            let coeffs = BiquadCoeffs { a0, a1, a2, b1, b2 };

            // Normalize to 0 dB at 1 kHz.
            let gain1khz = freq_gain(&coeffs, 1000.0, sr);
            let gc = 1.0 / gain1khz;
            self.rc.r1.a0 = coeffs.a0 * gc;
            self.rc.r1.a1 = coeffs.a1 * gc;
            self.rc.r1.a2 = coeffs.a2 * gc;
            self.rc.r1.b1 = coeffs.b1;
            self.rc.r1.b2 = coeffs.b2;
        }

        let cutfreq = ffmin(0.45 * sr, 21000.0);
        set_lp_rbj(&mut self.rc.brickw, cutfreq, 0.707, sr, 1.0);
    }
}

/// `filter_channels()` for one channel of `aemphasis`: brickwall low-pass
/// (into the same buffer) followed by the emphasis biquad, or the emphasis
/// biquad alone. `src` is never read after `dst` is written at the same
/// index, so aliasing is irrelevant; in-place callers pass a snapshot.
fn process_emphasis_channel(
    rc: &RiaaCurve,
    w: &mut [f64],
    src: &[u8],
    dst: &mut [u8],
    ns: usize,
    level_in: f64,
    level_out: f64,
) {
    if rc.use_brickw {
        biquad_process(&rc.brickw, dst, src, ns, &mut w[2..4], level_in, 1.0);
        let stage = dst.to_vec();
        biquad_process(&rc.r1, dst, &stage, ns, &mut w[0..2], 1.0, level_out);
    } else {
        biquad_process(&rc.r1, dst, src, ns, &mut w[0..2], level_in, level_out);
    }
}

impl FilterInstance for AEmphasisFilter {
    fn name(&self) -> &str {
        "aemphasis"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels == 0 || channels > self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        // Snapshot the source planes: the C filter reads a sample before
        // writing the same index, so processing a snapshot is byte-identical
        // and keeps the input alive for the non-writable copy path.
        let srcs: Vec<Vec<u8>> = (0..channels).map(|ch| frame.plane(ch).to_vec()).collect();
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        let rc = self.rc;
        let level_in = self.level_in;
        let level_out = self.level_out;

        for ch in 0..channels {
            let w = &mut self.w[ch * 4..ch * 4 + 4];
            let dst = out.plane_mut(ch);
            process_emphasis_channel(&rc, w, &srcs[ch], dst, ns, level_in, level_out);
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.w.clear();
        self.configured = false;
    }
}

// ================================================================= atilt

/// `MAX_ORDER` in af_atilt.c.
pub const ATILT_MAX_ORDER: usize = 30;

#[derive(Clone, Copy, Debug, Default)]
struct TiltCoeffs {
    g: f64,
    a1: f64,
    b0: f64,
    b1: f64,
}

/// `prewarp()`.
fn prewarp(w: f64, t: f64, wp: f64) -> f64 {
    wp * (w * t * 0.5).tan() / (wp * t * 0.5).tan()
}

/// `mz()`: zero frequency of stage `i`.
fn mz(i: usize, w0: f64, r: f64, alpha: f64) -> f64 {
    w0 * r.powf(-alpha + i as f64)
}

/// `mp()`: pole frequency of stage `i`.
fn mp(i: usize, w0: f64, r: f64) -> f64 {
    w0 * r.powf(i as f64)
}

fn mzh(i: usize, t: f64, w0: f64, r: f64, alpha: f64) -> f64 {
    prewarp(mz(i, w0, r, alpha), t, w0)
}

fn mph(i: usize, t: f64, w0: f64, r: f64) -> f64 {
    prewarp(mp(i, w0, r), t, w0)
}

/// `set_tf1s()` (the unused `alpha` argument is dropped).
fn set_tf1s(coeffs: &mut TiltCoeffs, b1: f64, b0: f64, a0: f64, w1: f64, sr: f64) {
    let c = 1.0 / (w1 * 0.5 / sr).tan();
    let d = a0 + c;

    coeffs.b1 = (b0 - b1 * c) / d;
    coeffs.b0 = (b0 + b1 * c) / d;
    coeffs.a1 = (a0 - c) / d;
    coeffs.g = a0 / b0;
}

/// `af_atilt.c` - spectral tilt filter (cascade of first-order shelves).
pub struct ATiltFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `freq` (default 10000, 20..192000).
    pub freq: f64,
    /// `slope` (default 0, -1..1).
    pub slope: f64,
    /// `width` (default 1000, 100..10000).
    pub width: f64,
    /// `order` (default 5, 2..30).
    pub order: i64,
    /// `level` (default 1, 0..4).
    pub level: f64,
    coeffs: [TiltCoeffs; ATILT_MAX_ORDER],
    /// `s->w` in the input sample type: `float` for FLTP, `double` for DBLP.
    w_f32: Vec<f32>,
    w_f64: Vec<f64>,
    channels: usize,
    configured: bool,
}

impl ATiltFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            freq: 10000.0,
            slope: 0.0,
            width: 1000.0,
            order: 5,
            level: 1.0,
            coeffs: [TiltCoeffs::default(); ATILT_MAX_ORDER],
            w_f32: Vec::new(),
            w_f64: Vec::new(),
            channels: 0,
            configured: false,
        };
        walk_opts(
            args,
            &["freq", "slope", "width", "order", "level"],
            |key, val| {
                match key {
                    "freq" => f.freq = parse_double_opt(val, 20.0, 192000.0)?,
                    "slope" => f.slope = parse_double_opt(val, -1.0, 1.0)?,
                    "width" => f.width = parse_double_opt(val, 100.0, 10000.0)?,
                    "order" => f.order = parse_int_opt(val, 2.0, ATILT_MAX_ORDER as f64)?,
                    "level" => f.level = parse_double_opt(val, 0.0, 4.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || !matches!(link.format, AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP)
        {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        let channels = link.channels.max(0) as usize;
        if channels == 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        if link.format == AV_SAMPLE_FMT_FLTP {
            self.w_f32 = vec![0.0; channels * 2 * ATILT_MAX_ORDER];
        } else {
            self.w_f64 = vec![0.0; channels * 2 * ATILT_MAX_ORDER];
        }
        self.set_filter(
            self.order as usize,
            f64::from(link.sample_rate),
            self.freq,
            self.width,
            self.slope,
        );
        self.configured = true;
        Ok(())
    }

    /// `set_filter()`.
    fn set_filter(&mut self, order: usize, sr: f64, f0: f64, bw: f64, alpha: f64) {
        let w0 = 2.0 * PI * f0;
        let f1 = f0 + bw;
        let w1 = 1.0;
        let r = (f1 / f0).powf(1.0 / (order as f64 - 1.0));
        let t = 1.0 / sr;

        for i in 0..order {
            let coeffs = &mut self.coeffs[i];
            set_tf1s(
                coeffs,
                1.0,
                mzh(i, t, w0, r, alpha),
                mph(i, t, w0, r),
                w1,
                sr,
            );
        }
    }

    /// `FILTER(fltp, float)` channel loop.
    fn filter_channel_fltp(&mut self, ch: usize, src: &[u8], dst: &mut [u8], ns: usize) {
        let order = self.order as usize;
        let level = self.level as f32;
        for b in 0..order {
            let c = self.coeffs[b];
            let g = c.g as f32;
            let a1 = c.a1 as f32;
            let b0 = c.b0 as f32;
            let b1 = c.b1 as f32;
            let w = &mut self.w_f32
                [ch * 2 * ATILT_MAX_ORDER + b * 2..ch * 2 * ATILT_MAX_ORDER + b * 2 + 2];
            for n in 0..ns {
                let sain = if b > 0 {
                    read_f32(dst, n)
                } else {
                    read_f32(src, n) * level
                };
                let saout = sain * b0 + w[0] * b1 - w[1] * a1;

                w[0] = sain;
                w[1] = saout;

                write_f32(dst, n, saout * g);
            }
        }
    }

    /// `FILTER(dblp, double)` channel loop.
    fn filter_channel_dblp(&mut self, ch: usize, src: &[u8], dst: &mut [u8], ns: usize) {
        let order = self.order as usize;
        let level = self.level;
        for b in 0..order {
            let c = self.coeffs[b];
            let g = c.g;
            let a1 = c.a1;
            let b0 = c.b0;
            let b1 = c.b1;
            let w = &mut self.w_f64
                [ch * 2 * ATILT_MAX_ORDER + b * 2..ch * 2 * ATILT_MAX_ORDER + b * 2 + 2];
            for n in 0..ns {
                let sain = if b > 0 {
                    read_f64(dst, n)
                } else {
                    read_f64(src, n) * level
                };
                let saout = sain * b0 + w[0] * b1 - w[1] * a1;

                w[0] = sain;
                w[1] = saout;

                write_f64(dst, n, saout * g);
            }
        }
    }
}

impl FilterInstance for ATiltFilter {
    fn name(&self) -> &str {
        "atilt"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        let fmt = frame.format;
        if !matches!(fmt, AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP) {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels == 0 || channels > self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let srcs: Vec<Vec<u8>> = (0..channels).map(|ch| frame.plane(ch).to_vec()).collect();
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };

        for ch in 0..channels {
            let dst = out.plane_mut(ch);
            if fmt == AV_SAMPLE_FMT_FLTP {
                self.filter_channel_fltp(ch, &srcs[ch], dst, ns);
            } else {
                self.filter_channel_dblp(ch, &srcs[ch], dst, ns);
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.w_f32.clear();
        self.w_f64.clear();
        self.configured = false;
    }
}

// ============================================================== acontrast

/// `af_acontrast.c` - simple audio dynamic range compression/expansion.
pub struct AContrastFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `contrast` (default 33, 0..100).
    pub contrast: f32,
}

impl AContrastFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[
                    AV_SAMPLE_FMT_FLT,
                    AV_SAMPLE_FMT_FLTP,
                    AV_SAMPLE_FMT_DBL,
                    AV_SAMPLE_FMT_DBLP,
                ],
            )],
            out_pads: Vec::new(),
            contrast: 33.0,
        };
        walk_opts(args, &["contrast"], |key, val| {
            match key {
                "contrast" => f.contrast = parse_float_opt(val, 0.0, 100.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || !matches!(
                link.format,
                AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBL | AV_SAMPLE_FMT_DBLP
            )
        {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `filter_flt()` / `filter_dbl()` (packed).
    fn filter_packed(&self, fmt: i32, dst: &mut [u8], src: &[u8], ns: usize, channels: usize) {
        let contrast = self.contrast / 750.0;
        if fmt == AV_SAMPLE_FMT_FLT {
            for n in 0..ns {
                for c in 0..channels {
                    let idx = n * channels + c;
                    // C: float d = src[c] * M_PI_2; (product in double).
                    let d = (f64::from(read_f32(src, idx)) * std::f64::consts::FRAC_PI_2) as f32;
                    write_f32(dst, idx, (d + contrast * (d * 4.0).sin()).sin());
                }
            }
        } else {
            for n in 0..ns {
                for c in 0..channels {
                    let idx = n * channels + c;
                    let d = read_f64(src, idx) * std::f64::consts::FRAC_PI_2;
                    write_f64(dst, idx, (d + f64::from(contrast) * (d * 4.0).sin()).sin());
                }
            }
        }
    }

    /// `filter_fltp()` / `filter_dblp()` (planar).
    fn filter_planar(&self, fmt: i32, _ch: usize, dst: &mut [u8], src: &[u8], ns: usize) {
        let contrast = self.contrast / 750.0;
        if fmt == AV_SAMPLE_FMT_FLTP {
            for n in 0..ns {
                let d = (f64::from(read_f32(src, n)) * std::f64::consts::FRAC_PI_2) as f32;
                write_f32(dst, n, (d + contrast * (d * 4.0).sin()).sin());
            }
        } else {
            for n in 0..ns {
                let d = read_f64(src, n) * std::f64::consts::FRAC_PI_2;
                write_f64(dst, n, (d + f64::from(contrast) * (d * 4.0).sin()).sin());
            }
        }
    }
}

impl FilterInstance for AContrastFilter {
    fn name(&self) -> &str {
        "acontrast"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        let fmt = frame.format;
        let channels = channels_of(&frame, link);
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let srcs: Vec<Vec<u8>> = if fmt_planar(fmt) {
            (0..channels).map(|ch| frame.plane(ch).to_vec()).collect()
        } else {
            vec![frame.plane(0).to_vec()]
        };
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        if fmt_planar(fmt) {
            for ch in 0..channels {
                let dst = out.plane_mut(ch);
                self.filter_planar(fmt, ch, dst, &srcs[ch], ns);
            }
        } else {
            let dst = out.plane_mut(0);
            self.filter_packed(fmt, dst, &srcs[0], ns, channels);
        }
        Ok(out)
    }
}

// ============================================================ stereotools

/// `mode` unit constants (af_stereotools.c).
pub const STEREOTOOLS_MODE_LR_LR: i64 = 0;
pub const STEREOTOOLS_MODE_LR_MS: i64 = 1;
pub const STEREOTOOLS_MODE_MS_LR: i64 = 2;
pub const STEREOTOOLS_MODE_LR_LL: i64 = 3;
pub const STEREOTOOLS_MODE_LR_RR: i64 = 4;
pub const STEREOTOOLS_MODE_LR_L_PLUS_R: i64 = 5;
pub const STEREOTOOLS_MODE_LR_RL: i64 = 6;
pub const STEREOTOOLS_MODE_MS_LL: i64 = 7;
pub const STEREOTOOLS_MODE_MS_RR: i64 = 8;
pub const STEREOTOOLS_MODE_MS_RL: i64 = 9;
pub const STEREOTOOLS_MODE_LR_L_MINUS_R: i64 = 10;
/// `bmode` unit constants (af_stereotools.c).
pub const STEREOTOOLS_BMODE_BALANCE: i64 = 0;
pub const STEREOTOOLS_BMODE_AMPLITUDE: i64 = 1;
pub const STEREOTOOLS_BMODE_POWER: i64 = 2;

/// `af_stereotools.c` - various stereo manipulation modes plus a delay line.
pub struct StereoToolsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub level_in: f64,
    pub level_out: f64,
    pub balance_in: f64,
    pub balance_out: f64,
    pub softclip: bool,
    pub mute_l: bool,
    pub mute_r: bool,
    pub phase_l: bool,
    pub phase_r: bool,
    pub mode: i64,
    pub slev: f64,
    pub sbal: f64,
    pub mlev: f64,
    pub mpan: f64,
    pub base: f64,
    pub delay: f64,
    pub sc_level: f64,
    pub phase: f64,
    pub bmode_in: i64,
    pub bmode_out: i64,
    /// `ctx->is_disabled`: pass the input samples through unchanged.
    pub disabled: bool,
    /// `s->buffer`: the delay line, `s->length` doubles.
    buffer: Vec<f64>,
    /// `s->length`.
    length: usize,
    /// `s->pos` (write position, always even).
    pos: usize,
    inv_atan_shape: f64,
    phase_sin_coef: f64,
    phase_cos_coef: f64,
    configured: bool,
}

impl StereoToolsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![{
                let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL]);
                p.channel_counts = vec![2];
                p
            }],
            out_pads: Vec::new(),
            level_in: 1.0,
            level_out: 1.0,
            balance_in: 0.0,
            balance_out: 0.0,
            softclip: false,
            mute_l: false,
            mute_r: false,
            phase_l: false,
            phase_r: false,
            mode: STEREOTOOLS_MODE_LR_LR,
            slev: 1.0,
            sbal: 0.0,
            mlev: 1.0,
            mpan: 0.0,
            base: 0.0,
            delay: 0.0,
            sc_level: 1.0,
            phase: 0.0,
            bmode_in: STEREOTOOLS_BMODE_BALANCE,
            bmode_out: STEREOTOOLS_BMODE_BALANCE,
            disabled: false,
            buffer: Vec::new(),
            length: 0,
            pos: 0,
            inv_atan_shape: 1.0,
            phase_sin_coef: 0.0,
            phase_cos_coef: 1.0,
            configured: false,
        };
        walk_opts(
            args,
            &[
                "level_in",
                "level_out",
                "balance_in",
                "balance_out",
                "softclip",
                "mutel",
                "muter",
                "phasel",
                "phaser",
                "mode",
                "slev",
                "sbal",
                "mlev",
                "mpan",
                "base",
                "delay",
                "sclevel",
                "phase",
                "bmode_in",
                "bmode_out",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.015625, 64.0)?,
                    "balance_in" => f.balance_in = parse_double_opt(val, -1.0, 1.0)?,
                    "balance_out" => f.balance_out = parse_double_opt(val, -1.0, 1.0)?,
                    "softclip" => f.softclip = parse_bool_opt(val)?,
                    "mutel" => f.mute_l = parse_bool_opt(val)?,
                    "muter" => f.mute_r = parse_bool_opt(val)?,
                    "phasel" => f.phase_l = parse_bool_opt(val)?,
                    "phaser" => f.phase_r = parse_bool_opt(val)?,
                    "mode" => {
                        f.mode = parse_int_named(
                            val,
                            &[
                                ("lr>lr", STEREOTOOLS_MODE_LR_LR),
                                ("lr>ms", STEREOTOOLS_MODE_LR_MS),
                                ("ms>lr", STEREOTOOLS_MODE_MS_LR),
                                ("lr>ll", STEREOTOOLS_MODE_LR_LL),
                                ("lr>rr", STEREOTOOLS_MODE_LR_RR),
                                ("lr>l+r", STEREOTOOLS_MODE_LR_L_PLUS_R),
                                ("lr>rl", STEREOTOOLS_MODE_LR_RL),
                                ("ms>ll", STEREOTOOLS_MODE_MS_LL),
                                ("ms>rr", STEREOTOOLS_MODE_MS_RR),
                                ("ms>rl", STEREOTOOLS_MODE_MS_RL),
                                ("lr>l-r", STEREOTOOLS_MODE_LR_L_MINUS_R),
                            ],
                            0.0,
                            10.0,
                        )?
                    }
                    "slev" => f.slev = parse_double_opt(val, 0.015625, 64.0)?,
                    "sbal" => f.sbal = parse_double_opt(val, -1.0, 1.0)?,
                    "mlev" => f.mlev = parse_double_opt(val, 0.015625, 64.0)?,
                    "mpan" => f.mpan = parse_double_opt(val, -1.0, 1.0)?,
                    "base" => f.base = parse_double_opt(val, -1.0, 1.0)?,
                    "delay" => f.delay = parse_double_opt(val, -20.0, 20.0)?,
                    "sclevel" => f.sc_level = parse_double_opt(val, 1.0, 100.0)?,
                    "phase" => f.phase = parse_double_opt(val, 0.0, 360.0)?,
                    "bmode_in" => {
                        f.bmode_in = parse_int_named(
                            val,
                            &[
                                ("balance", STEREOTOOLS_BMODE_BALANCE),
                                ("amplitude", STEREOTOOLS_BMODE_AMPLITUDE),
                                ("power", STEREOTOOLS_BMODE_POWER),
                            ],
                            0.0,
                            2.0,
                        )?
                    }
                    "bmode_out" => {
                        f.bmode_out = parse_int_named(
                            val,
                            &[
                                ("balance", STEREOTOOLS_BMODE_BALANCE),
                                ("amplitude", STEREOTOOLS_BMODE_AMPLITUDE),
                                ("power", STEREOTOOLS_BMODE_POWER),
                            ],
                            0.0,
                            2.0,
                        )?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBL || link.channels != 2
        {
            return Err(EINVAL);
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        // FFALIGN((sample_rate + 9) / 10, 2)
        self.length = (((link.sample_rate + 9) / 10) as usize + 1) & !1;
        self.buffer = vec![0.0; self.length];
        self.pos = 0;
        self.inv_atan_shape = 1.0 / self.sc_level.atan();
        self.phase_cos_coef = (self.phase / 180.0 * PI).cos();
        self.phase_sin_coef = (self.phase / 180.0 * PI).sin();
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for StereoToolsFilter {
    fn name(&self) -> &str {
        "stereotools"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        if frame.format != AV_SAMPLE_FMT_DBL || channels_of(&frame, link) != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        let src = out.plane(0).to_vec();

        let sb = if self.base < 0.0 {
            self.base * 0.5
        } else {
            self.base
        };
        let sbal = 1.0 + self.sbal;
        let mpan = 1.0 + self.mpan;
        let slev = self.slev;
        let mlev = self.mlev;
        let balance_in = self.balance_in;
        let balance_out = self.balance_out;
        let level_in = self.level_in;
        let level_out = self.level_out;
        let sc_level = self.sc_level;
        let delay = self.delay;
        let length = self.length;
        let mute_l = self.mute_l;
        let mute_r = self.mute_r;
        let phase_l = self.phase_l;
        let phase_r = self.phase_r;
        let mode = self.mode;
        let bmode_in = self.bmode_in;
        let bmode_out = self.bmode_out;
        let softclip = self.softclip;
        let inv_atan_shape = self.inv_atan_shape;
        let phase_cos_coef = self.phase_cos_coef;
        let phase_sin_coef = self.phase_sin_coef;
        let buffer = &mut self.buffer;
        let mut pos = self.pos;

        let mut nbuf = (f64::from(link.sample_rate) * (delay.abs() / 1000.0)) as i32;
        nbuf -= nbuf % 2;

        let dst = out.plane_mut(0);
        for n in 0..ns {
            let mut l_ = read_f64(&src, 2 * n);
            let mut r_ = read_f64(&src, 2 * n + 1);
            let (mut l, mut r, m, big_s);
            let (mut gl, mut gr, mut gd);

            l_ *= level_in;
            r_ *= level_in;

            gl = 1.0 - ffmax(0.0, balance_in);
            gr = 1.0 + ffmin(0.0, balance_in);
            match bmode_in {
                1 => {
                    gd = gl - gr;
                    gl = 1.0 + gd;
                    gr = 1.0 - gd;
                }
                2 => {
                    if balance_in < 0.0 {
                        gr = ffmax(0.5, gr);
                        gl = 1.0 / gr;
                    } else if balance_in > 0.0 {
                        gl = ffmax(0.5, gl);
                        gr = 1.0 / gl;
                    }
                }
                _ => {}
            }
            l_ *= gl;
            r_ *= gr;

            if softclip {
                r_ = inv_atan_shape * (r_ * sc_level).atan();
                l_ = inv_atan_shape * (l_ * sc_level).atan();
            }

            match mode {
                0 => {
                    m = (l_ + r_) * 0.5;
                    big_s = (l_ - r_) * 0.5;
                    l = m * mlev * ffmin(1.0, 2.0 - mpan) + big_s * slev * ffmin(1.0, 2.0 - sbal);
                    r = m * mlev * ffmin(1.0, mpan) - big_s * slev * ffmin(1.0, sbal);
                    l_ = l;
                    r_ = r;
                }
                1 => {
                    l = l_ * ffmin(1.0, 2.0 - sbal);
                    r = r_ * ffmin(1.0, sbal);
                    l_ = 0.5 * (l + r) * mlev;
                    r_ = 0.5 * (l - r) * slev;
                }
                2 => {
                    l = l_ * mlev * ffmin(1.0, 2.0 - mpan) + r_ * slev * ffmin(1.0, 2.0 - sbal);
                    r = l_ * mlev * ffmin(1.0, mpan) - r_ * slev * ffmin(1.0, sbal);
                    l_ = l;
                    r_ = r;
                }
                3 => {
                    r_ = l_;
                }
                4 => {
                    l_ = r_;
                }
                5 => {
                    l_ = (l_ + r_) * 0.5;
                    r_ = l_;
                }
                6 => {
                    l = l_;
                    l_ = r_;
                    r_ = l;
                    m = (l_ + r_) * 0.5;
                    big_s = (l_ - r_) * 0.5;
                    l = m * mlev * ffmin(1.0, 2.0 - mpan) + big_s * slev * ffmin(1.0, 2.0 - sbal);
                    r = m * mlev * ffmin(1.0, mpan) - big_s * slev * ffmin(1.0, sbal);
                    l_ = l;
                    r_ = r;
                }
                7 => {
                    l = l_ * mlev * ffmin(1.0, 2.0 - mpan) + r_ * slev * ffmin(1.0, 2.0 - sbal);
                    l_ = l;
                    r_ = l;
                }
                8 => {
                    r = l_ * mlev * ffmin(1.0, mpan) - r_ * slev * ffmin(1.0, sbal);
                    l_ = r;
                    r_ = r;
                }
                9 => {
                    l = l_ * mlev * ffmin(1.0, 2.0 - mpan) + r_ * slev * ffmin(1.0, 2.0 - sbal);
                    r = l_ * mlev * ffmin(1.0, mpan) - r_ * slev * ffmin(1.0, sbal);
                    l_ = r;
                    r_ = l;
                }
                10 => {
                    l_ = (l_ - r_) * 0.5;
                    r_ = l_;
                }
                _ => {}
            }

            l_ *= if mute_l { 0.0 } else { 1.0 };
            r_ *= if mute_r { 0.0 } else { 1.0 };

            l_ *= 2.0 * (if phase_l { 0.0 } else { 1.0 }) - 1.0;
            r_ *= 2.0 * (if phase_r { 0.0 } else { 1.0 }) - 1.0;

            buffer[pos] = l_;
            buffer[pos + 1] = r_;

            if delay > 0.0 {
                r_ = buffer[(pos as i64 - i64::from(nbuf) + 1 + length as i64) as usize % length];
            } else if delay < 0.0 {
                l_ = buffer[(pos as i64 - i64::from(nbuf) + length as i64) as usize % length];
            }

            l = l_ + sb * l_ - sb * r_;
            r = r_ + sb * r_ - sb * l_;
            l_ = l;
            r_ = r;

            l = l_ * phase_cos_coef - r_ * phase_sin_coef;
            r = l_ * phase_sin_coef + r_ * phase_cos_coef;
            l_ = l;
            r_ = r;

            pos = (pos + 2) % length;

            gl = 1.0 - ffmax(0.0, balance_out);
            gr = 1.0 + ffmin(0.0, balance_out);
            match bmode_out {
                1 => {
                    gd = gl - gr;
                    gl = 1.0 + gd;
                    gr = 1.0 - gd;
                }
                2 => {
                    if balance_out < 0.0 {
                        gr = ffmax(0.5, gr);
                        gl = 1.0 / gr;
                    } else if balance_out > 0.0 {
                        gl = ffmax(0.5, gl);
                        gr = 1.0 / gl;
                    }
                }
                _ => {}
            }
            l_ *= gl;
            r_ *= gr;

            l_ *= level_out;
            r_ *= level_out;

            if self.disabled {
                write_f64(dst, 2 * n, read_f64(&src, 2 * n));
                write_f64(dst, 2 * n + 1, read_f64(&src, 2 * n + 1));
            } else {
                write_f64(dst, 2 * n, l_);
                write_f64(dst, 2 * n + 1, r_);
            }
        }
        self.pos = pos;
        Ok(out)
    }
    fn uninit(&mut self) {
        self.buffer.clear();
        self.configured = false;
    }
}

// ========================================================== silencedetect

/// `MAX_DURATION` in af_silencedetect.c (24 h in microseconds).
pub const SILENCEDETECT_MAX_DURATION: i64 = 24 * 3600 * 1_000_000;

/// `af_silencedetect.c` - detect silence intervals (metadata-only).
pub struct SilenceDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `noise` (default 0.001, 0..DBL_MAX).
    pub noise: f64,
    /// `duration` in microseconds (default 2 s, 0..24 h).
    pub duration: i64,
    /// `mono` (default false).
    pub mono: bool,
    /// Accumulated INFO lines (without the `[Parsed_silencedetect @ ...]`
    /// prefix).
    logs: Vec<String>,
    channels: usize,
    independent_channels: usize,
    nb_null_samples: Vec<i64>,
    start: Vec<i64>,
    frame_end: i64,
    last_sample_rate: i32,
    time_base: AVRational,
    /// `duration` rescaled to samples (`config_input`).
    duration_samples: i64,
    /// `noise` after the integer-format scaling.
    noise_scaled: f64,
    drained: bool,
    configured: bool,
}

impl SilenceDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[
                    AV_SAMPLE_FMT_DBL,
                    AV_SAMPLE_FMT_DBLP,
                    AV_SAMPLE_FMT_FLT,
                    AV_SAMPLE_FMT_FLTP,
                    AV_SAMPLE_FMT_S32,
                    AV_SAMPLE_FMT_S32P,
                    AV_SAMPLE_FMT_S16,
                    AV_SAMPLE_FMT_S16P,
                ],
            )],
            out_pads: Vec::new(),
            noise: 0.001,
            duration: 2_000_000,
            mono: false,
            logs: Vec::new(),
            channels: 0,
            independent_channels: 0,
            nb_null_samples: Vec::new(),
            start: Vec::new(),
            frame_end: 0,
            last_sample_rate: 0,
            time_base: AVRational::new(0, 1),
            duration_samples: 0,
            noise_scaled: 0.001,
            drained: false,
            configured: false,
        };
        walk_opts(args, &["n", "d", "mono"], |key, val| {
            match key {
                "n" | "noise" => f.noise = parse_double_opt(val, 0.0, f64::MAX)?,
                "d" | "duration" => {
                    f.duration = parse_duration_opt(val, 0, SILENCEDETECT_MAX_DURATION)?
                }
                "mono" | "m" => f.mono = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || !matches!(
                link.format,
                AV_SAMPLE_FMT_DBL
                    | AV_SAMPLE_FMT_DBLP
                    | AV_SAMPLE_FMT_FLT
                    | AV_SAMPLE_FMT_FLTP
                    | AV_SAMPLE_FMT_S32
                    | AV_SAMPLE_FMT_S32P
                    | AV_SAMPLE_FMT_S16
                    | AV_SAMPLE_FMT_S16P
            )
        {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let channels = link.channels.max(0) as usize;
        if channels == 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.duration_samples = av_rescale(self.duration, i64::from(link.sample_rate), 1_000_000);
        self.independent_channels = if self.mono { channels } else { 1 };
        self.nb_null_samples = vec![0; self.independent_channels];
        self.start = vec![INT64_MIN; self.independent_channels];
        self.noise_scaled = match link.format {
            AV_SAMPLE_FMT_S32 | AV_SAMPLE_FMT_S32P => self.noise * f64::from(i32::MAX),
            AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P => self.noise * f64::from(i16::MAX),
            _ => self.noise,
        };
        self.configured = true;
        Ok(())
    }

    /// The INFO lines collected so far (each without a trailing newline).
    pub fn log_lines(&self) -> Vec<String> {
        self.logs.clone()
    }

    /// The `uninit` flush: report a silence that is still open.
    pub fn drain(&mut self) {
        if self.drained {
            return;
        }
        self.drained = true;
        for c in 0..self.independent_channels {
            if self.start[c] > INT64_MIN {
                self.update(None, false, c as i64, 0);
            }
        }
    }

    /// The flat per-sample silence flags in C iteration order.
    fn silence_flags(&self, frame: &AVFrame, channels: usize) -> Vec<bool> {
        let fmt = frame.format;
        let ns = frame.nb_samples.max(0) as usize;
        let total = ns * channels;
        let planar = fmt_planar(fmt);
        let mut out = Vec::with_capacity(total);
        match fmt {
            AV_SAMPLE_FMT_DBL | AV_SAMPLE_FMT_DBLP => {
                let noise = self.noise;
                for flat in 0..total {
                    let v = if planar {
                        read_f64(frame.plane(flat % channels), flat / channels)
                    } else {
                        read_f64(frame.plane(0), flat)
                    };
                    out.push(v < noise && v > -noise);
                }
            }
            AV_SAMPLE_FMT_FLT | AV_SAMPLE_FMT_FLTP => {
                let noise = self.noise as f32;
                for flat in 0..total {
                    let v = if planar {
                        read_f32(frame.plane(flat % channels), flat / channels)
                    } else {
                        read_f32(frame.plane(0), flat)
                    };
                    out.push(v < noise && v > -noise);
                }
            }
            AV_SAMPLE_FMT_S32 | AV_SAMPLE_FMT_S32P => {
                let noise = self.noise_scaled as i32;
                for flat in 0..total {
                    let v = if planar {
                        read_i32(frame.plane(flat % channels), flat / channels)
                    } else {
                        read_i32(frame.plane(0), flat)
                    };
                    out.push(i64::from(v) < i64::from(noise) && i64::from(v) > -i64::from(noise));
                }
            }
            AV_SAMPLE_FMT_S16 | AV_SAMPLE_FMT_S16P => {
                let noise = self.noise_scaled as i16;
                for flat in 0..total {
                    let v = if planar {
                        read_i16(frame.plane(flat % channels), flat / channels)
                    } else {
                        read_i16(frame.plane(0), flat)
                    };
                    out.push(i64::from(v) < i64::from(noise) && i64::from(v) > -i64::from(noise));
                }
            }
            _ => {}
        }
        out
    }

    /// `update()`: one sample of one channel.
    fn update(
        &mut self,
        mut insamples: Option<&mut AVFrame>,
        is_silence: bool,
        current_sample: i64,
        nb_samples_notify: i64,
    ) {
        let channels = self.channels as i64;
        let independent = self.independent_channels as i64;
        let channel = (current_sample % independent) as usize;
        if is_silence {
            if self.start[channel] == INT64_MIN {
                self.nb_null_samples[channel] += 1;
                if self.nb_null_samples[channel] >= nb_samples_notify {
                    let pts = insamples.as_ref().map_or(0, |f| f.pts);
                    let off =
                        current_sample / channels + 1 - nb_samples_notify * independent / channels;
                    let st = pts.wrapping_add(av_rescale_q(
                        off,
                        AVRational::new(1, self.last_sample_rate),
                        self.time_base,
                    ));
                    self.start[channel] = st;
                    let ts = ts_time_string(st, self.time_base);
                    if let Some(f) = insamples.as_deref_mut() {
                        set_meta(
                            f,
                            if self.mono { channel + 1 } else { 0 },
                            "silence_start",
                            &ts,
                        );
                    }
                    if self.mono {
                        self.logs
                            .push(format!("channel: {channel} | silence_start: {ts}"));
                    } else {
                        self.logs.push(format!("silence_start: {ts}"));
                    }
                }
            }
        } else {
            if self.start[channel] > INT64_MIN {
                let end_pts = if let Some(f) = insamples.as_deref() {
                    f.pts.wrapping_add(av_rescale_q(
                        current_sample / channels,
                        AVRational::new(1, self.last_sample_rate),
                        self.time_base,
                    ))
                } else {
                    self.frame_end
                };
                let duration_ts = end_pts.wrapping_sub(self.start[channel]);
                if let Some(f) = insamples.as_deref_mut() {
                    let ch = if self.mono { channel + 1 } else { 0 };
                    let ts = ts_time_string(end_pts, self.time_base);
                    set_meta(f, ch, "silence_end", &ts);
                    let tsd = ts_time_string(duration_ts, self.time_base);
                    set_meta(f, ch, "silence_duration", &tsd);
                }
                let ts = ts_time_string(end_pts, self.time_base);
                let tsd = ts_time_string(duration_ts, self.time_base);
                if self.mono {
                    self.logs.push(format!(
                        "channel: {channel} | silence_end: {ts} | silence_duration: {tsd}"
                    ));
                } else {
                    self.logs
                        .push(format!("silence_end: {ts} | silence_duration: {tsd}"));
                }
            }
            self.nb_null_samples[channel] = 0;
            self.start[channel] = INT64_MIN;
        }
    }
}

/// `set_meta()`: `lavfi.<key>` or `lavfi.<key>.<channel>`.
fn set_meta(frame: &mut AVFrame, channel: usize, key: &str, value: &str) {
    let key2 = if channel != 0 {
        format!("lavfi.{key}.{channel}")
    } else {
        format!("lavfi.{key}")
    };
    let _ = av_dict_set(&mut frame.metadata, Some(&key2), Some(value), 0);
}

impl FilterInstance for SilenceDetectFilter {
    fn name(&self) -> &str {
        "silencedetect"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure(in_link)
    }
    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        self.configure(link)?;
        let channels = channels_of(&frame, link);
        if channels != self.channels {
            return Err(EINVAL);
        }
        let srate = sample_rate_of(&frame, link);
        if srate <= 0 {
            return Err(EINVAL);
        }
        // Scale the number of null samples to the new sample rate.
        if self.last_sample_rate != 0 && self.last_sample_rate != srate {
            for c in 0..self.independent_channels {
                self.nb_null_samples[c] =
                    i64::from(srate) * self.nb_null_samples[c] / i64::from(self.last_sample_rate);
            }
        }
        self.last_sample_rate = srate;
        self.time_base = tb_of(&frame, link);
        self.frame_end = frame.pts.wrapping_add(av_rescale_q(
            i64::from(frame.nb_samples),
            AVRational::new(1, srate),
            self.time_base,
        ));
        let notify = self.duration_samples * if self.mono { 1 } else { channels as i64 };

        let flags = self.silence_flags(&frame, channels);
        for (i, sil) in flags.iter().enumerate() {
            self.update(Some(&mut frame), *sil, i as i64, notify);
        }

        Ok(frame)
    }
    fn uninit(&mut self) {
        self.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio_link(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_AUDIO);
        l.format = fmt;
        l.channels = 2;
        l.sample_rate = 44100;
        l.channel_layout = 3;
        l.time_base = AVRational::new(1, 44100);
        l
    }

    #[test]
    fn emphasis_options() {
        let f = AEmphasisFilter::parse("").unwrap();
        assert_eq!((f.level_in, f.level_out, f.mode, f.type_), (1.0, 1.0, 0, 4));
        let f = AEmphasisFilter::parse("2:0.5:production:75kf").unwrap();
        assert_eq!((f.level_in, f.level_out, f.mode, f.type_), (2.0, 0.5, 1, 8));
        assert!(AEmphasisFilter::parse("type=9").is_err());
        assert!(AEmphasisFilter::parse("level_in=-1").is_err());
    }

    #[test]
    fn tilt_coeffs_and_formats() {
        let f = ATiltFilter::parse("").unwrap();
        assert_eq!(
            (f.freq, f.slope, f.width, f.order, f.level),
            (10000.0, 0.0, 1000.0, 5, 1.0)
        );
        let mut f = ATiltFilter::parse("order=2").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_DBLP)).unwrap();
        assert_eq!(f.w_f64.len(), 2 * 2 * ATILT_MAX_ORDER);
        // order 2 is the smallest cascade.
        assert!(f.coeffs[0].b0 != 0.0 && f.coeffs[1].b0 != 0.0);
    }

    #[test]
    fn contrast_passthrough_at_zero() {
        // contrast=0 turns the shaper into sin(d), which is not identity for
        // |src| > 1/M_PI_2*... but the formula is the C one; check a sample.
        let f = AContrastFilter::parse("contrast=0").unwrap();
        let mut dst = vec![0u8; 8];
        f.filter_packed(AV_SAMPLE_FMT_DBL, &mut dst, &1.0f64.to_le_bytes(), 1, 1);
        let v = f64::from_le_bytes(dst[..8].try_into().unwrap());
        assert_eq!(v, (std::f64::consts::FRAC_PI_2).sin());
    }

    #[test]
    fn stereotools_length() {
        let mut f = StereoToolsFilter::parse("").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
        // FFALIGN((44100 + 9) / 10, 2) = FFALIGN(4410, 2) = 4410
        assert_eq!(f.length, 4410);
        assert_eq!(f.buffer.len(), 4410);
        // inv_atan_shape = 1 / atan(sc_level=1)
        assert_eq!(f.inv_atan_shape, 1.0 / 1.0f64.atan());
    }

    #[test]
    fn stereotools_disabled_passthrough() {
        let link = audio_link(AV_SAMPLE_FMT_DBL);
        let mut f = StereoToolsFilter::parse("mode=lr>ms:delay=10").unwrap();
        f.disabled = true;
        f.configure(&link).unwrap();
        let raw: Vec<u8> = (0..8)
            .flat_map(|i| ((i as f64) * 0.25 - 1.0).to_le_bytes())
            .collect();
        let mut fr = AVFrame::new();
        fr.format = AV_SAMPLE_FMT_DBL;
        fr.channels = 2;
        fr.nb_samples = 4;
        fr.sample_rate = 44100;
        fr.time_base = AVRational::new(1, 44100);
        fr.linesize[0] = raw.len() as i32;
        fr.buf[0] = Some(AVBuffer::from_bytes(&raw));
        let out = f.filter_frame(&link, fr).unwrap();
        assert_eq!(out.plane(0)[..raw.len()], raw[..]);
    }

    #[test]
    fn silencedetect_duration_and_ts() {
        let mut f = SilenceDetectFilter::parse("d=0.005").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_DBLP)).unwrap();
        // av_rescale(5000, 44100, 1000000) = round(220.5) = 221 (NEAR_INF)
        assert_eq!(f.duration_samples, 221);
        assert_eq!(f.independent_channels, 1);
        let mut f = SilenceDetectFilter::parse("d=0.005:mono=1").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_DBLP)).unwrap();
        assert_eq!(f.independent_channels, 2);
        assert_eq!(f.start, vec![INT64_MIN, INT64_MIN]);

        let tb = AVRational::new(1, 44100);
        assert_eq!(ts_time_string(0, tb), "0");
        assert_eq!(ts_time_string(441, tb), "0.01");
        assert_eq!(ts_time_string(-441, tb), "-0.01");
        assert_eq!(ts_time_string(rustmpeg_util::AV_NOPTS_VALUE, tb), "NOPTS");
    }

    #[test]
    fn silencedetect_integer_noise_scaling() {
        let mut f = SilenceDetectFilter::parse("n=0.001").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_S16)).unwrap();
        assert_eq!(f.noise_scaled, 0.001 * f64::from(i16::MAX));
        let mut f = SilenceDetectFilter::parse("n=0.001").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_S32P)).unwrap();
        assert_eq!(f.noise_scaled, 0.001 * f64::from(i32::MAX));
        let mut f = SilenceDetectFilter::parse("n=0.001").unwrap();
        f.configure(&audio_link(AV_SAMPLE_FMT_DBL)).unwrap();
        assert_eq!(f.noise_scaled, 0.001);
    }
}
