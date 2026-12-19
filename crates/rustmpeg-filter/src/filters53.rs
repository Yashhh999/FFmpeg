//! Filter batch 53: asetnsamples, dcshift, extrastereo, haas and
//! stereowiden (wave-163).
//!
//! Clean-room ports of `libavfilter/af_asetnsamples.c`
//! (`CONFIG_ASETNSAMPLES_FILTER`), `libavfilter/af_dcshift.c`
//! (`CONFIG_DCSHIFT_FILTER`), `libavfilter/af_extrastereo.c`
//! (`CONFIG_EXTRASTEREO_FILTER`), `libavfilter/af_haas.c`
//! (`CONFIG_HAAS_FILTER`) and `libavfilter/af_stereowiden.c`
//! (`CONFIG_STEREOWIDEN_FILTER`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `asetnsamples`, `dcshift`,
//! `extrastereo`, `haas` and `stereowiden`. All are deterministic scalar C
//! once `-cpuflags 0` disables SIMD and `-filter_threads 1` forces a single
//! job; none needs a GPU, an external library, a neural-network backend or a
//! codec. Every source was confirmed at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `asetnsamples`:
//!   - `nb_out_samples`/`n` (int, default 1024, range 1..INT_MAX).
//!   - `pad`/`p` (bool, default 1, range 0..1).
//!   - Positional: `nb_out_samples pad`.
//! * `dcshift`:
//!   - `shift` (double, default 0, range -1..1).
//!   - `limitergain` (double, default 0, range 0..1).
//!   - Positional: `shift limitergain`.
//! * `extrastereo`:
//!   - `m` (float, default 2.5, range -10..10).
//!   - `c` (bool, default 1, range 0..1).
//!   - Positional: `m c`.
//! * `haas`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `level_out` (double, default 1, range 0.015625..64).
//!   - `side_gain` (double, default 1, range 0.015625..64).
//!   - `middle_source` (int, default `mid`=2, range 0..3, unit `source`):
//!     `left`=0, `right`=1, `mid`=2 (L+R), `side`=3 (L-R).
//!   - `middle_phase` (bool, default 0, range 0..1).
//!   - `left_delay` (double, default 2.05, range 0..40).
//!   - `left_balance` (double, default -1, range -1..1).
//!   - `left_gain` (double, default 1, range 0.015625..64).
//!   - `left_phase` (bool, default 0, range 0..1).
//!   - `right_delay` (double, default 2.12, range 0..40).
//!   - `right_balance` (double, default 1, range -1..1).
//!   - `right_gain` (double, default 1, range 0.015625..64).
//!   - `right_phase` (bool, default 1, range 0..1).
//!   - Positional: `level_in level_out side_gain middle_source
//!     middle_phase left_delay left_balance left_gain left_phase
//!     right_delay right_balance right_gain right_phase`.
//! * `stereowiden`:
//!   - `delay` (float, default 20, range 1..100).
//!   - `feedback` (float, default 0.3, range 0..0.9).
//!   - `crossfeed` (float, default 0.3, range 0..0.8).
//!   - `drymix` (float, default 0.8, range 0..1).
//!   - Positional: `delay feedback crossfeed drymix`.
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, `AV_OPT_TYPE_BOOL` accepts `auto`/`true,y,yes,enable,enabled,on`
//! / `false,n,no,disable,disabled,off` and otherwise a full-string base-10
//! integer in [0,1].
//!
//! # Accepted formats
//!
//! * `asetnsamples`: `ff_audio_default_filterpad` on both pads - every
//!   sample format, sample rate and channel layout is accepted (frames are
//!   only re-chunked, never reinterpreted).
//! * `dcshift`: `FILTER_SINGLE_SAMPLEFMT(AV_SAMPLE_FMT_S32P)` - packed-32
//!   planar only.
//! * `extrastereo`, `stereowiden`: `AV_SAMPLE_FMT_FLT` (packed float) and
//!   `AV_CHANNEL_LAYOUT_STEREO` only.
//! * `haas`: `AV_SAMPLE_FMT_DBL` (packed double) and
//!   `AV_CHANNEL_LAYOUT_STEREO` only.
//!
//! The sample-format and channel-count constraints are advertised on the
//! [`FilterPad`] lists; a mismatching frame is rejected with `EINVAL` (the
//! C graph would have auto-inserted `aformat`/`aresample`, which is the
//! CLI's job in this crate too).
//!
//! # Port notes / limits
//!
//! * The crate's `FilterInstance` is a one-in/one-out push model.
//!   `asetnsamples` produces zero, one or several frames per input frame:
//!   [`AsetNsamplesFilter::push_frame`] / [`AsetNsamplesFilter::flush`] are
//!   the exact streaming API (the `FilterInstance` impl concatenates them,
//!   the filters7 convention for multi-output audio filters).
//! * `asetnsamples` is ported together with the `take_samples()` logic of
//!   `libavfilter/avfilter.c` it drives (frame queue, sample skipping with
//!   pts adjustment, `av_frame_copy_props` from the first queued frame,
//!   `ff_get_audio_buffer` allocation of the merged frame).
//! * `dcshift` computes `limiterthreshold` in `init()`; here it is computed
//!   by `configure()` from the current option values. The C filter has no
//!   runtime-settable options, so this is equivalent.
//! * `haas` allocates its delay buffer (`av_calloc`, power-of-two size,
//!   `av_freep` in uninit) in `config_input`; here `configure()` does.
//! * `stereowiden` computes `length = lrintf(delay * sample_rate / 1000) * 2`
//!   in `config_input` and rejects `length == 0` with `EINVAL`.
//! * Channel counts above 8 are supported through `AVFrame.extended_buf`
//!   for planar formats, matching C `extended_data`.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//! * Runtime `process_command` updates are not modelled by this crate's
//!   filter API: options apply at configure time. Timeline
//!   (`ctx->is_disabled`) is not modelled either; `asetnsamples` keeps the
//!   disabled pass-through path behind the plain boolean
//!   [`AsetNsamplesFilter::nb_out_samples_disabled`] field.
//!
//! # Skipped template paths
//!
//! None of the five sources has a template or per-architecture DSP file:
//! every one is scalar C, and `-cpuflags 0` changes nothing (there is no
//! `x86/`, `aarch64/` or `*_template.c` companion for any of them). The
//! skipped upstream code is framework-level only:
//!
//! * `af_asetnsamples.c`: the `activate()` scheduling around
//!   `ff_inlink_consume_samples` / `FF_FILTER_FORWARD_STATUS` /
//!   `FF_FILTER_FORWARD_WANTED`; the consume/pad logic itself is ported.
//! * `af_dcshift.c`, `af_extrastereo.c`, `af_haas.c`, `af_stereowiden.c`:
//!   `query_formats` negotiation (advertised as pad lists), the slice
//!   threading (`ff_filter_execute` splits channels; one job is identical),
//!   and `process_command`/timeline plumbing.
//! * All five: the `filter_frame` writability dance is ported with
//!   `av_frame_is_writable`, but the sample source is snapshotted before the
//!   output plane is written (same bytes, no aliasing).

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
    clippy::unnecessary_literal_bound,
    clippy::assign_op_pattern,
    clippy::manual_midpoint
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, av_samples_silence_fill, AV_SAMPLE_FMT_DBL,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S32P,
};
use rustmpeg_util::{
    av_frame_is_writable, av_rescale_q, AVBuffer, AVFrame, AVRational, AV_NOPTS_VALUE,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;

/// `INT_MAX` as a double-comparable bound (`AVOption.max` of int options).
const INT_MAX: i64 = i32::MAX as i64;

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

fn ffmax_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

fn ffmin_f32(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}

/// `av_clipf_c` = `FFMIN(FFMAX(a, amin), amax)` (NaN maps to `amin`).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffmin_f32(ffmax_f32(a, amin), amax)
}

/// `av_clipl_int32_c`.
fn av_clipl_int32(a: i64) -> i32 {
    if ((a as u64).wrapping_add(0x8000_0000) & !0xFFFF_FFFFu64) != 0 {
        ((a >> 63) as i32) ^ 0x7FFF_FFFF
    } else {
        a as i32
    }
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

fn planes_of(fmt: i32, channels: usize) -> usize {
    if fmt_planar(fmt) {
        channels
    } else {
        1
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

    /// Allocate a zeroed audio frame of `ns` samples.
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
}

/// `av_samples_copy(dst, src, dst_off, src_off, n, channels, fmt)`.
fn copy_samples(
    dst: &mut AVFrame,
    src: &AVFrame,
    dst_off: usize,
    src_off: usize,
    n: usize,
    channels: usize,
) {
    let fmt = src.format;
    let bps = bps_of(fmt);
    if n == 0 || bps == 0 {
        return;
    }
    if fmt_planar(fmt) {
        for ch in 0..channels {
            let s = src.plane(ch);
            let d = dst.plane_mut(ch);
            let so = src_off * bps;
            let dof = dst_off * bps;
            let len = n * bps;
            if so + len <= s.len() && dof + len <= d.len() {
                d[dof..dof + len].copy_from_slice(&s[so..so + len]);
            }
        }
    } else {
        let s = src.plane(0);
        let d = dst.plane_mut(0);
        let stride = channels * bps;
        let so = src_off * stride;
        let dof = dst_off * stride;
        let len = n * stride;
        if so + len <= s.len() && dof + len <= d.len() {
            d[dof..dof + len].copy_from_slice(&s[so..so + len]);
        }
    }
}

/// `av_samples_set_silence(buf, offset, n, channels, fmt)`.
fn set_silence(f: &mut AVFrame, offset: usize, n: usize, channels: usize) {
    let fmt = f.format;
    let bps = bps_of(fmt);
    let fill = av_samples_silence_fill(fmt);
    if bps == 0 || n == 0 {
        return;
    }
    if fmt_planar(fmt) {
        for ch in 0..channels {
            let d = f.plane_mut(ch);
            let dof = offset * bps;
            let len = n * bps;
            if dof + len <= d.len() {
                for b in &mut d[dof..dof + len] {
                    *b = fill;
                }
            }
        }
    } else {
        let d = f.plane_mut(0);
        let dof = offset * channels * bps;
        let len = n * channels * bps;
        if dof + len <= d.len() {
            for b in &mut d[dof..dof + len] {
                *b = fill;
            }
        }
    }
}

/// Concatenate same-format audio frames into one (trait projection).
fn concat_audio(frames: Vec<AVFrame>, fallback: &AVFrame, channels: usize) -> AVFrame {
    if frames.is_empty() {
        let p = AudioParams {
            format: fallback.format,
            channels: channels.max(1),
            channel_layout: fallback.channel_layout,
            sample_rate: fallback.sample_rate,
            time_base: fallback.time_base,
        };
        let mut e = p.alloc(0);
        e.pts = fallback.pts;
        return e;
    }
    if frames.len() == 1 {
        return frames.into_iter().next().unwrap();
    }
    let total: usize = frames.iter().map(|f| f.nb_samples.max(0) as usize).sum();
    let fmt = frames[0].format;
    let p = AudioParams {
        format: fmt,
        channels,
        channel_layout: frames[0].channel_layout,
        sample_rate: frames[0].sample_rate,
        time_base: frames[0].time_base,
    };
    let mut out = p.alloc(total);
    let mut off = 0usize;
    for fr in &frames {
        let n = fr.nb_samples.max(0) as usize;
        copy_samples(&mut out, fr, off, 0, n, channels);
        off += n;
    }
    out.pts = frames[0].pts;
    out.pkt_duration = frames[0].pkt_duration;
    out
}

/// Snapshot every active plane of a frame (used before writing an output
/// that may alias the input when C would process in place).
fn snapshot_planes(f: &AVFrame, planes: usize) -> Vec<Vec<u8>> {
    (0..planes).map(|p| f.plane(p).to_vec()).collect()
}

/// Build an output frame: the input itself when writable, else a fresh
/// buffer with the C `av_frame_copy_props`.
fn output_frame(frame: AVFrame, p: &AudioParams) -> (AVFrame, bool) {
    if av_frame_is_writable(&frame) != 0 {
        (frame, true)
    } else {
        let ns = frame.nb_samples.max(0) as usize;
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);
        (out, false)
    }
}

fn read_i32(s: &[u8], i: usize) -> i32 {
    i32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn write_i32(s: &mut [u8], i: usize, v: i32) {
    s[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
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

/// `lrintf`: round to nearest, ties to even (the default FP rounding mode).
fn lrintf(x: f32) -> i64 {
    let r = x.round(); // ties away from zero
    if (x - x.trunc()).abs() == 0.5 {
        // Tie: pick the even neighbour.
        if (r as i64) % 2 != 0 {
            return r as i64 - x.signum() as i64;
        }
    }
    r as i64
}

// ============================================================ asetnsamples

/// One entry of the input link's frame queue (`FFFrameBucket` + the
/// `samples_skipped` bookkeeping of `ff_framequeue_skip_samples`).
struct QueuedAudio {
    frame: AVFrame,
    /// Samples already consumed from the front of `frame`.
    offset: usize,
}

impl QueuedAudio {
    fn available(&self) -> usize {
        (self.frame.nb_samples.max(0) as usize).saturating_sub(self.offset)
    }
}

/// `af_asetnsamples.c`: re-chunk the audio stream into frames of exactly
/// `nb_out_samples` samples, optionally zero-padding the last frame.
pub struct AsetNsamplesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `nb_out_samples` / `n` (default 1024, 1..INT_MAX).
    pub nb_out_samples: i32,
    /// `pad` / `p` (default 1).
    pub pad: bool,
    /// `ctx->is_disabled` collapses `nb_samples` to 0: frames pass through
    /// one by one without re-chunking. This crate's API has no timeline, so
    /// the flag is a plain field (never set by the oracle paths).
    pub nb_out_samples_disabled: bool,
    queue: VecDeque<QueuedAudio>,
    /// `true` once the input status was acknowledged.
    pub eof: bool,
    format: i32,
    channels: usize,
    sample_rate: i32,
    time_base: AVRational,
    configured: bool,
}

impl AsetNsamplesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            nb_out_samples: 1024,
            pad: true,
            nb_out_samples_disabled: false,
            queue: VecDeque::new(),
            eof: false,
            format: -1,
            channels: 0,
            sample_rate: 0,
            time_base: AVRational::new(0, 1),
            configured: false,
        };
        walk_opts(args, &["nb_out_samples", "pad"], |key, val| {
            match key {
                "nb_out_samples" | "n" => {
                    f.nb_out_samples = parse_int_opt(val, 1.0, INT_MAX as f64)? as i32;
                }
                "pad" | "p" => f.pad = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.channels = link.channels.max(0) as usize;
        self.sample_rate = link.sample_rate;
        self.time_base = link.time_base;
        if self.time_base.den == 0 {
            self.time_base = AVRational::new(1, self.sample_rate.max(1));
        }
        self.configured = true;
        Ok(())
    }

    /// `ff_framequeue_queued_samples` of the C input link.
    pub fn queued_samples(&self) -> usize {
        self.queue.iter().map(QueuedAudio::available).sum()
    }

    /// `take_samples()` from `libavfilter/avfilter.c` with `min == max`.
    fn take_samples(&mut self, min: usize, max: usize) -> Option<AVFrame> {
        if self.queue.is_empty() {
            return None;
        }
        // Shortcut: untouched frame already in [min, max].
        {
            let f0 = &self.queue[0];
            if f0.offset == 0 && f0.available() >= min && f0.available() <= max {
                let mut fr = self.queue.pop_front().unwrap().frame;
                fr.duration = av_rescale_q(
                    fr.nb_samples.max(0) as i64,
                    AVRational::new(1, fr.sample_rate.max(1)),
                    self.time_base,
                );
                fr.pkt_duration = fr.duration;
                return Some(fr);
            }
        }
        let queued_frames = self.queue.len();
        let mut nb_samples = 0usize;
        let mut nb_frames = 0usize;
        for i in 0..queued_frames {
            let avail = self.queue[i].available();
            if nb_samples + avail > max {
                if nb_samples < min {
                    nb_samples = max;
                }
                break;
            }
            nb_samples += avail;
            nb_frames += 1;
        }
        let frame0 = &self.queue[0].frame;
        let p = AudioParams {
            format: frame0.format,
            channels: self.channels,
            channel_layout: frame0.channel_layout,
            sample_rate: self.sample_rate,
            time_base: self.time_base,
        };
        let mut out = p.alloc(nb_samples);
        copy_props(&mut out, frame0);
        let mut pos = 0usize;
        for _ in 0..nb_frames {
            let q = self.queue.pop_front().unwrap();
            let n = q.available();
            copy_samples(&mut out, &q.frame, pos, q.offset, n, self.channels);
            pos += n;
        }
        if pos < nb_samples {
            let n = nb_samples - pos;
            let q = &mut self.queue[0];
            copy_samples(&mut out, &q.frame, pos, q.offset, n, self.channels);
            q.offset += n;
            if q.frame.pts != AV_NOPTS_VALUE {
                q.frame.pts += av_rescale_q(
                    n as i64,
                    AVRational::new(1, q.frame.sample_rate.max(1)),
                    self.time_base,
                );
            }
        }
        out.duration = av_rescale_q(
            nb_samples as i64,
            AVRational::new(1, self.sample_rate.max(1)),
            self.time_base,
        );
        out.pkt_duration = out.duration;
        Some(out)
    }

    /// Consume one input frame. Returns every output frame the C activate()
    /// loop would produce from it (zero or more).
    pub fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.configure(link)?;
        if frame.nb_samples <= 0 {
            return self.flush(link, usize::MAX);
        }
        self.queue.push_back(QueuedAudio { frame, offset: 0 });
        let n = if self.nb_out_samples_disabled {
            0
        } else {
            self.nb_out_samples as usize
        };
        if n == 0 {
            // ctx->is_disabled: the queued frame (or its remainder) is
            // forwarded untouched.
            let q = self.queue.pop_front().unwrap();
            let avail = q.available();
            if q.offset == 0 {
                return Ok(vec![q.frame]);
            }
            let p = AudioParams {
                format: q.frame.format,
                channels: self.channels,
                channel_layout: q.frame.channel_layout,
                sample_rate: q.frame.sample_rate,
                time_base: q.frame.time_base,
            };
            let mut o = p.alloc(avail);
            copy_props(&mut o, &q.frame);
            copy_samples(&mut o, &q.frame, 0, q.offset, avail, self.channels);
            return Ok(vec![o]);
        }
        let mut out = Vec::new();
        while self.queued_samples() >= n {
            match self.take_samples(n, n) {
                Some(f) => out.push(f),
                None => break,
            }
        }
        Ok(out)
    }

    /// Acknowledge EOF and drain the queue. The last frame is shorter than
    /// `nb_out_samples` unless `pad` is set.
    pub fn flush(&mut self, link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        self.configure(link)?;
        self.eof = true;
        let n = self.nb_out_samples as usize;
        let mut out = Vec::new();
        while self.queued_samples() > 0 && out.len() < limit {
            let Some(mut f) = self.take_samples(n, n) else {
                break;
            };
            let nb = f.nb_samples.max(0) as usize;
            if self.pad && nb < n {
                // ff_get_audio_buffer(outlink, nb_samples) + av_samples_copy
                // + av_samples_set_silence.
                let p = AudioParams {
                    format: f.format,
                    channels: self.channels,
                    channel_layout: f.channel_layout,
                    sample_rate: f.sample_rate,
                    time_base: f.time_base,
                };
                let mut pad_frame = p.alloc(n);
                copy_props(&mut pad_frame, &f);
                copy_samples(&mut pad_frame, &f, 0, 0, nb, self.channels);
                set_silence(&mut pad_frame, nb, n - nb, self.channels);
                pad_frame.duration = av_rescale_q(
                    n as i64,
                    AVRational::new(1, self.sample_rate.max(1)),
                    self.time_base,
                );
                pad_frame.pkt_duration = pad_frame.duration;
                f = pad_frame;
            }
            out.push(f);
        }
        Ok(out)
    }
}

impl FilterInstance for AsetNsamplesFilter {
    fn name(&self) -> &str {
        "asetnsamples"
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
        let channels = channels_of(&frame, link);
        let fb = frame.clone();
        let frames = if frame.nb_samples <= 0 {
            self.flush(link, usize::MAX)?
        } else {
            self.push_frame(link, frame)?
        };
        Ok(concat_audio(frames, &fb, channels))
    }
}

// ================================================================= dcshift

/// `af_dcshift.c`: apply a DC shift with an optional soft limiter.
pub struct DcShiftFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `shift` (default 0, -1..1).
    pub shift: f64,
    /// `limitergain` (default 0, 0..1).
    pub limiter_gain: f64,
    /// `s->limiterthreshold` from `init()`.
    limiter_threshold: f64,
    configured: bool,
}

impl DcShiftFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_S32P],
            )],
            out_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_S32P],
            )],
            shift: 0.0,
            limiter_gain: 0.0,
            limiter_threshold: 0.0,
            configured: false,
        };
        walk_opts(args, &["shift", "limitergain"], |key, val| {
            match key {
                "shift" => f.shift = parse_double_opt(val, -1.0, 1.0)?,
                "limitergain" => f.limiter_gain = parse_double_opt(val, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        // init(): INT32_MAX * (1.0 - (fabs(dcshift) - limitergain))
        self.limiter_threshold =
            f64::from(i32::MAX) * (1.0 - (self.shift.abs() - self.limiter_gain));
        self.configured = true;
        Ok(())
    }

    /// `s->limiterthreshold` as computed by `init()`.
    pub fn limiter_threshold(&self) -> f64 {
        self.limiter_threshold
    }
}

impl FilterInstance for DcShiftFilter {
    fn name(&self) -> &str {
        "dcshift"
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
        if frame.format != AV_SAMPLE_FMT_S32P {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, planes_of(frame.format, channels));
        let (mut out, _in_place) = output_frame(frame, &p);
        let dcshift = self.shift;
        for ch in 0..channels {
            let dst = out.plane_mut(ch);
            for j in 0..ns {
                let mut d = f64::from(read_i32(&src[ch], j));
                if self.limiter_gain > 0.0 {
                    if d > self.limiter_threshold && dcshift > 0.0 {
                        d = (d - self.limiter_threshold) * self.limiter_gain
                            / (f64::from(i32::MAX) - self.limiter_threshold)
                            + self.limiter_threshold
                            + dcshift;
                    } else if d < -self.limiter_threshold && dcshift < 0.0 {
                        d = (d + self.limiter_threshold) * self.limiter_gain
                            / (f64::from(i32::MAX) - self.limiter_threshold)
                            - self.limiter_threshold
                            + dcshift;
                    } else {
                        d = dcshift * f64::from(i32::MAX) + d;
                    }
                } else {
                    d = dcshift * (f64::from(i32::MAX) + 1.0) + d;
                }
                write_i32(dst, j, av_clipl_int32(d as i64));
            }
        }
        Ok(out)
    }
}

// ============================================================= extrastereo

/// `af_extrastereo.c`: widen the stereo difference by `m`, optionally
/// clipping to [-1, 1].
pub struct ExtraStereoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `m` (default 2.5, -10..10).
    pub mult: f32,
    /// `c` (default 1).
    pub clip: bool,
}

impl ExtraStereoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_FLT])],
            out_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_FLT])],
            mult: 2.5,
            clip: true,
        };
        walk_opts(args, &["m", "c"], |key, val| {
            match key {
                "m" => f.mult = parse_float_opt(val, -10.0, 10.0)?,
                "c" => f.clip = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(f))
    }
}

fn stereo_pad(formats: &[i32]) -> FilterPad {
    let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, formats);
    p.channel_counts = vec![2];
    p
}

impl FilterInstance for ExtraStereoFilter {
    fn name(&self) -> &str {
        "extrastereo"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if frame.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, 1);
        let (mut out, _in_place) = output_frame(frame, &p);
        let dst = out.plane_mut(0);
        let mult = self.mult;
        for n in 0..ns {
            let left = read_f32(&src[0], n * 2);
            let right = read_f32(&src[0], n * 2 + 1);
            let average = (left + right) / 2.0f32;
            let mut left = average + mult * (left - average);
            let mut right = average + mult * (right - average);
            if self.clip {
                left = av_clipf(left, -1.0, 1.0);
                right = av_clipf(right, -1.0, 1.0);
            }
            write_f32(dst, n * 2, left);
            write_f32(dst, n * 2 + 1, right);
        }
        Ok(out)
    }
}

// =================================================================== haas

/// `middle_source` unit constants.
pub const HAAS_SOURCE_LEFT: i32 = 0;
pub const HAAS_SOURCE_RIGHT: i32 = 1;
pub const HAAS_SOURCE_MID: i32 = 2;
pub const HAAS_SOURCE_SIDE: i32 = 3;

/// `af_haas.c`: Haas stereo enhancer (packed double, stereo).
pub struct HaasFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub level_in: f64,
    pub level_out: f64,
    pub side_gain: f64,
    pub middle_source: i32,
    pub middle_phase: bool,
    pub left_delay: f64,
    pub left_balance: f64,
    pub left_gain: f64,
    pub left_phase: bool,
    pub right_delay: f64,
    pub right_balance: f64,
    pub right_gain: f64,
    pub right_phase: bool,
    buffer: Vec<f64>,
    buffer_size: usize,
    write_ptr: u32,
    delay: [u32; 2],
    balance_l: [f64; 2],
    balance_r: [f64; 2],
    phase: [f64; 2],
    sample_rate: i32,
    configured: bool,
}

/// `MAX_HAAS_DELAY` in `af_haas.c`.
pub const MAX_HAAS_DELAY: i32 = 40;

impl HaasFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_DBL])],
            out_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_DBL])],
            level_in: 1.0,
            level_out: 1.0,
            side_gain: 1.0,
            middle_source: HAAS_SOURCE_MID,
            middle_phase: false,
            left_delay: 2.05,
            left_balance: -1.0,
            left_gain: 1.0,
            left_phase: false,
            right_delay: 2.12,
            right_balance: 1.0,
            right_gain: 1.0,
            right_phase: true,
            buffer: Vec::new(),
            buffer_size: 0,
            write_ptr: 0,
            delay: [0; 2],
            balance_l: [0.0; 2],
            balance_r: [0.0; 2],
            phase: [0.0; 2],
            sample_rate: 0,
            configured: false,
        };
        let source_names: &[(&str, i64)] = &[("left", 0), ("right", 1), ("mid", 2), ("side", 3)];
        walk_opts(
            args,
            &[
                "level_in",
                "level_out",
                "side_gain",
                "middle_source",
                "middle_phase",
                "left_delay",
                "left_balance",
                "left_gain",
                "left_phase",
                "right_delay",
                "right_balance",
                "right_gain",
                "right_phase",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.015625, 64.0)?,
                    "side_gain" => f.side_gain = parse_double_opt(val, 0.015625, 64.0)?,
                    "middle_source" => {
                        f.middle_source = parse_int_named(val, source_names, 0.0, 3.0)? as i32;
                    }
                    "middle_phase" => f.middle_phase = parse_bool_opt(val)?,
                    "left_delay" => f.left_delay = parse_double_opt(val, 0.0, 40.0)?,
                    "left_balance" => f.left_balance = parse_double_opt(val, -1.0, 1.0)?,
                    "left_gain" => f.left_gain = parse_double_opt(val, 0.015625, 64.0)?,
                    "left_phase" => f.left_phase = parse_bool_opt(val)?,
                    "right_delay" => f.right_delay = parse_double_opt(val, 0.0, 40.0)?,
                    "right_balance" => f.right_balance = parse_double_opt(val, -1.0, 1.0)?,
                    "right_gain" => f.right_gain = parse_double_opt(val, 0.015625, 64.0)?,
                    "right_phase" => f.right_phase = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        let sample_rate = link.sample_rate;
        if sample_rate <= 0 {
            return Err(EINVAL);
        }
        // config_input: next power of two >= sample_rate * MAX_HAAS_DELAY * .001
        let min_buf_size = (f64::from(sample_rate) * f64::from(MAX_HAAS_DELAY) * 0.001) as usize;
        let mut new_buf_size = 1usize;
        while new_buf_size < min_buf_size {
            new_buf_size <<= 1;
        }
        self.buffer = vec![0.0; new_buf_size];
        self.buffer_size = new_buf_size;
        self.write_ptr = 0;
        self.delay[0] = (self.left_delay * 0.001 * f64::from(sample_rate)) as u32;
        self.delay[1] = (self.right_delay * 0.001 * f64::from(sample_rate)) as u32;
        self.phase[0] = if self.left_phase { 1.0 } else { -1.0 };
        self.phase[1] = if self.right_phase { 1.0 } else { -1.0 };
        self.balance_l[0] = (self.left_balance + 1.0) / 2.0 * self.left_gain * self.phase[0];
        self.balance_r[0] =
            (1.0 - (self.left_balance + 1.0) / 2.0) * self.left_gain * self.phase[0];
        self.balance_l[1] = (self.right_balance + 1.0) / 2.0 * self.right_gain * self.phase[1];
        self.balance_r[1] =
            (1.0 - (self.right_balance + 1.0) / 2.0) * self.right_gain * self.phase[1];
        self.sample_rate = sample_rate;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for HaasFilter {
    fn name(&self) -> &str {
        "haas"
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
        if frame.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, 1);
        let (mut out, _in_place) = output_frame(frame, &p);
        let dst = out.plane_mut(0);
        let mask = self.buffer_size - 1;
        let level_in = self.level_in;
        let level_out = self.level_out;
        let side_gain = self.side_gain;
        for n in 0..ns {
            let s0 = read_f64(&src[0], n * 2);
            let s1 = read_f64(&src[0], n * 2 + 1);
            let mut mid = match self.middle_source {
                0 => s0,
                1 => s1,
                2 => (s0 + s1) * 0.5,
                _ => (s0 - s1) * 0.5,
            };
            mid *= level_in;
            let wp = self.write_ptr as usize;
            self.buffer[wp] = mid;
            let p0 = (wp + self.buffer_size - self.delay[0] as usize) & mask;
            let p1 = (wp + self.buffer_size - self.delay[1] as usize) & mask;
            if self.middle_phase {
                mid = -mid;
            }
            let side0 = self.buffer[p0] * side_gain;
            let side1 = self.buffer[p1] * side_gain;
            let side_l = side0 * self.balance_l[0] - side1 * self.balance_l[1];
            let side_r = side1 * self.balance_r[1] - side0 * self.balance_r[0];
            write_f64(dst, n * 2, (mid + side_l) * level_out);
            write_f64(dst, n * 2 + 1, (mid + side_r) * level_out);
            self.write_ptr = (self.write_ptr + 1) & mask as u32;
        }
        Ok(out)
    }
}

// ============================================================ stereowiden

/// `af_stereowiden.c`: stereo widening with a feedback delay line
/// (packed float, stereo).
pub struct StereoWidenFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `delay` in milliseconds (default 20, 1..100).
    pub delay: f32,
    /// `feedback` (default 0.3, 0..0.9).
    pub feedback: f32,
    /// `crossfeed` (default 0.3, 0..0.8).
    pub crossfeed: f32,
    /// `drymix` (default 0.8, 0..1).
    pub drymix: f32,
    buffer: Vec<f32>,
    /// `s->cur` as an index into `buffer` (floats).
    cur: usize,
    length: usize,
    sample_rate: i32,
    configured: bool,
}

impl StereoWidenFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_FLT])],
            out_pads: vec![stereo_pad(&[AV_SAMPLE_FMT_FLT])],
            delay: 20.0,
            feedback: 0.3,
            crossfeed: 0.3,
            drymix: 0.8,
            buffer: Vec::new(),
            cur: 0,
            length: 0,
            sample_rate: 0,
            configured: false,
        };
        walk_opts(
            args,
            &["delay", "feedback", "crossfeed", "drymix"],
            |key, val| {
                match key {
                    "delay" => f.delay = parse_float_opt(val, 1.0, 100.0)?,
                    "feedback" => f.feedback = parse_float_opt(val, 0.0, 0.9)?,
                    "crossfeed" => f.crossfeed = parse_float_opt(val, 0.0, 0.8)?,
                    "drymix" => f.drymix = parse_float_opt(val, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        let sample_rate = link.sample_rate;
        if sample_rate <= 0 {
            return Err(EINVAL);
        }
        // config_input: length = lrintf(delay * sample_rate / 1000); length *= 2;
        let mut length = lrintf(self.delay * sample_rate as f32 / 1000.0);
        length *= 2;
        if length == 0 {
            return Err(EINVAL);
        }
        self.length = length as usize;
        self.buffer = vec![0.0; self.length];
        self.cur = 0;
        self.sample_rate = sample_rate;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for StereoWidenFilter {
    fn name(&self) -> &str {
        "stereowiden"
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
        if frame.format != AV_SAMPLE_FMT_FLT {
            return Err(EINVAL);
        }
        let channels = channels_of(&frame, link);
        if channels != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src = snapshot_planes(&frame, 1);
        let (mut out, _in_place) = output_frame(frame, &p);
        let dst = out.plane_mut(0);
        let drymix = self.drymix;
        let crossfeed = self.crossfeed;
        let feedback = self.feedback;
        for n in 0..ns {
            let left = read_f32(&src[0], n * 2);
            let right = read_f32(&src[0], n * 2 + 1);
            if self.cur == self.length {
                self.cur = 0;
            }
            let c0 = self.buffer[self.cur];
            let c1 = self.buffer[self.cur + 1];
            write_f32(
                dst,
                n * 2,
                drymix * left - crossfeed * right - feedback * c1,
            );
            write_f32(
                dst,
                n * 2 + 1,
                drymix * right - crossfeed * left - feedback * c0,
            );
            self.buffer[self.cur] = left;
            self.buffer[self.cur + 1] = right;
            self.cur += 2;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::samplefmt::AV_SAMPLE_FMT_FLTP;

    #[test]
    fn option_defaults() {
        let f = AsetNsamplesFilter::parse("").unwrap();
        assert_eq!(f.nb_out_samples, 1024);
        assert!(f.pad);

        let f = DcShiftFilter::parse("").unwrap();
        assert_eq!(f.shift, 0.0);
        assert_eq!(f.limiter_gain, 0.0);

        let f = ExtraStereoFilter::parse("").unwrap();
        assert_eq!(f.mult, 2.5);
        assert!(f.clip);

        let f = HaasFilter::parse("").unwrap();
        assert_eq!(f.middle_source, HAAS_SOURCE_MID);
        assert_eq!(f.left_delay, 2.05);
        assert_eq!(f.right_delay, 2.12);
        assert!(!f.left_phase);
        assert!(f.right_phase);

        let f = StereoWidenFilter::parse("").unwrap();
        assert_eq!(f.delay, 20.0);
        assert_eq!(f.feedback, 0.3);
        assert_eq!(f.crossfeed, 0.3);
        assert_eq!(f.drymix, 0.8);
    }

    #[test]
    fn option_ranges() {
        assert!(AsetNsamplesFilter::parse("n=1").is_ok());
        assert!(AsetNsamplesFilter::parse("n=0").is_err());
        assert!(AsetNsamplesFilter::parse("p=0").is_ok());
        assert!(AsetNsamplesFilter::parse("p=2").is_err());

        assert!(DcShiftFilter::parse("shift=-1").is_ok());
        assert!(DcShiftFilter::parse("shift=1.5").is_err());
        assert!(DcShiftFilter::parse("limitergain=1").is_ok());
        assert!(DcShiftFilter::parse("limitergain=-0.1").is_err());

        assert!(ExtraStereoFilter::parse("m=-10").is_ok());
        assert!(ExtraStereoFilter::parse("m=10.5").is_err());
        assert!(ExtraStereoFilter::parse("c=false").is_ok());

        assert!(HaasFilter::parse("middle_source=left").is_ok());
        assert!(HaasFilter::parse("middle_source=4").is_err());
        assert!(HaasFilter::parse("left_delay=40").is_ok());
        assert!(HaasFilter::parse("left_delay=40.5").is_err());
        assert!(HaasFilter::parse("left_gain=0.015625").is_ok());
        assert!(HaasFilter::parse("left_gain=0").is_err());

        assert!(StereoWidenFilter::parse("delay=1").is_ok());
        assert!(StereoWidenFilter::parse("delay=0.5").is_err());
        assert!(StereoWidenFilter::parse("feedback=0.9").is_ok());
        assert!(StereoWidenFilter::parse("feedback=1").is_err());
        assert!(StereoWidenFilter::parse("crossfeed=0.8").is_ok());
        assert!(StereoWidenFilter::parse("drymix=1").is_ok());
        assert!(StereoWidenFilter::parse("drymix=1.1").is_err());
    }

    #[test]
    fn bool_names_follow_opt_c() {
        assert!(parse_bool_opt("true").unwrap());
        assert!(parse_bool_opt("yes").unwrap());
        assert!(parse_bool_opt("on").unwrap());
        assert!(!parse_bool_opt("false").unwrap());
        assert!(!parse_bool_opt("off").unwrap());
        assert!(!parse_bool_opt("0").unwrap());
        assert!(parse_bool_opt("1").unwrap());
        assert!(parse_bool_opt("auto").is_err()); // -1 is out of [0,1]
        assert!(parse_bool_opt("2").is_err());
        assert!(parse_bool_opt("bogus").is_err());
    }

    #[test]
    fn clip_helpers_match_c() {
        assert_eq!(av_clipl_int32(i64::from(i32::MAX) + 1), i32::MAX);
        assert_eq!(av_clipl_int32(i64::from(i32::MIN) - 1), i32::MIN);
        assert_eq!(av_clipl_int32(-7), -7);
        assert_eq!(av_clipf(f32::NAN, -1.0, 1.0), -1.0);
        assert_eq!(av_clipf(2.0, -1.0, 1.0), 1.0);
    }

    #[test]
    fn lrintf_ties_to_even() {
        assert_eq!(lrintf(0.5), 0);
        assert_eq!(lrintf(1.5), 2);
        assert_eq!(lrintf(2.5), 2);
        assert_eq!(lrintf(-2.5), -2);
        assert_eq!(lrintf(44.1), 44);
    }

    #[test]
    fn multichannel_planes_beyond_eight() {
        let p = AudioParams {
            format: AV_SAMPLE_FMT_FLTP,
            channels: 10,
            channel_layout: 0,
            sample_rate: 44100,
            time_base: AVRational::new(1, 44100),
        };
        let mut a = p.alloc(8);
        assert_eq!(a.extended_buf.len(), 2);
        for ch in 0..10 {
            let pl = a.plane_mut(ch);
            for i in 0..8 {
                write_f32(pl, i, (ch * 10 + i) as f32);
            }
        }
        let mut b = p.alloc(8);
        copy_samples(&mut b, &a, 0, 0, 8, 10);
        for ch in 0..10 {
            for i in 0..8 {
                assert_eq!(read_f32(b.plane(ch), i), (ch * 10 + i) as f32);
            }
        }
    }
}
