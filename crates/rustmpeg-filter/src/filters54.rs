//! Filter batch 54: aderivative/aintegral, adynamicsmooth,
//! compensationdelay, crystalizer and earwax (wave-164).
//!
//! Clean-room ports of `libavfilter/af_aderivative.c`
//! (`CONFIG_ADERIVATIVE_FILTER` / `CONFIG_AINTEGRAL_FILTER`),
//! `libavfilter/af_adynamicsmooth.c` (`CONFIG_ADYNAMICSMOOTH_FILTER`),
//! `libavfilter/af_compensationdelay.c` (`CONFIG_COMPENSATIONDELAY_FILTER`),
//! `libavfilter/af_crystalizer.c` (`CONFIG_CRYSTALIZER_FILTER`) and
//! `libavfilter/af_earwax.c` (`CONFIG_EARWAX_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `aderivative`, `aintegral`,
//! `adynamicsmooth`, `compensationdelay`, `crystalizer` and `earwax`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/
//! libavfilter/<name>`.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `aderivative`/`aintegral`: no options.
//! * `adynamicsmooth`:
//!   - `sensitivity` (double, default 2, range 0..1000000).
//!   - `basefreq` (double, default 22050, range 2..1000000).
//!   - Positional: `sensitivity basefreq`.
//! * `compensationdelay`:
//!   - `mm` (int, default 0, range 0..10).
//!   - `cm` (int, default 0, range 0..100).
//!   - `m` (int, default 0, range 0..100).
//!   - `dry` (double, default 0, range 0..1).
//!   - `wet` (double, default 1, range 0..1).
//!   - `temp` (int, default 20, range -50..50).
//!   - Positional: `mm cm m dry wet temp`.
//! * `crystalizer`:
//!   - `i` (float, default 2.0, range -10..10).
//!   - `c` (bool, default 1, range 0..1).
//!   - Positional: `i c`.
//! * `earwax`: no options.
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, `AV_OPT_TYPE_BOOL` accepts `auto`/`true,y,yes,enable,enabled,on`
//! / `false,n,no,disable,disabled,off` and otherwise a full-string base-10
//! integer in [0,1].
//!
//! # Accepted formats
//!
//! * `aderivative`: `AV_SAMPLE_FMT_S16P`, `AV_SAMPLE_FMT_FLTP`,
//!   `AV_SAMPLE_FMT_S32P`, `AV_SAMPLE_FMT_DBLP`.
//! * `aintegral`: `AV_SAMPLE_FMT_FLTP`, `AV_SAMPLE_FMT_DBLP`.
//! * `adynamicsmooth`, `compensationdelay`: `AV_SAMPLE_FMT_DBLP` only
//!   (`FILTER_SINGLE_SAMPLEFMT`).
//! * `crystalizer`: `AV_SAMPLE_FMT_FLT`, `AV_SAMPLE_FMT_FLTP`,
//!   `AV_SAMPLE_FMT_DBL`, `AV_SAMPLE_FMT_DBLP`.
//! * `earwax`: `AV_SAMPLE_FMT_S16P` only, `AV_CHANNEL_LAYOUT_STEREO` only and
//!   44100 Hz only (`query_formats` advertises exactly those lists).
//!
//! A link/frame outside the advertised lists is rejected with `EINVAL` (the
//! C graph would have auto-inserted `aformat`/`aresample`, which is the
//! CLI's job in this crate too).
//!
//! # Port notes / limits
//!
//! * The crate's `FilterInstance` is a one-in/one-out push model; every
//!   filter in this batch is one-in/one-out upstream as well.
//! * `aderivative.c` defines two filters from one context. Both are ported
//!   as [`ADerivativeFilter`] (`integral` selects the second); the `prev`
//!   frame of one sample per channel is allocated on the first frame and
//!   persists across frames, exactly like C.
//! * `adynamicsmooth` keeps three state doubles per channel in its
//!   `coeffs` frame; `compensationdelay` keeps a power-of-two delay line and
//!   a write pointer shared by all channels and frames. Both are
//!   zero-initialized by `ff_get_audio_buffer` upstream and by the local
//!   [`AudioParams::alloc`] here.
//! * `compensationdelay` computes `delay` from the current option values in
//!   `config_input`; the C `process_command` recomputation is not modelled
//!   (this crate's API applies options at configure time). The delay line
//!   size uses the same `unsigned` shift loop as C.
//! * `crystalizer` has 16 template instantiations (inverse/noinverse x
//!   clip/noclip x flt/fltp/dbl/dblp). They are collapsed into one
//!   per-format loop with the two booleans, keeping the exact operation
//!   order: `prev` is updated with the *unclipped* value, the clip is
//!   applied afterwards, and `scale = 1 / (1 - mult)` is evaluated in the
//!   sample type.
//! * `earwax` keeps two 32-tap FIR states per channel pair. Its
//!   `scalarproduct` accumulates in `int32_t` and shifts right by 7 before
//!   `av_clip_int16`, which is ported literally.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//! * Runtime `process_command` updates and timeline (`ctx->is_disabled`)
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time and the disabled pass-through paths are exposed as plain
//!   boolean fields.
//!
//! # Skipped template paths
//!
//! None of the five sources has a template or per-architecture DSP file:
//! every one is scalar C and `-cpuflags 0` changes nothing (there is no
//! `x86/`, `aarch64/` or `*_template.c` companion for any of them). The
//! skipped upstream code is framework-level only:
//!
//! * `af_aderivative.c`: the `is_disabled` silence reset is ported, but the
//!   timeline machinery that sets it is not.
//! * `af_adynamicsmooth.c`, `af_compensationdelay.c`, `af_crystalizer.c`:
//!   `ff_filter_execute` slice threading (channels are split across jobs;
//!   one job is byte-identical), `process_command`, and the
//!   `av_frame_is_writable` dance (ported with the same in-place decision).
//! * `af_earwax.c`: `query_formats` negotiation is advertised as pad lists
//!   instead of running the framework negotiation.
//! * All five: `av_frame_copy_props` is modelled by [`copy_props`] for the
//!   fields the crate's `AVFrame` carries.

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
    AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S32P,
};
use rustmpeg_util::{av_frame_is_writable, AVBuffer, AVFrame, AVRational};

const EINVAL: i32 = -22;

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

fn av_clip_int16(a: i32) -> i16 {
    if (a.wrapping_add(0x8000) & !0xFFFF) != 0 {
        ((a >> 31) ^ 0x7FFF) as i16
    } else {
        a as i16
    }
}

fn av_sat_sub32(a: i32, b: i32) -> i32 {
    let r = i64::from(a) - i64::from(b);
    r.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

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

fn ffmax_f64(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

fn ffmin_f64(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// `av_clipd_c`.
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    ffmin_f64(ffmax_f64(a, amin), amax)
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

    fn from_link(link: &Link) -> Self {
        Self {
            format: link.format,
            channels: link.channels.max(0) as usize,
            channel_layout: link.channel_layout,
            sample_rate: link.sample_rate,
            time_base: link.time_base,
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

fn read_i16(s: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([s[i * 2], s[i * 2 + 1]])
}

fn write_i16(s: &mut [u8], i: usize, v: i16) {
    s[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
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

// ================================================ aderivative / aintegral

fn derivative_s16p(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_i16(src, n);
        let d = av_clip_int16(i32::from(current) - i32::from(read_i16(prv, 0)));
        write_i16(dst, n, d);
        write_i16(prv, 0, current);
    }
}

fn derivative_s32p(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_i32(src, n);
        let d = av_sat_sub32(current, read_i32(prv, 0));
        write_i32(dst, n, d);
        write_i32(prv, 0, current);
    }
}

fn derivative_fltp(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_f32(src, n);
        write_f32(dst, n, current - read_f32(prv, 0));
        write_f32(prv, 0, current);
    }
}

fn derivative_dblp(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_f64(src, n);
        write_f64(dst, n, current - read_f64(prv, 0));
        write_f64(prv, 0, current);
    }
}

fn integral_fltp(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_f32(src, n);
        let v = current + read_f32(prv, 0);
        write_f32(dst, n, v);
        write_f32(prv, 0, v);
    }
}

fn integral_dblp(src: &[u8], dst: &mut [u8], prv: &mut [u8], ns: usize) {
    for n in 0..ns {
        let current = read_f64(src, n);
        let v = current + read_f64(prv, 0);
        write_f64(dst, n, v);
        write_f64(prv, 0, v);
    }
}

/// `af_aderivative.c`: first difference (`aderivative`) or running sum
/// (`aintegral`) of the input, carrying one sample per channel between
/// frames.
pub struct ADerivativeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `true` for the `aintegral` variant (same context upstream).
    pub integral: bool,
    prev: Option<AVFrame>,
    /// `ctx->is_disabled`: pass through and reset the carried sample.
    pub disabled: bool,
    configured: bool,
}

impl ADerivativeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[
                    AV_SAMPLE_FMT_S16P,
                    AV_SAMPLE_FMT_FLTP,
                    AV_SAMPLE_FMT_S32P,
                    AV_SAMPLE_FMT_DBLP,
                ],
            )],
            out_pads: Vec::new(),
            integral: false,
            prev: None,
            disabled: false,
            configured: false,
        };
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    /// The `aintegral` variant (same upstream context, different pads).
    pub fn parse_integral(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self::parse(args)?;
        f.integral = true;
        f.in_pads[0].formats = vec![AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_DBLP];
        f.out_pads.clone_from(&f.in_pads);
        Ok(f)
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if self.configured {
            return Ok(());
        }
        if link.media_type != MEDIA_AUDIO {
            return Err(EINVAL);
        }
        let ok = if self.integral {
            matches!(link.format, AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_DBLP)
        } else {
            matches!(
                link.format,
                AV_SAMPLE_FMT_S16P | AV_SAMPLE_FMT_FLTP | AV_SAMPLE_FMT_S32P | AV_SAMPLE_FMT_DBLP
            )
        };
        if !ok {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for ADerivativeFilter {
    fn name(&self) -> &str {
        if self.integral {
            "aintegral"
        } else {
            "aderivative"
        }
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

        if self.disabled {
            // af_aderivative.c: reset the carried sample and forward.
            if let Some(prev) = self.prev.as_mut() {
                set_silence(prev, 0, 1, channels);
            }
            return Ok(frame);
        }

        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);

        if self.prev.is_none() {
            self.prev = Some(p.alloc(1));
        }
        let prev = self.prev.as_mut().unwrap();

        for ch in 0..channels {
            let src = frame.plane(ch);
            let dst = out.plane_mut(ch);
            let prv = prev.plane_mut(ch);
            if self.integral {
                match fmt {
                    AV_SAMPLE_FMT_FLTP => integral_fltp(src, dst, prv, ns),
                    AV_SAMPLE_FMT_DBLP => integral_dblp(src, dst, prv, ns),
                    _ => return Err(EINVAL),
                }
            } else {
                match fmt {
                    AV_SAMPLE_FMT_S16P => derivative_s16p(src, dst, prv, ns),
                    AV_SAMPLE_FMT_FLTP => derivative_fltp(src, dst, prv, ns),
                    AV_SAMPLE_FMT_S32P => derivative_s32p(src, dst, prv, ns),
                    AV_SAMPLE_FMT_DBLP => derivative_dblp(src, dst, prv, ns),
                    _ => return Err(EINVAL),
                }
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.prev = None;
    }
}

// ========================================================= adynamicsmooth

/// `af_adynamicsmooth.c`: dynamic smoothing of the input audio (two-pole
/// low-pass whose coefficient follows the band energy).
pub struct ADynamicSmoothFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `sensitivity` (default 2, 0..1000000).
    pub sensitivity: f64,
    /// `basefreq` (default 22050, 2..1000000).
    pub basefreq: f64,
    /// Per-channel state: `coeffs[0] = low1`, `coeffs[1] = low2`,
    /// `coeffs[2] = inz`.
    coeffs: Option<AVFrame>,
    pub disabled: bool,
}

impl ADynamicSmoothFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            sensitivity: 2.0,
            basefreq: 22050.0,
            coeffs: None,
            disabled: false,
        };
        walk_opts(args, &["sensitivity", "basefreq"], |key, val| {
            match key {
                "sensitivity" => f.sensitivity = parse_double_opt(val, 0.0, 1_000_000.0)?,
                "basefreq" => f.basefreq = parse_double_opt(val, 2.0, 1_000_000.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if self.coeffs.is_none() {
            self.coeffs = Some(AudioParams::from_link(link).alloc(3));
        }
        Ok(())
    }
}

impl FilterInstance for ADynamicSmoothFilter {
    fn name(&self) -> &str {
        "adynamicsmooth"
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
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let srcs = snapshot_planes(&frame, channels);
        // af_adynamicsmooth.c: wc = basefreq / in->sample_rate (per frame).
        let wc = self.basefreq / f64::from(frame.sample_rate);
        let (mut out, _in_place) = output_frame(frame, &p);

        let sensitivity = self.sensitivity;
        let coeffs = self.coeffs.as_mut().unwrap();
        for ch in 0..channels {
            let src = &srcs[ch];
            let dst = out.plane_mut(ch);
            let c = coeffs.plane_mut(ch);
            let mut low1 = read_f64(c, 0);
            let mut low2 = read_f64(c, 1);
            let mut inz = read_f64(c, 2);

            for n in 0..ns {
                let low1z = low1;
                let low2z = low2;
                let bandz = low2z - low1z;
                let wd = wc + sensitivity * bandz.abs();
                let g = 1.0f64.min(wd * (5.9948827 + wd * (-11.969296 + wd * 15.959062)));

                low1 = low1z + g * (0.5 * (read_f64(src, n) + inz) - low1z);
                low2 = low2z + g * (0.5 * (low1 + low1z) - low2z);
                inz = read_f64(src, n);
                write_f64(dst, n, if self.disabled { read_f64(src, n) } else { low2 });
            }

            write_f64(c, 0, low1);
            write_f64(c, 1, low2);
            write_f64(c, 2, inz);
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.coeffs = None;
    }
}

// ====================================================== compensationdelay

/// Speed of sound in air, in km/h (0 °C reference curve).
fn comp_delay_sound_speed_km_h(temp: i32) -> f64 {
    1.85325 * (643.95 * (((f64::from(temp) + 273.15) / 273.15).sqrt()))
}

fn comp_delay_sound_speed_cm_s(temp: i32) -> f64 {
    comp_delay_sound_speed_km_h(temp) * (1000.0 * 100.0) / (60.0 * 60.0)
}

fn comp_delay_sound_front_delay(temp: i32) -> f64 {
    1.0 / comp_delay_sound_speed_cm_s(temp)
}

/// Maximum distance the options can express (cm).
const COMP_DELAY_MAX_DISTANCE: f64 = 100.0 * 100.0 + 100.0 * 1.0 + 1.0;

/// Maximum delay (seconds) the delay line must hold.
fn comp_delay_max_delay() -> f64 {
    COMP_DELAY_MAX_DISTANCE * comp_delay_sound_front_delay(50)
}

/// `af_compensationdelay.c`: distance/temperature-controlled delay line
/// with dry/wet mix.
pub struct CompensationDelayFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mm` (default 0, 0..10).
    pub distance_mm: i32,
    /// `cm` (default 0, 0..100).
    pub distance_cm: i32,
    /// `m` (default 0, 0..100).
    pub distance_m: i32,
    /// `dry` (default 0, 0..1).
    pub dry: f64,
    /// `wet` (default 1, 0..1).
    pub wet: f64,
    /// `temp` (default 20, -50..50).
    pub temp: i32,
    delay: u32,
    w_ptr: u32,
    buf_size: u32,
    delay_frame: Option<AVFrame>,
    pub disabled: bool,
}

impl CompensationDelayFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            distance_mm: 0,
            distance_cm: 0,
            distance_m: 0,
            dry: 0.0,
            wet: 1.0,
            temp: 20,
            delay: 0,
            w_ptr: 0,
            buf_size: 1,
            delay_frame: None,
            disabled: false,
        };
        walk_opts(
            args,
            &["mm", "cm", "m", "dry", "wet", "temp"],
            |key, val| {
                match key {
                    "mm" => f.distance_mm = parse_int_opt(val, 0.0, 10.0)? as i32,
                    "cm" => f.distance_cm = parse_int_opt(val, 0.0, 100.0)? as i32,
                    "m" => f.distance_m = parse_int_opt(val, 0.0, 100.0)? as i32,
                    "dry" => f.dry = parse_double_opt(val, 0.0, 1.0)?,
                    "wet" => f.wet = parse_double_opt(val, 0.0, 1.0)?,
                    "temp" => f.temp = parse_int_opt(val, -50.0, 50.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    /// The configured delay in samples (`s->delay`).
    #[must_use]
    pub fn delay_samples(&self) -> u32 {
        self.delay
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if self.delay_frame.is_some() {
            return Ok(());
        }
        let sr = f64::from(link.sample_rate);
        let delay = (f64::from(self.distance_m) * 100.0
            + f64::from(self.distance_cm) * 1.0
            + f64::from(self.distance_mm) * 0.1)
            * comp_delay_sound_front_delay(self.temp)
            * sr;
        self.delay = delay as u32;

        let min_size = (sr * comp_delay_max_delay()) as u32;
        let mut new_size: u32 = 1;
        while new_size < min_size {
            new_size <<= 1;
        }
        self.buf_size = new_size;
        self.delay_frame = Some(AudioParams::from_link(link).alloc(new_size as usize));
        Ok(())
    }
}

impl FilterInstance for CompensationDelayFilter {
    fn name(&self) -> &str {
        "compensationdelay"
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
        if channels == 0 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);

        let b_mask = self.buf_size - 1;
        let delay = self.delay;
        let dry = self.dry;
        let wet = self.wet;
        let mut w_ptr: u32 = 0;

        for ch in 0..channels {
            w_ptr = self.w_ptr;
            let mut r_ptr = w_ptr.wrapping_add(self.buf_size).wrapping_sub(delay) & b_mask;

            let src = frame.plane(ch);
            let dst = out.plane_mut(ch);
            let buffer = self.delay_frame.as_mut().unwrap().plane_mut(ch);

            for n in 0..ns {
                let sample = read_f64(src, n);

                write_f64(buffer, w_ptr as usize, sample);
                write_f64(dst, n, dry * sample + wet * read_f64(buffer, r_ptr as usize));
                w_ptr = w_ptr.wrapping_add(1) & b_mask;
                r_ptr = r_ptr.wrapping_add(1) & b_mask;
            }
        }
        self.w_ptr = w_ptr;

        if self.disabled {
            return Ok(frame);
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.delay_frame = None;
    }
}

// ============================================================= crystalizer

/// `af_crystalizer.c`: noise-sharpening filter (first difference with
/// optional inversion and clipping).
pub struct CrystalizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `i` (default 2.0, -10..10).
    pub intensity: f32,
    /// `c` (default true).
    pub clip: bool,
    prev: Option<AVFrame>,
    pub disabled: bool,
}

impl CrystalizerFilter {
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
            intensity: 2.0,
            clip: true,
            prev: None,
            disabled: false,
        };
        walk_opts(args, &["i", "c"], |key, val| {
            match key {
                "i" => f.intensity = parse_float_opt(val, -10.0, 10.0)?,
                "c" => f.clip = parse_bool_opt(val)?,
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
}

impl FilterInstance for CrystalizerFilter {
    fn name(&self) -> &str {
        "crystalizer"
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

        if self.prev.is_none() {
            self.prev = Some(p.alloc(1));
        }
        let srcs = snapshot_planes(&frame, planes_of(fmt, channels));
        let (mut out, _in_place) = output_frame(frame, &p);

        let mult = if self.disabled { 0.0f32 } else { self.intensity };
        let clip = self.clip;
        let prev = self.prev.as_mut().unwrap();

        if fmt_planar(fmt) {
            for ch in 0..channels {
                let src = &srcs[ch];
                let dst = out.plane_mut(ch);
                let prv = prev.plane_mut(ch);
                match fmt {
                    AV_SAMPLE_FMT_FLTP => {
                        let scale = 1.0f32 / (-mult + 1.0);
                        for n in 0..ns {
                            let current = read_f32(src, n);
                            let mut v = if mult < 0.0 {
                                let v = (current - read_f32(prv, 0) * mult) * scale;
                                write_f32(prv, 0, v);
                                v
                            } else {
                                let v = current + (current - read_f32(prv, 0)) * mult;
                                write_f32(prv, 0, current);
                                v
                            };
                            if clip {
                                v = av_clipf(v, -1.0, 1.0);
                            }
                            write_f32(dst, n, v);
                        }
                    }
                    AV_SAMPLE_FMT_DBLP => {
                        let mult = f64::from(mult);
                        let scale = 1.0f64 / (-mult + 1.0);
                        for n in 0..ns {
                            let current = read_f64(src, n);
                            let mut v = if mult < 0.0 {
                                let v = (current - read_f64(prv, 0) * mult) * scale;
                                write_f64(prv, 0, v);
                                v
                            } else {
                                let v = current + (current - read_f64(prv, 0)) * mult;
                                write_f64(prv, 0, current);
                                v
                            };
                            if clip {
                                v = av_clipd(v, -1.0, 1.0);
                            }
                            write_f64(dst, n, v);
                        }
                    }
                    _ => return Err(EINVAL),
                }
            }
        } else {
            let src = &srcs[0];
            let dst = out.plane_mut(0);
            let prv = prev.plane_mut(0);
            match fmt {
                AV_SAMPLE_FMT_FLT => {
                    let scale = 1.0f32 / (-mult + 1.0);
                    for c in 0..channels {
                        for n in 0..ns {
                            let idx = n * channels + c;
                            let current = read_f32(src, idx);
                            let mut v = if mult < 0.0 {
                                let v = (current - read_f32(prv, c) * mult) * scale;
                                write_f32(prv, c, v);
                                v
                            } else {
                                let v = current + (current - read_f32(prv, c)) * mult;
                                write_f32(prv, c, current);
                                v
                            };
                            if clip {
                                v = av_clipf(v, -1.0, 1.0);
                            }
                            write_f32(dst, idx, v);
                        }
                    }
                }
                AV_SAMPLE_FMT_DBL => {
                    let mult = f64::from(mult);
                    let scale = 1.0f64 / (-mult + 1.0);
                    for c in 0..channels {
                        for n in 0..ns {
                            let idx = n * channels + c;
                            let current = read_f64(src, idx);
                            let mut v = if mult < 0.0 {
                                let v = (current - read_f64(prv, c) * mult) * scale;
                                write_f64(prv, c, v);
                                v
                            } else {
                                let v = current + (current - read_f64(prv, c)) * mult;
                                write_f64(prv, c, current);
                                v
                            };
                            if clip {
                                v = av_clipd(v, -1.0, 1.0);
                            }
                            write_f64(dst, idx, v);
                        }
                    }
                }
                _ => return Err(EINVAL),
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.prev = None;
    }
}

// ================================================================= earwax

/// 32-tap stereo FIR, interleaved as in `af_earwax.c` (`filt[i*2]` left,
/// `filt[i*2+1]` right).
const EARWAX_FILT: [i8; 64] = [
    4, -6, 4, -11, -1, -5, 3, 3, -2, 5, -5, 0, 9, 1, 6, 3, -4, -1, -5, -3, -2, -5, -7, 1, 6, -7,
    30, -29, 12, -3, -11, 4, -3, 7, -20, 23, 2, 0, 1, -6, -14, -5, 15, -18, 6, 7, 15, -10, -14,
    22, -7, -2, -4, 9, 6, -12, 6, -6, 0, -11, 0, -5, 4, 0,
];

const EARWAX_NUMTAPS: usize = 32;

fn scalarproduct(
    inp: &[i16],
    filt: &[i16; EARWAX_NUMTAPS],
    dst: &mut [u8],
    dstart: usize,
    count: usize,
) -> usize {
    let mut o = dstart;
    for i in 0..count {
        let mut sample: i32 = 0;
        for j in 0..EARWAX_NUMTAPS {
            sample = sample.wrapping_add(i32::from(inp[i + j]) * i32::from(filt[j]));
        }
        write_i16(dst, o, av_clip_int16(sample >> 7));
        o += 1;
    }
    o
}

/// `af_earwax.c`: stereo widener (two 32-tap FIRs per input channel, mixed
/// cross-wise), s16p/stereo/44100 only.
pub struct EarwaxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    filter: [[i16; EARWAX_NUMTAPS]; 2],
    taps: [[i16; EARWAX_NUMTAPS * 2]; 4],
    frames: [Option<AVFrame>; 2],
}

impl EarwaxFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: Vec::new(),
            out_pads: Vec::new(),
            filter: [[0; EARWAX_NUMTAPS]; 2],
            taps: [[0; EARWAX_NUMTAPS * 2]; 4],
            frames: [None, None],
        };
        // query_formats: s16p, stereo, 44100 only.
        let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_S16P]);
        p.channel_counts = vec![2];
        p.sample_rates = vec![44100];
        f.in_pads = vec![p];
        f.out_pads.clone_from(&f.in_pads);
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        for i in 0..EARWAX_NUMTAPS {
            f.filter[0][i] = i16::from(EARWAX_FILT[i * 2]);
            f.filter[1][i] = i16::from(EARWAX_FILT[i * 2 + 1]);
        }
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || link.format != AV_SAMPLE_FMT_S16P
            || link.channels != 2
            || link.sample_rate != 44100
        {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `convolve(ctx, in, input_ch, output_ch, filter_ch, tap_ch)`.
    fn convolve(
        &mut self,
        in_frame: &AVFrame,
        input_ch: usize,
        output_ch: usize,
        filter_ch: usize,
        tap_ch: usize,
    ) {
        let ns = in_frame.nb_samples.max(0) as usize;
        let taps = &mut self.taps[tap_ch];
        let filt = &self.filter[filter_ch];
        let src = in_frame.plane(input_ch);
        let src_i16: Vec<i16> = (0..ns).map(|i| read_i16(src, i)).collect();
        let dst_frame = self.frames[input_ch].as_mut().unwrap();
        let dst = dst_frame.plane_mut(output_ch);

        let len = EARWAX_NUMTAPS.min(ns);
        // copy part of new input and process with saved input
        taps[EARWAX_NUMTAPS..EARWAX_NUMTAPS + len].copy_from_slice(&src_i16[..len]);
        let dpos = scalarproduct(&taps[..len + EARWAX_NUMTAPS], filt, dst, 0, len);

        // process current input
        if ns >= EARWAX_NUMTAPS {
            scalarproduct(&src_i16, filt, dst, dpos, ns - EARWAX_NUMTAPS);
            // save part of input for next round
            taps[..EARWAX_NUMTAPS]
                .copy_from_slice(&src_i16[ns - EARWAX_NUMTAPS..ns]);
        } else {
            taps.copy_within(ns..ns + EARWAX_NUMTAPS, 0);
        }
    }

    fn mix(f0: &AVFrame, f1: &AVFrame, out: &mut [u8], i0: usize, i1: usize, ns: usize) {
        let a = f0.plane(i0);
        let b = f1.plane(i1);
        for n in 0..ns {
            write_i16(
                out,
                n,
                av_clip_int16(i32::from(read_i16(&a, n)) + i32::from(read_i16(&b, n))),
            );
        }
    }
}

impl FilterInstance for EarwaxFilter {
    fn name(&self) -> &str {
        "earwax"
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
        if frame.format != AV_SAMPLE_FMT_S16P || channels_of(&frame, link) != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let mut out = p.alloc(ns);
        copy_props(&mut out, &frame);

        for ch in 0..2 {
            let need = match &self.frames[ch] {
                Some(f) => (f.nb_samples as usize) < ns,
                None => true,
            };
            if need {
                self.frames[ch] = Some(p.alloc(ns));
            }
        }

        self.convolve(&frame, 0, 0, 0, 0);
        self.convolve(&frame, 0, 1, 1, 1);
        self.convolve(&frame, 1, 0, 0, 2);
        self.convolve(&frame, 1, 1, 1, 3);

        let f0 = self.frames[0].as_ref().unwrap();
        let f1 = self.frames[1].as_ref().unwrap();
        for out_ch in 0..2 {
            let (i0, i1) = if out_ch == 0 { (1, 0) } else { (0, 1) };
            let dst = out.plane_mut(out_ch);
            Self::mix(f0, f1, dst, i0, i1, ns);
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.frames = [None, None];
    }
}

// ------------------------------------------------------------------ misc

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_parsing_ranges() {
        assert!(ADynamicSmoothFilter::parse("sensitivity=0:basefreq=2").is_ok());
        assert!(ADynamicSmoothFilter::parse("sensitivity=1000000:basefreq=1000000").is_ok());
        assert!(ADynamicSmoothFilter::parse("sensitivity=-1").is_err());
        assert!(ADynamicSmoothFilter::parse("basefreq=1.5").is_err());
        assert!(CompensationDelayFilter::parse("mm=10:cm=100:m=100").is_ok());
        assert!(CompensationDelayFilter::parse("mm=11").is_err());
        assert!(CompensationDelayFilter::parse("temp=-50:dry=1:wet=0").is_ok());
        assert!(CompensationDelayFilter::parse("temp=51").is_err());
        assert!(CrystalizerFilter::parse("i=-10:c=0").is_ok());
        assert!(CrystalizerFilter::parse("i=10.5").is_err());
        assert!(CrystalizerFilter::parse("c=off").is_ok());
        assert!(ADerivativeFilter::parse("x=1").is_err());
        assert!(EarwaxFilter::parse("x=1").is_err());
    }

    #[test]
    fn clip_helpers() {
        assert_eq!(av_clip_int16(1000), 1000);
        assert_eq!(av_clip_int16(40000), 32767);
        assert_eq!(av_clip_int16(-40000), -32768);
        assert_eq!(av_sat_sub32(i32::MIN, 1), i32::MIN);
        assert_eq!(av_sat_sub32(i32::MAX, -1), i32::MAX);
        assert_eq!(av_sat_sub32(5, 3), 2);
    }
}
