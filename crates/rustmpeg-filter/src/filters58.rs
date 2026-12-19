//! Filter batch 58: acrusher, asubboost, alimiter, mcompand and drmeter
//! (wave-180).
//!
//! Clean-room ports of `libavfilter/af_acrusher.c`
//! (`CONFIG_ACRUSHER_FILTER`), `libavfilter/af_asubboost.c`
//! (`CONFIG_ASUBBOOST_FILTER`), `libavfilter/af_alimiter.c`
//! (`CONFIG_ALIMITER_FILTER`), `libavfilter/af_mcompand.c`
//! (`CONFIG_MCOMPAND_FILTER`) and `libavfilter/af_drmeter.c`
//! (`CONFIG_DRMETER_FILTER`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS (the
//! locks directory is empty). The system ffmpeg 9.1 on PATH exposes
//! `acrusher`, `asubboost`, `alimiter`, `mcompand` and `drmeter`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: `vibrato` (its per-channel
//! delay line is `av_malloc_array`-ed and read before every slot has been
//! written - the output depends on uninitialized heap contents),
//! `adecorrelate` (default `seed=-1` calls `av_get_random_seed()`, so the
//! default run is not reproducible), `apsyclip` (needs the float FFT
//! `AVTX` engine, which this crate does not carry), `anlms`/`anlmf`/`arls`
//! and `asdr`/`asisdr`/`apsnr` (two inputs, modelled by this crate's
//! single-input [`FilterInstance`]), `pan` (needs the libswresample
//! rematrix engine), `channelmap` (needs the full channel-layout string
//! parser in the option walk), the `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi`
//! wrappers (GPU) and the external-library/neural filters (`ladspa`, `lv2`,
//! `bs2b`, `rubberband`, `whisper`, `sofalizer`, `arnndn`, `asr`).
//! `flanger`, `chorus`, `asoftclip` and `asupercut` remain excluded for the
//! documented reason of earlier batches (uninitialized C heap state in their
//! DSP state).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `acrusher`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `level_out` (double, default 1, range 0.015625..64).
//!   - `bits` (double, default 8, range 1..64).
//!   - `mix` (double, default 0.5, range 0..1).
//!   - `mode` (int, default `lin`=0, range 0..1, unit `mode`): `lin`=0,
//!     `log`=1.
//!   - `dc` (double, default 1, range 0.25..4).
//!   - `aa` (double, default 0.5, range 0..1).
//!   - `samples` (double, default 1, range 1..250).
//!   - `lfo` (bool, default 0).
//!   - `lforange` (double, default 20, range 1..250).
//!   - `lforate` (double, default 0.3, range 0.01..200).
//!   - Positional: `level_in level_out bits mix mode dc aa samples lfo
//!     lforange lforate`.
//! * `asubboost`:
//!   - `dry` (double, default 1, range 0..1).
//!   - `wet` (double, default 1, range 0..1).
//!   - `boost` (double, default 2, range 1..12).
//!   - `decay` (double, default 0, range 0..1).
//!   - `feedback` (double, default 0.9, range 0..1).
//!   - `cutoff` (double, default 100, range 50..900).
//!   - `slope` (double, default 0.5, range 0.0001..1).
//!   - `delay` (double, default 20, range 1..100).
//!   - `channels` (string, default "all"): channel layout to filter.
//!   - Positional: `dry wet boost decay feedback cutoff slope delay
//!     channels`.
//! * `alimiter`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `level_out` (double, default 1, range 0.015625..64).
//!   - `limit` (double, default 1, range 0.0625..1).
//!   - `attack` (double, default 5, range 0.1..80).
//!   - `release` (double, default 50, range 1..8000).
//!   - `asc` (bool, default 0).
//!   - `asc_level` (double, default 0.5, range 0..1).
//!   - `level` (bool, default 1).
//!   - `latency` (bool, default 0).
//!   - Positional: `level_in level_out limit attack release asc asc_level
//!     level latency`.
//! * `mcompand`:
//!   - `args` (string, default the five-band string of the upstream table):
//!     per-band `attacks,decays curve points topfreq [delay [volume
//!     [gain]]]` joined by `|`.
//! * `drmeter`:
//!   - `length` (double, default 3, range 0.01..10): window length in
//!     seconds.
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, named unit constants are accepted before the numeric form and
//! `AV_OPT_TYPE_BOOL` goes through `set_string_bool`.
//!
//! # Accepted formats
//!
//! * `acrusher`: `AV_SAMPLE_FMT_DBL`, any channel count.
//! * `asubboost`: `AV_SAMPLE_FMT_DBLP`, any channel count.
//! * `alimiter`: `AV_SAMPLE_FMT_DBL`, any channel count.
//! * `mcompand`: `AV_SAMPLE_FMT_DBLP`, any channel count.
//! * `drmeter`: `AV_SAMPLE_FMT_FLT` and `AV_SAMPLE_FMT_FLTP`, any channel
//!   count.
//!
//! A mismatching frame is rejected with `EINVAL` (the C graph would have
//! auto-inserted `aformat`/`aresample`, which is the CLI's job in this crate
//! too).
//!
//! # Port notes / limits
//!
//! * All five keep their per-channel state across frames exactly like the C
//!   contexts (`av_calloc`/zeroed context memory or `ff_get_audio_buffer`'s
//!   silence-filled frames), which is why they are oracle-stable.
//! * `acrusher` replicates the `roundf`/`round` split (the bit-reduction
//!   rounding is single precision, the LFO sample count is double rounded
//!   half away from zero) and the reuse of the `samples` option field as the
//!   running LFO value.
//! * `asubboost` parses `channels` with this crate's
//!   `AVChannelLayout::from_string`; on a parse error the previous layout is
//!   kept (C leaves the partially-parsed struct behind, which is not
//!   modelled). Bypassed channels are copied unchanged.
//! * `alimiter` ports the whole look-ahead limiter including the `asc`
//!   auto-release bookkeeping, the fifo timestamp correction and the
//!   `latency` trim/pad. `request_frame()`'s tail padding is exposed as
//!   [`ALimiterFilter::drain`] (the pull-model hook this crate has no
//!   equivalent for); with `latency=0` the method returns nothing. The
//!   integer division in the `pdelta` expressions is guarded: upstream
//!   would divide by zero only for an impossible stream, this port yields
//!   `+inf` there.
//! * `mcompand` ports the band routing literally (the `abuf`/`bbuf`/`cbuf`
//!   pointer swap), the persistent `band_buf1/2/3` scratch frames and the
//!   never-initialized `delay_size` field that makes the look-ahead branch
//!   apply the volume to the delay slot in place. Upstream's `Crossover.pos`
//!   is shared by all channels of a band while `previous[]` is per channel,
//!   so after a partial last frame the mirrored ring is read out of phase:
//!   the output of that frame depends on its exact length (a documented
//!   upstream quirk, not reproduced by construction but matched for the
//!   oracle framing). The oracle fixtures replay 1024-sample frames (the
//!   default `aevalsrc` framing); full frames are frame-size invariant. The
//!   `args` parser mirrors `av_strtok`
//!   and `sscanf("%lf")` including its prefix semantics for decimal,
//!   `inf`/`nan`; hexadecimal float literals are not accepted (documented
//!   limit shared with the rest of the crate).
//! * `drmeter` passes frames through untouched and accumulates the same
//!   float statistics; [`DRMeterFilter::stats_lines`] renders the upstream
//!   `av_log` lines with a C `%g` (precision 6) formatter so they can be
//!   compared against the oracle's log output.
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either.
//! * The sample data is stored little-endian (the x86 oracle's native
//!   order), like the rest of the crate.
//!
//! # Skipped template paths
//!
//! None of the five sources has a `*_template.c` or per-architecture DSP
//! file: every one is scalar C and `-cpuflags 0` changes nothing (there is
//! no `x86/`, `aarch64/` or `*_template.c` companion for any of them). The
//! skipped upstream code is framework-level only:
//!
//! * all five: `query_formats` negotiation (advertised as pad lists), slice
//!   threading (`ff_filter_execute` splits channels; one job is
//!   byte-identical), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_alimiter.c`: the `request_frame` pull loop is the [`ALimiterFilter::drain`]
//!   method instead of a graph callback.
//! * `af_mcompand.c`: the persistent `band_buf1/2/3` frames are per-frame
//!   scratch vectors (identical outputs, see above).
//! * `af_drmeter.c`: `av_log` output is returned as strings from
//!   [`DRMeterFilter::stats_lines`] instead of being written to a logger.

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
    clippy::unnecessary_literal_bound,
    clippy::manual_clamp,
    clippy::if_same_then_else
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::{
    av_get_bytes_per_sample, av_sample_fmt_is_planar, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP,
    AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLTP,
};
use rustmpeg_util::{
    av_frame_is_writable, av_rescale_q, AVChannelLayout, AVFrame, AVRational, AVBuffer,
    AV_CHANNEL_ORDER_NATIVE, AV_CHANNEL_ORDER_UNSPEC, AV_NOPTS_VALUE,
};
use std::collections::VecDeque;
use std::f64::consts::PI;

const EINVAL: i32 = -22;
const M_LN10: f64 = std::f64::consts::LN_10;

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

/// `AV_OPT_TYPE_DOUBLE`: range-check and store the double.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// C `strtol(s, &end, 10)`: leading whitespace, optional sign, digits; the
/// rest of the string is ignored (only `end == s` is an error in `opt.c`).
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
    if !any {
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

// -------------------------------------------------------------- audio IO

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

/// `AVChannelLayout` of a link (native mask when known, UNSPEC otherwise).
fn link_layout(link: &Link, channels: usize) -> AVChannelLayout {
    if link.channel_layout != 0 {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_NATIVE,
            nb_channels: channels as i32,
            mask: link.channel_layout,
            map: Vec::new(),
        }
    } else {
        AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: channels as i32,
            mask: 0,
            map: Vec::new(),
        }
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
        if self.channel_layout != 0 {
            out.ch_layout = AVChannelLayout {
                order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
                nb_channels: self.channels as i32,
                mask: self.channel_layout,
                map: Vec::new(),
            };
        }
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

/// `av_frame_copy_props` subset for audio frames (format, channels and
/// channel layout are *not* copied by C, so an output link property set by
/// `ff_get_audio_buffer` survives the props copy).
fn copy_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.pkt_duration = src.pkt_duration;
    dst.duration = src.duration;
    dst.time_base = src.time_base;
    dst.flags = src.flags;
    dst.sample_rate = src.sample_rate;
    dst.metadata.clone_from(&src.metadata);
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

fn read_f32(s: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]])
}

fn ffmin(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

fn ffmax(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// `av_clipd(a, amin, amax)` (NaN passes through, like C).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip(a, amin, amax)` for ints.
fn av_clip(a: i64, amin: i64, amax: i64) -> i64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `FFSIGN(a)`: `(a) > 0 ? 1 : -1`.
fn ffsign(a: f64) -> f64 {
    if a > 0.0 { 1.0 } else { -1.0 }
}

// ================================================================ acrusher
//
// libavfilter/af_acrusher.c

/// `mode` unit constants (af_acrusher.c).
pub const ACRUSHER_MODE_LIN: i64 = 0;
pub const ACRUSHER_MODE_LOG: i64 = 1;

/// `LFOContext`.
#[derive(Clone, Copy, Debug, Default)]
struct LfoContext {
    freq: f64,
    offset: f64,
    srate: i32,
    amount: f64,
    pwidth: f64,
    phase: f64,
}

/// `SRContext`.
#[derive(Clone, Copy, Debug, Default)]
struct SrContext {
    target: f64,
    real: f64,
    samples: f64,
    last: f64,
}

/// `af_acrusher.c` - reduce audio bit resolution.
pub struct ACrusherFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0.015625..64).
    pub level_in: f64,
    /// `level_out` (default 1, 0.015625..64).
    pub level_out: f64,
    /// `bits` (default 8, 1..64).
    pub bits: f64,
    /// `mix` (default 0.5, 0..1).
    pub mix: f64,
    /// `mode` (default `lin`=0, 0..1).
    pub mode: i64,
    /// `dc` (default 1, 0.25..4).
    pub dc: f64,
    /// `aa` (default 0.5, 0..1).
    pub aa: f64,
    /// `samples` (default 1, 1..250); reused as the running LFO value.
    pub samples: f64,
    /// `lfo` (bool, default 0).
    pub lfo_enabled: bool,
    /// `lforange` (default 20, 1..250).
    pub lforange: f64,
    /// `lforate` (default 0.3, 0.01..200).
    pub lforate: f64,
    // config_input() derived state.
    idc: f64,
    sqr: f64,
    aa1: f64,
    coeff: f64,
    round: i32,
    smin: f64,
    sdiff: f64,
    lfo: LfoContext,
    sr: Vec<SrContext>,
    configured: bool,
}

impl ACrusherFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBL],
            )],
            out_pads: Vec::new(),
            level_in: 1.0,
            level_out: 1.0,
            bits: 8.0,
            mix: 0.5,
            mode: ACRUSHER_MODE_LIN,
            dc: 1.0,
            aa: 0.5,
            samples: 1.0,
            lfo_enabled: false,
            lforange: 20.0,
            lforate: 0.3,
            idc: 0.0,
            sqr: 0.0,
            aa1: 0.0,
            coeff: 0.0,
            round: 0,
            smin: 0.0,
            sdiff: 0.0,
            lfo: LfoContext::default(),
            sr: Vec::new(),
            configured: false,
        };
        walk_opts(
            args,
            &[
                "level_in", "level_out", "bits", "mix", "mode", "dc", "aa", "samples", "lfo",
                "lforange", "lforate",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.015625, 64.0)?,
                    "bits" => f.bits = parse_double_opt(val, 1.0, 64.0)?,
                    "mix" => f.mix = parse_double_opt(val, 0.0, 1.0)?,
                    "mode" => {
                        f.mode = parse_int_named(
                            val,
                            &[("lin", ACRUSHER_MODE_LIN), ("log", ACRUSHER_MODE_LOG)],
                            0.0,
                            1.0,
                        )?
                    }
                    "dc" => f.dc = parse_double_opt(val, 0.25, 4.0)?,
                    "aa" => f.aa = parse_double_opt(val, 0.0, 1.0)?,
                    "samples" => f.samples = parse_double_opt(val, 1.0, 250.0)?,
                    "lfo" => f.lfo_enabled = parse_bool_opt(val)?,
                    "lforange" => f.lforange = parse_double_opt(val, 1.0, 250.0)?,
                    "lforate" => f.lforate = parse_double_opt(val, 0.01, 200.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        // config_input().
        self.idc = 1.0 / self.dc;
        self.coeff = self.bits.exp2() - 1.0;
        self.sqr = (self.coeff / 2.0).sqrt();
        self.aa1 = (1.0 - self.aa) / 2.0;
        self.round = self.samples.round() as i32;
        let rad = self.lforange / 2.0;
        self.smin = ffmax(self.samples - rad, 1.0);
        let sunder = self.samples - rad - self.smin;
        let mut smax = ffmin(self.samples + rad, 250.0);
        let sover = self.samples + rad - smax;
        smax -= sunder;
        self.smin -= sover;
        self.sdiff = smax - self.smin;
        self.lfo.freq = self.lforate;
        self.lfo.pwidth = 1.0;
        self.lfo.srate = link.sample_rate;
        self.lfo.amount = 0.5;
        self.sr = vec![SrContext::default(); link.channels as usize];
        self.configured = true;
        Ok(())
    }

    fn lfo_get(&self) -> f64 {
        let mut phs = ffmin(
            100.0,
            self.lfo.phase / ffmin(1.99, ffmax(0.01, self.lfo.pwidth)) + self.lfo.offset,
        );
        if phs > 1.0 {
            phs %= 1.0;
        }
        let val = ((phs * 360.0) * PI / 180.0).sin();
        val * self.lfo.amount
    }

    fn lfo_advance(&mut self, count: u32) {
        self.lfo.phase = (self.lfo.phase
            + f64::from(count) * self.lfo.freq * (1.0 / f64::from(self.lfo.srate)))
        .abs();
        if self.lfo.phase >= 1.0 {
            self.lfo.phase %= 1.0;
        }
    }

    fn factor(y: f64, k: f64, aa1: f64, aa: f64) -> f64 {
        0.5 * ((PI * ((y - k).abs() - aa1) / aa - std::f64::consts::FRAC_PI_2).sin() + 1.0)
    }

    fn bitreduction(&self, input: f64) -> f64 {
        let sqr = self.sqr;
        let coeff = self.coeff;
        let aa = self.aa;
        let aa1 = self.aa1;
        // add dc
        let input = if input > 0.0 {
            input * self.dc
        } else {
            input * self.idc
        };
        let mut k;
        match self.mode {
            ACRUSHER_MODE_LOG => {
                let y = sqr * input.abs().ln() + sqr * sqr;
                k = f64::from((y as f32).round());
                if input == 0.0 {
                    k = 0.0;
                } else if k - aa1 <= y && y <= k + aa1 {
                    k = input / input.abs() * (k / sqr - sqr).exp();
                } else if y > k + aa1 {
                    let x = (k / sqr - sqr).exp();
                    k = ffsign(input)
                        * (x + (((k + 1.0) / sqr - sqr).exp() - x) * Self::factor(y, k, aa1, aa));
                } else {
                    let x = (k / sqr - sqr).exp();
                    k = input / input.abs()
                        * (x - (x - ((k - 1.0) / sqr - sqr).exp()) * Self::factor(y, k, aa1, aa));
                }
            }
            _ => {
                let y = input * coeff;
                k = f64::from((y as f32).round());
                if k - aa1 <= y && y <= k + aa1 {
                    k /= coeff;
                } else if y > k + aa1 {
                    k = k / coeff + ((k + 1.0) / coeff - k / coeff) * Self::factor(y, k, aa1, aa);
                } else {
                    k = k / coeff - (k / coeff - (k - 1.0) / coeff) * Self::factor(y, k, aa1, aa);
                }
            }
        }
        // mix between dry and wet signal
        k += (input - k) * self.mix;
        // remove dc
        if k > 0.0 { k * self.idc } else { k * self.dc }
    }

    fn samplereduction(round: i32, samples: f64, sr: &mut SrContext, input: f64) -> f64 {
        sr.samples += 1.0;
        if sr.samples >= f64::from(round) {
            sr.target += samples;
            sr.real += f64::from(round);
            if sr.target + samples >= sr.real + 1.0 {
                sr.last = input;
                sr.target = 0.0;
                sr.real = 0.0;
            }
            sr.samples = 0.0;
        }
        sr.last
    }
}

impl FilterInstance for ACrusherFilter {
    fn name(&self) -> &str {
        "acrusher"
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
        if channels == 0 {
            return Err(EINVAL);
        }
        if channels > self.sr.len() {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let writable = av_frame_is_writable(&frame) != 0;
        // The C code reads `src` while writing `dst`; reads always precede
        // the write at the same index, so a snapshot is equivalent.
        let src_snap: Vec<u8> = frame.plane(0).to_vec();
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        let level_in = self.level_in;
        let level_out = self.level_out;
        let mix = self.mix;
        {
            let dst = out.plane_mut(0);
            for n in 0..ns {
                if self.lfo_enabled {
                    self.samples = self.smin + self.sdiff * (self.lfo_get() + 0.5);
                    self.round = self.samples.round() as i32;
                }
                for c in 0..channels {
                    let src_sample = read_f64(&src_snap, n * channels + c);
                    let mut sample = src_sample * level_in;
                    sample = mix
                        * Self::samplereduction(self.round, self.samples, &mut self.sr[c], sample)
                        + src_sample * (1.0 - mix) * level_in;
                    let v = self.bitreduction(sample) * level_out;
                    write_f64(dst, n * channels + c, v);
                }
                if self.lfo_enabled {
                    self.lfo_advance(1);
                }
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.sr.clear();
        self.lfo = LfoContext::default();
        self.configured = false;
    }
}

// =============================================================== asubboost
//
// libavfilter/af_asubboost.c

/// `af_asubboost.c` - boost subwoofer frequencies.
pub struct ASubBoostFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `dry` (default 1, 0..1).
    pub dry_gain: f64,
    /// `wet` (default 1, 0..1).
    pub wet_gain: f64,
    /// `boost` (default 2, 1..12).
    pub max_boost: f64,
    /// `decay` (default 0, 0..1).
    pub decay: f64,
    /// `feedback` (default 0.9, 0..1).
    pub feedback: f64,
    /// `cutoff` (default 100, 50..900).
    pub cutoff: f64,
    /// `slope` (default 0.5, 0.0001..1).
    pub slope: f64,
    /// `delay` (default 20, 1..100).
    pub delay: f64,
    /// `channels` (default "all").
    pub channels: String,
    a1: f64,
    a2: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    ch_layout: AVChannelLayout,
    write_pos: Vec<i32>,
    buffer_samples: i32,
    w: Vec<[f64; 3]>,
    buffer: Vec<Vec<f64>>,
    configured: bool,
}

impl ASubBoostFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            dry_gain: 1.0,
            wet_gain: 1.0,
            max_boost: 2.0,
            decay: 0.0,
            feedback: 0.9,
            cutoff: 100.0,
            slope: 0.5,
            delay: 20.0,
            channels: "all".to_string(),
            a1: 0.0,
            a2: 0.0,
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            ch_layout: AVChannelLayout::default(),
            write_pos: Vec::new(),
            buffer_samples: 0,
            w: Vec::new(),
            buffer: Vec::new(),
            configured: false,
        };
        walk_opts(
            args,
            &[
                "dry", "wet", "boost", "decay", "feedback", "cutoff", "slope", "delay",
                "channels",
            ],
            |key, val| {
                match key {
                    "dry" => f.dry_gain = parse_double_opt(val, 0.0, 1.0)?,
                    "wet" => f.wet_gain = parse_double_opt(val, 0.0, 1.0)?,
                    "boost" => f.max_boost = parse_double_opt(val, 1.0, 12.0)?,
                    "decay" => f.decay = parse_double_opt(val, 0.0, 1.0)?,
                    "feedback" => f.feedback = parse_double_opt(val, 0.0, 1.0)?,
                    "cutoff" => f.cutoff = parse_double_opt(val, 50.0, 900.0)?,
                    "slope" => f.slope = parse_double_opt(val, 0.0001, 1.0)?,
                    "delay" => f.delay = parse_double_opt(val, 1.0, 100.0)?,
                    "channels" => f.channels = strip_quotes(val),
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn get_coeffs(&mut self, sample_rate: i32) {
        let w0 = 2.0 * PI * self.cutoff / f64::from(sample_rate);
        let alpha = w0.sin() / 2.0 * (2.0 * (1.0 / self.slope - 1.0) + 2.0).sqrt();
        let a0 = 1.0 + alpha;
        let mut a1 = -2.0 * w0.cos();
        let mut a2 = 1.0 - alpha;
        let mut b0 = (1.0 - w0.cos()) / 2.0;
        let mut b1 = 1.0 - w0.cos();
        let mut b2 = (1.0 - w0.cos()) / 2.0;
        a1 /= a0;
        a2 /= a0;
        b0 /= a0;
        b1 /= a0;
        b2 /= a0;
        self.a1 = a1;
        self.a2 = a2;
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.buffer_samples = (f64::from(sample_rate) * self.delay / 1000.0) as i32;
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let channels = link.channels as usize;
        // sample_rate/10 samples per channel; at least one so absurd
        // sample rates cannot index an empty buffer (upstream would read
        // out of bounds there).
        self.buffer = vec![vec![0.0; ((link.sample_rate / 10) as usize).max(1)]; channels];
        self.w = vec![[0.0; 3]; channels];
        self.write_pos = vec![0; channels];
        self.get_coeffs(link.sample_rate);
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for ASubBoostFilter {
    fn name(&self) -> &str {
        "asubboost"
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
        if channels == 0 || channels > self.write_pos.len() {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let writable = av_frame_is_writable(&frame) != 0;
        let src_planes: Vec<Vec<u8>> = (0..channels).map(|ch| frame.plane(ch).to_vec()).collect();
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };

        // fp->filter_frame(): copy the input layout, then let the option
        // replace it when it is not "all".
        let in_layout = link_layout(link, channels);
        let mut layout = in_layout.clone();
        if self.channels != "all" {
            if let Ok(l) = AVChannelLayout::from_string(&self.channels) {
                layout = l;
            }
        }
        self.ch_layout = layout;

        let dry = self.dry_gain;
        let wet = self.wet_gain;
        let feedback = self.feedback;
        let decay = self.decay;
        let max_boost = self.max_boost;
        let b0 = self.b0;
        let b1 = self.b1;
        let b2 = self.b2;
        let a1 = -self.a1;
        let a2 = -self.a2;
        let buffer_samples = self.buffer_samples;
        let a = 0.00001;
        let b = 1.0 - a;

        for ch in 0..channels {
            let src = &src_planes[ch];
            let channel = in_layout.channel_from_index(ch as u32);
            let bypass = self.ch_layout.index_from_channel(channel) < 0;
            let dst = out.plane_mut(ch);
            if bypass {
                if !writable {
                    dst[..ns * 8].copy_from_slice(&src[..ns * 8]);
                }
                continue;
            }
            let buffer = &mut self.buffer[ch];
            let w = &mut self.w[ch];
            let mut write_pos = self.write_pos[ch];
            for n in 0..ns {
                let x = read_f64(src, n);
                let out_sample = x * b0 + w[0];
                w[0] = b1 * x + w[1] + a1 * out_sample;
                w[1] = b2 * x + a2 * out_sample;
                buffer[write_pos as usize] =
                    buffer[write_pos as usize] * decay + out_sample * feedback;
                let mut boost = av_clipd(
                    (1.0 - (x * dry).abs()) / buffer[write_pos as usize].abs(),
                    0.0,
                    max_boost,
                );
                w[2] = if boost > w[2] {
                    w[2] * b + a * boost
                } else {
                    w[2] * a + b * boost
                };
                w[2] = av_clipd(w[2], 0.0, max_boost);
                boost = (x * dry + w[2] * buffer[write_pos as usize]) * wet;
                write_f64(dst, n, boost);
                write_pos += 1;
                if write_pos >= buffer_samples {
                    write_pos = 0;
                }
            }
            self.write_pos[ch] = write_pos;
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.buffer.clear();
        self.w.clear();
        self.write_pos.clear();
        self.ch_layout = AVChannelLayout::default();
        self.configured = false;
    }
}

// ================================================================= alimiter
//
// libavfilter/af_alimiter.c

/// `MetaItem`.
#[derive(Clone, Copy, Debug, Default)]
struct MetaItem {
    pts: i64,
    nb_samples: i32,
}

/// `af_alimiter.c` - audio look-ahead limiter.
pub struct ALimiterFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0.015625..64).
    pub level_in: f64,
    /// `level_out` (default 1, 0.015625..64).
    pub level_out: f64,
    /// `limit` (default 1, 0.0625..1).
    pub limit: f64,
    /// `attack` (default 5, 0.1..80).
    pub attack: f64,
    /// `release` (default 50, 1..8000).
    pub release: f64,
    /// `asc` (bool, default 0).
    pub auto_release: bool,
    /// `asc_level` (default 0.5, 0..1).
    pub asc_coeff: f64,
    /// `level` (bool, default 1).
    pub auto_level: bool,
    /// `latency` (bool, default 0).
    pub latency: bool,
    // runtime state.
    att: f64,
    asc: f64,
    asc_c: i32,
    asc_pos: i32,
    buffer: Vec<f64>,
    buffer_size: i32,
    pos: i32,
    nextpos: Vec<i32>,
    nextdelta: Vec<f64>,
    in_trim: i32,
    out_pad: i32,
    next_in_pts: i64,
    next_out_pts: i64,
    fifo: VecDeque<MetaItem>,
    delta: f64,
    nextiter: i32,
    nextlen: i32,
    asc_changed: i32,
    params: AudioParams,
    configured: bool,
}

impl ALimiterFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBL],
            )],
            out_pads: Vec::new(),
            level_in: 1.0,
            level_out: 1.0,
            limit: 1.0,
            attack: 5.0,
            release: 50.0,
            auto_release: false,
            asc_coeff: 0.5,
            auto_level: true,
            latency: false,
            att: 1.0,
            asc: 0.0,
            asc_c: 0,
            asc_pos: -1,
            buffer: Vec::new(),
            buffer_size: 0,
            pos: 0,
            nextpos: Vec::new(),
            nextdelta: Vec::new(),
            in_trim: 0,
            out_pad: 0,
            next_in_pts: AV_NOPTS_VALUE,
            next_out_pts: AV_NOPTS_VALUE,
            fifo: VecDeque::new(),
            delta: 0.0,
            nextiter: 0,
            nextlen: 0,
            asc_changed: 0,
            params: AudioParams {
                format: AV_SAMPLE_FMT_DBL,
                channels: 0,
                channel_layout: 0,
                sample_rate: 0,
                time_base: AVRational::new(0, 1),
            },
            configured: false,
        };
        walk_opts(
            args,
            &[
                "level_in", "level_out", "limit", "attack", "release", "asc", "asc_level",
                "level", "latency",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.015625, 64.0)?,
                    "limit" => f.limit = parse_double_opt(val, 0.0625, 1.0)?,
                    "attack" => f.attack = parse_double_opt(val, 0.1, 80.0)?,
                    "release" => f.release = parse_double_opt(val, 1.0, 8000.0)?,
                    "asc" => f.auto_release = parse_bool_opt(val)?,
                    "asc_level" => f.asc_coeff = parse_double_opt(val, 0.0, 1.0)?,
                    "level" => f.auto_level = parse_bool_opt(val)?,
                    "latency" => f.latency = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        let channels = link.channels;
        // config_input().
        let obuffer_size = i64::from(link.sample_rate) * i64::from(channels) / 10 + i64::from(channels);
        if obuffer_size > i64::from(i32::MAX) {
            return Err(EINVAL);
        }
        let obuffer_size = obuffer_size as usize;
        self.buffer = vec![0.0; obuffer_size];
        self.nextdelta = vec![0.0; obuffer_size];
        self.nextpos = vec![-1; obuffer_size];
        self.buffer_size = (f64::from(link.sample_rate) * (self.attack / 1000.0) * f64::from(channels))
            as i32;
        self.buffer_size -= self.buffer_size % channels;
        if self.latency {
            self.in_trim = self.buffer_size / channels - 1;
            self.out_pad = self.in_trim;
        }
        self.next_out_pts = AV_NOPTS_VALUE;
        self.next_in_pts = AV_NOPTS_VALUE;
        if self.buffer_size <= 0 {
            return Err(EINVAL);
        }
        self.params = AudioParams {
            format: AV_SAMPLE_FMT_DBL,
            channels: channels as usize,
            channel_layout: link.channel_layout,
            sample_rate: link.sample_rate,
            time_base: link.time_base,
        };
        self.configured = true;
        Ok(())
    }

    fn get_rdelta(
        &self,
        release: f64,
        asc_coeff: f64,
        sample_rate: i32,
        limit: f64,
        patt: f64,
        asc: bool,
    ) -> f64 {
        let mut rdelta = (1.0 - patt) / (f64::from(sample_rate) * release);
        if asc && self.auto_release && self.asc_c > 0 {
            let a_att = limit / (asc_coeff * self.asc) * f64::from(self.asc_c);
            if a_att > patt {
                let delta = ffmax(
                    (a_att - patt) / (f64::from(sample_rate) * release),
                    rdelta / 10.0,
                );
                if delta < rdelta {
                    rdelta = delta;
                }
            }
        }
        rdelta
    }

    /// `filter_frame()` returning `None` when the frame is fully trimmed
    /// (upstream returns 0 without emitting).
    fn process(&mut self, frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if frame.format != AV_SAMPLE_FMT_DBL {
            return Err(EINVAL);
        }
        let link = Link {
            media_type: MEDIA_AUDIO,
            format: AV_SAMPLE_FMT_DBL,
            channels: self.params.channels as i32,
            sample_rate: self.params.sample_rate,
            channel_layout: self.params.channel_layout,
            time_base: self.params.time_base,
            ..Link::new(MEDIA_AUDIO)
        };
        let channels = self.params.channels;
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, &link);
        let writable = av_frame_is_writable(&frame) != 0;
        let src_snap: Vec<u8> = frame.plane(0).to_vec();
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };

        let release = self.release / 1000.0;
        let asc_coeff = 0.5f64.powf(self.asc_coeff - 0.5) * 2.0 * -1.0;
        let limit = self.limit;
        let level = if self.auto_level { 1.0 / limit } else { 1.0 };
        let level_out = self.level_out;
        let level_in = self.level_in;
        let buffer_size = self.buffer_size;

        {
            let dst = out.plane_mut(0);
            for n in 0..ns {
                let mut peak: f64 = 0.0;
                for c in 0..channels {
                    let sample = read_f64(&src_snap, n * channels + c) * level_in;
                    self.buffer[self.pos as usize + c] = sample;
                    peak = ffmax(peak, sample.abs());
                }

                if self.auto_release && peak > limit {
                    self.asc += peak;
                    self.asc_c += 1;
                }

                if peak > limit {
                    let patt = ffmin(limit / peak, 1.0);
                    let rdelta =
                        self.get_rdelta(release, asc_coeff, self.params.sample_rate, limit, patt, false);
                    let delta = (limit / peak - self.att) / f64::from(buffer_size)
                        * f64::from(channels as i32);
                    let mut found = false;

                    if delta < self.delta {
                        self.delta = delta;
                        self.nextpos[0] = self.pos;
                        self.nextpos[1] = -1;
                        self.nextdelta[0] = rdelta;
                        self.nextlen = 1;
                        self.nextiter = 0;
                    } else {
                        let mut i = self.nextiter;
                        while i < self.nextiter + self.nextlen {
                            let j = (i % buffer_size) as usize;
                            let mut ppeak: f64 = 0.0;
                            if self.nextpos[j] >= 0 {
                                for c in 0..channels {
                                    ppeak = ffmax(
                                        ppeak,
                                        self.buffer[self.nextpos[j] as usize + c].abs(),
                                    );
                                }
                            }
                            let denom = ((buffer_size - self.nextpos[j] + self.pos)
                                % buffer_size)
                                / channels as i32;
                            let pdelta = if denom == 0 {
                                f64::INFINITY
                            } else {
                                (limit / peak - limit / ppeak) / f64::from(denom)
                            };
                            if pdelta < self.nextdelta[j] {
                                self.nextdelta[j] = pdelta;
                                found = true;
                                break;
                            }
                            i += 1;
                        }
                        if found {
                            self.nextlen = i - self.nextiter + 1;
                            let bs = buffer_size as usize;
                            let idx = ((self.nextiter + self.nextlen) as usize) % bs;
                            self.nextpos[idx] = self.pos;
                            self.nextdelta[idx] = rdelta;
                            let idx2 = ((self.nextiter + self.nextlen + 1) as usize) % bs;
                            self.nextpos[idx2] = -1;
                            self.nextlen += 1;
                        }
                    }
                }

                let buf_start = ((self.pos + channels as i32) as usize) % buffer_size as usize;
                let buf: Vec<f64> = (0..channels).map(|c| self.buffer[buf_start + c]).collect();
                let mut peak: f64 = 0.0;
                for c in 0..channels {
                    peak = ffmax(peak, buf[c].abs());
                }

                if self.pos == self.asc_pos && self.asc_changed == 0 {
                    self.asc_pos = -1;
                }

                if self.auto_release && self.asc_pos == -1 && peak > limit {
                    self.asc -= peak;
                    self.asc_c -= 1;
                }

                self.att += self.delta;

                for c in 0..channels {
                    write_f64(dst, n * channels + c, buf[c] * self.att);
                }

                if (self.pos + channels as i32) % buffer_size
                    == self.nextpos[self.nextiter as usize]
                {
                    if self.auto_release {
                        self.delta = self.get_rdelta(
                            release,
                            asc_coeff,
                            self.params.sample_rate,
                            limit,
                            self.att,
                            true,
                        );
                        if self.nextlen > 1 {
                            let pnextpos =
                                self.nextpos[((self.nextiter + 1) as usize) % buffer_size as usize];
                            let mut ppeak: f64 = 0.0;
                            for c in 0..channels {
                                ppeak = ffmax(ppeak, self.buffer[pnextpos as usize + c].abs());
                            }
                            let denom = ((buffer_size + pnextpos
                                - (self.pos + channels as i32) % buffer_size)
                                % buffer_size)
                                / channels as i32;
                            let pdelta = if denom == 0 {
                                f64::INFINITY
                            } else {
                                (limit / ppeak - self.att) / f64::from(denom)
                            };
                            if pdelta < self.delta {
                                self.delta = pdelta;
                            }
                        }
                    } else {
                        self.delta = self.nextdelta[self.nextiter as usize];
                        self.att = limit / peak;
                    }

                    self.nextlen -= 1;
                    self.nextpos[self.nextiter as usize] = -1;
                    self.nextiter = (self.nextiter + 1) % buffer_size;
                }

                if self.att > 1.0 {
                    self.att = 1.0;
                    self.delta = 0.0;
                    self.nextiter = 0;
                    self.nextlen = 0;
                    self.nextpos[0] = -1;
                }

                if self.att <= 0.0 {
                    self.att = 0.0000000000001;
                    self.delta = (1.0 - self.att) / (f64::from(self.params.sample_rate) * release);
                }

                if self.att != 1.0 && (1.0 - self.att) < 0.0000000000001 {
                    self.att = 1.0;
                }

                if self.delta != 0.0 && self.delta.abs() < 0.00000000000001 {
                    self.delta = 0.0;
                }

                for c in 0..channels {
                    let v = read_f64(dst, n * channels + c);
                    write_f64(
                        dst,
                        n * channels + c,
                        av_clipd(v, -limit, limit) * level * level_out,
                    );
                }

                self.pos = (self.pos + channels as i32) % buffer_size;
            }
        }

        // Timestamp bookkeeping (av_fifo of MetaItem).
        self.fifo.push_back(MetaItem {
            pts: out.pts,
            nb_samples: out.nb_samples,
        });

        let mut new_out_samples = out.nb_samples;
        if self.in_trim > 0 {
            let trim = new_out_samples.min(self.in_trim);
            new_out_samples -= trim;
            self.in_trim -= trim;
        }

        if new_out_samples <= 0 {
            return Ok(None);
        } else if new_out_samples < out.nb_samples {
            let offset = (out.nb_samples - new_out_samples) as usize;
            {
                let plane = out.plane_mut(0);
                let total = new_out_samples as usize * channels * 8;
                plane.copy_within(offset * channels * 8..offset * channels * 8 + total, 0);
            }
            out.nb_samples = new_out_samples;
            self.in_trim = 0;
        }

        let meta = self.fifo.pop_front().unwrap_or_default();
        let out_duration = av_rescale_q(
            out.nb_samples as i64,
            self.params.time_base,
            AVRational::new(1, self.params.sample_rate),
        );
        let in_duration = av_rescale_q(
            meta.nb_samples as i64,
            self.params.time_base,
            AVRational::new(1, self.params.sample_rate),
        );
        let in_pts = meta.pts;

        if self.next_out_pts != AV_NOPTS_VALUE
            && out.pts != self.next_out_pts
            && self.next_in_pts != AV_NOPTS_VALUE
            && in_pts == self.next_in_pts
        {
            out.pts = self.next_out_pts;
        } else {
            out.pts = in_pts;
        }
        self.next_in_pts = in_pts + in_duration;
        self.next_out_pts = out.pts + out_duration;

        Ok(Some(out))
    }

    /// `request_frame()`'s tail padding at EOF: feed `out_pad` zero samples
    /// through the limiter and return the emitted frames.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        let mut outs = Vec::new();
        while self.out_pad > 0 && self.configured {
            let ns = 1024.min(self.out_pad) as usize;
            self.out_pad -= ns as i32;
            let mut frame = self.params.alloc(ns);
            frame.pts = self.next_in_pts;
            if let Ok(Some(o)) = self.process(frame) {
                outs.push(o);
            }
        }
        outs
    }
}

impl FilterInstance for ALimiterFilter {
    fn name(&self) -> &str {
        "alimiter"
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
        match self.process(frame)? {
            Some(f) => Ok(f),
            None => Ok(self.params.alloc(0)),
        }
    }
    fn uninit(&mut self) {
        self.buffer.clear();
        self.nextpos.clear();
        self.nextdelta.clear();
        self.fifo.clear();
        self.att = 1.0;
        self.asc = 0.0;
        self.asc_c = 0;
        self.asc_pos = -1;
        self.pos = 0;
        self.delta = 0.0;
        self.nextiter = 0;
        self.nextlen = 0;
        self.in_trim = 0;
        self.out_pad = 0;
        self.configured = false;
    }
}

// ================================================================= mcompand
//
// libavfilter/af_mcompand.c

const MCOMPAND_N: usize = 4;

/// `CompandSegment`.
#[derive(Clone, Copy, Debug, Default)]
struct CompandSegment {
    x: f64,
    y: f64,
    a: f64,
    b: f64,
}

/// `CompandT`.
#[derive(Clone, Debug, Default)]
struct CompandT {
    segments: Vec<CompandSegment>,
    nb_segments: usize,
    in_min_lin: f64,
    out_min_lin: f64,
    curve_db: f64,
    gain_db: f64,
}

/// `PrevCrossover`.
#[derive(Clone, Copy, Debug, Default)]
struct PrevCrossover {
    in_: f64,
    out_low: f64,
    out_high: f64,
}

/// `Crossover`.
#[derive(Clone, Debug)]
struct Crossover {
    previous: Vec<[PrevCrossover; MCOMPAND_N * 2]>,
    pos: usize,
    coefs: [f64; 3 * (MCOMPAND_N + 1)],
}

impl Default for Crossover {
    fn default() -> Self {
        Self {
            previous: Vec::new(),
            pos: 0,
            coefs: [0.0; 3 * (MCOMPAND_N + 1)],
        }
    }
}

/// `CompBand`.
#[derive(Clone, Debug, Default)]
struct CompBand {
    transfer_fn: CompandT,
    attack_rate: Vec<f64>,
    decay_rate: Vec<f64>,
    volume: Vec<f64>,
    delay: f64,
    topfreq: f64,
    filter: Crossover,
    delay_buf: Vec<Vec<f64>>,
    /// Never assigned upstream (`delay_size` stays 0).
    delay_size: usize,
    delay_buf_ptr: usize,
    delay_buf_cnt: usize,
}

/// `af_mcompand.c` - multiband compress or expand.
pub struct MCompandFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `args` (the whole multi-band parameter string).
    pub args: String,
    nb_bands: usize,
    bands: Vec<CompBand>,
    /// `band_buf1/2/3`: persistent per-channel scratch planes (indexed
    /// `[buffer][channel]`), sized to the largest frame seen like C.
    band_bufs: [Vec<Vec<f64>>; 3],
    band_samples: usize,
    delay_buf_size: usize,
    sample_rate: i32,
    channels: usize,
    configured: bool,
}

/// `av_strtok()` over a borrowed string (delimiter set, skips runs).
fn next_token<'a>(s: &'a str, delims: &str, pos: &mut usize) -> Option<&'a str> {
    let b = s.as_bytes();
    let d = delims.as_bytes();
    while *pos < b.len() && d.contains(&b[*pos]) {
        *pos += 1;
    }
    if *pos >= b.len() {
        return None;
    }
    let start = *pos;
    while *pos < b.len() && !d.contains(&b[*pos]) {
        *pos += 1;
    }
    Some(&s[start..*pos])
}

/// `count_items()`.
fn count_items(s: &str, delimiter: char) -> usize {
    let mut n = 1;
    for c in s.chars() {
        if c == delimiter {
            n += 1;
        }
    }
    n
}

/// `sscanf(str, "%lf")` prefix: C `strtod` semantics for decimal / inf / nan.
fn scan_f64_prefix(s: &str) -> Option<(f64, &str)> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let start_num = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let rest_lower = s[i..].to_ascii_lowercase();
    if rest_lower.starts_with("inf") {
        let mut j = i + 3;
        if rest_lower[3..].starts_with("inity") {
            j += 5;
        }
        let tok = &s[start_num..j];
        let v = if tok.starts_with('-') { f64::NEG_INFINITY } else { f64::INFINITY };
        return Some((v, &s[j..]));
    }
    if rest_lower.starts_with("nan") {
        let j = i + 3;
        return Some((f64::NAN, &s[j..]));
    }
    let mut digits = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let mut edigits = 0;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
            edigits += 1;
        }
        if edigits > 0 {
            i = j;
        }
    }
    let tok = &s[start_num..i];
    let v: f64 = tok.parse().ok()?;
    Some((v, &s[i..]))
}

fn square_quadratic(x: &[f64], y: &mut [f64]) {
    y[0] = x[0] * x[0];
    y[1] = 2.0 * x[0] * x[1];
    y[2] = 2.0 * x[0] * x[2] + x[1] * x[1];
    y[3] = 2.0 * x[1] * x[2];
    y[4] = x[2] * x[2];
}

impl MCompandFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            args: "0.005,0.1 6 -47/-40,-34/-34,-17/-33 100 | 0.003,0.05 6 -47/-40,-34/-34,-17/-33 400 | 0.000625,0.0125 6 -47/-40,-34/-34,-15/-33 1600 | 0.0001,0.025 6 -47/-40,-34/-34,-31/-31,-0/-30 6400 | 0,0.025 6 -38/-31,-28/-28,-0/-25 22000".to_string(),
            nb_bands: 0,
            bands: Vec::new(),
            band_bufs: [Vec::new(), Vec::new(), Vec::new()],
            band_samples: 0,
            delay_buf_size: 0,
            sample_rate: 0,
            channels: 0,
            configured: false,
        };
        walk_opts(args, &["args"], |key, val| {
            match key {
                "args" => f.args = strip_quotes(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn parse_points(
        points: &str,
        nb_points: usize,
        radius: f64,
        s: &mut CompandT,
    ) -> Result<(), i32> {
        let mut sp = 0usize;
        let mut new_nb_items = 0usize;
        for i in 0..nb_points {
            let tstr = next_token(points, ",", &mut sp).ok_or(EINVAL)?;
            // sscanf(tstr, "%lf/%lf", &S(i).x, &S(i).y) != 2
            let (x, rest) = scan_f64_prefix(tstr).ok_or(EINVAL)?;
            let rest = rest.strip_prefix('/').ok_or(EINVAL)?;
            let (y, _) = scan_f64_prefix(rest).ok_or(EINVAL)?;
            s.segments[2 * (i + 1)].x = x;
            s.segments[2 * (i + 1)].y = y;
            if i > 0 && s.segments[2 * i].x > s.segments[2 * (i + 1)].x {
                return Err(EINVAL);
            }
            s.segments[2 * (i + 1)].y -= s.segments[2 * (i + 1)].x;
            new_nb_items += 1;
        }
        let mut num = new_nb_items;

        // Add 0,0 if necessary (S(x) = segments[2*x] from here on).
        if num == 0 || s.segments[2 * (num - 1)].x != 0.0 {
            num += 1;
        }
        // Add a tail off segment at the start.
        s.segments[0].x = s.segments[2].x - 2.0 * s.curve_db;
        s.segments[0].y = s.segments[2].y;
        num += 1;

        // Join adjacent colinear segments.
        let mut i = 2usize;
        while i < num {
            let g1 = (s.segments[2 * (i - 1)].y - s.segments[2 * (i - 2)].y)
                * (s.segments[2 * i].x - s.segments[2 * (i - 1)].x);
            let g2 = (s.segments[2 * i].y - s.segments[2 * (i - 1)].y)
                * (s.segments[2 * (i - 1)].x - s.segments[2 * (i - 2)].x);
            if (g1 - g2).abs() != 0.0 {
                i += 1;
                continue;
            }
            num -= 1;
            i -= 1;
            for j in i..num {
                s.segments[2 * j] = s.segments[2 * (j + 1)];
            }
            i += 1;
        }

        for i in (0..s.nb_segments).step_by(2) {
            s.segments[i].y += s.gain_db;
            s.segments[i].x *= M_LN10 / 20.0;
            s.segments[i].y *= M_LN10 / 20.0;
        }

        // The knot interpolation loop; `i` keeps its exit value for the
        // final L(2)/L(3) assignments like C.
        let mut i = 4usize;
        while i < s.nb_segments {
            // L(x) = segments[i - x]
            let l4 = i - 4;
            let l2 = i - 2;
            let l0 = i;
            s.segments[l4].a = 0.0;
            s.segments[l4].b = (s.segments[l2].y - s.segments[l4].y)
                / (s.segments[l2].x - s.segments[l4].x);

            s.segments[l2].a = 0.0;
            s.segments[l2].b = (s.segments[l0].y - s.segments[l2].y)
                / (s.segments[l0].x - s.segments[l2].x);

            let mut theta = (s.segments[l2].y - s.segments[l4].y)
                .atan2(s.segments[l2].x - s.segments[l4].x);
            let len = (s.segments[l2].x - s.segments[l4].x)
                .hypot(s.segments[l2].y - s.segments[l4].y);
            let r = ffmin(radius, len);
            s.segments[i - 3].x = s.segments[l2].x - r * theta.cos();
            s.segments[i - 3].y = s.segments[l2].y - r * theta.sin();

            theta = (s.segments[l0].y - s.segments[l2].y)
                .atan2(s.segments[l0].x - s.segments[l2].x);
            let len = (s.segments[l0].x - s.segments[l2].x)
                .hypot(s.segments[l0].y - s.segments[l2].y);
            let r = ffmin(radius, len / 2.0);
            let x = s.segments[l2].x + r * theta.cos();
            let y = s.segments[l2].y + r * theta.sin();

            let cx = (s.segments[i - 3].x + s.segments[l2].x + x) / 3.0;
            let cy = (s.segments[i - 3].y + s.segments[l2].y + y) / 3.0;

            s.segments[l2].x = x;
            s.segments[l2].y = y;

            let in1 = cx - s.segments[i - 3].x;
            let out1 = cy - s.segments[i - 3].y;
            let in2 = s.segments[l2].x - s.segments[i - 3].x;
            let out2 = s.segments[l2].y - s.segments[i - 3].y;
            s.segments[i - 3].a = (out2 / in2 - out1 / in1) / (in2 - in1);
            s.segments[i - 3].b = out1 / in1 - s.segments[i - 3].a * in1;
            i += 2;
        }
        // L(3).x = 0; L(3).y = L(2).y;
        s.segments[i - 3].x = 0.0;
        s.segments[i - 3].y = s.segments[i - 2].y;

        s.in_min_lin = s.segments[1].x.exp();
        s.out_min_lin = s.segments[1].y.exp();
        Ok(())
    }

    fn crossover_setup(&self, p: &mut Crossover, frequency: f64) -> Result<(), i32> {
        let w0 = 2.0 * PI * frequency / f64::from(self.sample_rate);
        let q = 0.5f64.sqrt();
        let alpha = w0.sin() / (2.0 * q);
        let mut x = [0.0f64; 9];

        if w0 > PI {
            return Err(EINVAL);
        }

        x[0] = (1.0 - w0.cos()) / 2.0;
        x[1] = 1.0 - w0.cos();
        x[2] = (1.0 - w0.cos()) / 2.0;
        x[3] = (1.0 + w0.cos()) / 2.0;
        x[4] = -(1.0 + w0.cos());
        x[5] = (1.0 + w0.cos()) / 2.0;
        x[6] = 1.0 + alpha;
        x[7] = -2.0 * w0.cos();
        x[8] = 1.0 - alpha;

        let norm = x[6];
        for v in &mut x {
            *v /= norm;
        }

        square_quadratic(&x, &mut p.coefs[0..]);
        square_quadratic(&x[3..], &mut p.coefs[5..]);
        square_quadratic(&x[6..], &mut p.coefs[10..]);

        p.previous = vec![[PrevCrossover::default(); MCOMPAND_N * 2]; self.channels];
        Ok(())
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        self.sample_rate = link.sample_rate;
        self.channels = link.channels as usize;

        // config_output().
        let mut max_delay_size = 0i32;
        let nb_bands = count_items(&self.args, '|').max(1);
        self.bands = vec![CompBand::default(); nb_bands];
        let mut new_nb_items = 0usize;
        let p = self.args.clone();
        let mut saveptr = 0usize;

        for i in 0..nb_bands {
            let tstr = next_token(&p, "|", &mut saveptr).ok_or(EINVAL)?.to_string();
            let mut saveptr2 = 0usize;
            let attacks = next_token(&tstr, " ", &mut saveptr2)
                .ok_or(EINVAL)?
                .to_string();

            let nb_attacks = count_items(&attacks, ',');
            if nb_attacks == 0 || nb_attacks & 1 != 0 {
                return Err(EINVAL);
            }

            let channels = self.channels;
            self.bands[i].attack_rate = vec![0.0; channels];
            self.bands[i].decay_rate = vec![0.0; channels];
            self.bands[i].volume = vec![0.0; channels];

            let mut saveptr3 = 0usize;
            let p3 = attacks;
            let mut k = 0usize;
            while k < (nb_attacks / 2).min(channels) {
                let t3 = next_token(&p3, ",", &mut saveptr3).ok_or(EINVAL)?;
                if let Some((v, _)) = scan_f64_prefix(t3) {
                    self.bands[i].attack_rate[k] = v;
                }
                let t3 = next_token(&p3, ",", &mut saveptr3).ok_or(EINVAL)?;
                if let Some((v, _)) = scan_f64_prefix(t3) {
                    self.bands[i].decay_rate[k] = v;
                }
                let sr = f64::from(link.sample_rate);
                if self.bands[i].attack_rate[k] > 1.0 / sr {
                    self.bands[i].attack_rate[k] =
                        1.0 - (-1.0 / (sr * self.bands[i].attack_rate[k])).exp();
                } else {
                    self.bands[i].attack_rate[k] = 1.0;
                }
                if self.bands[i].decay_rate[k] > 1.0 / sr {
                    self.bands[i].decay_rate[k] =
                        1.0 - (-1.0 / (sr * self.bands[i].decay_rate[k])).exp();
                } else {
                    self.bands[i].decay_rate[k] = 1.0;
                }
                k += 1;
            }
            for ch in k..channels {
                self.bands[i].attack_rate[ch] = self.bands[i].attack_rate[k - 1];
                self.bands[i].decay_rate[ch] = self.bands[i].decay_rate[k - 1];
            }

            let curve_tok = next_token(&tstr, " ", &mut saveptr2)
                .ok_or(EINVAL)?
                .to_string();
            if let Some((v, _)) = scan_f64_prefix(&curve_tok) {
                self.bands[i].transfer_fn.curve_db = v;
            }
            let radius = self.bands[i].transfer_fn.curve_db * M_LN10 / 20.0;

            let points_tok = next_token(&tstr, " ", &mut saveptr2)
                .ok_or(EINVAL)?
                .to_string();
            let nb_points = count_items(&points_tok, ',');
            self.bands[i].transfer_fn.nb_segments = (nb_points + 4) * 2;
            self.bands[i].transfer_fn.segments =
                vec![CompandSegment::default(); self.bands[i].transfer_fn.nb_segments];
            let mut tf = std::mem::take(&mut self.bands[i].transfer_fn);
            let r = Self::parse_points(&points_tok, nb_points, radius, &mut tf);
            self.bands[i].transfer_fn = tf;
            r?;

            let topfreq_tok = next_token(&tstr, " ", &mut saveptr2)
                .ok_or(EINVAL)?
                .to_string();
            let mut got_topfreq = false;
            if let Some((v, _)) = scan_f64_prefix(&topfreq_tok) {
                self.bands[i].topfreq = v;
                got_topfreq = true;
            }
            if self.bands[i].topfreq < 0.0
                || self.bands[i].topfreq >= f64::from(link.sample_rate) / 2.0
            {
                return Err(EINVAL);
            }
            if self.bands[i].topfreq != 0.0 {
                let mut filter = std::mem::take(&mut self.bands[i].filter);
                let r = self.crossover_setup(&mut filter, self.bands[i].topfreq);
                self.bands[i].filter = filter;
                r?;
            }

            let delay_tok = next_token(&tstr, " ", &mut saveptr2).map(|s| s.to_string());
            if let Some(delay_tok) = delay_tok {
                if let Some((v, _)) = scan_f64_prefix(&delay_tok) {
                    self.bands[i].delay = v;
                }
                max_delay_size =
                    max_delay_size.max((self.bands[i].delay * f64::from(link.sample_rate)) as i32);

                let vol_tok = next_token(&tstr, " ", &mut saveptr2).map(|s| s.to_string());
                if let Some(vol_tok) = vol_tok {
                    let mut initial_volume = 0.0;
                    if let Some((v, _)) = scan_f64_prefix(&vol_tok) {
                        initial_volume = v;
                    }
                    initial_volume = 10.0f64.powf(initial_volume / 20.0);
                    for k in 0..channels {
                        self.bands[i].volume[k] = initial_volume;
                    }

                    let gain_tok = next_token(&tstr, " ", &mut saveptr2).map(|s| s.to_string());
                    if let Some(gain_tok) = gain_tok {
                        if let Some((v, _)) = scan_f64_prefix(&gain_tok) {
                            self.bands[i].transfer_fn.gain_db = v;
                        }
                    }
                }
            }
            new_nb_items += usize::from(got_topfreq);
        }
        self.nb_bands = new_nb_items;

        self.delay_buf_size = max_delay_size.max(0) as usize;
        if self.delay_buf_size > 0 {
            for i in 0..self.nb_bands.min(self.bands.len()) {
                self.bands[i].delay_buf = vec![vec![0.0; self.delay_buf_size]; self.channels];
            }
        }
        self.configured = true;
        Ok(())
    }
}

/// `get_volume()`.
fn mcompand_get_volume(s: &CompandT, in_lin: f64) -> f64 {
    if in_lin <= s.in_min_lin {
        return s.out_min_lin;
    }
    let mut in_log = in_lin.ln();
    let mut i = 1usize;
    while i < s.nb_segments {
        if in_log <= s.segments[i].x {
            break;
        }
        i += 1;
    }
    let cs = &s.segments[i - 1];
    in_log -= cs.x;
    let out_log = cs.y + in_log * (cs.a * in_log + cs.b);
    out_log.exp()
}

/// `crossover()`: the aliasing quirks (ibuf may alias obuf_low/obuf_high) are
/// reproduced by reading through the buffer array at exactly the C points.
fn mcompand_crossover(
    prev: &mut [[PrevCrossover; MCOMPAND_N * 2]],
    pos: &mut usize,
    coefs: &[f64; 3 * (MCOMPAND_N + 1)],
    bufs: &mut [Vec<f64>; 4],
    ibuf: usize,
    obuf_low: usize,
    obuf_high: usize,
    len: usize,
    ch: usize,
) {
    for i in 0..len {
        *pos = if *pos != 0 { *pos - 1 } else { MCOMPAND_N - 1 };
        let mut j = 1usize;
        let mut out_low = coefs[0] * bufs[ibuf][i];
        for _ in 0..4 {
            out_low += coefs[j] * prev[ch][*pos + j].in_
                - coefs[2 * MCOMPAND_N + 2 + j] * prev[ch][*pos + j].out_low;
            j += 1;
        }
        bufs[obuf_low][i] = out_low;

        let mut j = 1usize;
        let mut out_high = coefs[MCOMPAND_N + 1] * bufs[ibuf][i];
        for _ in 0..4 {
            out_high += coefs[j + MCOMPAND_N + 1] * prev[ch][*pos + j].in_
                - coefs[2 * MCOMPAND_N + 2 + j] * prev[ch][*pos + j].out_high;
            j += 1;
        }
        bufs[obuf_high][i] = out_high;

        let inv = bufs[ibuf][i];
        prev[ch][*pos + MCOMPAND_N].in_ = inv;
        prev[ch][*pos].in_ = inv;
        prev[ch][*pos + MCOMPAND_N].out_low = out_low;
        prev[ch][*pos].out_low = out_low;
        prev[ch][*pos + MCOMPAND_N].out_high = out_high;
        prev[ch][*pos].out_high = out_high;
    }
}

impl MCompandFilter {
    fn mcompand_channel(
        band: &mut CompBand,
        bufs: &mut [Vec<f64>; 4],
        src: usize,
        dst: usize,
        len: usize,
        ch: usize,
        delay_buf_size: usize,
    ) {
        for i in 0..len {
            // update_volume(l, fabs(ibuf[i]), ch)
            let x = bufs[src][i];
            let delta = x.abs() - band.volume[ch];
            if delta > 0.0 {
                band.volume[ch] += delta * band.attack_rate[ch];
            } else {
                band.volume[ch] += delta * band.decay_rate[ch];
            }

            let level_in_lin = band.volume[ch];
            let level_out_lin = mcompand_get_volume(&band.transfer_fn, level_in_lin);

            if delay_buf_size == 0 {
                bufs[dst][i] = x * level_out_lin;
            } else {
                let ds = delay_buf_size;
                let ptr = band.delay_buf_ptr;
                // if (delay_buf_cnt >= delay_size): delay_size is never set
                let slot = (ptr + ds - band.delay_size) % ds;
                let checkbuf = band.delay_buf[ch][slot] * level_out_lin;
                band.delay_buf[ch][slot] = checkbuf;
                if band.delay_buf_cnt >= ds {
                    bufs[dst][i] = band.delay_buf[ch][ptr];
                } else {
                    band.delay_buf_cnt += 1;
                }
                band.delay_buf[ch][ptr] = bufs[src][i];
                band.delay_buf_ptr = (ptr + 1) % ds;
            }
        }
    }
}

impl FilterInstance for MCompandFilter {
    fn name(&self) -> &str {
        "mcompand"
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
        let mut out = AudioParams {
            format: AV_SAMPLE_FMT_DBLP,
            channels,
            channel_layout: frame.channel_layout,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        }
        .alloc(ns);
        out.pts = frame.pts;
        out.ch_layout = frame.ch_layout.clone();

        let nb_bands = self.nb_bands;
        let delay_buf_size = self.delay_buf_size;
        // if (s->band_samples < in->nb_samples): free and reallocate the
        // three scratch frames (zeroed by ff_get_audio_buffer).
        if self.band_samples < ns {
            self.band_bufs = [
                vec![vec![0.0; ns]; channels],
                vec![vec![0.0; ns]; channels],
                vec![vec![0.0; ns]; channels],
            ];
            self.band_samples = ns;
        }
        for ch in 0..channels {
            let in_ch: Vec<f64> = {
                let plane = frame.plane(ch);
                (0..ns).map(|i| read_f64(plane, i)).collect()
            };
            let mut bufs: [Vec<f64>; 4] = [
                in_ch,
                std::mem::take(&mut self.band_bufs[0][ch]),
                std::mem::take(&mut self.band_bufs[1][ch]),
                std::mem::take(&mut self.band_bufs[2][ch]),
            ];
            let mut abuf = 0usize;
            let mut bbuf = 2usize;
            let mut cbuf = 1usize;
            for band in 0..nb_bands {
                let topfreq = self.bands[band].topfreq;
                if topfreq != 0.0 {
                    let b = &mut self.bands[band];
                    let coefs = b.filter.coefs;
                    mcompand_crossover(
                        &mut b.filter.previous,
                        &mut b.filter.pos,
                        &coefs,
                        &mut bufs,
                        abuf,
                        bbuf,
                        cbuf,
                        ns,
                        ch,
                    );
                } else {
                    bbuf = abuf;
                    abuf = cbuf;
                }
                if abuf == 0 {
                    abuf = 3;
                }
                Self::mcompand_channel(
                    &mut self.bands[band],
                    &mut bufs,
                    bbuf,
                    abuf,
                    ns,
                    ch,
                    delay_buf_size,
                );
                {
                    let dst = out.plane_mut(ch);
                    for i in 0..ns {
                        let v = read_f64(dst, i) + bufs[abuf][i];
                        write_f64(dst, i, v);
                    }
                }
                std::mem::swap(&mut abuf, &mut cbuf);
            }
            self.band_bufs[0][ch] = std::mem::take(&mut bufs[1]);
            self.band_bufs[1][ch] = std::mem::take(&mut bufs[2]);
            self.band_bufs[2][ch] = std::mem::take(&mut bufs[3]);
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.bands.clear();
        self.nb_bands = 0;
        self.band_bufs = [Vec::new(), Vec::new(), Vec::new()];
        self.band_samples = 0;
        self.delay_buf_size = 0;
        self.configured = false;
    }
}

// ================================================================== drmeter
//
// libavfilter/af_drmeter.c

const DRMETER_BINS: usize = 32768;

/// `ChannelStats`.
#[derive(Clone, Debug)]
struct ChannelStats {
    nb_samples: u64,
    blknum: u64,
    peak: f32,
    sum: f32,
    peaks: Vec<u32>,
    rms: Vec<u32>,
}

impl Default for ChannelStats {
    fn default() -> Self {
        Self {
            nb_samples: 0,
            blknum: 0,
            peak: 0.0,
            sum: 0.0,
            peaks: vec![0; DRMETER_BINS + 1],
            rms: vec![0; DRMETER_BINS + 1],
        }
    }
}

/// `af_drmeter.c` - measure audio dynamic range.
pub struct DRMeterFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `length` (default 3, 0.01..10): window length in seconds.
    pub length: f64,
    chstats: Vec<ChannelStats>,
    nb_channels: usize,
    tc_samples: i64,
    configured: bool,
}

impl DRMeterFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_FLT],
            )],
            out_pads: Vec::new(),
            length: 3.0,
            chstats: Vec::new(),
            nb_channels: 0,
            tc_samples: 0,
            configured: false,
        };
        walk_opts(args, &["length"], |key, val| {
            match key {
                "length" => f.length = parse_double_opt(val, 0.01, 10.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads.clone_from(&f.in_pads);
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO
            || (link.format != AV_SAMPLE_FMT_FLTP && link.format != AV_SAMPLE_FMT_FLT)
        {
            return Err(EINVAL);
        }
        if link.channels <= 0 || link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        self.nb_channels = link.channels as usize;
        self.chstats = vec![ChannelStats::default(); self.nb_channels];
        self.tc_samples = (self.length * f64::from(link.sample_rate)).round_ties_even() as i64;
        self.configured = true;
        Ok(())
    }

    fn finish_block(p: &mut ChannelStats) {
        let rms = (2.0f32 * p.sum / p.nb_samples as f32).sqrt();
        let peak = p.peak;
        let rms_bin = av_clip((rms * DRMETER_BINS as f32).round_ties_even() as i64, 0, DRMETER_BINS as i64)
            as usize;
        let peak_bin =
            av_clip((peak * DRMETER_BINS as f32).round_ties_even() as i64, 0, DRMETER_BINS as i64)
                as usize;
        p.rms[rms_bin] += 1;
        p.peaks[peak_bin] += 1;
        p.peak = 0.0;
        p.sum = 0.0;
        p.nb_samples = 0;
        p.blknum += 1;
    }

    fn update_stat(&mut self, ch: usize, sample: f32) {
        let tc = self.tc_samples;
        let p = &mut self.chstats[ch];
        p.peak = sample.abs().max(p.peak);
        p.sum += sample * sample;
        p.nb_samples += 1;
        if p.nb_samples as i64 >= tc {
            Self::finish_block(p);
        }
    }

    /// `print_stats()`: the upstream `av_log` lines (C `%g`, precision 6 on
    /// the double-promoted float values), or the single "No data" line.
    pub fn stats_lines(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let mut dr = 0.0f32;
        for ch in 0..self.nb_channels {
            let p = &mut self.chstats[ch];
            if p.nb_samples == 0 {
                out.push("No data, dynamic range not measurable".to_string());
                return out;
            }
            Self::finish_block(p);
            let mut first = false;
            let mut peak_bin = DRMETER_BINS;
            for i in (0..=DRMETER_BINS).rev() {
                if p.peaks[i] != 0 {
                    if first || p.peaks[i] > 1 {
                        peak_bin = i;
                        break;
                    }
                    first = true;
                }
            }
            let secondpeak = peak_bin as f32 / DRMETER_BINS as f32;
            let last = (0.2f32 * p.blknum as f32).round_ties_even() as i64;
            let mut rmssum = 0.0f32;
            let mut j: i64 = 0;
            let mut i = DRMETER_BINS as i64;
            while i >= 0 && j < last {
                let idx = i as usize;
                if p.rms[idx] != 0 {
                    let v = idx as f32 / DRMETER_BINS as f32;
                    rmssum += v * v * p.rms[idx] as f32;
                    j += i64::from(p.rms[idx]);
                }
                i -= 1;
            }
            let chdr = 20.0f32 * (secondpeak / (rmssum / last as f32).sqrt()).log10();
            dr += chdr;
            out.push(format!("Channel {}: DR: {}", ch + 1, format_g_f64(f64::from(chdr))));
        }
        out.push(format!(
            "Overall DR: {}",
            format_g_f64(f64::from(dr / self.nb_channels as f32))
        ));
        out
    }
}

impl FilterInstance for DRMeterFilter {
    fn name(&self) -> &str {
        "drmeter"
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
        let channels = channels_of(&frame, link);
        if channels == 0 || channels > self.nb_channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        match frame.format {
            AV_SAMPLE_FMT_FLTP => {
                for c in 0..channels {
                    let plane = frame.plane(c);
                    for i in 0..ns {
                        let v = read_f32(plane, i);
                        self.update_stat(c, v);
                    }
                }
            }
            AV_SAMPLE_FMT_FLT => {
                let plane = frame.plane(0);
                for i in 0..ns {
                    for c in 0..channels {
                        let v = read_f32(plane, i * channels + c);
                        self.update_stat(c, v);
                    }
                }
            }
            _ => return Err(EINVAL),
        }
        Ok(frame)
    }
    fn uninit(&mut self) {
        self.chstats.clear();
        self.configured = false;
    }
}

/// C `printf("%g", v)` with the default precision 6 (used by the drmeter
/// log lines; av_log promotes the float arguments to double).
fn format_g_f64(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".to_string() } else { "0".to_string() };
    }
    let p = 6i32;
    let es = format!("{:.*e}", (p - 1) as usize, v);
    let (mant, exp) = es.split_once('e').unwrap();
    let x: i32 = exp.parse().unwrap();
    if x >= -4 && x < p {
        let mut s = format!("{:.*}", (p - 1 - x).max(0) as usize, v);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    } else {
        let mut s = mant.to_string();
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        let sign = if x < 0 { '-' } else { '+' };
        let ax = x.abs();
        s.push('e');
        s.push(sign);
        if ax < 10 {
            s.push('0');
        }
        s.push_str(&ax.to_string());
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let a = ACrusherFilter::parse("").unwrap();
        assert_eq!(a.level_in, 1.0);
        assert_eq!(a.level_out, 1.0);
        assert_eq!(a.bits, 8.0);
        assert_eq!(a.mix, 0.5);
        assert_eq!(a.mode, ACRUSHER_MODE_LIN);
        assert_eq!(a.dc, 1.0);
        assert_eq!(a.aa, 0.5);
        assert_eq!(a.samples, 1.0);
        assert!(!a.lfo_enabled);
        assert_eq!(a.lforange, 20.0);
        assert_eq!(a.lforate, 0.3);

        let b = ASubBoostFilter::parse("").unwrap();
        assert_eq!(
            (
                b.dry_gain,
                b.wet_gain,
                b.max_boost,
                b.decay,
                b.feedback,
                b.cutoff,
                b.slope,
                b.delay,
            ),
            (1.0, 1.0, 2.0, 0.0, 0.9, 100.0, 0.5, 20.0)
        );
        assert_eq!(b.channels, "all");

        let l = ALimiterFilter::parse("").unwrap();
        assert_eq!(
            (l.level_in, l.level_out, l.limit, l.attack, l.release),
            (1.0, 1.0, 1.0, 5.0, 50.0)
        );
        assert!(!l.auto_release);
        assert_eq!(l.asc_coeff, 0.5);
        assert!(l.auto_level);
        assert!(!l.latency);

        let d = DRMeterFilter::parse("").unwrap();
        assert_eq!(d.length, 3.0);
    }

    #[test]
    fn ranges() {
        assert!(ACrusherFilter::parse("bits=0").is_err());
        assert!(ACrusherFilter::parse("bits=65").is_err());
        assert!(ACrusherFilter::parse("mix=1.5").is_err());
        assert!(ACrusherFilter::parse("dc=0.2").is_err());
        assert!(ASubBoostFilter::parse("cutoff=49").is_err());
        assert!(ASubBoostFilter::parse("slope=0").is_err());
        assert!(ALimiterFilter::parse("limit=0").is_err());
        assert!(ALimiterFilter::parse("attack=0").is_err());
        assert!(DRMeterFilter::parse("length=0").is_err());
        assert!(DRMeterFilter::parse("length=11").is_err());
    }

    #[test]
    fn named_constants() {
        assert_eq!(ACrusherFilter::parse("mode=log").unwrap().mode, ACRUSHER_MODE_LOG);
        assert_eq!(ACrusherFilter::parse("mode=lin").unwrap().mode, ACRUSHER_MODE_LIN);
        assert!(ACrusherFilter::parse("lfo=yes").unwrap().lfo_enabled);
        assert!(ALimiterFilter::parse("asc=1:latency=on").unwrap().latency);
    }

    #[test]
    fn mcompand_default_args_parse() {
        let mut f = MCompandFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_AUDIO);
        link.format = AV_SAMPLE_FMT_DBLP;
        link.channels = 2;
        link.sample_rate = 44100;
        link.channel_layout = 3;
        link.time_base = AVRational::new(1, 44100);
        f.configure(&link).unwrap();
        assert_eq!(f.nb_bands, 5);
        assert_eq!(f.delay_buf_size, 0);
    }

    #[test]
    fn positional() {
        let a = ACrusherFilter::parse("2:3:5:0.25:1:1.5:0.75:4:0:10:2").unwrap();
        assert_eq!(a.level_in, 2.0);
        assert_eq!(a.level_out, 3.0);
        assert_eq!(a.bits, 5.0);
        assert_eq!(a.mix, 0.25);
        assert_eq!(a.mode, ACRUSHER_MODE_LOG);
        assert_eq!(a.dc, 1.5);
        assert_eq!(a.aa, 0.75);
        assert_eq!(a.samples, 4.0);
        assert!(!a.lfo_enabled);
        assert_eq!(a.lforange, 10.0);
        assert_eq!(a.lforate, 2.0);
        let l = ALimiterFilter::parse("2:0.5:0.4:2:20:1:0.3:1:0").unwrap();
        assert_eq!(l.level_in, 2.0);
        assert_eq!(l.level_out, 0.5);
        assert_eq!(l.limit, 0.4);
        assert_eq!(l.attack, 2.0);
        assert_eq!(l.release, 20.0);
        assert!(l.auto_release);
        assert_eq!(l.asc_coeff, 0.3);
        assert!(l.auto_level);
        assert!(!l.latency);
    }

    #[test]
    fn mcompand_bad_args() {
        fn cfg_err(args: &str) -> bool {
            let mut f = MCompandFilter::parse(args).unwrap();
            let mut link = Link::new(MEDIA_AUDIO);
            link.format = AV_SAMPLE_FMT_DBLP;
            link.channels = 2;
            link.sample_rate = 44100;
            link.channel_layout = 3;
            f.configure(&link).is_err()
        }
        assert!(cfg_err("args='0.005 6 -47/-40 100'")); // odd attack/decay count
        assert!(cfg_err("args=''"));
        assert!(cfg_err("args='0.005,0.1 6 -47/-40 30000'")); // topfreq >= Nyquist
        assert!(MCompandFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn format_g_matches_c() {
        assert_eq!(format_g_f64(0.0), "0");
        assert_eq!(format_g_f64(-0.0), "-0");
        assert_eq!(format_g_f64(1.0), "1");
        assert_eq!(format_g_f64(14.123456), "14.1235");
        assert_eq!(format_g_f64(0.000123456), "0.000123456");
        assert_eq!(format_g_f64(1234567.0), "1.23457e+06");
        assert_eq!(format_g_f64(0.00001234567), "1.23457e-05");
    }
}
