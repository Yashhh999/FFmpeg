//! Filter batch 57: deesser, virtualbass, agate, aexciter and crossfeed
//! (wave-176).
//!
//! Clean-room ports of `libavfilter/af_deesser.c` (`CONFIG_DEESSER_FILTER`),
//! `libavfilter/af_virtualbass.c` (`CONFIG_VIRTUALBASS_FILTER`),
//! `libavfilter/af_agate.c` (`CONFIG_AGATE_FILTER`),
//! `libavfilter/af_aexciter.c` (`CONFIG_AEXCITER_FILTER`) and
//! `libavfilter/af_crossfeed.c` (`CONFIG_CROSSFEED_FILTER`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS (the
//! locks directory is empty). The system ffmpeg 9.1 on PATH exposes
//! `deesser`, `virtualbass`, `agate`, `aexciter` and `crossfeed`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at
//! `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/
//! <name>`.
//!
//! Rejected candidates from the same wave pool: `sidechaingate` (the second
//! half of `af_agate.c`: two inputs, modelled by this crate's single-input
//! [`FilterInstance`]), `pan` (needs the libswresample rematrix engine),
//! `superequalizer` (needs the float RDFT transform), `channelmap` (needs
//! the full channel-layout string parser) and the
//! `*_opencl`/`*_cuda`/`*_vulkan`/`*_vaapi` wrappers (GPU). External-library
//! wrappers (`ladspa`, `lv2`, `bs2b`, `rubberband`, `whisper`, `sofalizer`)
//! and neural filters (`arnndn`, `asr`) were skipped for the same reason as
//! in earlier batches. `flanger`, `chorus`, `asoftclip` and `asupercut` were
//! left for another batch: their per-channel DSP state is allocated with
//! `av_malloc`/`ff_get_audio_buffer` (uninitialized in C), so a byte-exact
//! port would silently depend on the initial heap contents; the five chosen
//! filters all keep their state in `av_calloc`-ed or zeroed context memory.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `deesser`:
//!   - `i` (double, default 0, range 0..1): intensity.
//!   - `m` (double, default 0.5, range 0..1): max de-essing.
//!   - `f` (double, default 0.5, range 0..1): frequency.
//!   - `s` (int, default `o`=1, range 0..2, unit `mode`): `i`=0 (input),
//!     `o`=1 (output), `e`=2 (ess).
//!   - Positional: `i m f s`.
//! * `virtualbass`:
//!   - `cutoff` (double, default 250, range 100..500).
//!   - `strength` (double, default 3, range 0.5..3).
//!   - Positional: `cutoff strength`.
//! * `agate`:
//!   - `level_in` (double, default 1, range 0.015625..64).
//!   - `mode` (int, default `downward`=0, range 0..1, unit `mode`):
//!     `downward`=0, `upward`=1.
//!   - `range` (double, default 0.06125, range 0..1).
//!   - `threshold` (double, default 0.125, range 0..1).
//!   - `ratio` (double, default 2, range 1..9000).
//!   - `attack` (double, default 20, range 0.01..9000).
//!   - `release` (double, default 250, range 0.01..9000).
//!   - `makeup` (double, default 1, range 1..64).
//!   - `knee` (double, default 2.828427125, range 1..8).
//!   - `detection` (int, default `rms`=1, range 0..1, unit `detection`):
//!     `peak`=0, `rms`=1.
//!   - `link` (int, default `average`=0, range 0..1, unit `link`):
//!     `average`=0, `maximum`=1.
//!   - `level_sc` (double, default 1, range 0.015625..64).
//!   - Positional: `level_in mode range threshold ratio attack release
//!     makeup knee detection link level_sc`.
//! * `aexciter`:
//!   - `level_in` (double, default 1, range 0..64).
//!   - `level_out` (double, default 1, range 0..64).
//!   - `amount` (double, default 1, range 0..64).
//!   - `drive` (double, default 8.5, range 0.1..10).
//!   - `blend` (double, default 0, range -10..10).
//!   - `freq` (double, default 7500, range 2000..12000).
//!   - `ceil` (double, default 9999, range 9999..20000).
//!   - `listen` (bool, default 0).
//!   - Positional: `level_in level_out amount drive blend freq ceil listen`.
//! * `crossfeed`:
//!   - `strength` (double, default 0.2, range 0..1).
//!   - `range` (double, default 0.5, range 0..1).
//!   - `slope` (double, default 0.5, range 0.01..1).
//!   - `level_in` (double, default 0.9, range 0..1).
//!   - `level_out` (double, default 1, range 0..1).
//!   - `block_size` (int, default 0, range 0..32768).
//!   - Positional: `strength range slope level_in level_out block_size`.
//!
//! All option values are parsed with the release/9.1 `libavutil/opt.c`
//! semantics: numeric options are range-checked as doubles before
//! `llrint`, named unit constants are accepted before the numeric form and
//! `AV_OPT_TYPE_BOOL` goes through `set_string_bool`.
//!
//! # Accepted formats
//!
//! * `deesser`: `AV_SAMPLE_FMT_DBLP`, any channel count.
//! * `virtualbass`: `AV_SAMPLE_FMT_DBLP`, stereo in, 2.1 out.
//! * `agate`: `AV_SAMPLE_FMT_DBL`, any channel count.
//! * `aexciter`: `AV_SAMPLE_FMT_DBL`, any channel count.
//! * `crossfeed`: `AV_SAMPLE_FMT_DBL` and `AV_CHANNEL_LAYOUT_STEREO` only.
//!
//! The sample-format and channel-count constraints are advertised on the
//! [`FilterPad`] lists; a mismatching frame is rejected with `EINVAL` (the C
//! graph would have auto-inserted `aformat`/`aresample`, which is the CLI's
//! job in this crate too).
//!
//! # Port notes / limits
//!
//! * All five keep their per-channel state across frames exactly like the C
//!   contexts (`av_calloc`/zeroed `priv` memory), which is why they are
//!   oracle-stable.
//! * `deesser` computes `intensity`, `maxdess` and `iirAmount` once per
//!   channel loop like C (the expressions depend only on options and the
//!   sample rate).
//! * `virtualbass` writes a fresh 2.1 frame (L/R copied, LFE generated) and
//!   never processes in place, matching C. The output `AVChannelLayout` is
//!   `2.1` (`0xB`) and the LFE plane is the third plane.
//! * `agate` is the single-input half of `af_agate.c`. `gate()` runs with
//!   the main input as its own sidechain (`level_sc` scaled), `link`
//!   averaging or maximising over the channels, `rms` squaring the detector,
//!   one-pole attack/release smoothing and the hermite-interpolated soft
//!   knee (`libavfilter/hermite.h`).
//! * `aexciter` keeps the per-channel `ChannelParams` (two high-pass
//!   biquads before the waveshaper, two after, plus two low-pass biquads when
//!   `ceil >= 10000`) exactly as C.
//! * `crossfeed` has two paths. `block_size=0` is the direct per-sample
//!   stereo path with the two-state IIR on the side signal. `block_size>0`
//!   enables the C look-ahead path: the filter consumes fixed blocks
//!   (`ff_inlink_consume_samples`), filters the side signal forward, then
//!   runs a zero-state reverse filter for the look-ahead, and delays the
//!   output by one block with the same pts/nb_samples bookkeeping (the first
//!   emitted frame has `nb_samples = 0`). Because this crate's
//!   [`FilterInstance`] is a push model with one output frame per call, a
//!   frame that contains several blocks queues the extra blocks internally;
//!   [`CrossfeedFilter::drain`] (EOF) processes the rest plus the final
//!   look-ahead block. In a graph the queued frames are returned by the
//!   following calls; the raw sample stream is identical to C's.
//!   Two upstream quirks are replicated literally: `s->w1`/`s->w2` are
//!   saved after the first half-block filter only (the second half's state
//!   is discarded), and when the total sample count is not a multiple of
//!   `block_size` the C code feeds the final short frame to the block path,
//!   which reads `block_size` samples out of it (an out-of-bounds read in
//!   upstream). This port pads that final block with zeros, so fixtures use
//!   block sizes that divide the input length.
//! * Runtime `process_command` updates, slice threading and timeline
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time. `ctx->is_disabled` pass-through is not modelled either
//!   (no filter here exposes a disabled boolean).
//! * Option values are parsed as plain decimal numbers plus the named unit
//!   constants; the full `av_expr` grammar that `opt.c` accepts for numeric
//!   values is not implemented, consistent with the rest of this crate.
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
//! * all five: `query_formats` negotiation (advertised as pad lists), slice
//!   threading (`ff_filter_execute` splits channels; one job is
//!   byte-identical), `process_command` plumbing and
//!   `AVFILTER_FLAG_SUPPORT_TIMELINE_*` / `ctx->is_disabled` handling.
//! * `af_deesser.c`, `af_virtualbass.c`, `af_agate.c`, `af_aexciter.c`,
//!   `af_crossfeed.c`: the `av_frame_is_writable` dance is ported with the
//!   same in-place decision where C processes in place; `virtualbass` always
//!   allocates a new frame like C.
//! * `af_agate.c`: the `CONFIG_SIDECHAINGATE_FILTER` half (two inputs,
//!   `AVAudioFifo` alignment, `activate` loop) is not part of `agate`.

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
    AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBLP, av_get_bytes_per_sample, av_sample_fmt_is_planar,
};
use rustmpeg_util::{AVBuffer, AVChannelLayout, AVFrame, AVRational, av_frame_is_writable};
use std::collections::VecDeque;
use std::f64::consts::PI;

const EINVAL: i32 = -22;

/// `AV_CHANNEL_LAYOUT_STEREO` mask (FL|FR).
pub const LAYOUT_STEREO: u64 = 0x3;
/// `AV_CHANNEL_LAYOUT_2POINT1` mask (FL|FR|LFE).
pub const LAYOUT_2POINT1: u64 = 0xB;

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

fn ffmin(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}

fn ffmax(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

// ================================================================ deesser

/// `s` unit constants of af_deesser.c (`enum OutModes`).
pub const DEESSER_MODE_IN: i64 = 0;
pub const DEESSER_MODE_OUT: i64 = 1;
pub const DEESSER_MODE_ESS: i64 = 2;

/// One `DeesserChannel`.
#[derive(Clone, Copy, Debug, Default)]
struct DeesserChannel {
    s1: f64,
    s2: f64,
    s3: f64,
    m1: f64,
    m2: f64,
    ratio_a: f64,
    ratio_b: f64,
    iir_sample_a: f64,
    iir_sample_b: f64,
    flip: bool,
}

/// `af_deesser.c` - de-esser (dynamic high-frequency attenuation).
pub struct DeesserFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `i` (default 0, 0..1).
    pub intensity: f64,
    /// `m` (default 0.5, 0..1).
    pub max: f64,
    /// `f` (default 0.5, 0..1).
    pub frequency: f64,
    /// `s` (default `o`=1, 0..2).
    pub mode: i64,
    chan: Vec<DeesserChannel>,
    channels: usize,
    configured: bool,
}

impl DeesserFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats(
                "default",
                MEDIA_AUDIO,
                &[AV_SAMPLE_FMT_DBLP],
            )],
            out_pads: Vec::new(),
            intensity: 0.0,
            max: 0.5,
            frequency: 0.5,
            mode: DEESSER_MODE_OUT,
            chan: Vec::new(),
            channels: 0,
            configured: false,
        };
        walk_opts(args, &["i", "m", "f", "s"], |key, val| {
            match key {
                "i" => f.intensity = parse_double_opt(val, 0.0, 1.0)?,
                "m" => f.max = parse_double_opt(val, 0.0, 1.0)?,
                "f" => f.frequency = parse_double_opt(val, 0.0, 1.0)?,
                "s" => {
                    f.mode = parse_int_named(
                        val,
                        &[
                            ("i", DEESSER_MODE_IN),
                            ("o", DEESSER_MODE_OUT),
                            ("e", DEESSER_MODE_ESS),
                        ],
                        0.0,
                        2.0,
                    )?
                }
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
        if self.configured {
            return Ok(());
        }
        let channels = link.channels.max(0) as usize;
        if channels == 0 {
            return Err(EINVAL);
        }
        self.channels = channels;
        self.chan = vec![DeesserChannel::default(); channels];
        // config_input(): ratioA = ratioB = 1.0, everything else zeroed.
        for c in &mut self.chan {
            c.ratio_a = 1.0;
            c.ratio_b = 1.0;
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for DeesserFilter {
    fn name(&self) -> &str {
        "deesser"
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
        let sample_rate = sample_rate_of(&frame, link);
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

        let overallscale = if sample_rate < 44100 {
            44100.0 / f64::from(sample_rate)
        } else {
            f64::from(sample_rate) / 44100.0
        };
        let intensity = self.intensity.powf(5.0) * (8192.0 / overallscale);
        let maxdess = 1.0 / 10.0f64.powf(((self.max - 1.0) * 48.0) / 20.0);
        let iir_amount = self.frequency.powf(2.0) / overallscale;

        for ch in 0..channels {
            let dec = &mut self.chan[ch];
            let dst = out.plane_mut(ch);
            for i in 0..ns {
                let orig = read_f64(&srcs[ch], i);
                let mut sample = orig;

                dec.s3 = dec.s2;
                dec.s2 = dec.s1;
                dec.s1 = sample;
                dec.m1 = (dec.s1 - dec.s2) * ((dec.s1 - dec.s2) / 1.3);
                dec.m2 = (dec.s2 - dec.s3) * ((dec.s1 - dec.s2) / 1.3);
                let mut sense = (dec.m1 - dec.m2) * ((dec.m1 - dec.m2) / 1.3);
                let attackspeed = 7.0 + sense * 1024.0;

                sense = 1.0 + intensity * intensity * sense;
                sense = ffmin(sense, intensity);
                let recovery = 1.0 + (0.01 / sense);

                let offset = 1.0 - sample.abs();

                if dec.flip {
                    dec.iir_sample_a = (dec.iir_sample_a * (1.0 - (offset * iir_amount)))
                        + (sample * (offset * iir_amount));
                    if dec.ratio_a < sense {
                        dec.ratio_a = ((dec.ratio_a * attackspeed) + sense) / (attackspeed + 1.0);
                    } else {
                        dec.ratio_a = 1.0 + ((dec.ratio_a - 1.0) / recovery);
                    }

                    dec.ratio_a = ffmin(dec.ratio_a, maxdess);
                    sample = dec.iir_sample_a + ((sample - dec.iir_sample_a) / dec.ratio_a);
                } else {
                    dec.iir_sample_b = (dec.iir_sample_b * (1.0 - (offset * iir_amount)))
                        + (sample * (offset * iir_amount));
                    if dec.ratio_b < sense {
                        dec.ratio_b = ((dec.ratio_b * attackspeed) + sense) / (attackspeed + 1.0);
                    } else {
                        dec.ratio_b = 1.0 + ((dec.ratio_b - 1.0) / recovery);
                    }

                    dec.ratio_b = ffmin(dec.ratio_b, maxdess);
                    sample = dec.iir_sample_b + ((sample - dec.iir_sample_b) / dec.ratio_b);
                }

                dec.flip = !dec.flip;

                let v = match self.mode {
                    DEESSER_MODE_IN => orig,
                    DEESSER_MODE_ESS => orig - sample,
                    _ => sample,
                };
                write_f64(dst, i, v);
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.chan.clear();
        self.configured = false;
    }
}

// ============================================================ virtualbass

/// `vb_fun()` of af_virtualbass.c.
fn vb_fun(x: f64) -> f64 {
    let y = 2.5 * (0.9 * x).atan() + 2.5 * (1.0 - ((0.9 * x) * (0.9 * x))).sqrt() - 2.5;
    if y < 0.0 { y.sin() } else { y }
}

/// `af_virtualbass.c` - stereo to 2.1 virtual bass enhancer.
pub struct VirtualBassFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `cutoff` (default 250, 100..500).
    pub cutoff: f64,
    /// `strength` (default 3, 0.5..3).
    pub strength: f64,
    a: [f64; 3],
    m: [f64; 3],
    cf: [f64; 2],
    configured: bool,
}

impl VirtualBassFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![{
                let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBLP]);
                p.channel_counts = vec![2];
                p
            }],
            out_pads: Vec::new(),
            cutoff: 250.0,
            strength: 3.0,
            a: [0.0; 3],
            m: [0.0; 3],
            cf: [0.0; 2],
            configured: false,
        };
        walk_opts(args, &["cutoff", "strength"], |key, val| {
            match key {
                "cutoff" => f.cutoff = parse_double_opt(val, 100.0, 500.0)?,
                "strength" => f.strength = parse_double_opt(val, 0.5, 3.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.out_pads = vec![{
            let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBLP]);
            p.channel_counts = vec![3];
            p
        }];
        Ok(Box::new(f))
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.media_type != MEDIA_AUDIO || link.format != AV_SAMPLE_FMT_DBLP {
            return Err(EINVAL);
        }
        if link.channels > 0 && link.channels != 2 {
            return Err(EINVAL);
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        // config_input(): Q = 0.707.
        let q = 0.707;
        let g = (PI * self.cutoff / f64::from(link.sample_rate)).tan();
        let k = 1.0 / q;
        self.a[0] = 1.0 / (1.0 + g * (g + k));
        self.a[1] = g * self.a[0];
        self.a[2] = g * self.a[1];
        self.m[0] = 0.0;
        self.m[1] = 0.0;
        self.m[2] = 1.0;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for VirtualBassFilter {
    fn name(&self) -> &str {
        "virtualbass"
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
        if channels != 2 {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams {
            format: AV_SAMPLE_FMT_DBLP,
            channels: 3,
            channel_layout: LAYOUT_2POINT1,
            sample_rate: sample_rate_of(&frame, link),
            time_base: tb_of(&frame, link),
        };
        let mut out = p.alloc(ns);
        out.ch_layout = AVChannelLayout {
            order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
            nb_channels: 3,
            mask: LAYOUT_2POINT1,
            map: Vec::new(),
        };
        copy_props(&mut out, &frame);

        let st = PI / self.strength;
        let a0 = self.a[0];
        let a1 = self.a[1];
        let a2 = self.a[2];
        let m0 = self.m[0];
        let m1 = self.m[1];
        let m2 = self.m[2];
        let mut b0 = self.cf[0];
        let mut b1 = self.cf[1];

        let lsrc = frame.plane(0).to_vec();
        let rsrc = frame.plane(1).to_vec();
        {
            let ldst = out.plane_mut(0);
            for n in 0..ns {
                let l = read_f64(&lsrc, n);
                ldst[n * 8..n * 8 + 8].copy_from_slice(&l.to_le_bytes());
            }
        }
        {
            let rdst = out.plane_mut(1);
            for n in 0..ns {
                let r = read_f64(&rsrc, n);
                rdst[n * 8..n * 8 + 8].copy_from_slice(&r.to_le_bytes());
            }
        }
        {
            let lfe = out.plane_mut(2);
            for n in 0..ns {
                let center = (read_f64(&lsrc, n) + read_f64(&rsrc, n)) * 0.5;
                let v0 = center;
                let v3 = v0 - b1;
                let v1 = a0 * b0 + a1 * v3;
                let v2 = b1 + a1 * b0 + a2 * v3;

                b0 = 2.0 * v1 - b0;
                b1 = 2.0 * v2 - b1;

                let b = m0 * v0 + m1 * v1 + m2 * v2;
                let vb = (vb_fun(b) * st).sin();

                lfe[n * 8..n * 8 + 8].copy_from_slice(&vb.to_le_bytes());
            }
        }
        self.cf[0] = b0;
        self.cf[1] = b1;
        Ok(out)
    }
    fn uninit(&mut self) {
        self.cf = [0.0; 2];
        self.configured = false;
    }
}

// ================================================================== agate

/// `mode` unit constants (af_agate.c).
pub const AGATE_MODE_DOWNWARD: i64 = 0;
pub const AGATE_MODE_UPWARD: i64 = 1;
/// `detection` unit constants.
pub const AGATE_DETECTION_PEAK: i64 = 0;
pub const AGATE_DETECTION_RMS: i64 = 1;
/// `link` unit constants.
pub const AGATE_LINK_AVERAGE: i64 = 0;
pub const AGATE_LINK_MAXIMUM: i64 = 1;

/// `hermite_interpolation()` of libavfilter/hermite.h.
fn hermite_interpolation(x: f64, x0: f64, x1: f64, p0: f64, p1: f64, m0: f64, m1: f64) -> f64 {
    let width = x1 - x0;
    let t = (x - x0) / width;
    let m0 = m0 * width;
    let m1 = m1 * width;

    let t2 = t * t;
    let t3 = t2 * t;
    let ct0 = p0;
    let ct1 = m0;

    let ct2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1;
    let ct3 = 2.0 * p0 + m0 - 2.0 * p1 + m1;

    ct3 * t3 + ct2 * t2 + ct1 * t + ct0
}

/// `A fake infinity value` / `IS_FAKE_INFINITY()`.
const FAKE_INFINITY: f64 = 65536.0 * 65536.0;

/// `output_gain()`.
fn agate_output_gain(
    lin_slope: f64,
    ratio: f64,
    thres: f64,
    knee: f64,
    knee_start: f64,
    knee_stop: f64,
    range: f64,
    mode: i32,
) -> f64 {
    let slope = lin_slope.ln();
    let mut tratio = ratio;

    if (ratio - FAKE_INFINITY).abs() < 1.0 {
        tratio = 1000.0;
    }
    let mut gain = (slope - thres) * tratio + thres;
    let delta = tratio;

    if mode != 0 {
        if knee > 1.0 && slope < knee_stop {
            gain = hermite_interpolation(
                slope,
                knee_stop,
                knee_start,
                (knee_stop - thres) * tratio + thres,
                knee_start,
                delta,
                1.0,
            );
        }
    } else if knee > 1.0 && slope > knee_start {
        gain = hermite_interpolation(
            slope,
            knee_start,
            knee_stop,
            (knee_start - thres) * tratio + thres,
            knee_stop,
            delta,
            1.0,
        );
    }
    ffmax(range, (gain - slope).exp())
}

/// `af_agate.c` - audio gate (`agate`; the two-input `sidechaingate` is not
/// part of this port).
pub struct AGateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0.015625..64).
    pub level_in: f64,
    /// `mode` (default `downward`=0, 0..1).
    pub mode: i64,
    /// `range` (default 0.06125, 0..1).
    pub range: f64,
    /// `threshold` (default 0.125, 0..1).
    pub threshold: f64,
    /// `ratio` (default 2, 1..9000).
    pub ratio: f64,
    /// `attack` (default 20, 0.01..9000).
    pub attack: f64,
    /// `release` (default 250, 0.01..9000).
    pub release: f64,
    /// `makeup` (default 1, 1..64).
    pub makeup: f64,
    /// `knee` (default 2.828427125, 1..8).
    pub knee: f64,
    /// `detection` (default `rms`=1, 0..1).
    pub detection: i64,
    /// `link` (default `average`=0, 0..1).
    pub link: i64,
    /// `level_sc` (default 1, 0.015625..64).
    pub level_sc: f64,
    thres: f64,
    knee_start: f64,
    knee_stop: f64,
    lin_knee_start: f64,
    lin_knee_stop: f64,
    lin_slope: f64,
    attack_coeff: f64,
    release_coeff: f64,
    configured: bool,
}

impl AGateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL])],
            out_pads: Vec::new(),
            level_in: 1.0,
            mode: AGATE_MODE_DOWNWARD,
            range: 0.06125,
            threshold: 0.125,
            ratio: 2.0,
            attack: 20.0,
            release: 250.0,
            makeup: 1.0,
            knee: 2.828427125,
            detection: AGATE_DETECTION_RMS,
            link: AGATE_LINK_AVERAGE,
            level_sc: 1.0,
            thres: 0.0,
            knee_start: 0.0,
            knee_stop: 0.0,
            lin_knee_start: 0.0,
            lin_knee_stop: 0.0,
            lin_slope: 0.0,
            attack_coeff: 0.0,
            release_coeff: 0.0,
            configured: false,
        };
        walk_opts(
            args,
            &[
                "level_in", "mode", "range", "threshold", "ratio", "attack", "release", "makeup",
                "knee", "detection", "link", "level_sc",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.015625, 64.0)?,
                    "mode" => {
                        f.mode = parse_int_named(
                            val,
                            &[("downward", 0), ("upward", 1)],
                            0.0,
                            1.0,
                        )?
                    }
                    "range" => f.range = parse_double_opt(val, 0.0, 1.0)?,
                    "threshold" => f.threshold = parse_double_opt(val, 0.0, 1.0)?,
                    "ratio" => f.ratio = parse_double_opt(val, 1.0, 9000.0)?,
                    "attack" => f.attack = parse_double_opt(val, 0.01, 9000.0)?,
                    "release" => f.release = parse_double_opt(val, 0.01, 9000.0)?,
                    "makeup" => f.makeup = parse_double_opt(val, 1.0, 64.0)?,
                    "knee" => f.knee = parse_double_opt(val, 1.0, 8.0)?,
                    "detection" => {
                        f.detection = parse_int_named(
                            val,
                            &[("peak", 0), ("rms", 1)],
                            0.0,
                            1.0,
                        )?
                    }
                    "link" => {
                        f.link = parse_int_named(
                            val,
                            &[("average", 0), ("maximum", 1)],
                            0.0,
                            1.0,
                        )?
                    }
                    "level_sc" => f.level_sc = parse_double_opt(val, 0.015625, 64.0)?,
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
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        // agate_config_input().
        let mut lin_threshold = self.threshold;
        let lin_knee_sqrt = self.knee.sqrt();

        if self.detection != 0 {
            lin_threshold *= lin_threshold;
        }

        let sr = f64::from(link.sample_rate);
        self.attack_coeff = ffmin(1.0, 1.0 / (self.attack * sr / 4000.0));
        self.release_coeff = ffmin(1.0, 1.0 / (self.release * sr / 4000.0));
        self.lin_knee_stop = lin_threshold * lin_knee_sqrt;
        self.lin_knee_start = lin_threshold / lin_knee_sqrt;
        self.thres = lin_threshold.ln();
        self.knee_start = self.lin_knee_start.ln();
        self.knee_stop = self.lin_knee_stop.ln();
        self.configured = true;
        Ok(())
    }

    /// `gate()` with the main input as its own sidechain. Note that
    /// `agate`'s `filter_frame` passes `s->level_in` as the sidechain gain
    /// (the `level_sc` option is only used by `sidechaingate`).
    fn gate(&mut self, src: &[f64], dst: &mut [f64], ns: usize, channels: usize) {
        let level_in = self.level_in;
        let level_sc = self.level_in;
        for n in 0..ns {
            let base = n * channels;
            let mut abs_sample = (src[base] * level_sc).abs();
            let mut gain = 1.0;

            if self.link == 1 {
                for c in 1..channels {
                    abs_sample = ffmax((src[base + c] * level_sc).abs(), abs_sample);
                }
            } else {
                for c in 1..channels {
                    abs_sample += (src[base + c] * level_sc).abs();
                }
                abs_sample /= channels as f64;
            }

            if self.detection != 0 {
                abs_sample *= abs_sample;
            }

            self.lin_slope += (abs_sample - self.lin_slope)
                * if abs_sample > self.lin_slope {
                    self.attack_coeff
                } else {
                    self.release_coeff
                };

            let detected = if self.mode != 0 {
                self.lin_slope > self.lin_knee_start
            } else {
                self.lin_slope < self.lin_knee_stop
            };

            if self.lin_slope > 0.0 && detected {
                gain = agate_output_gain(
                    self.lin_slope,
                    self.ratio,
                    self.thres,
                    self.knee,
                    self.knee_start,
                    self.knee_stop,
                    self.range,
                    self.mode as i32,
                );
            }

            let factor = level_in * gain * self.makeup;
            for c in 0..channels {
                dst[base + c] = src[base + c] * factor;
            }
        }
    }
}

impl FilterInstance for AGateFilter {
    fn name(&self) -> &str {
        "agate"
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
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src: Vec<f64> = {
            let plane = frame.plane(0);
            (0..ns * channels).map(|i| read_f64(plane, i)).collect()
        };
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        {
            let dst = out.plane_mut(0);
            let mut dv = vec![0f64; ns * channels];
            self.gate(&src, &mut dv, ns, channels);
            for (i, v) in dv.iter().enumerate() {
                write_f64(dst, i, *v);
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.lin_slope = 0.0;
        self.configured = false;
    }
}

// =============================================================== aexciter

/// One `ChannelParams` of af_aexciter.c.
#[derive(Clone, Copy, Debug, Default)]
struct ChannelParams {
    #[allow(dead_code)] // present in the C struct, only touched by runtime reconfig
    blend_old: f64,
    #[allow(dead_code)] // present in the C struct, only touched by runtime reconfig
    drive_old: f64,
    rdrive: f64,
    rbdr: f64,
    kpa: f64,
    kpb: f64,
    kna: f64,
    knb: f64,
    ap: f64,
    an: f64,
    imr: f64,
    kc: f64,
    srct: f64,
    sq: f64,
    pwrq: f64,
    prev_med: f64,
    prev_out: f64,
    hp: [f64; 5],
    lp: [f64; 5],
    hw: [[f64; 2]; 4],
    lw: [[f64; 2]; 2],
}

/// `M()`.
fn m_zero(x: f64) -> f64 {
    if x.abs() > 0.00000001 { x } else { 0.0 }
}

/// `D()`.
fn d_sqrt(x: f64) -> f64 {
    let x = x.abs();
    if x > 0.00000001 { x.sqrt() } else { 0.0 }
}

/// `bprocess()`.
fn bprocess(input: f64, c: &[f64; 5], w: &mut [f64; 2]) -> f64 {
    let out = c[2] * input + w[0];

    w[0] = c[3] * input + w[1] + c[0] * out;
    w[1] = c[4] * input + c[1] * out;

    out
}

/// `set_params()`.
fn aexciter_set_params(
    p: &mut ChannelParams,
    blend: f64,
    drive: f64,
    srate: f64,
    freq: f64,
    ceil: f64,
) {
    p.rdrive = 12.0 / drive;
    p.rbdr = p.rdrive / (10.5 - blend) * 780.0 / 33.0;
    p.kpa = d_sqrt(2.0 * (p.rdrive * p.rdrive) - 1.0) + 1.0;
    p.kpb = (2.0 - p.kpa) / 2.0;
    p.ap = ((p.rdrive * p.rdrive) - p.kpa + 1.0) / 2.0;
    p.kc = p.kpa / d_sqrt(2.0 * d_sqrt(2.0 * (p.rdrive * p.rdrive) - 1.0) - 2.0 * p.rdrive * p.rdrive);

    p.srct = (0.1 * srate) / (0.1 * srate + 1.0);
    p.sq = p.kc * p.kc + 1.0;
    p.knb = -1.0 * p.rbdr / d_sqrt(p.sq);
    p.kna = 2.0 * p.kc * p.rbdr / d_sqrt(p.sq);
    p.an = p.rbdr * p.rbdr / p.sq;
    p.imr = 2.0 * p.knb + d_sqrt(2.0 * p.kna + 4.0 * p.an - 1.0);
    p.pwrq = 2.0 / (p.imr + 1.0);

    let mut w0 = 2.0 * PI * freq / srate;
    let mut alpha = w0.sin() / (2.0 * 0.707);
    let mut a0 = 1.0 + alpha;
    let mut a1 = -2.0 * w0.cos();
    let mut a2 = 1.0 - alpha;
    let mut b0 = (1.0 + w0.cos()) / 2.0;
    let mut b1 = -(1.0 + w0.cos());
    let mut b2 = (1.0 + w0.cos()) / 2.0;

    p.hp[0] = -a1 / a0;
    p.hp[1] = -a2 / a0;
    p.hp[2] = b0 / a0;
    p.hp[3] = b1 / a0;
    p.hp[4] = b2 / a0;

    w0 = 2.0 * PI * ceil / srate;
    alpha = w0.sin() / (2.0 * 0.707);
    a0 = 1.0 + alpha;
    a1 = -2.0 * w0.cos();
    a2 = 1.0 - alpha;
    b0 = (1.0 - w0.cos()) / 2.0;
    b1 = 1.0 - w0.cos();
    b2 = (1.0 - w0.cos()) / 2.0;

    p.lp[0] = -a1 / a0;
    p.lp[1] = -a2 / a0;
    p.lp[2] = b0 / a0;
    p.lp[3] = b1 / a0;
    p.lp[4] = b2 / a0;
}

/// `distortion_process()`.
fn aexciter_distortion(p: &mut ChannelParams, input: f64, ceil: f64) -> f64 {
    let mut proc = input;

    proc = bprocess(proc, &p.hp, &mut p.hw[0]);
    proc = bprocess(proc, &p.hp, &mut p.hw[1]);

    let med = if proc >= 0.0 {
        (d_sqrt(p.ap + proc * (p.kpa - proc)) + p.kpb) * p.pwrq
    } else {
        (d_sqrt(p.an - proc * (p.kna + proc)) + p.knb) * p.pwrq * -1.0
    };

    proc = p.srct * (med - p.prev_med + p.prev_out);
    p.prev_med = m_zero(med);
    p.prev_out = m_zero(proc);

    proc = bprocess(proc, &p.hp, &mut p.hw[2]);
    proc = bprocess(proc, &p.hp, &mut p.hw[3]);

    if ceil >= 10000.0 {
        proc = bprocess(proc, &p.lp, &mut p.lw[0]);
        proc = bprocess(proc, &p.lp, &mut p.lw[1]);
    }

    proc
}

/// `af_aexciter.c` - harmonic exciter.
pub struct AExciterFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `level_in` (default 1, 0..64).
    pub level_in: f64,
    /// `level_out` (default 1, 0..64).
    pub level_out: f64,
    /// `amount` (default 1, 0..64).
    pub amount: f64,
    /// `drive` (default 8.5, 0.1..10).
    pub drive: f64,
    /// `blend` (default 0, -10..10).
    pub blend: f64,
    /// `freq` (default 7500, 2000..12000).
    pub freq: f64,
    /// `ceil` (default 9999, 9999..20000).
    pub ceil: f64,
    /// `listen` (default false).
    pub listen: bool,
    cp: Vec<ChannelParams>,
    channels: usize,
    configured: bool,
}

impl AExciterFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL])],
            out_pads: Vec::new(),
            level_in: 1.0,
            level_out: 1.0,
            amount: 1.0,
            drive: 8.5,
            blend: 0.0,
            freq: 7500.0,
            ceil: 9999.0,
            listen: false,
            cp: Vec::new(),
            channels: 0,
            configured: false,
        };
        walk_opts(
            args,
            &[
                "level_in", "level_out", "amount", "drive", "blend", "freq", "ceil", "listen",
            ],
            |key, val| {
                match key {
                    "level_in" => f.level_in = parse_double_opt(val, 0.0, 64.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.0, 64.0)?,
                    "amount" => f.amount = parse_double_opt(val, 0.0, 64.0)?,
                    "drive" => f.drive = parse_double_opt(val, 0.1, 10.0)?,
                    "blend" => f.blend = parse_double_opt(val, -10.0, 10.0)?,
                    "freq" => f.freq = parse_double_opt(val, 2000.0, 12000.0)?,
                    "ceil" => f.ceil = parse_double_opt(val, 9999.0, 20000.0)?,
                    "listen" => f.listen = parse_bool_opt(val)?,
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
        if link.sample_rate <= 0 {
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
        self.cp = vec![ChannelParams::default(); channels];
        for p in &mut self.cp {
            aexciter_set_params(
                p,
                self.blend,
                self.drive,
                f64::from(link.sample_rate),
                self.freq,
                self.ceil,
            );
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for AExciterFilter {
    fn name(&self) -> &str {
        "aexciter"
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
        if channels == 0 || channels > self.channels {
            return Err(EINVAL);
        }
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);
        let src: Vec<f64> = {
            let plane = frame.plane(0);
            (0..ns * channels).map(|i| read_f64(plane, i)).collect()
        };
        let writable = av_frame_is_writable(&frame) != 0;
        let mut out = if writable {
            frame
        } else {
            let mut o = p.alloc(ns);
            copy_props(&mut o, &frame);
            o
        };
        let level_in = self.level_in;
        let level_out = self.level_out;
        let amount = self.amount;
        let listen = 1.0 - f64::from(i32::from(self.listen));
        let ceil = self.ceil;
        {
            let dst = out.plane_mut(0);
            for n in 0..ns {
                for c in 0..channels {
                    let idx = n * channels + c;
                    let sample = src[idx] * level_in;
                    let mut sample = aexciter_distortion(&mut self.cp[c], sample, ceil);
                    sample = sample * amount + listen * src[idx];
                    sample *= level_out;
                    write_f64(dst, idx, sample);
                }
            }
        }
        Ok(out)
    }
    fn uninit(&mut self) {
        self.cp.clear();
        self.configured = false;
    }
}

// ============================================================== crossfeed

/// `reverse_samples()`.
fn reverse_samples(dst: &mut [f64], src: &[f64], nb_samples: usize) {
    for i in 0..nb_samples {
        dst[i] = src[nb_samples - 1 - i];
    }
}

/// `filter_samples()`; `src` and `dst` may alias (C passes the same buffer
/// for the reverse pass), so the source sample is read before writing.
fn filter_samples(
    dst: &mut [f64],
    src: &[f64],
    nb_samples: usize,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    sw1: &mut f64,
    sw2: &mut f64,
) {
    let mut w1 = *sw1;
    let mut w2 = *sw2;

    for n in 0..nb_samples {
        let side = src[n];
        let oside = side * b0 + w1;

        w1 = b1 * side + w2 + a1 * oside;
        w2 = b2 * side + a2 * oside;

        dst[n] = oside;
    }

    *sw1 = w1;
    *sw2 = w2;
}

/// `af_crossfeed.c` - headphone crossfeed filter.
///
/// `block_size=0` is the direct path. With `block_size>0` the look-ahead
/// path runs on fixed blocks; [`CrossfeedFilter::drain`] must be called at
/// end of stream to flush the remaining queued blocks and the final
/// look-ahead block (the C `activate` does this from
/// `ff_inlink_acknowledge_status`).
pub struct CrossfeedFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `strength` (default 0.2, 0..1).
    pub strength: f64,
    /// `range` (default 0.5, 0..1).
    pub range: f64,
    /// `slope` (default 0.5, 0.01..1).
    pub slope: f64,
    /// `level_in` (default 0.9, 0..1).
    pub level_in: f64,
    /// `level_out` (default 1, 0..1).
    pub level_out: f64,
    /// `block_size` (default 0, 0..32768).
    pub block_size: i64,
    block_samples: usize,
    a1: f64,
    a2: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    w1: f64,
    w2: f64,
    pts: i64,
    nb_samples: i64,
    mid: Vec<f64>,
    side: [Vec<f64>; 3],
    pending: Vec<f64>,
    pending_pts: i64,
    outq: VecDeque<AVFrame>,
    sample_rate: i32,
    time_base: AVRational,
    configured: bool,
}

impl CrossfeedFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Self {
            in_pads: vec![{
                let mut p = FilterPad::with_formats("default", MEDIA_AUDIO, &[AV_SAMPLE_FMT_DBL]);
                p.channel_counts = vec![2];
                p
            }],
            out_pads: Vec::new(),
            strength: 0.2,
            range: 0.5,
            slope: 0.5,
            level_in: 0.9,
            level_out: 1.0,
            block_size: 0,
            block_samples: 0,
            a1: 0.0,
            a2: 0.0,
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            w1: 0.0,
            w2: 0.0,
            pts: 0,
            nb_samples: 0,
            mid: Vec::new(),
            side: [Vec::new(), Vec::new(), Vec::new()],
            pending: Vec::new(),
            pending_pts: rustmpeg_util::AV_NOPTS_VALUE,
            outq: VecDeque::new(),
            sample_rate: 0,
            time_base: AVRational::new(0, 1),
            configured: false,
        };
        walk_opts(
            args,
            &["strength", "range", "slope", "level_in", "level_out", "block_size"],
            |key, val| {
                match key {
                    "strength" => f.strength = parse_double_opt(val, 0.0, 1.0)?,
                    "range" => f.range = parse_double_opt(val, 0.0, 1.0)?,
                    "slope" => f.slope = parse_double_opt(val, 0.01, 1.0)?,
                    "level_in" => f.level_in = parse_double_opt(val, 0.0, 1.0)?,
                    "level_out" => f.level_out = parse_double_opt(val, 0.0, 1.0)?,
                    "block_size" => f.block_size = parse_int_opt(val, 0.0, 32768.0)?,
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
        if link.channels > 0 && link.channels != 2 {
            return Err(EINVAL);
        }
        if link.sample_rate <= 0 {
            return Err(EINVAL);
        }
        if self.configured {
            return Ok(());
        }
        // config_input(); ff_exp10(x) = exp2(M_LOG2_10 * x).
        let a = (std::f64::consts::LOG2_10 * (self.strength * -30.0 / 40.0)).exp2();
        let w0 = 2.0 * PI * (1.0 - self.range) * 2100.0 / f64::from(link.sample_rate);

        let alpha = w0.sin() / 2.0 * ((a + 1.0 / a) * (1.0 / self.slope - 1.0) + 2.0).sqrt();

        let a0 = (a + 1.0) + (a - 1.0) * w0.cos() + 2.0 * a.sqrt() * alpha;
        self.a1 = -2.0 * ((a - 1.0) + (a + 1.0) * w0.cos());
        self.a2 = (a + 1.0) + (a - 1.0) * w0.cos() - 2.0 * a.sqrt() * alpha;
        self.b0 = a * ((a + 1.0) - (a - 1.0) * w0.cos() + 2.0 * a.sqrt() * alpha);
        self.b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * w0.cos());
        self.b2 = a * ((a + 1.0) - (a - 1.0) * w0.cos() - 2.0 * a.sqrt() * alpha);

        self.a1 /= a0;
        self.a2 /= a0;
        self.b0 /= a0;
        self.b1 /= a0;
        self.b2 /= a0;

        if self.block_samples == 0 && self.block_size > 0 {
            self.block_samples = self.block_size as usize;
            self.mid = vec![0.0; self.block_samples * 2];
            for s in &mut self.side {
                *s = vec![0.0; self.block_samples * 2];
            }
        }
        self.configured = true;
        Ok(())
    }

    /// One non-EOF look-ahead block (`filter_frame(..., eof = 0)`).
    /// `logical_nb` is the input frame's sample count (smaller than the block
    /// for the final partial block upstream feeds to this path).
    fn process_block(&mut self, block: &[f64], pts: i64, logical_nb: usize, p: &AudioParams) {
        let bs = self.block_samples;
        let level_in = self.level_in;
        let level_out = self.level_out;
        let (b0, b1, b2) = (self.b0, self.b1, self.b2);
        let a1 = -self.a1;
        let a2 = -self.a2;
        let mut w1 = self.w1;
        let mut w2 = self.w2;

        let mut out = p.alloc(bs);
        {
            let (m0, m1) = self.mid.split_at_mut(bs);
            let [s0, s1, s2] = &mut self.side;
            let (s0a, s0b) = s0.split_at_mut(bs);
            let (s1a, s1b) = s1.split_at_mut(bs);

            for n in 0..bs {
                m1[n] = (block[2 * n] + block[2 * n + 1]) * level_in * 0.5;
                s0b[n] = (block[2 * n] - block[2 * n + 1]) * level_in * 0.5;
            }

            filter_samples(s1a, s0a, bs, b0, b1, b2, a1, a2, &mut w1, &mut w2);
            // Upstream saves s->w1/w2 after the *first* half only; the next
            // block continues from that state (the second half's state is
            // discarded). Replicated literally.
            self.w1 = w1;
            self.w2 = w2;
            filter_samples(s1b, s0b, bs, b0, b1, b2, a1, a2, &mut w1, &mut w2);

            reverse_samples(s2, s1, bs * 2);
            w1 = 0.0;
            w2 = 0.0;
            let snap: Vec<f64> = s2.clone();
            filter_samples(s2, &snap, bs * 2, b0, b1, b2, a1, a2, &mut w1, &mut w2);

            reverse_samples(s1, s2, bs * 2);

            let dst = out.plane_mut(0);
            for n in 0..bs {
                write_f64(dst, 2 * n, (m0[n] + s1[n]) * level_out);
                write_f64(dst, 2 * n + 1, (m0[n] - s1[n]) * level_out);
            }

            self.mid.copy_within(bs..2 * bs, 0);
            s0.copy_within(bs..2 * bs, 0);
        }

        out.pts = self.pts;
        out.nb_samples = self.nb_samples as i32;
        self.pts = pts;
        self.nb_samples = logical_nb as i64;
        self.outq.push_back(out);
    }

    /// The final look-ahead block (`filter_frame(..., eof = 1)`).
    fn process_eof(&mut self, p: &AudioParams) {
        let bs = self.block_samples;
        let level_out = self.level_out;
        let mut out = p.alloc(bs);
        {
            let msrc = &self.mid[0..bs];
            let ssrc = &self.side[1][bs..2 * bs];
            let dst = out.plane_mut(0);
            for n in 0..bs {
                write_f64(dst, 2 * n, (msrc[n] + ssrc[n]) * level_out);
                write_f64(dst, 2 * n + 1, (msrc[n] - ssrc[n]) * level_out);
            }
        }
        out.pts = self.pts;
        out.nb_samples = self.nb_samples as i32;
        self.pts = rustmpeg_util::AV_NOPTS_VALUE;
        self.nb_samples = bs as i64;
        self.outq.push_back(out);
    }

    /// EOF flush for the look-ahead path: returns the remaining queued
    /// blocks plus the final look-ahead block. No-op for `block_size=0`.
    pub fn drain(&mut self) -> Vec<AVFrame> {
        if self.block_samples > 0 && !self.pending.is_empty() {
            // Upstream's final partial block is fed to the block path anyway
            // (it reads block_samples samples from a shorter frame, i.e. out
            // of bounds). This port pads the tail with zeros.
            let bs = self.block_samples;
            let logical = self.pending.len() / 2;
            self.pending.resize(2 * bs, 0.0);
            let block: Vec<f64> = std::mem::take(&mut self.pending);
            let p = AudioParams {
                format: AV_SAMPLE_FMT_DBL,
                channels: 2,
                channel_layout: LAYOUT_STEREO,
                sample_rate: self.sample_rate,
                time_base: self.time_base,
            };
            self.process_block(&block, self.pending_pts, logical, &p);
        }
        if self.block_samples > 0 {
            let p = AudioParams {
                format: AV_SAMPLE_FMT_DBL,
                channels: 2,
                channel_layout: LAYOUT_STEREO,
                sample_rate: self.sample_rate,
                time_base: self.time_base,
            };
            self.process_eof(&p);
        }
        self.outq.drain(..).collect()
    }
}

impl FilterInstance for CrossfeedFilter {
    fn name(&self) -> &str {
        "crossfeed"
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
        self.sample_rate = sample_rate_of(&frame, link);
        self.time_base = tb_of(&frame, link);
        let ns = frame.nb_samples.max(0) as usize;
        let p = AudioParams::from_frame(&frame, link);

        if self.block_samples == 0 {
            let src: Vec<f64> = {
                let plane = frame.plane(0);
                (0..ns * 2).map(|i| read_f64(plane, i)).collect()
            };
            let writable = av_frame_is_writable(&frame) != 0;
            let mut out = if writable {
                frame
            } else {
                let mut o = p.alloc(ns);
                copy_props(&mut o, &frame);
                o
            };
            let level_in = self.level_in;
            let level_out = self.level_out;
            let (b0, b1, b2) = (self.b0, self.b1, self.b2);
            let a1 = -self.a1;
            let a2 = -self.a2;
            let mut w1 = self.w1;
            let mut w2 = self.w2;
            {
                let dst = out.plane_mut(0);
                for n in 0..ns {
                    let l = src[2 * n];
                    let r = src[2 * n + 1];
                    let mid = (l + r) * level_in * 0.5;
                    let side = (l - r) * level_in * 0.5;
                    let oside = side * b0 + w1;

                    w1 = b1 * side + w2 + a1 * oside;
                    w2 = b2 * side + a2 * oside;

                    write_f64(dst, 2 * n, (mid + oside) * level_out);
                    write_f64(dst, 2 * n + 1, (mid - oside) * level_out);
                }
            }
            self.w1 = w1;
            self.w2 = w2;
            return Ok(out);
        }

        // Look-ahead path: append the frame samples and run every complete
        // block; one queued frame is returned per call, the rest from
        // drain().
        if self.pending.is_empty() {
            self.pending_pts = frame.pts;
        }
        {
            let plane = frame.plane(0);
            for i in 0..ns * 2 {
                self.pending.push(read_f64(plane, i));
            }
        }
        let bs = self.block_samples;
        let sr = self.sample_rate;
        while self.pending.len() >= 2 * bs {
            let block: Vec<f64> = self.pending.drain(..2 * bs).collect();
            let pts = self.pending_pts;
            if pts != rustmpeg_util::AV_NOPTS_VALUE {
                let delta = rustmpeg_util::av_rescale_q(
                    bs as i64,
                    AVRational::new(1, sr.max(1)),
                    self.time_base,
                );
                self.pending_pts = pts + delta;
            }
            self.process_block(&block, pts, bs, &p);
        }
        match self.outq.pop_front() {
            Some(f) => Ok(f),
            None => Ok(p.alloc(0)),
        }
    }
    fn uninit(&mut self) {
        self.mid.clear();
        for s in &mut self.side {
            s.clear();
        }
        self.pending.clear();
        self.outq.clear();
        self.w1 = 0.0;
        self.w2 = 0.0;
        self.pts = 0;
        self.nb_samples = 0;
        self.block_samples = 0;
        self.configured = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_frame(ns: usize, ch: usize) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_DBL;
        f.channels = ch as i32;
        f.channel_layout = if ch == 1 { 4 } else { 3 };
        f.sample_rate = 44100;
        f.time_base = AVRational::new(1, 44100);
        f.nb_samples = ns as i32;
        let buf = vec![0u8; ns * ch * 8];
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
        f
    }

    fn planar_frame(ns: usize, ch: usize) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_DBLP;
        f.channels = ch as i32;
        f.channel_layout = if ch == 1 { 4 } else { 3 };
        f.sample_rate = 44100;
        f.time_base = AVRational::new(1, 44100);
        f.nb_samples = ns as i32;
        for c in 0..ch {
            let buf = vec![0u8; ns * 8];
            f.linesize[c] = buf.len() as i32;
            f.buf[c] = Some(AVBuffer::from_bytes(&buf));
        }
        f
    }

    fn stereo_link(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_AUDIO);
        l.format = fmt;
        l.channels = 2;
        l.sample_rate = 44100;
        l.channel_layout = LAYOUT_STEREO;
        l.time_base = AVRational::new(1, 44100);
        l
    }

    #[test]
    fn defaults() {
        let d = DeesserFilter::parse("").unwrap();
        assert_eq!((d.intensity, d.max, d.frequency, d.mode), (0.0, 0.5, 0.5, DEESSER_MODE_OUT));
        let v = VirtualBassFilter::parse("").unwrap();
        assert_eq!((v.cutoff, v.strength), (250.0, 3.0));
        let g = AGateFilter::parse("").unwrap();
        assert_eq!(g.level_in, 1.0);
        assert_eq!(g.mode, AGATE_MODE_DOWNWARD);
        assert_eq!(g.range, 0.06125);
        assert_eq!(g.threshold, 0.125);
        assert_eq!(g.ratio, 2.0);
        assert_eq!((g.attack, g.release), (20.0, 250.0));
        assert_eq!(g.makeup, 1.0);
        assert_eq!(g.knee, 2.828427125);
        assert_eq!(g.detection, AGATE_DETECTION_RMS);
        assert_eq!(g.link, AGATE_LINK_AVERAGE);
        assert_eq!(g.level_sc, 1.0);
        let a = AExciterFilter::parse("").unwrap();
        assert_eq!(a.level_in, 1.0);
        assert_eq!(a.level_out, 1.0);
        assert_eq!(a.amount, 1.0);
        assert_eq!(a.drive, 8.5);
        assert_eq!(a.blend, 0.0);
        assert_eq!(a.freq, 7500.0);
        assert_eq!(a.ceil, 9999.0);
        assert!(!a.listen);
        let x = CrossfeedFilter::parse("").unwrap();
        assert_eq!(
            (x.strength, x.range, x.slope, x.level_in, x.level_out, x.block_size),
            (0.2, 0.5, 0.5, 0.9, 1.0, 0)
        );
    }

    #[test]
    fn named_constants() {
        assert_eq!(DeesserFilter::parse("s=i").unwrap().mode, DEESSER_MODE_IN);
        assert_eq!(DeesserFilter::parse("s=o").unwrap().mode, DEESSER_MODE_OUT);
        assert_eq!(DeesserFilter::parse("s=e").unwrap().mode, DEESSER_MODE_ESS);
        assert_eq!(AGateFilter::parse("mode=upward").unwrap().mode, AGATE_MODE_UPWARD);
        assert_eq!(AGateFilter::parse("detection=peak").unwrap().detection, AGATE_DETECTION_PEAK);
        assert_eq!(AGateFilter::parse("link=maximum").unwrap().link, AGATE_LINK_MAXIMUM);
        assert!(AExciterFilter::parse("listen=yes").unwrap().listen);
        assert!(!AExciterFilter::parse("listen=off").unwrap().listen);
    }

    #[test]
    fn positional_shorthand() {
        let a = AGateFilter::parse("1:1:0.2:0.3:4:5:50:2:3:0:1:2").unwrap();
        assert_eq!(a.level_in, 1.0);
        assert_eq!(a.mode, 1);
        assert_eq!(a.range, 0.2);
        assert_eq!(a.threshold, 0.3);
        assert_eq!(a.ratio, 4.0);
        assert_eq!(a.attack, 5.0);
        assert_eq!(a.release, 50.0);
        assert_eq!(a.makeup, 2.0);
        assert_eq!(a.knee, 3.0);
        assert_eq!(a.detection, 0);
        assert_eq!(a.link, 1);
        assert_eq!(a.level_sc, 2.0);
        let d = DeesserFilter::parse("0.6:0.7:0.4:2").unwrap();
        assert_eq!((d.intensity, d.max, d.frequency, d.mode), (0.6, 0.7, 0.4, 2));
        let x = CrossfeedFilter::parse("0.6:0.2:0.3:0.7:0.8:0").unwrap();
        assert_eq!((x.strength, x.range, x.slope, x.level_in, x.level_out), (0.6, 0.2, 0.3, 0.7, 0.8));
    }

    #[test]
    fn option_ranges_rejected() {
        assert!(DeesserFilter::parse("i=2").is_err());
        assert!(DeesserFilter::parse("s=3").is_err());
        assert!(VirtualBassFilter::parse("cutoff=50").is_err());
        assert!(VirtualBassFilter::parse("strength=0.4").is_err());
        assert!(AGateFilter::parse("threshold=1.5").is_err());
        assert!(AGateFilter::parse("ratio=0.5").is_err());
        assert!(AGateFilter::parse("attack=0").is_err());
        assert!(AGateFilter::parse("knee=9").is_err());
        assert!(AGateFilter::parse("mode=2").is_err());
        assert!(AExciterFilter::parse("drive=20").is_err());
        assert!(AExciterFilter::parse("listen=maybe").is_err());
        assert!(CrossfeedFilter::parse("slope=0").is_err());
        assert!(CrossfeedFilter::parse("block_size=32769").is_err());
        assert!(CrossfeedFilter::parse("block_size=-1").is_err());
        // opt.c stores llrint(1.5) = 2 for an integer option.
        assert_eq!(CrossfeedFilter::parse("block_size=1.5").unwrap().block_size, 2);
        assert!(CrossfeedFilter::parse("bogus=1").is_err());
        assert!(CrossfeedFilter::parse("strength=0.2:0.5").is_err()); // shorthand after key
        assert!(CrossfeedFilter::parse("0.2:0.5:0.5:0.9:1:0:extra").is_err()); // too many
    }

    #[test]
    fn format_rejected() {
        let mut d = DeesserFilter::parse("").unwrap();
        let mut l = stereo_link(AV_SAMPLE_FMT_DBL);
        assert_eq!(d.configure(&l), Err(EINVAL));
        l.format = AV_SAMPLE_FMT_DBLP;
        assert!(d.configure(&l).is_ok());
        assert_eq!(d.filter_frame(&l, packed_frame(16, 2)).err(), Some(EINVAL));
        assert_eq!(d.filter_frame(&l, planar_frame(16, 2)).unwrap().nb_samples, 16);

        let mut x = CrossfeedFilter::parse("").unwrap();
        let mut l = stereo_link(AV_SAMPLE_FMT_DBL);
        l.channels = 6;
        assert_eq!(x.configure(&l), Err(EINVAL));
        l.channels = 2;
        assert!(x.configure(&l).is_ok());

        let mut v = VirtualBassFilter::parse("").unwrap();
        let mut l = stereo_link(AV_SAMPLE_FMT_DBLP);
        l.channels = 4;
        assert_eq!(v.configure(&l), Err(EINVAL));
        l.channels = 2;
        assert!(v.configure(&l).is_ok());
        assert_eq!(v.outputs()[0].channel_counts, vec![3]);

        let mut g = AGateFilter::parse("").unwrap();
        let l = stereo_link(AV_SAMPLE_FMT_DBL);
        assert!(g.configure(&l).is_ok());
        assert_eq!(g.filter_frame(&l, packed_frame(10, 2)).unwrap().nb_samples, 10);
    }

    #[test]
    fn crossfeed_block_queue_and_drain() {
        let mut x = CrossfeedFilter::parse("block_size=100").unwrap();
        let l = stereo_link(AV_SAMPLE_FMT_DBL);
        x.configure(&l).unwrap();
        let first = x.filter_frame(&l, packed_frame(500, 2)).unwrap();
        assert_eq!(first.nb_samples, 0);
        let rest = x.drain();
        assert_eq!(rest.len(), 5);
        let total: i32 = rest.iter().map(|f| f.nb_samples).sum();
        assert_eq!(total, 500);
    }

    #[test]
    fn crossfeed_direct_is_frame_stateful() {
        let mut x = CrossfeedFilter::parse("").unwrap();
        let l = stereo_link(AV_SAMPLE_FMT_DBL);
        x.configure(&l).unwrap();
        let out = x.filter_frame(&l, packed_frame(8, 2)).unwrap();
        assert_eq!(out.nb_samples, 8);
        assert_eq!(out.channels, 2);
    }
}
