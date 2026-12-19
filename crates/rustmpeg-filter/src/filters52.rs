//! Filter batch 52: split, interleave, concat, bench and cue (wave-160).
//!
//! Clean-room ports of `libavfilter/split.c` (`CONFIG_SPLIT_FILTER` /
//! `CONFIG_ASPLIT_FILTER`), `libavfilter/f_interleave.c`
//! (`CONFIG_INTERLEAVE_FILTER` / `CONFIG_AINTERLEAVE_FILTER`),
//! `libavfilter/avf_concat.c` (`CONFIG_CONCAT_FILTER`),
//! `libavfilter/f_bench.c` (`CONFIG_BENCH_FILTER` / `CONFIG_ABENCH_FILTER`)
//! and `libavfilter/f_cue.c` (`CONFIG_CUE_FILTER` / `CONFIG_ACUE_FILTER`)
//! against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `split`/`asplit`, `interleave`/
//! `ainterleave`, `concat`, `bench`/`abench` and `cue`/`acue`. All are
//! deterministic scalar C once `-cpuflags 0` disables SIMD and
//! `-filter_threads 1` forces a single job; none needs a GPU, an external
//! library, a neural-network backend or a codec. Every source was confirmed
//! at `https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/
//! libavfilter/<name>`.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `split`/`asplit`:
//!   - `outputs` (int, default 2, range 1..INT_MAX).
//!   - Positional: `outputs`.
//! * `interleave`/`ainterleave`:
//!   - `nb_inputs`/`n` (int, default 2, range 1..INT_MAX).
//!   - `duration` (int, default `longest`=0, range 0..2, unit `duration`):
//!     `longest`=0, `shortest`=1, `first`=2.
//!   - Positional: `nb_inputs duration`.
//! * `concat`:
//!   - `n` (int, default 2, range 1..INT_MAX).
//!   - `v` (int, default 1, range 0..INT_MAX).
//!   - `a` (int, default 0, range 0..INT_MAX).
//!   - `unsafe` (bool, default 0, range 0..1).
//!   - Positional: `n v a unsafe`.
//! * `bench`/`abench`:
//!   - `action` (int, default `start`=0, range 0..1, unit `action`):
//!     `start`=0, `stop`=1.
//!   - Positional: `action`.
//! * `cue`/`acue`:
//!   - `cue` (int64, default 0, range 0..INT64_MAX).
//!   - `preroll` (duration, default 0, range 0..INT64_MAX).
//!   - `buffer` (duration, default 0, range 0..INT64_MAX).
//!   - Positional: `cue preroll buffer`.
//!
//! # Accepted formats
//!
//! All five use the default pad lists (`ff_video_default_filterpad` /
//! `ff_audio_default_filterpad`): every video/audio format is accepted and
//! forwarded untouched. Only `concat` rewrites timestamps; no filter reads
//! pixel or sample data.
//!
//! # Port notes / limits
//!
//! * The crate's `FilterInstance` is a one-in/one-out push model, while the
//!   C filters are multi-pad. Each filter therefore additionally exposes the
//!   exact pad-level API ([`SplitFilter::push`], [`InterleaveFilter::push`] /
//!   [`InterleaveFilter::process`], [`ConcatFilter::push`] /
//!   [`ConcatFilter::eof_input`]): the `FilterInstance` impl is only the
//!   linear-graph projection and is documented per filter.
//! * `concat` is ported for the video streams (`v` outputs). The audio
//!   silence-generation path (`queue_silence`/`send_silence`, `a` > 0) needs
//!   `ff_get_audio_buffer`/`av_samples_set_silence` plumbing this crate does
//!   not have, so `a` > 0 is rejected with `AVERROR(ENOSYS)` (documented
//!   skip, like the fixed-point template paths elsewhere). `v=0` is accepted
//!   literally (no pads).
//! * `concat`'s output link time base is `AV_TIME_BASE_Q`, as in C.
//! * `interleave`'s `config_output` compares width/height/SAR; the crate's
//!   [`Link`] has no SAR field, so [`VideoParams`] carries it.
//! * `bench` and `cue` read `av_gettime()`. Their frame output is
//!   deterministic; the timing log values are not. [`BenchFilter::push_at`]
//!   and [`CueFilter::time_override`] inject the clock for tests; production
//!   paths use the wall clock exactly like C.
//! * `bench`'s `start_time` metadata key (`lavfi.bench.start_time`) is an
//!   `AVDictionary` integer string (`av_dict_set_int`), and `stop` parses it
//!   with `strtoll(value, NULL, 0)`.
//! * Runtime `process_command` updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time. `concat`'s `next` command is exposed as
//!   [`ConcatFilter::process_command`].
//! * The audio halves (`asplit`, `ainterleave`, `abench`, `acue`) share the
//!   same code upstream and here; only the pad media type differs.
//! * `split` clones frames with `av_frame_clone`; the util port allocates a
//!   buffer for buffer-less frames (real link frames always carry buffers),
//!   so a synthetic empty `AVFrame` clones as ENOMEM here.
//!
//! # Skipped template paths
//!
//! * `split.c`: the `FF_FILTER_FORWARD_WANTED_ANY` request scheduling is the
//!   graph framework, not filter logic; output/input status is modelled by
//!   the `out_eof`/`in_eof` booleans.
//! * `f_interleave.c`: the request/wanted scheduling at the end of
//!   `activate()`; the audio `config_output` is empty upstream; the output
//!   frame rate `{1,0}` is recorded but unused by frame processing.
//! * `avf_concat.c`: the audio streams (`queue_silence`/`send_silence`),
//!   `query_formats` (this crate's default pads accept every format) and
//!   forwarding a downstream EOF status back to the inputs.
//! * `f_bench.c`: nothing beyond the graph's metadata-only flag.
//! * `f_cue.c`: `is_disabled` timeline handling; the sleep loop is ported
//!   literally but wall-clock waits are not part of any deterministic
//!   oracle.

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
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::missing_panics_doc,
    clippy::verbose_bit_mask,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::identity_op,
    clippy::eq_op,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::neg_multiply,
    clippy::reversed_empty_ranges,
    clippy::unnecessary_literal_bound
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::{
    av_dict_get, av_dict_set, av_dict_set_int, av_frame_clone, av_parse_time, av_rescale,
    av_rescale_q, AVFrame, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AV_NOPTS_VALUE,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const EAGAIN: i32 = -11;
const ENOSYS: i32 = -38;

/// `AV_TIME_BASE_Q` (1/1000000).
const AV_TIME_BASE_Q: AVRational = AVRational {
    num: 1,
    den: 1_000_000,
};

// ------------------------------------------------------------------ media

/// Pad media type of the C filter variant being ported.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MediaKind {
    Video,
    Audio,
}

impl MediaKind {
    fn media_type(self) -> i32 {
        match self {
            Self::Video => MEDIA_VIDEO,
            Self::Audio => MEDIA_AUDIO,
        }
    }
}

/// The video link fields `config_output` compares upstream: width, height,
/// sample aspect ratio and (concat only) frame rate. The crate's [`Link`]
/// carries w/h but not SAR or frame rate, so they are passed alongside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoParams {
    pub w: i32,
    pub h: i32,
    pub sar: AVRational,
    pub frame_rate: AVRational,
}

impl Default for VideoParams {
    fn default() -> Self {
        Self {
            w: 0,
            h: 0,
            sar: AVRational { num: 0, den: 1 },
            frame_rate: AVRational { num: 0, den: 1 },
        }
    }
}

impl VideoParams {
    #[must_use]
    pub fn new(w: i32, h: i32, sar: AVRational) -> Self {
        Self {
            w,
            h,
            sar,
            frame_rate: AVRational { num: 25, den: 1 },
        }
    }
}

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

/// `AV_OPT_TYPE_INT` value parsing: the C parses a double and stores
/// `llrint(value)` after checking the range against the double.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_INT64` value parsing (same double round-trip as INT).
fn parse_i64_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min as f64 || v > max as f64 {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_BOOL`: `opt.c` accepts the exact strings "true"/"false"
/// before falling back to the numeric 0/1 parse.
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    match t.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Ok(parse_int_opt(&t, 0.0, 1.0)? != 0),
    }
}

/// `AV_OPT_TYPE_DURATION`: `av_parse_time(value, duration = 1)` microseconds,
/// then the AVOption range check (`opt.c` returns ERANGE; this crate maps
/// option range failures to EINVAL, as `parse_int_opt` does).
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

/// `av_gettime()`: microseconds since the epoch.
fn av_gettime() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as i64)
}

/// C `snprintf("%f")`: six decimals, `nan`/`inf` lower-case.
fn fmt_f(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{v:.6}")
    }
}

/// C `strtoll(s, NULL, 0)`: leading whitespace, optional sign, `0x` hex /
/// leading-`0` octal / decimal, saturating on overflow like glibc.
fn strtoll_base0(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] == b' ' || (b[i] as char).is_ascii_whitespace()) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut base = 10u32;
    if i < b.len() && b[i] == b'0' {
        if i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
            base = 16;
            i += 2;
        } else {
            base = 8;
        }
    }
    let mut val: i128 = 0;
    let mut any = false;
    while i < b.len() {
        let Some(d) = (b[i] as char).to_digit(36) else {
            break;
        };
        if d >= base {
            break;
        }
        any = true;
        val = val
            .saturating_mul(i128::from(base))
            .saturating_add(i128::from(d));
        i += 1;
    }
    if !any {
        return 0;
    }
    let v = if neg { -val } else { val };
    v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

// ================================================================== split
//
// Port of `split.c`: one input, N outputs, each a clone of the input frame.

/// `split` (video) / `asplit` (audio).
pub struct SplitFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Which C filter variant this instance is.
    pub media: MediaKind,
    name: &'static str,
    /// `outputs` option.
    pub nb_outputs: i32,
    /// `ff_outlink_get_status()` per output: `true` once the output ended.
    pub out_eof: Vec<bool>,
    /// `true` once every output ended and the C sets the input status.
    pub in_eof: bool,
    /// Clones routed to outputs 1.. by the linear-graph [`FilterInstance`]
    /// projection of `filter_frame` (see [`Self::push`]).
    pub extra: VecDeque<(usize, AVFrame)>,
}

impl SplitFilter {
    fn parse_kind(media: MediaKind, name: &'static str, args: &str) -> Result<Box<Self>, i32> {
        let mut nb_outputs = 2i32;
        walk_opts(args, &["outputs"], |k, v| {
            match k {
                "outputs" => {
                    nb_outputs = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let mt = media.media_type();
        let out_pads = (0..nb_outputs as usize)
            .map(|i| FilterPad::new(&format!("output{i}"), mt))
            .collect();
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", mt)],
            out_pads,
            media,
            name,
            nb_outputs,
            out_eof: vec![false; nb_outputs as usize],
            in_eof: false,
            extra: VecDeque::new(),
        }))
    }

    /// Parse `split` arguments (video pads).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Video, "split", args)
    }

    /// Parse `asplit` arguments (audio pads).
    pub fn parse_audio(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Audio, "asplit", args)
    }

    /// `activate()` for one consumed input frame: clone to every output
    /// whose status is still zero, in output order. The C frees the input
    /// afterwards; the Rust input is dropped by the caller.
    pub fn push(&mut self, frame: AVFrame) -> Result<Vec<(usize, AVFrame)>, i32> {
        let mut out = Vec::new();
        for i in 0..self.nb_outputs as usize {
            if self.out_eof.get(i).copied().unwrap_or(true) {
                continue;
            }
            match av_frame_clone(&frame) {
                Some(clone) => out.push((i, clone)),
                None => return Err(ENOMEM),
            }
        }
        Ok(out)
    }

    /// Set one output's status (the C `ff_outlink_set_status`/EOF path).
    /// When every output ended, the C sets the input status too.
    pub fn set_output_eof(&mut self, i: usize) {
        if let Some(e) = self.out_eof.get_mut(i) {
            *e = true;
        }
        if self.all_outputs_eof() {
            self.in_eof = true;
        }
    }

    /// `ff_outlink_get_status(outputs[i]) != 0` for all outputs.
    #[must_use]
    pub fn all_outputs_eof(&self) -> bool {
        self.out_eof.iter().all(|e| *e)
    }
}

impl FilterInstance for SplitFilter {
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut emitted = self.push(frame)?;
        self.extra.extend(emitted.drain(1..));
        emitted.pop().map(|(_, f)| f).ok_or(EAGAIN)
    }
}

// ============================================================= interleave
//
// Port of `f_interleave.c`: N inputs, one output; frames are emitted in
// increasing pts order (ties go to the lowest input index).

/// `duration` unit constants.
pub const DURATION_LONGEST: i32 = 0;
pub const DURATION_SHORTEST: i32 = 1;
pub const DURATION_FIRST: i32 = 2;

/// One `activate()` step of [`InterleaveFilter::process`].
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum InterleaveOut {
    Frame(AVFrame),
    Eof,
    NeedInput,
}

/// `interleave` (video) / `ainterleave` (audio).
pub struct InterleaveFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Which C filter variant this instance is.
    pub media: MediaKind,
    name: &'static str,
    /// `nb_inputs`/`n` option.
    pub nb_inputs: i32,
    /// `duration` option.
    pub duration_mode: i32,
    /// `s->pts`: the last output pts.
    pub pts: i64,
    /// Per-input link time bases (the C `ctx->inputs[i]->time_base`).
    pub in_time_bases: Vec<AVRational>,
    /// One queue per input (the C input link frame queues).
    pub queues: Vec<VecDeque<AVFrame>>,
    /// Input status: `true` once the input signalled EOF.
    pub eof: Vec<bool>,
    /// Output status: `true` once the filter set EOF on its output.
    pub out_eof: bool,
    /// Output link parameters set by `config_output` (video).
    pub out_w: i32,
    pub out_h: i32,
    pub out_sar: AVRational,
    pub out_frame_rate: AVRational,
    pub out_tb: AVRational,
    /// Verbose/warning log lines (`av_log` text).
    pub logs: Vec<String>,
}

impl InterleaveFilter {
    fn parse_kind(media: MediaKind, name: &'static str, args: &str) -> Result<Box<Self>, i32> {
        let mut nb_inputs = 2i32;
        let mut duration_mode = DURATION_LONGEST;
        walk_opts(args, &["nb_inputs", "duration"], |k, v| {
            match k {
                "nb_inputs" | "n" => {
                    nb_inputs = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32;
                }
                "duration" => {
                    duration_mode = parse_int_named(
                        v,
                        &[
                            ("longest", i64::from(DURATION_LONGEST)),
                            ("shortest", i64::from(DURATION_SHORTEST)),
                            ("first", i64::from(DURATION_FIRST)),
                        ],
                        0.0,
                        2.0,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let mt = media.media_type();
        let in_pads = (0..nb_inputs as usize)
            .map(|i| FilterPad::new(&format!("input{i}"), mt))
            .collect();
        Ok(Box::new(Self {
            in_pads,
            out_pads: vec![FilterPad::new("default", mt)],
            media,
            name,
            nb_inputs,
            duration_mode,
            pts: 0,
            in_time_bases: vec![AVRational { num: 1, den: 25 }; nb_inputs as usize],
            queues: vec![VecDeque::new(); nb_inputs as usize],
            eof: vec![false; nb_inputs as usize],
            out_eof: false,
            out_w: 0,
            out_h: 0,
            out_sar: AVRational { num: 0, den: 1 },
            out_frame_rate: AVRational { num: 0, den: 1 },
            out_tb: AVRational { num: 0, den: 1 },
            logs: Vec::new(),
        }))
    }

    /// Parse `interleave` arguments (video pads).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Video, "interleave", args)
    }

    /// Parse `ainterleave` arguments (audio pads).
    pub fn parse_audio(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Audio, "ainterleave", args)
    }

    /// `config_output()`: for video, every input must agree on size and SAR
    /// with input 0 (the output takes input 0's parameters). The output time
    /// base is `AV_TIME_BASE_Q`.
    pub fn config_output(&mut self, inputs: &[VideoParams]) -> Result<(), i32> {
        if self.media == MediaKind::Video {
            let first = inputs.first().copied().unwrap_or_default();
            self.out_tb = AV_TIME_BASE_Q;
            self.out_w = first.w;
            self.out_h = first.h;
            self.out_sar = first.sar;
            self.out_frame_rate = AVRational { num: 1, den: 0 };
            for (i, p) in inputs.iter().enumerate().skip(1) {
                if first.w != p.w || first.h != p.h || first.sar != p.sar {
                    self.logs.push(format!(
                        "Parameters for input link input{i} (size {}x{}, SAR {}:{}) do not match the corresponding output link parameters ({}x{}, SAR {}:{})",
                        p.w,
                        p.h,
                        p.sar.num,
                        p.sar.den,
                        first.w,
                        first.h,
                        first.sar.num,
                        first.sar.den
                    ));
                    return Err(EINVAL);
                }
            }
        }
        Ok(())
    }

    /// Queue one frame on input `idx` (the C input link queue).
    pub fn push(&mut self, idx: usize, frame: AVFrame) -> Result<(), i32> {
        let q = self.queues.get_mut(idx).ok_or(EINVAL)?;
        q.push_back(frame);
        Ok(())
    }

    /// Signal input EOF (the C `ff_inlink_acknowledge_status` result; kept
    /// set, which reaches the same duration decisions as C's one-shot
    /// acknowledge followed by the output being marked EOF).
    pub fn eof_input(&mut self, idx: usize) -> Result<(), i32> {
        let e = self.eof.get_mut(idx).ok_or(EINVAL)?;
        *e = true;
        Ok(())
    }

    /// One `activate()` iteration. `NeedInput` = `FFERROR_NOT_READY`:
    /// queue more frames or signal EOF.
    pub fn process(&mut self) -> Result<InterleaveOut, i32> {
        if self.out_eof {
            return Ok(InterleaveOut::Eof);
        }
        let n = self.nb_inputs as usize;
        let mut nb_eofs = 0usize;
        let mut first_eof = false;
        for i in 0..n {
            // The C acknowledges status only when the input queue is empty.
            let is_eof = self.eof.get(i).copied().unwrap_or(false)
                && self.queues.get(i).is_none_or(VecDeque::is_empty);
            if is_eof {
                nb_eofs += 1;
            }
            if i == 0 {
                first_eof = is_eof;
            }
        }
        if (nb_eofs > 0 && self.duration_mode == DURATION_SHORTEST)
            || (nb_eofs == n && self.duration_mode == DURATION_LONGEST)
            || (first_eof && self.duration_mode == DURATION_FIRST)
        {
            self.out_eof = true;
            return Ok(InterleaveOut::Eof);
        }

        let nb_inputs_with_frames = self.queues.iter().take(n).filter(|q| !q.is_empty()).count();
        if nb_inputs_with_frames >= n.saturating_sub(nb_eofs) {
            let mut pts = i64::MAX;
            let mut input_idx: Option<usize> = None;
            for i in 0..n {
                let Some(q) = self.queues.get(i) else {
                    continue;
                };
                let Some(front) = q.front() else { continue };
                if front.pts == AV_NOPTS_VALUE {
                    self.logs.push(
                        "NOPTS value for input frame cannot be accepted, frame discarded"
                            .to_string(),
                    );
                    if let Some(q) = self.queues.get_mut(i) {
                        q.pop_front();
                    }
                    return Err(AVERROR_INVALIDDATA);
                }
                let tb = self
                    .in_time_bases
                    .get(i)
                    .copied()
                    .unwrap_or(AVRational { num: 1, den: 1 });
                let q_pts = av_rescale_q(front.pts, tb, AV_TIME_BASE_Q);
                if q_pts < pts {
                    pts = q_pts;
                    input_idx = Some(i);
                }
            }
            if let Some(i) = input_idx {
                let mut frame = self
                    .queues
                    .get_mut(i)
                    .and_then(VecDeque::pop_front)
                    .expect("selected input has a queued frame");
                frame.pts = pts;
                self.pts = pts;
                return Ok(InterleaveOut::Frame(frame));
            }
        }
        Ok(InterleaveOut::NeedInput)
    }
}

impl FilterInstance for InterleaveFilter {
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Linear-graph projection: only input 0 is fed; multi-input runs use
        // `push` + `process`.
        self.push(0, frame)?;
        match self.process()? {
            InterleaveOut::Frame(f) => Ok(f),
            InterleaveOut::Eof => Err(AVERROR_EOF),
            InterleaveOut::NeedInput => Err(EAGAIN),
        }
    }
}

// ================================================================= concat
//
// Port of the video path of `avf_concat.c`: N segments of V streams are
// concatenated, timestamps rescaled to AV_TIME_BASE_Q and shifted by the
// running segment delta.

/// Per-input state (`struct concat_in`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ConcatIn {
    pub pts: i64,
    pub nb_frames: i64,
    pub eof: bool,
}

/// `concat`: concatenate segments of video streams.
pub struct ConcatFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `n` option.
    pub nb_segments: u32,
    /// `v` option.
    pub nb_video_streams: u32,
    /// `a` option (always 0 here: the audio path is rejected at parse).
    pub nb_audio_streams: u32,
    /// `unsafe` option.
    pub unsafe_: bool,
    /// `cur_idx`: index of the first input of the current segment.
    pub cur_idx: usize,
    /// `delta_ts`: timestamp added to produce output timestamps.
    pub delta_ts: i64,
    /// `nb_in_active`: active inputs in the current segment.
    pub nb_in_active: u32,
    /// `cat->in[]`.
    pub in_state: Vec<ConcatIn>,
    /// Output link time base (always `AV_TIME_BASE_Q`).
    pub out_tb: AVRational,
    /// Output link parameters set by `config_output`, per output stream.
    pub out_params: Vec<VideoParams>,
    /// `av_log` text of the verbose paths.
    pub logs: Vec<String>,
}

impl ConcatFilter {
    /// Parse `concat` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut nb_segments = 2i64;
        let mut nb_video = 1i64;
        let mut nb_audio = 0i64;
        let mut unsafe_ = false;
        walk_opts(args, &["n", "v", "a", "unsafe"], |k, v| {
            match k {
                "n" => nb_segments = parse_int_opt(v, 1.0, f64::from(i32::MAX))?,
                "v" => nb_video = parse_int_opt(v, 0.0, f64::from(i32::MAX))?,
                "a" => nb_audio = parse_int_opt(v, 0.0, f64::from(i32::MAX))?,
                "unsafe" => unsafe_ = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if nb_audio != 0 {
            // The audio path needs silence generation buffers this crate
            // does not provide (documented skip of the template path).
            return Err(ENOSYS);
        }
        let nb_segments = nb_segments as u32;
        let nb_video = nb_video as u32;
        let mut in_pads = Vec::new();
        for seg in 0..nb_segments {
            for s in 0..nb_video as usize {
                in_pads.push(FilterPad::new(&format!("in{seg}:v{s}"), MEDIA_VIDEO));
            }
        }
        let out_pads = (0..nb_video as usize)
            .map(|s| FilterPad::new(&format!("out:v{s}"), MEDIA_VIDEO))
            .collect();
        let nb_inputs = in_pads.len();
        Ok(Box::new(Self {
            in_pads,
            out_pads,
            nb_segments,
            nb_video_streams: nb_video,
            nb_audio_streams: 0,
            unsafe_,
            cur_idx: 0,
            delta_ts: 0,
            nb_in_active: nb_video,
            in_state: vec![ConcatIn::default(); nb_inputs],
            out_tb: AV_TIME_BASE_Q,
            out_params: vec![VideoParams::default(); nb_video as usize],
            logs: Vec::new(),
        }))
    }

    /// Number of output pads (`nb_streams[VIDEO] + nb_streams[AUDIO]`).
    #[must_use]
    pub fn nb_outputs(&self) -> usize {
        self.nb_video_streams as usize + self.nb_audio_streams as usize
    }

    /// Number of input pads (`nb_segments * nb_outputs`).
    #[must_use]
    pub fn nb_inputs(&self) -> usize {
        self.in_state.len()
    }

    /// `config_output()` for one output stream: takes the first segment's
    /// parameters, warns on differing frame rates (VFR output) and checks
    /// size/SAR across segments unless `unsafe`.
    pub fn config_output(&mut self, out_no: usize, params: &[VideoParams]) -> Result<(), i32> {
        let nout = self.nb_outputs();
        if nout == 0 || out_no >= nout {
            return Err(EINVAL);
        }
        let mut out = params.get(out_no).copied().unwrap_or_default();
        for seg in 1..self.nb_segments as usize {
            let Some(p) = params.get(out_no + seg * nout) else {
                continue;
            };
            if out.frame_rate != p.frame_rate {
                self.logs.push(
                    "Video inputs have different frame rates, output will be VFR".to_string(),
                );
                out.frame_rate = AVRational { num: 1, den: 0 };
                break;
            }
        }
        for seg in 1..self.nb_segments as usize {
            let Some(p) = params.get(out_no + seg * nout) else {
                continue;
            };
            if out.sar.num == 0 {
                out.sar = p.sar;
            }
            if out.w != p.w
                || out.h != p.h
                || (out.sar.num != p.sar.num && p.sar.num != 0)
                || out.sar.den != p.sar.den
            {
                self.logs.push(format!(
                    "Input link in{seg}:v{out_no} parameters (size {}x{}, SAR {}:{}) do not match the corresponding output link out:v{out_no} parameters ({}x{}, SAR {}:{})",
                    p.w, p.h, p.sar.num, p.sar.den, out.w, out.h, out.sar.num, out.sar.den
                ));
                if !self.unsafe_ {
                    return Err(EINVAL);
                }
            }
        }
        if let Some(slot) = self.out_params.get_mut(out_no) {
            *slot = out;
        }
        Ok(())
    }

    /// `push_frame()`: rescale pts/duration to the output time base, track
    /// the running input pts (mean-duration extrapolation for video) and add
    /// the segment delta. Returns the output pad index and the frame.
    pub fn push(
        &mut self,
        in_no: usize,
        mut frame: AVFrame,
        in_tb: AVRational,
    ) -> Result<Option<(usize, AVFrame)>, i32> {
        let nout = self.nb_outputs();
        if nout == 0 || in_no >= self.in_state.len() {
            return Err(EINVAL);
        }
        let out_no = in_no % nout;
        frame.pts = av_rescale_q(frame.pts, in_tb, self.out_tb);
        frame.duration = av_rescale_q(frame.duration, in_tb, self.out_tb);
        let st = &mut self.in_state[in_no];
        st.pts = frame.pts;
        st.nb_frames += 1;
        // add duration to input PTS: video uses the mean duration
        if st.nb_frames >= 2 {
            st.pts = av_rescale(st.pts, st.nb_frames, st.nb_frames - 1);
        }
        frame.pts = frame.pts.wrapping_add(self.delta_ts);
        Ok(Some((out_no, frame)))
    }

    /// `close_input()` + the status-forwarding branch of `activate()`.
    /// Returns the `(output pad, eof pts)` statuses the C would set on the
    /// output links, and flushes the segment when its last input closed.
    pub fn eof_input(
        &mut self,
        in_no: usize,
        pts: i64,
        in_tb: AVRational,
    ) -> Result<Vec<(usize, i64)>, i32> {
        let nout = self.nb_outputs();
        if in_no >= self.in_state.len() {
            return Err(EINVAL);
        }
        let mut statuses = Vec::new();
        if !self.in_state[in_no].eof {
            self.in_state[in_no].eof = true;
            self.nb_in_active = self.nb_in_active.saturating_sub(1);
            let seg = in_no / nout.max(1);
            let stream = in_no % nout.max(1);
            self.logs.push(format!(
                "EOF on in{seg}:v{stream}, {} streams left in segment.",
                self.nb_in_active
            ));
        }
        if self.cur_idx < self.in_state.len()
            && self.cur_idx + nout >= self.in_state.len()
            && in_no >= self.cur_idx
            && in_no < self.cur_idx + nout
        {
            let out_no = in_no - self.cur_idx;
            let eof_pts = self
                .delta_ts
                .wrapping_add(av_rescale_q(pts, in_tb, self.out_tb));
            statuses.push((out_no, eof_pts));
        }
        if self.nb_in_active == 0 {
            self.flush_segment();
        }
        Ok(statuses)
    }

    /// `flush_segment()`: advance the segment delta by the largest input pts
    /// of the finished segment.
    pub fn flush_segment(&mut self) {
        let nout = self.nb_outputs();
        if nout == 0 {
            return;
        }
        let base = self.cur_idx;
        let mut pts = if base < self.in_state.len() {
            self.in_state[base].pts
        } else {
            0
        };
        for i in base + 1..(base + nout).min(self.in_state.len()) {
            pts = pts.max(self.in_state[i].pts);
        }
        self.delta_ts = self.delta_ts.wrapping_add(pts);
        self.cur_idx += nout;
        self.nb_in_active = nout as u32;
        self.logs
            .push(format!("Segment finished at pts={}", self.delta_ts));
    }

    /// `process_command("next")`.
    pub fn process_command(&mut self, cmd: &str) -> Result<(), i32> {
        if cmd == "next" {
            self.logs.push("Command received: next".to_string());
            if self.cur_idx + self.nb_outputs() >= self.in_state.len() {
                self.logs.push("There is no next segment".to_string());
                return Err(EINVAL);
            }
            self.flush_segment();
            return Ok(());
        }
        Err(ENOSYS)
    }
}

impl FilterInstance for ConcatFilter {
    fn name(&self) -> &str {
        "concat"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Linear projection: feeds input 0 only (works for one segment and
        // for the first segment of a multi-segment graph).
        self.push(0, frame, link.time_base)?
            .map(|(_, f)| f)
            .ok_or(EAGAIN)
    }
}

// ================================================================== bench
//
// Port of `f_bench.c`: measure the time a frame takes to traverse a graph
// segment, carried in frame metadata.

/// `bench` action constants.
pub const BENCH_ACTION_START: i32 = 0;
pub const BENCH_ACTION_STOP: i32 = 1;

/// `START_TIME_KEY` of `f_bench.c`.
pub const BENCH_START_TIME_KEY: &str = "lavfi.bench.start_time";

/// `bench` (video) / `abench` (audio).
pub struct BenchFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Which C filter variant this instance is.
    pub media: MediaKind,
    name: &'static str,
    /// `action` option.
    pub action: i32,
    pub max: i64,
    pub min: i64,
    pub sum: i64,
    pub n: i32,
    /// `av_log(AV_LOG_INFO, "t:%f avg:%f max:%f min:%f")` lines.
    pub logs: Vec<String>,
}

impl BenchFilter {
    fn parse_kind(media: MediaKind, name: &'static str, args: &str) -> Result<Box<Self>, i32> {
        let mut action = BENCH_ACTION_START;
        walk_opts(args, &["action"], |k, v| {
            match k {
                "action" => {
                    action = parse_int_named(
                        v,
                        &[
                            ("start", i64::from(BENCH_ACTION_START)),
                            ("stop", i64::from(BENCH_ACTION_STOP)),
                        ],
                        0.0,
                        1.0,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let mt = media.media_type();
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", mt)],
            out_pads: vec![FilterPad::new("default", mt)],
            media,
            name,
            action,
            max: i64::MIN,
            min: i64::MAX,
            sum: 0,
            n: 0,
            logs: Vec::new(),
        }))
    }

    /// Parse `bench` arguments (video pads).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Video, "bench", args)
    }

    /// Parse `abench` arguments (audio pads).
    pub fn parse_audio(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Audio, "abench", args)
    }

    /// `filter_frame()` with an injected `av_gettime()` value.
    pub fn push_at(&mut self, mut frame: AVFrame, t: i64) -> AVFrame {
        if t < 0 {
            return frame;
        }
        if self.action == BENCH_ACTION_START {
            av_dict_set_int(&mut frame.metadata, Some(BENCH_START_TIME_KEY), t, 0);
        } else if self.action == BENCH_ACTION_STOP {
            let start = av_dict_get(frame.metadata.as_ref(), BENCH_START_TIME_KEY, None, 0)
                .and_then(|e| e.value.clone())
                .map(|v| strtoll_base0(&v));
            if let Some(start) = start {
                let diff = t - start;
                self.sum = self.sum.wrapping_add(diff);
                self.n += 1;
                self.min = self.min.min(diff);
                self.max = self.max.max(diff);
                let t2f = |v: i64| v as f64 / 1_000_000.0;
                self.logs.push(format!(
                    "t:{} avg:{} max:{} min:{}",
                    fmt_f(t2f(diff)),
                    fmt_f(t2f(self.sum / i64::from(self.n))),
                    fmt_f(t2f(self.max)),
                    fmt_f(t2f(self.min))
                ));
            }
            av_dict_set(&mut frame.metadata, Some(BENCH_START_TIME_KEY), None, 0);
        }
        frame
    }
}

impl FilterInstance for BenchFilter {
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        Ok(self.push_at(frame, av_gettime()))
    }
}

// ==================================================================== cue
//
// Port of `f_cue.c`: hold the first frame until a wall-clock cue, with
// preroll/buffer windows.

/// `cue` (video) / `acue` (audio).
pub struct CueFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Which C filter variant this instance is.
    pub media: MediaKind,
    name: &'static str,
    pub first_pts: i64,
    /// `cue` option (unix timestamp, microseconds).
    pub cue: i64,
    /// `preroll` option (microseconds).
    pub preroll: i64,
    /// `buffer` option (microseconds).
    pub buffer: i64,
    /// The C `s->status` state machine position.
    pub status: i32,
    /// Frames queued on the input link.
    pub queue: VecDeque<AVFrame>,
    /// Input link time base (used to rescale frame pts to microseconds).
    pub in_tb: AVRational,
    /// Test seam: when set, used instead of `av_gettime()`.
    pub time_override: Option<i64>,
}

impl CueFilter {
    fn parse_kind(media: MediaKind, name: &'static str, args: &str) -> Result<Box<Self>, i32> {
        let mut cue = 0i64;
        let mut preroll = 0i64;
        let mut buffer = 0i64;
        walk_opts(args, &["cue", "preroll", "buffer"], |k, v| {
            match k {
                "cue" => cue = parse_i64_opt(v, 0, i64::MAX)?,
                "preroll" => preroll = parse_duration_opt(v, 0, i64::MAX)?,
                "buffer" => buffer = parse_duration_opt(v, 0, i64::MAX)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let mt = media.media_type();
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", mt)],
            out_pads: vec![FilterPad::new("default", mt)],
            media,
            name,
            first_pts: 0,
            cue,
            preroll,
            buffer,
            status: 0,
            queue: VecDeque::new(),
            in_tb: AVRational { num: 1, den: 25 },
            time_override: None,
        }))
    }

    /// Parse `cue` arguments (video pads).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Video, "cue", args)
    }

    /// Parse `acue` arguments (audio pads).
    pub fn parse_audio(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(MediaKind::Audio, "acue", args)
    }

    fn now(&self) -> i64 {
        self.time_override.unwrap_or_else(av_gettime)
    }

    /// Queue one frame on the input link.
    pub fn push(&mut self, frame: AVFrame) {
        self.queue.push_back(frame);
    }

    /// One `activate()` iteration: the `status` state machine of the C
    /// `activate()`. Returns the frame the C would forward, if any.
    pub fn process(&mut self) -> Result<Option<AVFrame>, i32> {
        if let Some(front) = self.queue.front() {
            let pts = av_rescale_q(front.pts, self.in_tb, AV_TIME_BASE_Q);
            if self.status == 0 {
                self.first_pts = pts;
                self.status += 1;
            }
            if self.status == 1 {
                if pts.wrapping_sub(self.first_pts) < self.preroll {
                    return Ok(self.queue.pop_front());
                }
                self.first_pts = pts;
                self.status += 1;
            }
            if self.status == 2 {
                let last = self.queue.back().expect("queue is non-empty");
                let last_pts = av_rescale_q(last.pts, self.in_tb, AV_TIME_BASE_Q);
                if !(last_pts.wrapping_sub(self.first_pts) < self.buffer
                    && self.now().wrapping_sub(self.cue) < 0)
                {
                    self.status += 1;
                }
            }
            if self.status == 3 {
                let mut diff = self.now().wrapping_sub(self.cue);
                while diff < 0 {
                    let us = (-diff / 2).clamp(100, 1_000_000);
                    std::thread::sleep(std::time::Duration::from_micros(us as u64));
                    diff = self.now().wrapping_sub(self.cue);
                }
                self.status += 1;
            }
            if self.status == 4 {
                return Ok(self.queue.pop_front());
            }
        }
        Ok(None)
    }
}

impl FilterInstance for CueFilter {
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.in_tb = link.time_base;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.push(frame);
        self.process()?.ok_or(EAGAIN)
    }
}

// ================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strtoll_matches_c() {
        assert_eq!(strtoll_base0("42"), 42);
        assert_eq!(strtoll_base0("  42x"), 42);
        assert_eq!(strtoll_base0("0x10"), 16);
        assert_eq!(strtoll_base0("010"), 8);
        assert_eq!(strtoll_base0("-7"), -7);
        assert_eq!(strtoll_base0("+7"), 7);
        assert_eq!(strtoll_base0(""), 0);
        assert_eq!(strtoll_base0("abc"), 0);
        assert_eq!(strtoll_base0("9223372036854775808"), i64::MAX);
        assert_eq!(strtoll_base0("-9223372036854775809"), i64::MIN);
    }

    #[test]
    fn fmt_f_matches_printf() {
        assert_eq!(fmt_f(0.0), "0.000000");
        assert_eq!(fmt_f(-0.0), "-0.000000");
        assert_eq!(fmt_f(1.5), "1.500000");
        assert_eq!(fmt_f(f64::NAN), "nan");
        assert_eq!(fmt_f(f64::INFINITY), "inf");
        assert_eq!(fmt_f(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn split_options_and_pads() {
        let f = SplitFilter::parse("").unwrap();
        assert_eq!(f.nb_outputs, 2);
        assert_eq!(f.outputs().len(), 2);
        assert_eq!(f.outputs()[0].name, "output0");
        assert_eq!(f.outputs()[1].name, "output1");
        assert_eq!(f.inputs()[0].media_type, MEDIA_VIDEO);

        let f = SplitFilter::parse("3").unwrap();
        assert_eq!(f.nb_outputs, 3);

        let f = SplitFilter::parse_audio("outputs=4").unwrap();
        assert_eq!(f.name(), "asplit");
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);
        assert_eq!(f.outputs().len(), 4);

        assert!(SplitFilter::parse("0").is_err());
        assert!(SplitFilter::parse("bogus=1").is_err());
    }

    fn mk_alloc_frame(pts: i64) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = 16;
        f.height = 16;
        f.format = 0; // AV_PIX_FMT_YUV420P
        assert_eq!(rustmpeg_util::av_frame_get_buffer(&mut f, 0), 0);
        f.pts = pts;
        f
    }

    #[test]
    fn split_pushes_clones() {
        let mut f = SplitFilter::parse("3").unwrap();
        let out = f.push(mk_alloc_frame(7)).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(
            out.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert!(out.iter().all(|(_, f)| f.pts == 7));

        f.set_output_eof(1);
        let out = f.push(mk_alloc_frame(0)).unwrap();
        assert_eq!(out.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 2]);
        f.set_output_eof(0);
        f.set_output_eof(2);
        assert!(f.all_outputs_eof());
        assert_eq!(f.push(mk_alloc_frame(0)).unwrap().len(), 0);
    }

    #[test]
    fn interleave_options() {
        let f = InterleaveFilter::parse("").unwrap();
        assert_eq!(f.nb_inputs, 2);
        assert_eq!(f.inputs().len(), 2);
        assert_eq!(f.duration_mode, DURATION_LONGEST);
        assert_eq!(f.outputs()[0].media_type, MEDIA_VIDEO);

        let f = InterleaveFilter::parse("n=3:duration=shortest").unwrap();
        assert_eq!(f.nb_inputs, 3);
        assert_eq!(f.duration_mode, DURATION_SHORTEST);
        assert_eq!(f.inputs().len(), 3);

        let f = InterleaveFilter::parse_audio("2:first").unwrap();
        assert_eq!(f.name(), "ainterleave");
        assert_eq!(f.duration_mode, DURATION_FIRST);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);

        assert!(InterleaveFilter::parse("0").is_err());
        assert!(InterleaveFilter::parse("duration=3").is_err());
        assert!(InterleaveFilter::parse("bogus=1").is_err());
    }

    fn mk_frame(pts: i64) -> AVFrame {
        let mut f = AVFrame::new();
        f.pts = pts;
        f.duration = 1;
        f
    }

    #[test]
    fn interleave_orders_by_pts() {
        let mut f = InterleaveFilter::parse("n=2").unwrap();
        f.in_time_bases = vec![AVRational { num: 1, den: 5 }; 2];
        f.push(0, mk_frame(0)).unwrap();
        f.push(0, mk_frame(1)).unwrap();
        f.push(1, mk_frame(0)).unwrap();
        f.push(1, mk_frame(1)).unwrap();
        // The last queued frame is held until input 0's EOF is acknowledged
        // (`nb_inputs_with_frames >= nb_inputs - nb_eofs`).
        f.eof_input(0).unwrap();
        let mut order = Vec::new();
        loop {
            match f.process().unwrap() {
                InterleaveOut::Frame(fr) => order.push(fr.pts),
                InterleaveOut::NeedInput => break,
                InterleaveOut::Eof => unreachable!(),
            }
        }
        assert_eq!(order, vec![0, 0, 200000, 200000]);
        assert_eq!(f.pts, 200000);
        f.eof_input(1).unwrap();
        assert!(matches!(f.process().unwrap(), InterleaveOut::Eof));
    }

    #[test]
    fn interleave_duration_modes() {
        // shortest: stops once input 1 is drained + EOF.
        let mut f = InterleaveFilter::parse("n=2:duration=shortest").unwrap();
        f.in_time_bases = vec![AVRational { num: 1, den: 5 }; 2];
        f.push(0, mk_frame(0)).unwrap();
        f.push(1, mk_frame(0)).unwrap();
        f.push(0, mk_frame(1)).unwrap();
        f.eof_input(1).unwrap();
        let mut n = 0;
        loop {
            match f.process().unwrap() {
                InterleaveOut::Frame(_) => n += 1,
                InterleaveOut::NeedInput => break,
                InterleaveOut::Eof => break,
            }
        }
        assert_eq!(n, 2);
        assert!(f.out_eof);
        assert!(matches!(f.process().unwrap(), InterleaveOut::Eof));
    }

    #[test]
    fn interleave_nopts_discarded() {
        let mut f = InterleaveFilter::parse("n=2").unwrap();
        f.push(0, mk_frame(AV_NOPTS_VALUE)).unwrap();
        f.push(1, mk_frame(0)).unwrap();
        assert_eq!(f.process().unwrap_err(), AVERROR_INVALIDDATA);
        assert_eq!(f.queues[0].len(), 0);
        assert!(f.logs[0].contains("NOPTS"));
    }

    #[test]
    fn concat_options_and_pads() {
        let f = ConcatFilter::parse("").unwrap();
        assert_eq!(f.nb_segments, 2);
        assert_eq!(f.nb_video_streams, 1);
        assert_eq!(f.inputs().len(), 2);
        assert_eq!(f.outputs().len(), 1);
        assert_eq!(f.inputs()[0].name, "in0:v0");
        assert_eq!(f.inputs()[1].name, "in1:v0");
        assert_eq!(f.outputs()[0].name, "out:v0");
        assert_eq!(f.nb_in_active, 1);
        assert_eq!(f.out_tb, AV_TIME_BASE_Q);

        let f = ConcatFilter::parse("n=3:v=2").unwrap();
        assert_eq!(f.inputs().len(), 6);
        assert_eq!(f.outputs().len(), 2);

        // Audio streams are a documented ENOSYS.
        assert_eq!(ConcatFilter::parse("a=1").err(), Some(ENOSYS));
        assert!(ConcatFilter::parse("n=0").is_err());
        assert!(ConcatFilter::parse("unsafe=2").is_err());
        assert!(ConcatFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn concat_pts_delta_and_eof() {
        let mut f = ConcatFilter::parse("n=2:v=1").unwrap();
        let tb = AVRational { num: 1, den: 5 };
        let mut pts = Vec::new();
        for i in 0..6 {
            let (out_no, fr) = f.push(0, mk_frame(i), tb).unwrap().unwrap();
            assert_eq!(out_no, 0);
            pts.push(fr.pts);
        }
        assert_eq!(pts, vec![0, 200000, 400000, 600000, 800000, 1000000]);
        assert_eq!(f.eof_input(0, 6, tb).unwrap().len(), 0);
        assert_eq!(f.delta_ts, 1200000);
        assert_eq!(f.cur_idx, 1);
        for i in 0..6 {
            let (_, fr) = f.push(1, mk_frame(i), tb).unwrap().unwrap();
            pts.push(fr.pts);
        }
        assert_eq!(
            &pts[6..],
            &[1200000, 1400000, 1600000, 1800000, 2000000, 2200000]
        );
        let statuses = f.eof_input(1, 6, tb).unwrap();
        assert_eq!(statuses, vec![(0, 2400000)]);
    }

    #[test]
    fn concat_unsafe_config() {
        let mut f = ConcatFilter::parse("n=2:v=1").unwrap();
        let p0 = VideoParams::new(64, 48, AVRational { num: 1, den: 1 });
        let mut p1 = p0;
        p1.w = 32;
        assert!(f.config_output(0, &[p0, p1]).is_err());
        let mut f = ConcatFilter::parse("n=2:v=1:unsafe=1").unwrap();
        assert!(f.config_output(0, &[p0, p1]).is_ok());
        assert!(f.logs[0].contains("do not match"));
    }

    #[test]
    fn bench_options_and_metadata() {
        let mut f = BenchFilter::parse("action=start").unwrap();
        let fr = f.push_at(AVFrame::new(), 1000);
        let e = av_dict_get(fr.metadata.as_ref(), BENCH_START_TIME_KEY, None, 0).unwrap();
        assert_eq!(e.value.as_deref(), Some("1000"));

        let mut stop = BenchFilter::parse("action=stop").unwrap();
        let out = stop.push_at(fr, 3000);
        assert_eq!(stop.n, 1);
        assert_eq!(stop.sum, 2000);
        assert_eq!(stop.min, 2000);
        assert_eq!(stop.max, 2000);
        assert_eq!(
            stop.logs,
            vec!["t:0.002000 avg:0.002000 max:0.002000 min:0.002000"]
        );
        assert!(av_dict_get(out.metadata.as_ref(), BENCH_START_TIME_KEY, None, 0).is_none());

        let f = BenchFilter::parse_audio("stop").unwrap();
        assert_eq!(f.name(), "abench");
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);

        assert!(BenchFilter::parse("action=2").is_err());
        assert!(BenchFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn bench_negative_time_passthrough() {
        let mut f = BenchFilter::parse("action=start").unwrap();
        let fr = f.push_at(AVFrame::new(), -1);
        assert!(fr.metadata.is_none());
    }

    #[test]
    fn cue_options_and_state_machine() {
        let mut f = CueFilter::parse("").unwrap();
        f.time_override = Some(10_000_000);
        f.in_tb = AVRational { num: 1, den: 5 };
        f.push(mk_frame(0));
        assert_eq!(f.process().unwrap().unwrap().pts, 0);
        assert_eq!(f.status, 4);
        f.push(mk_frame(1));
        assert_eq!(f.process().unwrap().unwrap().pts, 1);
        assert!(f.process().unwrap().is_none());

        let f = CueFilter::parse_audio("cue=1:preroll=0.4:buffer=0.2").unwrap();
        assert_eq!(f.name, "acue");
        assert_eq!(f.cue, 1);
        assert_eq!(f.preroll, 400_000);
        assert_eq!(f.buffer, 200_000);
        assert_eq!(f.inputs()[0].media_type, MEDIA_AUDIO);

        assert!(CueFilter::parse("cue=-1").is_err());
        assert!(CueFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn cue_preroll_passes_early_frames() {
        let mut f = CueFilter::parse("preroll=0.4").unwrap();
        f.time_override = Some(10_000_000);
        f.in_tb = AVRational { num: 1, den: 5 };
        // pts 0 and 0.2s are inside the preroll window: forwarded while
        // status stays at 1.
        for i in 0..2 {
            f.push(mk_frame(i));
            assert!(f.process().unwrap().is_some());
            assert_eq!(f.status, 1);
        }
        // 0.4s is not < preroll: advance to the pass-through state.
        f.push(mk_frame(2));
        assert!(f.process().unwrap().is_some());
        assert_eq!(f.status, 4);
    }

    #[test]
    fn positional_shorthand() {
        assert_eq!(SplitFilter::parse("3").unwrap().nb_outputs, 3);
        assert_eq!(
            InterleaveFilter::parse("3:shortest").unwrap().duration_mode,
            DURATION_SHORTEST
        );
        assert_eq!(ConcatFilter::parse("3:2").unwrap().inputs().len(), 6);
        assert_eq!(
            BenchFilter::parse("stop").unwrap().action,
            BENCH_ACTION_STOP
        );
        assert_eq!(CueFilter::parse("5:0.1:0.2").unwrap().buffer, 200_000);
    }
}
