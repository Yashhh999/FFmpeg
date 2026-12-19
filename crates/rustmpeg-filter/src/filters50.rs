//! Filter batch 50: reverse (video), trim (video), loop (video), select and
//! drawgraph (wave-149).
//!
//! Clean-room ports of the video halves of `libavfilter/f_reverse.c`
//! (`CONFIG_REVERSE_FILTER`) and `libavfilter/trim.c`
//! (`CONFIG_TRIM_FILTER`), the video half of `libavfilter/f_loop.c`
//! (`CONFIG_LOOP_FILTER`), `libavfilter/f_select.c` (`CONFIG_SELECT_FILTER`)
//! and `libavfilter/f_drawgraph.c` (`CONFIG_DRAWGRAPH_FILTER`) against FFmpeg
//! `release/9.1`. The audio halves of `f_reverse.c`/`trim.c` (`areverse`,
//! `atrim`) were ported earlier in `filters7.rs` and are not duplicated here.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: every upstream file here is
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes `reverse`, `trim`, `loop`, `select` and
//! `drawgraph`. All are deterministic scalar C once `-cpuflags 0` disables
//! SIMD and `-filter_threads 1` forces a single job; none needs a GPU, an
//! external library, a neural-network backend or a codec.
//!
//! The remaining PENDING `vf_*` pool at this revision is dominated by
//! GPU/hwaccel filters, external-library wrappers (lcms2, quirc, freetype,
//! cairo, LCEVC, ...), DNN filters, codec-backed filters (Snow: `uspp`,
//! `mcdeint`), the two DSP sub-files already embedded in `filters38.rs`
//! (`vf_fsppdsp.c`, `vf_idetdsp.c`), the huge `vf_v360.c` and the batch-49
//! files (`null`, `bm3d`, `gainmap`, `ssim360`) which are in flight. This
//! batch therefore ports five PENDING CPU-only V->V filters of the same
//! libavfilter module.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `reverse`: no options.
//! * `trim` (video):
//!   - `start`/`starti` (duration, default INT64_MAX, range INT64_MIN..INT64_MAX).
//!   - `end`/`endi` (duration, default INT64_MAX, same range).
//!   - `start_pts` (int64, default AV_NOPTS_VALUE).
//!   - `end_pts` (int64, default AV_NOPTS_VALUE).
//!   - `duration`/`durationi` (duration, default 0, range 0..INT64_MAX).
//!   - `start_frame` (int64, default -1, range -1..INT64_MAX).
//!   - `end_frame` (int64, default INT64_MAX, range 0..INT64_MAX).
//!   - Positional: `start end start_pts end_pts duration start_frame
//!     end_frame` (aliases share an offset, see `av_opt_set_from_string`).
//! * `loop` (video):
//!   - `loop` (int, default 0, range -1..INT_MAX).
//!   - `size` (int64, default 0, range 0..INT16_MAX).
//!   - `start` (int64, default 0, range -1..INT64_MAX).
//!   - `time` (duration, default INT64_MAX, range INT64_MIN..INT64_MAX).
//!   - Positional: `loop size start time`.
//! * `select`:
//!   - `expr`/`e` (string, default "1").
//!   - `outputs`/`n` (int, default 1, range 1..INT_MAX).
//!   - Positional: `expr outputs`.
//! * `drawgraph`:
//!   - `m1`..`m4` (string, default "").
//!   - `fg1`..`fg4` (string expressions, defaults 0xffff0000, 0xff00ff00,
//!     0xffff00ff, 0xffffff00).
//!   - `bg` (color, default white).
//!   - `min`/`max` (float, default -1/1, range INT_MIN..INT_MAX).
//!   - `mode` (int, default `line` = 2, range 0..2): `bar` 0, `dot` 1,
//!     `line` 2.
//!   - `slide` (int, default `frame` = 0, range 0..4): `frame` 0,
//!     `replace` 1, `scroll` 2, `rscroll` 3, `picture` 4.
//!   - `size`/`s` (image size, default 900x256).
//!   - `rate`/`r` (video rate, default 25).
//!   - Positional: `m1 fg1 m2 fg2 m3 fg3 m4 fg4 bg min max mode slide size
//!     rate`.
//!
//! # Pixel formats
//!
//! * `reverse`, `trim`, `loop`: the default video pad list (any format).
//! * `select`: any format; with scene detection the C restricts the graph to
//!   `rgb24 bgr24 rgba abgr bgra gray8 yuv420p yuvj420p yuv422p yuvj422p
//!   yuv420p10` and this port supports the 8-bit members (10-bit scene SAD is
//!   rejected as a documented limit).
//! * `drawgraph`: input any; output `rgba` only.
//!
//! # Port notes / limits
//!
//! * The crate's `FilterInstance` is a one-in/one-out push model; each filter
//!   additionally implements [`StreamFilter`], which mirrors the C
//!   `activate()` output sequence (`push_frame` per input frame, `flush` at
//!   EOF). Frames the C defers past EOF (reverse, loop tail, drawgraph
//!   `slide=picture`) are only reachable through [`StreamFilter`].
//! * Frames are owned by value in this crate, so the C's
//!   `av_frame_is_writable()` branches always take the in-place path.
//! * `loop` reads the output link's `frame_rate` for the duration fallback
//!   when a frame has no duration; the crate's `Link` does not carry a frame
//!   rate, so it is a public field ([`LoopVideoFilter::frame_rate`], default
//!   25/1) set by the caller.
//! * `select` computes `select_out` exactly but this crate's graph is a
//!   single linear chain: frames routed to outputs other than 0 are dropped.
//! * `drawgraph`'s `av_sscanf("%f")` prefix parse uses `av_strtod`, which
//!   additionally accepts FFmpeg SI postfixes (`1k`); numeric metadata is
//!   identical. C's double->uint32 conversion for `fg` is emulated with the
//!   x86-64 `cvttsd2si` behaviour ([`cvt_double_to_u32`]).
//! * Runtime `process_command` updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.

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
    clippy::reversed_empty_ranges
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
use std::collections::VecDeque;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_dict_get, av_dict_set, av_expr_eval, av_expr_parse, av_frame_clone, av_frame_copy_props,
    av_image_get_linesize, av_parse_color, av_parse_time, av_parse_video_rate,
    av_parse_video_size, av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale_q, av_strtod,
    AVExpr, AVFrame, AVRational, AV_NOPTS_VALUE, PixDesc,
};

const EINVAL: i32 = -22;
const ENOMEM: i32 = -12;
const EAGAIN: i32 = -11;

// `enum AVPictureType` (libavutil/pixfmt.h).
mod pt {
    pub const I: i32 = 1;
    pub const P: i32 = 2;
    pub const B: i32 = 3;
    pub const S: i32 = 4;
    pub const SI: i32 = 5;
    pub const SP: i32 = 6;
    pub const BI: i32 = 7;
}

/// `AV_TIME_BASE_Q` (1/1000000).
const AV_TIME_BASE_Q: AVRational = AVRational { num: 1, den: 1_000_000 };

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

/// `AV_OPT_TYPE_FLOAT` value parsing: range-checked as double, stored f32.
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_DURATION`: `av_parse_time(value, duration = 1)` microseconds.
fn parse_duration_opt(s: &str) -> Result<i64, i32> {
    let mut v = 0i64;
    if av_parse_time(&mut v, &strip_quotes(s), true) < 0 {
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

// ------------------------------------------------------------- helpers

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// `av_inv_q` (libavutil/rational.h).
fn av_inv_q(q: AVRational) -> AVRational {
    AVRational::new(q.den, q.num)
}

/// `av_q2d` (libavutil/rational.h).
fn av_q2d(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

/// `av_clipf`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a > amax {
        amax
    } else if a < amin {
        amin
    } else {
        a
    }
}

/// Active (w, h) of plane `p`, matching `av_pix_fmt_desc_get` geometry.
fn plane_dims(fmt: i32, w: i32, h: i32, p: usize) -> (usize, usize) {
    let Some(d) = av_pix_fmt_desc_get(fmt) else {
        return (0, 0);
    };
    let alpha = d.nb_components >= 4 && d.comp[3].plane as usize == p;
    let mut pw = w as usize;
    let mut ph = h as usize;
    if p > 0 && !alpha {
        pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
    }
    (pw, ph)
}

/// Allocate a video frame with the crate's default alignment
/// (`ff_get_video_buffer` equivalent).
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let ret = rustmpeg_util::av_frame_get_buffer(&mut f, 0);
    if ret < 0 {
        return Err(ret);
    }
    Ok(f)
}

/// `av_get_picture_type_char`.
fn av_get_picture_type_char(t: i32) -> char {
    match t {
        pt::I => 'I',
        pt::P => 'P',
        pt::B => 'B',
        pt::S => 'S',
        pt::SI => 'i',
        pt::SP => 'p',
        pt::BI => 'b',
        _ => '?',
    }
}

/// C `snprintf("%f")`: six decimals, `nan`/`inf` lower-case.
fn fmt_f(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v < 0.0 { "-inf".to_string() } else { "inf".to_string() }
    } else {
        format!("{v:.6}")
    }
}

// ------------------------------------------------------------ stream api

/// Exact-mirror streaming API: `push_frame` per input frame, `flush` at EOF.
pub trait StreamFilter {
    /// Consume one input frame, returning the frames the C filter would emit
    /// from it (in order).
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32>;
    /// EOF: return at most `limit` frames (`usize::MAX` = until drained).
    fn flush(&mut self, link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32>;
}

/// Feed a whole stream through a [`StreamFilter`] and flush at EOF.
pub fn run_stream<F: StreamFilter + ?Sized>(
    f: &mut F,
    link: &Link,
    input: Vec<AVFrame>,
    eof_limit: usize,
) -> Result<Vec<AVFrame>, i32> {
    let mut out = Vec::new();
    for fr in input {
        out.extend(f.push_frame(link, fr)?);
    }
    out.extend(f.flush(link, eof_limit)?);
    Ok(out)
}

// ================================================================== reverse
//
// Port of the video half of `f_reverse.c` (CONFIG_REVERSE_FILTER). The audio
// half (`areverse`) lives in filters7.rs.

/// `reverse`: buffer the whole stream, replay it in reverse at EOF.
pub struct ReverseVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    frames: Vec<AVFrame>,
    pts: Vec<i64>,
    duration: Vec<i64>,
    flush_idx: usize,
}

impl ReverseVideoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        // No AVOptions: upstream accepts an empty argument string only.
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frames: Vec::new(),
            pts: Vec::new(),
            duration: Vec::new(),
            flush_idx: 0,
        }))
    }

    /// `filter_frame()`: buffer the frame, no output yet.
    pub fn push(&mut self, frame: AVFrame) {
        self.pts.push(frame.pts);
        self.duration.push(frame.duration);
        self.frames.push(frame);
    }

    /// `request_frame()` at EOF: emit one buffered frame (LIFO order, with
    /// the pts/duration of the same index in arrival order).
    pub fn flush_frame(&mut self) -> Result<Option<AVFrame>, i32> {
        if self.frames.is_empty() {
            return Ok(None);
        }
        let mut out = self.frames.pop().unwrap();
        out.duration = self.duration[self.flush_idx];
        out.pts = self.pts[self.flush_idx];
        self.flush_idx += 1;
        Ok(Some(out))
    }
}

impl FilterInstance for ReverseVideoFilter {
    fn name(&self) -> &str {
        "reverse"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Deferred output: the graph projection has no way to express it.
        self.push(frame);
        Err(EAGAIN)
    }
}

impl StreamFilter for ReverseVideoFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.push(frame);
        Ok(Vec::new())
    }

    fn flush(&mut self, _link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        while out.len() < limit {
            match self.flush_frame()? {
                Some(f) => out.push(f),
                None => break,
            }
        }
        Ok(out)
    }
}

// ===================================================================== trim
//
// Port of the video half of `trim.c` (CONFIG_TRIM_FILTER). The audio half
// (`atrim`) lives in filters7.rs.

/// `trim` (video). Drops frames outside the configured range.
pub struct TrimVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `start`/`starti` (microseconds, default INT64_MAX).
    pub start_time: i64,
    /// `end`/`endi` (microseconds, default INT64_MAX).
    pub end_time: i64,
    /// `duration`/`durationi` (microseconds, default 0).
    pub duration: i64,
    /// `start_pts` (link time base, default AV_NOPTS_VALUE).
    pub start_pts: i64,
    /// `end_pts` (link time base, default AV_NOPTS_VALUE).
    pub end_pts: i64,
    /// `start_frame` (default -1).
    pub start_frame: i64,
    /// `end_frame` (default INT64_MAX).
    pub end_frame: i64,
    nb_frames: i64,
    first_pts: i64,
    duration_tb: i64,
    eof: bool,
    configured: bool,
}

impl TrimVideoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            start_time: i64::MAX,
            end_time: i64::MAX,
            duration: 0,
            start_pts: AV_NOPTS_VALUE,
            end_pts: AV_NOPTS_VALUE,
            start_frame: -1,
            end_frame: i64::MAX,
            nb_frames: 0,
            first_pts: AV_NOPTS_VALUE,
            duration_tb: 0,
            eof: false,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "start",
                "end",
                "start_pts",
                "end_pts",
                "duration",
                "start_frame",
                "end_frame",
            ],
            |key, val| {
                match key {
                    "start" | "starti" => f.start_time = parse_duration_opt(val)?,
                    "end" | "endi" => f.end_time = parse_duration_opt(val)?,
                    "start_pts" => f.start_pts = parse_i64_opt(val, i64::MIN, i64::MAX)?,
                    "end_pts" => f.end_pts = parse_i64_opt(val, i64::MIN, i64::MAX)?,
                    "duration" | "durationi" => {
                        let d = parse_duration_opt(val)?;
                        // AVOption range is 0..INT64_MAX.
                        if d < 0 {
                            return Err(EINVAL);
                        }
                        f.duration = d;
                    }
                    "start_frame" => f.start_frame = parse_i64_opt(val, -1, i64::MAX)?,
                    "end_frame" => f.end_frame = parse_i64_opt(val, 0, i64::MAX)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(f)
    }

    /// `config_input()`: resolve the time-based options into the link time
    /// base.
    pub fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let tb = link.time_base;
        if self.start_time != i64::MAX {
            let start_pts = av_rescale_q(self.start_time, AV_TIME_BASE_Q, tb);
            if self.start_pts == AV_NOPTS_VALUE || start_pts < self.start_pts {
                self.start_pts = start_pts;
            }
        }
        if self.end_time != i64::MAX {
            let end_pts = av_rescale_q(self.end_time, AV_TIME_BASE_Q, tb);
            if self.end_pts == AV_NOPTS_VALUE || end_pts > self.end_pts {
                self.end_pts = end_pts;
            }
        }
        if self.duration != 0 {
            self.duration_tb = av_rescale_q(self.duration, AV_TIME_BASE_Q, tb);
        }
        self.configured = true;
        Ok(())
    }

    /// `trim_filter_frame()`: `Some` = kept, `None` = dropped (or EOF).
    pub fn filter_frame(&mut self, frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // Drop everything if EOF has already been returned.
        if self.eof {
            return Ok(None);
        }

        if self.start_frame >= 0 || self.start_pts != AV_NOPTS_VALUE {
            let mut drop = true;
            if self.start_frame >= 0 && self.nb_frames >= self.start_frame {
                drop = false;
            }
            if self.start_pts != AV_NOPTS_VALUE
                && frame.pts != AV_NOPTS_VALUE
                && frame.pts >= self.start_pts
            {
                drop = false;
            }
            if drop {
                self.nb_frames += 1;
                return Ok(None);
            }
        }

        if self.first_pts == AV_NOPTS_VALUE && frame.pts != AV_NOPTS_VALUE {
            self.first_pts = frame.pts;
        }

        if self.end_frame != i64::MAX || self.end_pts != AV_NOPTS_VALUE || self.duration_tb != 0 {
            let mut drop = true;
            if self.end_frame != i64::MAX && self.nb_frames < self.end_frame {
                drop = false;
            }
            if self.end_pts != AV_NOPTS_VALUE
                && frame.pts != AV_NOPTS_VALUE
                && frame.pts < self.end_pts
            {
                drop = false;
            }
            if self.duration_tb != 0
                && frame.pts != AV_NOPTS_VALUE
                && frame.pts.wrapping_sub(self.first_pts) < self.duration_tb
            {
                drop = false;
            }
            if drop {
                self.eof = true;
                self.nb_frames += 1;
                return Ok(None);
            }
        }

        self.nb_frames += 1;
        Ok(Some(frame))
    }
}

impl FilterInstance for TrimVideoFilter {
    fn name(&self) -> &str {
        "trim"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        TrimVideoFilter::configure(self, link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.filter_frame(frame)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for TrimVideoFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.filter_frame(frame)?.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link, _limit: usize) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ===================================================================== loop
//
// Port of the video half of `f_loop.c` (CONFIG_LOOP_FILTER). The audio half
// (`aloop`) is not ported here.

/// `loop` (video): cache `size` frames and replay them `loop` times.
pub struct LoopVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `loop` option (reserved word in Rust).
    pub loop_count: i32,
    /// `size` option.
    pub size: i64,
    /// `start` option.
    pub start: i64,
    /// `time` option (microseconds).
    pub time: i64,
    /// Upstream's `outl->frame_rate`; the crate's `Link` has no frame rate.
    pub frame_rate: AVRational,
    frames: Vec<Option<AVFrame>>,
    nb_frames: usize,
    current_frame: usize,
    time_pts: i64,
    duration: i64,
    eof: bool,
    pts_offset: i64,
    in_frames: i64,
    /// Input frames not consumed yet (the C input link FIFO): while the
    /// cached frames are draining, arriving frames stay queued.
    queue: VecDeque<AVFrame>,
    /// The upstream warning when `size` is 0 is recorded here (no log infra).
    pub size_warning: bool,
}

impl LoopVideoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            loop_count: 0,
            size: 0,
            start: 0,
            time: i64::MAX,
            frame_rate: AVRational::new(25, 1),
            frames: Vec::new(),
            nb_frames: 0,
            current_frame: 0,
            time_pts: AV_NOPTS_VALUE,
            duration: 0,
            eof: false,
            pts_offset: 0,
            in_frames: 0,
            queue: VecDeque::new(),
            size_warning: false,
        });
        walk_opts(args, &["loop", "size", "start", "time"], |key, val| {
            match key {
                "loop" => f.loop_count = parse_int_opt(val, -1.0, i32::MAX as f64)? as i32,
                "size" => f.size = parse_i64_opt(val, 0, i16::MAX as i64)?,
                "start" => f.start = parse_i64_opt(val, -1, i64::MAX)?,
                "time" => f.time = parse_duration_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        f.size_warning = f.size == 0;
        Ok(f)
    }

    /// `check_size()`: the warning condition.
    pub fn check_size(&self) -> bool {
        self.size == 0
    }

    /// `update_time()`.
    fn update_time(&mut self, tb: AVRational) {
        if self.time != i64::MAX {
            let time_pts = av_rescale_q(self.time, AV_TIME_BASE_Q, tb);
            if self.time_pts == AV_NOPTS_VALUE || time_pts < self.time_pts {
                self.time_pts = time_pts;
            }
        }
    }

    fn ensure_slot(&mut self, idx: usize) {
        if self.frames.len() <= idx {
            self.frames.resize(idx + 1, None);
        }
    }

    /// `free_frames()`: free every cached frame but keep `nb_frames`
    /// (upstream does exactly that).
    fn free_frames(&mut self) {
        for f in &mut self.frames {
            *f = None;
        }
    }

    /// `push_frame()`: emit the next cached frame.
    pub fn push_cached(&mut self) -> Result<AVFrame, i32> {
        let cur = self.current_frame;
        self.ensure_slot(cur);
        let mut out = av_frame_clone(self.frames[cur].as_ref().ok_or(ENOMEM)?).ok_or(ENOMEM)?;
        out.pts = out.pts.wrapping_add(self.pts_offset);
        self.current_frame += 1;
        if self.current_frame >= self.nb_frames {
            self.current_frame = 0;
            self.pts_offset = self.pts_offset.wrapping_add(self.duration);
            if self.loop_count > 0 {
                self.loop_count -= 1;
            }
            if self.loop_count == 0 {
                self.free_frames();
            }
        }
        Ok(out)
    }

    /// `filter_frame()`: consume one queued input frame.
    fn consume(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let tb = link.time_base;
        self.in_frames += 1;
        let frame_count_out = self.in_frames;
        let triggered = ((self.start >= 0 && frame_count_out >= self.start)
            || (self.time_pts != AV_NOPTS_VALUE && frame.pts >= self.time_pts))
            && self.size > 0
            && self.loop_count != 0;
        if triggered {
            if (self.nb_frames as i64) < self.size {
                self.ensure_slot(self.nb_frames);
                self.frames[self.nb_frames] = Some(av_frame_clone(&frame).ok_or(ENOMEM)?);
                self.nb_frames += 1;
                let duration = if frame.duration != 0 {
                    frame.duration
                } else {
                    av_rescale_q(1, av_inv_q(self.frame_rate), tb)
                };
                self.duration = self.duration.wrapping_add(duration);
                self.pts_offset = self.duration;
                Ok(frame)
            } else {
                self.push_cached()
            }
        } else {
            let mut frame = frame;
            frame.pts = frame.pts.wrapping_add(self.pts_offset.wrapping_sub(self.duration));
            Ok(frame)
        }
    }

    /// One `activate()` step: either consumes a queued input frame or emits a
    /// cached one. `None` means the C would return `FFERROR_NOT_READY`.
    fn step(&mut self, link: &Link) -> Result<Option<AVFrame>, i32> {
        self.update_time(link.time_base);
        if (self.nb_frames as i64) < self.size || self.loop_count == 0 || self.size == 0 {
            if let Some(fr) = self.queue.pop_front() {
                return self.consume(link, fr).map(Some);
            }
            return Ok(None);
        }
        if self.loop_count != 0 && self.nb_frames as i64 == self.size && self.nb_frames > 0 {
            return self.push_cached().map(Some);
        }
        Ok(None)
    }

    /// Push one input frame through one `activate()` step (the C graph calls
    /// activate once per arriving frame / wanted output).
    pub fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.queue.push_back(frame);
        match self.step(link)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl FilterInstance for LoopVideoFilter {
    fn name(&self) -> &str {
        "loop"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        LoopVideoFilter::filter_frame(self, link, frame)
    }
}

impl StreamFilter for LoopVideoFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        match LoopVideoFilter::filter_frame(self, link, frame) {
            Ok(f) => Ok(vec![f]),
            Err(EAGAIN) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self, link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        // Pre-EOF `activate()`: drain cached frames, then consume the queued
        // input frames once looping has stopped.
        let mut out = Vec::new();
        while out.len() < limit {
            if (self.nb_frames as i64) < self.size || self.loop_count == 0 || self.size == 0 {
                let Some(fr) = self.queue.pop_front() else { break };
                out.push(self.consume(link, fr)?);
                continue;
            }
            if self.loop_count != 0 && self.nb_frames as i64 == self.size && self.nb_frames > 0 {
                out.push(self.push_cached()?);
                continue;
            }
            break;
        }
        // EOF: size := nb_frames, then keep draining if still looping.
        self.size = self.nb_frames as i64;
        self.eof = true;
        while out.len() < limit && self.loop_count != 0 && self.nb_frames > 0 {
            out.push(self.push_cached()?);
        }
        Ok(out)
    }
}

// =================================================================== select
//
// Port of `f_select.c` (CONFIG_SELECT_FILTER).

// `enum var_name` indices, in upstream order.
const VAR_TB: usize = 0;
const VAR_PTS: usize = 1;
const VAR_START_PTS: usize = 2;
const VAR_PREV_PTS: usize = 3;
const VAR_PREV_SELECTED_PTS: usize = 4;
const VAR_T: usize = 5;
const VAR_START_T: usize = 6;
const VAR_PREV_T: usize = 7;
const VAR_PREV_SELECTED_T: usize = 8;
const VAR_PICT_TYPE: usize = 9;
const VAR_I: usize = 10;
const VAR_P: usize = 11;
const VAR_B: usize = 12;
const VAR_S: usize = 13;
const VAR_SI: usize = 14;
const VAR_SP: usize = 15;
const VAR_BI: usize = 16;
const VAR_PICT_TYPE_I: usize = 17;
const VAR_PICT_TYPE_P: usize = 18;
const VAR_PICT_TYPE_B: usize = 19;
const VAR_PICT_TYPE_S: usize = 20;
const VAR_PICT_TYPE_SI: usize = 21;
const VAR_PICT_TYPE_SP: usize = 22;
const VAR_PICT_TYPE_BI: usize = 23;
const VAR_INTERLACE_TYPE: usize = 24;
const VAR_INTERLACE_TYPE_P: usize = 25;
const VAR_INTERLACE_TYPE_T: usize = 26;
const VAR_INTERLACE_TYPE_B: usize = 27;
const VAR_CONSUMED_SAMPLES_N: usize = 28;
const VAR_SAMPLES_N: usize = 29;
const VAR_SAMPLE_RATE: usize = 30;
const VAR_N: usize = 31;
const VAR_SELECTED_N: usize = 32;
const VAR_PREV_SELECTED_N: usize = 33;
const VAR_KEY: usize = 34;
const VAR_SCENE: usize = 35;
const VAR_CONCATDEC_SELECT: usize = 36;
const VAR_IH: usize = 37;
const VAR_IW: usize = 38;
const VAR_VIEW: usize = 39;
const VAR_VARS_NB: usize = 40;

/// `var_names[]` of `f_select.c`.
pub const SELECT_VAR_NAMES: [&str; VAR_VARS_NB] = [
    "TB",
    "pts",
    "start_pts",
    "prev_pts",
    "prev_selected_pts",
    "t",
    "start_t",
    "prev_t",
    "prev_selected_t",
    "pict_type",
    "I",
    "P",
    "B",
    "S",
    "SI",
    "SP",
    "BI",
    "PICT_TYPE_I",
    "PICT_TYPE_P",
    "PICT_TYPE_B",
    "PICT_TYPE_S",
    "PICT_TYPE_SI",
    "PICT_TYPE_SP",
    "PICT_TYPE_BI",
    "interlace_type",
    "PROGRESSIVE",
    "TOPFIRST",
    "BOTTOMFIRST",
    "consumed_samples_n",
    "samples_n",
    "sample_rate",
    "n",
    "selected_n",
    "prev_selected_n",
    "key",
    "scene",
    "concatdec_select",
    "ih",
    "iw",
    "view",
];

/// `TS2D()` (libavfilter/internal.h).
fn ts2d(ts: i64) -> f64 {
    if ts == AV_NOPTS_VALUE {
        f64::NAN
    } else {
        ts as f64
    }
}

/// C `strtoll()` prefix parse (used for the concatdec metadata values).
fn strtoll_prefix(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] == b' ' || (b'\t'..=b'\r').contains(&b[i])) {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        let d = i64::from(b[i] - b'0');
        v = if neg {
            v.saturating_mul(10).saturating_sub(d)
        } else {
            v.saturating_mul(10).saturating_add(d)
        };
        i += 1;
    }
    v
}

/// `ff_scene_sad_c()` (8-bit): sum of absolute differences.
fn scene_sad8(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize, w: usize, h: usize) -> u64 {
    let mut sad = 0u64;
    for y in 0..h {
        for x in 0..w {
            let a = src1.get(y * stride1 + x).copied().unwrap_or(0);
            let b = src2.get(y * stride2 + x).copied().unwrap_or(0);
            sad += u64::from((i32::from(a) - i32::from(b)).unsigned_abs());
        }
    }
    sad
}

/// `select` (video): pass frames whose expression is non-zero.
pub struct SelectVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `expr`/`e` option.
    pub expr_str: String,
    expr: Option<AVExpr>,
    var_values: [f64; VAR_VARS_NB],
    bitdepth: i32,
    nb_planes: usize,
    width: [i64; 4],
    height: [i64; 4],
    do_scene_detect: bool,
    prev_mafd: f64,
    prev_picref: Option<AVFrame>,
    /// Last evaluated expression result.
    pub select: f64,
    /// Last routed output pad (-1 = drop).
    pub select_out: i32,
    /// `outputs`/`n` option.
    pub nb_outputs: i32,
    in_count: i64,
    configured: bool,
    /// `av_log(AV_LOG_DEBUG, ...)` lines, one entry per input frame.
    pub log_lines: Vec<String>,
}

impl SelectVideoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut expr_str = String::from("1");
        let mut nb_outputs = 1i32;
        walk_opts(args, &["expr", "outputs"], |key, val| {
            match key {
                "expr" | "e" => expr_str = strip_quotes(val),
                "outputs" | "n" => nb_outputs = parse_int_opt(val, 1.0, i32::MAX as f64)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let do_scene_detect = expr_str.contains("scene");
        let expr = av_expr_parse(&expr_str, &SELECT_VAR_NAMES, &[], &[], &[], &[])?;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("output0", MEDIA_VIDEO)],
            expr_str,
            expr: Some(expr),
            var_values: [0.0; VAR_VARS_NB],
            bitdepth: 8,
            nb_planes: 1,
            width: [0; 4],
            height: [0; 4],
            do_scene_detect,
            prev_mafd: 0.0,
            prev_picref: None,
            select: 0.0,
            select_out: 0,
            nb_outputs,
            in_count: 0,
            configured: false,
            log_lines: Vec::new(),
        }))
    }

    /// `config_input()`.
    pub fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let is_yuv = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB == 0
            && desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_PLANAR != 0
            && desc.nb_components >= 3;
        self.bitdepth = desc.comp[0].depth;
        self.nb_planes = if is_yuv {
            1
        } else {
            av_pix_fmt_count_planes(link.format).unwrap_or(1).max(1) as usize
        };
        for plane in 0..self.nb_planes {
            let line_size = av_image_get_linesize(link.format, link.w, plane).map_err(|_| EINVAL)?;
            self.width[plane] = i64::from(line_size >> i32::from(self.bitdepth > 8));
            self.height[plane] = if plane == 1 || plane == 2 {
                i64::from((link.h + (1 << desc.log2_chroma_h) - 1) >> desc.log2_chroma_h)
            } else {
                i64::from(link.h)
            };
        }
        let v = &mut self.var_values;
        v[VAR_N] = 0.0;
        v[VAR_SELECTED_N] = 0.0;
        v[VAR_TB] = av_q2d(link.time_base);
        v[VAR_PREV_SELECTED_N] = f64::NAN;
        v[VAR_PREV_PTS] = f64::NAN;
        v[VAR_PREV_SELECTED_PTS] = f64::NAN;
        v[VAR_PREV_SELECTED_T] = f64::NAN;
        v[VAR_PREV_T] = f64::NAN;
        v[VAR_START_PTS] = f64::NAN;
        v[VAR_START_T] = f64::NAN;
        v[VAR_I] = f64::from(pt::I);
        v[VAR_P] = f64::from(pt::P);
        v[VAR_B] = f64::from(pt::B);
        v[VAR_SI] = f64::from(pt::SI);
        v[VAR_SP] = f64::from(pt::SP);
        v[VAR_BI] = f64::from(pt::BI);
        v[VAR_PICT_TYPE_I] = f64::from(pt::I);
        v[VAR_PICT_TYPE_P] = f64::from(pt::P);
        v[VAR_PICT_TYPE_B] = f64::from(pt::B);
        v[VAR_PICT_TYPE_SI] = f64::from(pt::SI);
        v[VAR_PICT_TYPE_SP] = f64::from(pt::SP);
        v[VAR_PICT_TYPE_BI] = f64::from(pt::BI);
        v[VAR_INTERLACE_TYPE_P] = 0.0;
        v[VAR_INTERLACE_TYPE_T] = 1.0;
        v[VAR_INTERLACE_TYPE_B] = 2.0;
        v[VAR_PICT_TYPE] = f64::NAN;
        v[VAR_INTERLACE_TYPE] = f64::NAN;
        v[VAR_SCENE] = f64::NAN;
        v[VAR_CONSUMED_SAMPLES_N] = f64::NAN;
        v[VAR_SAMPLES_N] = f64::NAN;
        v[VAR_IH] = f64::NAN;
        v[VAR_IW] = f64::NAN;
        v[VAR_SAMPLE_RATE] = f64::NAN;
        if self.do_scene_detect && self.bitdepth > 8 {
            // Only the 8-bit scene SAD is ported.
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }

    /// `get_concatdec_select()`.
    fn concatdec_select(frame: &AVFrame, pts: i64) -> f64 {
        let m = frame.metadata.as_ref();
        let start = av_dict_get(m, "lavf.concatdec.start_time", None, 0)
            .and_then(|e| e.value.clone());
        let dur = av_dict_get(m, "lavf.concatdec.duration", None, 0)
            .and_then(|e| e.value.clone());
        if let Some(start) = start {
            let start_time = strtoll_prefix(&start);
            if pts >= start_time {
                if let Some(d) = dur {
                    let duration = strtoll_prefix(&d);
                    if pts < start_time.wrapping_add(duration) {
                        return -1.0;
                    }
                    return 0.0;
                }
                return -1.0;
            }
            return 0.0;
        }
        f64::NAN
    }

    /// `get_scene_score()` (8-bit path).
    fn scene_score(&mut self, frame: &AVFrame) -> f64 {
        let mut ret = 0.0f64;
        if let Some(prev) = self.prev_picref.take() {
            if frame.height == prev.height && frame.width == prev.width {
                let mut sad = 0u64;
                let mut count = 0u64;
                for plane in 0..self.nb_planes {
                    let w = self.width[plane] as usize;
                    let h = self.height[plane] as usize;
                    let plane_sad = scene_sad8(
                        prev.plane(plane),
                        prev.linesize[plane].max(0) as usize,
                        frame.plane(plane),
                        frame.linesize[plane].max(0) as usize,
                        w,
                        h,
                    );
                    sad += plane_sad;
                    count += (w as u64) * (h as u64);
                }
                let mafd = sad as f64 / count as f64 / (1u64 << (self.bitdepth - 8)) as f64;
                let diff = (mafd - self.prev_mafd).abs();
                ret = f64::from(av_clipf((mafd.min(diff) / 100.0) as f32, 0.0, 1.0));
                self.prev_mafd = mafd;
            }
        }
        self.prev_picref = av_frame_clone(frame);
        ret
    }

    /// `select_frame()` + the `activate()` routing: `Some` when the frame is
    /// routed to output 0, `None` when dropped or routed elsewhere.
    pub fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        {
            let v = &mut self.var_values;
            if v[VAR_START_PTS].is_nan() {
                v[VAR_START_PTS] = ts2d(frame.pts);
            }
            if v[VAR_START_T].is_nan() {
                v[VAR_START_T] = ts2d(frame.pts) * av_q2d(link.time_base);
            }
            self.in_count += 1;
            v[VAR_N] = (self.in_count - 1) as f64;
            v[VAR_PTS] = ts2d(frame.pts);
            v[VAR_T] = ts2d(frame.pts) * av_q2d(link.time_base);
            v[VAR_KEY] = f64::from(i32::from(frame.flags & frame_flag::KEY != 0));
            v[VAR_CONCATDEC_SELECT] = Self::concatdec_select(
                &frame,
                av_rescale_q(frame.pts, link.time_base, AV_TIME_BASE_Q),
            );

            v[VAR_IH] = f64::from(frame.height);
            v[VAR_IW] = f64::from(frame.width);
            v[VAR_INTERLACE_TYPE] = if frame.flags & frame_flag::INTERLACED == 0 {
                0.0
            } else if frame.flags & frame_flag::TOP_FIELD_FIRST != 0 {
                1.0
            } else {
                2.0
            };
            v[VAR_PICT_TYPE] = f64::from(frame.pict_type);
        }
        if self.do_scene_detect {
            let scene = self.scene_score(&frame);
            self.var_values[VAR_SCENE] = scene;
            av_dict_set(
                &mut frame.metadata,
                Some("lavfi.scene_score"),
                Some(&fmt_f(scene)),
                0,
            );
        }
        let view = match rustmpeg_util::av_frame_get_side_data(
            &frame,
            rustmpeg_util::frame_side_data::VIEW_ID,
        ) {
            Some(sd) if sd.size() >= 4 => {
                let b = &sd.data()[..4];
                f64::from(i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => f64::NAN,
        };
        self.var_values[VAR_VIEW] = view;

        let res = {
            let e = self.expr.as_mut().ok_or(EINVAL)?;
            av_expr_eval(e, &self.var_values, &mut ())
        };
        self.select = res;
        self.log_lines.push(format!(
            "n:{} pts:{} t:{} key:{} interlace_type:{} pict_type:{} scene:{}",
            fmt_f(self.var_values[VAR_N]),
            fmt_f(self.var_values[VAR_PTS]),
            fmt_f(self.var_values[VAR_T]),
            i32::from(frame.flags & frame_flag::KEY != 0),
            if frame.flags & frame_flag::INTERLACED == 0 {
                'P'
            } else if frame.flags & frame_flag::TOP_FIELD_FIRST != 0 {
                'T'
            } else {
                'B'
            },
            av_get_picture_type_char(frame.pict_type),
            fmt_f(self.var_values[VAR_SCENE]),
        ));
        if res == 0.0 {
            self.select_out = -1;
        } else if res.is_nan() || res < 0.0 {
            self.select_out = 0;
        } else {
            let u = res.min(f64::from(self.nb_outputs)).ceil() as u32;
            self.select_out = ((u as i32) - 1).min(self.nb_outputs - 1);
        }
        self.log_lines
            .push(format!(" -> select:{} select_out:{}", fmt_f(res), self.select_out));
        if res != 0.0 {
            self.var_values[VAR_PREV_SELECTED_N] = self.var_values[VAR_N];
            self.var_values[VAR_PREV_SELECTED_PTS] = self.var_values[VAR_PTS];
            self.var_values[VAR_PREV_SELECTED_T] = self.var_values[VAR_T];
            self.var_values[VAR_SELECTED_N] += 1.0;
        }
        self.var_values[VAR_PREV_PTS] = self.var_values[VAR_PTS];
        self.var_values[VAR_PREV_T] = self.var_values[VAR_T];
        if res != 0.0 && self.select_out == 0 {
            Ok(Some(frame))
        } else {
            Ok(None)
        }
    }
}

impl FilterInstance for SelectVideoFilter {
    fn name(&self) -> &str {
        "select"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        if self.do_scene_detect {
            vec![
                AV_PIX_FMT_RGB24,
                AV_PIX_FMT_BGR24,
                AV_PIX_FMT_RGBA,
                AV_PIX_FMT_ABGR,
                AV_PIX_FMT_BGRA,
                AV_PIX_FMT_GRAY8,
                AV_PIX_FMT_YUV420P,
                AV_PIX_FMT_YUVJ420P,
                AV_PIX_FMT_YUV422P,
                13, // AV_PIX_FMT_YUVJ422P (no named constant in rustmpeg-util)
            ]
        } else {
            Vec::new()
        }
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        SelectVideoFilter::configure(self, link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.filter_frame(link, frame)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for SelectVideoFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.filter_frame(link, frame)?.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link, _limit: usize) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================ drawgraph
//
// Port of `f_drawgraph.c` (CONFIG_DRAWGRAPH_FILTER).

/// `AV_RN32`/`AV_WN32` native 32-bit access.
fn read32(buf: &[u8], off: usize) -> u32 {
    if off + 4 <= buf.len() {
        u32::from_ne_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    } else {
        0
    }
}

fn write32(buf: &mut [u8], off: usize, v: u32) {
    if off + 4 <= buf.len() {
        buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
}

/// Emulates x86-64 C `(uint32_t)(double)` (`cvttsd2si` to i64, truncated).
fn cvt_double_to_u32(v: f64) -> u32 {
    const LIM: f64 = 9_223_372_036_854_775_808.0; // 2^63
    let i = if v.is_nan() || !(-LIM..LIM).contains(&v) {
        i64::MIN
    } else {
        v.trunc() as i64
    };
    i as u32
}

/// C `sscanf(value, "%f", &vf) == 1`: returns `Some(f32)` on success.
fn sscanf_f(value: &str) -> Option<f32> {
    // sscanf skips leading whitespace.
    let s = value.trim_start_matches(|c: char| c == ' ' || ('\t'..='\r').contains(&c));
    let mut tail = 0usize;
    let v = av_strtod(s, Some(&mut tail));
    if tail == 0 { None } else { Some(v as f32) }
}

/// `drawgraph` (video): draw metadata values as a graph, output RGBA.
pub struct DrawGraphVideoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `m1`..`m4`.
    pub key: [String; 4],
    /// `min`.
    pub min: f32,
    /// `max`.
    pub max: f32,
    /// `fg1`..`fg4` expression strings.
    pub fg_str: [String; 4],
    fg_expr: [Option<AVExpr>; 4],
    /// `bg` (R, G, B, A).
    pub bg: [u8; 4],
    /// `mode` (0 bar, 1 dot, 2 line).
    pub mode: i32,
    /// `slide` (0 frame, 1 replace, 2 scroll, 3 rscroll, 4 picture).
    pub slide: i32,
    /// `size` width.
    pub w: i32,
    /// `size` height.
    pub h: i32,
    /// `rate`.
    pub frame_rate: AVRational,
    out: Option<AVFrame>,
    x: i32,
    prev_y: [i32; 4],
    first: [bool; 4],
    values: [Vec<f32>; 4],
    nb_values: i64,
    prev_pts: i64,
    time_base: AVRational,
}

impl DrawGraphVideoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut f = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            key: [String::new(), String::new(), String::new(), String::new()],
            min: -1.0,
            max: 1.0,
            fg_str: [
                "0xffff0000".to_string(),
                "0xff00ff00".to_string(),
                "0xffff00ff".to_string(),
                "0xffffff00".to_string(),
            ],
            fg_expr: [None, None, None, None],
            bg: [255, 255, 255, 255],
            mode: 2,
            slide: 0,
            w: 900,
            h: 256,
            frame_rate: AVRational::new(25, 1),
            out: None,
            x: 0,
            prev_y: [0; 4],
            first: [true; 4],
            values: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            nb_values: 0,
            prev_pts: AV_NOPTS_VALUE,
            time_base: AVRational::new(1, 25),
        });
        walk_opts(
            args,
            &[
                "m1", "fg1", "m2", "fg2", "m3", "fg3", "m4", "fg4", "bg", "min", "max", "mode",
                "slide", "size", "rate",
            ],
            |key, val| {
                match key {
                    "m1" => f.key[0] = strip_quotes(val),
                    "m2" => f.key[1] = strip_quotes(val),
                    "m3" => f.key[2] = strip_quotes(val),
                    "m4" => f.key[3] = strip_quotes(val),
                    "fg1" => f.fg_str[0] = strip_quotes(val),
                    "fg2" => f.fg_str[1] = strip_quotes(val),
                    "fg3" => f.fg_str[2] = strip_quotes(val),
                    "fg4" => f.fg_str[3] = strip_quotes(val),
                    "bg" => f.bg = av_parse_color(&strip_quotes(val))?,
                    "min" => f.min = parse_float_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?,
                    "max" => f.max = parse_float_opt(val, f64::from(i32::MIN), f64::from(i32::MAX))?,
                    "mode" => {
                        f.mode = parse_int_named(
                            val,
                            &[("bar", 0), ("dot", 1), ("line", 2)],
                            0.0,
                            2.0,
                        )? as i32
                    }
                    "slide" => {
                        f.slide = parse_int_named(
                            val,
                            &[
                                ("frame", 0),
                                ("replace", 1),
                                ("scroll", 2),
                                ("rscroll", 3),
                                ("picture", 4),
                            ],
                            0.0,
                            4.0,
                        )? as i32
                    }
                    "size" | "s" => {
                        let (w, h) = av_parse_video_size(&strip_quotes(val))?;
                        f.w = w;
                        f.h = h;
                    }
                    "rate" | "r" => f.frame_rate = av_parse_video_rate(&strip_quotes(val))?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        if f.max <= f.min {
            // "max is same or lower than min"
            return Err(EINVAL);
        }
        let var_names = ["MAX", "MIN", "VAL"];
        for i in 0..4 {
            f.fg_expr[i] = Some(av_expr_parse(&f.fg_str[i], &var_names, &[], &[], &[], &[])?);
        }
        Ok(f)
    }

    /// `config_output()`.
    pub fn configure(&mut self, _in_link: &Link) -> Result<(), i32> {
        if self.w <= 0 || self.h <= 0 || self.frame_rate.num <= 0 || self.frame_rate.den <= 0 {
            return Err(EINVAL);
        }
        self.time_base = av_inv_q(self.frame_rate);
        self.prev_pts = AV_NOPTS_VALUE;
        Ok(())
    }

    /// The output link parameters (`rgba`, `size`).
    pub fn out_link(&self) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = AV_PIX_FMT_RGBA;
        l.w = self.w;
        l.h = self.h;
        l.time_base = self.time_base;
        l
    }

    fn clear_image(&self, out: &mut AVFrame) {
        let bg = u32::from_ne_bytes(self.bg);
        let stride = out.linesize[0].max(0) as usize;
        let w = out.width as usize;
        let h = out.height as usize;
        let buf = out.plane_mut(0);
        for i in 0..h {
            for j in 0..w {
                write32(buf, i * stride + j * 4, bg);
            }
        }
    }

    /// One metadata channel's drawing step (the `for (i = 0; i < 4; i++)`
    /// body of `filter_frame`, plus the shared `x`/`y` computation).
    fn draw_value(&mut self, buf: &mut [u8], stride: usize, i: usize, vf: f32) {
        let min = self.min;
        let max = self.max;
        let values = [f64::from(max), f64::from(min), f64::from(vf)];
        let fg = {
            let e = self.fg_expr[i].as_mut();
            match e {
                Some(e) => cvt_double_to_u32(av_expr_eval(e, &values, &mut ())),
                None => 0,
            }
        };
        let bg = u32::from_ne_bytes(self.bg);

        if i == 0 && (self.x >= self.w || self.slide == 3) {
            if self.slide == 0 || self.slide == 1 {
                self.x = 0;
            }
            if self.slide == 2 {
                self.x = self.w - 1;
                for j in 0..self.h as usize {
                    let row = j * stride;
                    buf.copy_within(row + 4..row + self.w as usize * 4, row);
                }
            } else if self.slide == 3 {
                self.x = 0;
                for j in 0..self.h as usize {
                    let row = j * stride;
                    buf.copy_within(row..row + (self.w as usize - 1) * 4, row + 4);
                }
            } else if self.slide == 0 {
                let bg32 = bg;
                for j in 0..self.h as usize {
                    for k in 0..self.w as usize {
                        write32(buf, j * stride + k * 4, bg32);
                    }
                }
            }
        }

        let x = self.x;
        let y = ((self.h - 1) as f32 * (1.0 - (vf - min) / (max - min))) as i32;

        match self.mode {
            0 => {
                if i == 0 && self.slide > 0 {
                    for j in 0..self.h {
                        write32(buf, j as usize * stride + x as usize * 4, bg);
                    }
                }
                let old = read32(buf, y as usize * stride + x as usize * 4);
                for j in y..self.h {
                    let cur = read32(buf, j as usize * stride + x as usize * 4);
                    let next =
                        read32(buf, (j + 1).min(self.h - 1) as usize * stride + x as usize * 4);
                    if (old != bg && cur != old) || next != old {
                        write32(buf, j as usize * stride + x as usize * 4, fg);
                        break;
                    }
                    write32(buf, j as usize * stride + x as usize * 4, fg);
                }
            }
            1 => {
                if i == 0 && self.slide > 0 {
                    for j in 0..self.h {
                        write32(buf, j as usize * stride + x as usize * 4, bg);
                    }
                }
                write32(buf, y as usize * stride + x as usize * 4, fg);
            }
            _ => {
                if self.first[i] {
                    self.first[i] = false;
                    self.prev_y[i] = y;
                }
                if i == 0 && self.slide > 0 {
                    for j in 0..y {
                        write32(buf, j as usize * stride + x as usize * 4, bg);
                    }
                    for j in (y + 1..self.h).rev() {
                        write32(buf, j as usize * stride + x as usize * 4, bg);
                    }
                }
                if y <= self.prev_y[i] {
                    for j in y..=self.prev_y[i] {
                        write32(buf, j as usize * stride + x as usize * 4, fg);
                    }
                } else {
                    for j in self.prev_y[i]..=y {
                        write32(buf, j as usize * stride + x as usize * 4, fg);
                    }
                }
                self.prev_y[i] = y;
            }
        }
    }

    /// `filter_frame()`: returns the cloned output frame when the C pushes
    /// one, `None` otherwise.
    pub fn filter_frame(&mut self, in_link: &Link, frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if (self.slide != 4 || self.nb_values == 0)
            && (self.out.is_none()
                || self.out.as_ref().is_some_and(|o| o.width != self.w || o.height != self.h))
        {
            let mut o = alloc_video_frame(AV_PIX_FMT_RGBA, self.w, self.h)?;
            self.clear_image(&mut o);
            self.out = Some(o);
        }
        if self.slide != 4 || self.nb_values == 0 {
            if let Some(o) = self.out.as_mut() {
                av_frame_copy_props(o, &frame);
            }
        }

        let mut out = self.out.take();
        {
            let (buf, stride) = match out.as_mut() {
                Some(o) => {
                    let stride = o.linesize[0].max(0) as usize;
                    (o.plane_mut(0), stride)
                }
                None => return Err(EINVAL),
            };
            for i in 0..4 {
                if self.slide == 4 {
                    self.values[i].push(f32::NAN);
                }
                let Some(val_str) = av_dict_get(frame.metadata.as_ref(), &self.key[i], None, 0)
                    .and_then(|e| e.value.clone())
                else {
                    continue;
                };
                let Some(mut vf) = sscanf_f(&val_str) else {
                    continue;
                };
                vf = av_clipf(vf, self.min, self.max);
                if self.slide == 4 {
                    let last = self.values[i].len() - 1;
                    self.values[i][last] = vf;
                    continue;
                }
                self.draw_value(buf, stride, i, vf);
            }
        }
        self.out = out;
        self.nb_values += 1;
        self.x += 1;

        if self.slide == 4 {
            return Ok(None);
        }
        let out_pts = av_rescale_q(frame.pts, in_link.time_base, self.time_base);
        if out_pts == self.prev_pts {
            return Ok(None);
        }
        let mut clone = av_frame_clone(self.out.as_ref().ok_or(EINVAL)?).ok_or(ENOMEM)?;
        clone.pts = out_pts;
        self.prev_pts = out_pts;
        clone.duration = av_rescale_q(frame.duration, in_link.time_base, self.time_base);
        Ok(Some(clone))
    }

    /// `request_frame()` at EOF for `slide=picture`: render the accumulated
    /// values into one frame (once).
    pub fn flush_frame(&mut self) -> Result<Option<AVFrame>, i32> {
        if self.slide != 4 || self.nb_values == 0 {
            return Ok(None);
        }
        self.x = 0;
        let mut l = 0i64;
        let step = (self.nb_values as f32 / self.w as f32).ceil() as i64;
        let mut out = self.out.take().ok_or(EINVAL)?;
        {
            let stride = out.linesize[0].max(0) as usize;
            let buf = out.plane_mut(0);
            for k in 0..self.nb_values as usize {
                for i in 0..4 {
                    let vf = self.values[i][k];
                    if vf.is_nan() {
                        continue;
                    }
                    let values = [f64::from(self.max), f64::from(self.min), f64::from(vf)];
                    let fg = {
                        let e = self.fg_expr[i].as_mut();
                        match e {
                            Some(e) => cvt_double_to_u32(av_expr_eval(e, &values, &mut ())),
                            None => 0,
                        }
                    };
                    let x = self.x;
                    let y = ((self.h - 1) as f32 * (1.0 - (vf - self.min) / (self.max - self.min)))
                        as i32;
                    let bg = u32::from_ne_bytes(self.bg);
                    match self.mode {
                        0 => {
                            let old = read32(buf, y as usize * stride + x as usize * 4);
                            for j in y..self.h {
                                let cur = read32(buf, j as usize * stride + x as usize * 4);
                                let next = read32(
                                    buf,
                                    (j + 1).min(self.h - 1) as usize * stride + x as usize * 4,
                                );
                                if (old != bg && cur != old) || next != old {
                                    write32(buf, j as usize * stride + x as usize * 4, fg);
                                    break;
                                }
                                write32(buf, j as usize * stride + x as usize * 4, fg);
                            }
                        }
                        1 => write32(buf, y as usize * stride + x as usize * 4, fg),
                        _ => {
                            if self.first[i] {
                                self.first[i] = false;
                                self.prev_y[i] = y;
                            }
                            if y <= self.prev_y[i] {
                                for j in y..=self.prev_y[i] {
                                    write32(buf, j as usize * stride + x as usize * 4, fg);
                                }
                            } else {
                                for j in self.prev_y[i]..=y {
                                    write32(buf, j as usize * stride + x as usize * 4, fg);
                                }
                            }
                            self.prev_y[i] = y;
                        }
                    }
                }
                l += 1;
                if l >= step {
                    l = 0;
                    self.x += 1;
                }
            }
        }
        self.nb_values = 0;
        out.pts = 0;
        self.out = Some(out.clone());
        Ok(Some(out))
    }
}

impl FilterInstance for DrawGraphVideoFilter {
    fn name(&self) -> &str {
        "drawgraph"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_PIX_FMT_RGBA]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        DrawGraphVideoFilter::configure(self, link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.filter_frame(link, frame)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for DrawGraphVideoFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.filter_frame(link, frame)?.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link, limit: usize) -> Result<Vec<AVFrame>, i32> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        Ok(self.flush_frame()?.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn yuv_frame(w: i32, h: i32, seed: u8, pts: i64) -> AVFrame {
        let mut f = alloc_video_frame(AV_PIX_FMT_YUV420P, w, h).unwrap();
        f.pts = pts;
        f.duration = 1;
        for p in 0..3 {
            let (pw, ph) = plane_dims(AV_PIX_FMT_YUV420P, w, h, p);
            let ls = f.linesize[p] as usize;
            for y in 0..ph {
                for x in 0..pw {
                    f.plane_mut(p)[y * ls + x] =
                        seed.wrapping_add((p * 17 + x + y * 3) as u8);
                }
            }
        }
        f
    }

    fn video_link() -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = AV_PIX_FMT_YUV420P;
        l.w = 16;
        l.h = 12;
        l.time_base = AVRational::new(1, 5);
        l
    }

    #[test]
    fn reverse_orders_frames() {
        let link = video_link();
        let mut f = ReverseVideoFilter::parse("").unwrap();
        let frames: Vec<AVFrame> = (0..3).map(|i| yuv_frame(16, 12, i as u8, i)).collect();
        for fr in frames {
            assert!(f.push_frame(&link, fr).unwrap().is_empty());
        }
        let out = f.flush(&link, usize::MAX).unwrap();
        assert_eq!(out.len(), 3);
        // Content comes back LIFO, pts/duration are assigned in arrival order.
        assert_eq!(out[0].plane(0)[0], 2);
        assert_eq!(out[1].plane(0)[0], 1);
        assert_eq!(out[2].plane(0)[0], 0);
        assert_eq!(out[0].pts, 0);
        assert_eq!(out[1].pts, 1);
        assert_eq!(out[2].pts, 2);
    }

    #[test]
    fn trim_frame_range() {
        let link = video_link();
        let mut f = TrimVideoFilter::parse("start_frame=1:end_frame=4").unwrap();
        f.configure(&link).unwrap();
        let mut kept = Vec::new();
        for i in 0..6 {
            if let Some(fr) = f.filter_frame(yuv_frame(16, 12, 0, i)).unwrap() {
                kept.push(fr.pts);
            }
        }
        assert_eq!(kept, vec![1, 2, 3]);
    }

    #[test]
    fn trim_duration() {
        let link = video_link();
        let mut f = TrimVideoFilter::parse("duration=0.6").unwrap();
        f.configure(&link).unwrap();
        // duration_tb = 0.6s in 1/5 = 3 ticks.
        let mut kept = Vec::new();
        for i in 0..6 {
            if let Some(fr) = f.filter_frame(yuv_frame(16, 12, 0, i)).unwrap() {
                kept.push(fr.pts);
            }
        }
        assert_eq!(kept, vec![0, 1, 2]);
    }

    #[test]
    fn loop_repeats() {
        let link = video_link();
        let mut f = LoopVideoFilter::parse("loop=2:size=2").unwrap();
        let mut n = 0;
        for i in 0..4 {
            n += f.push_frame(&link, yuv_frame(16, 12, 0, i)).unwrap().len();
        }
        n += f.flush(&link, usize::MAX).unwrap().len();
        // 4 inputs + 2 cached pushes while queued + 2 drains at EOF.
        assert_eq!(n, 8);
        assert_eq!(f.loop_count, 0);
    }

    #[test]
    fn select_even_frames() {
        let link = video_link();
        let mut f = SelectVideoFilter::parse("expr=not(mod(n\\,2))").unwrap();
        f.configure(&link).unwrap();
        let mut kept = Vec::new();
        for i in 0..6 {
            if let Some(fr) = f.filter_frame(&link, yuv_frame(16, 12, 0, i)).unwrap() {
                kept.push(fr.pts);
            }
        }
        assert_eq!(kept, vec![0, 2, 4]);
    }

    #[test]
    fn drawgraph_options() {
        let f = DrawGraphVideoFilter::parse("").unwrap();
        assert_eq!(f.mode, 2);
        assert_eq!(f.slide, 0);
        assert_eq!(f.w, 900);
        assert_eq!(f.h, 256);
        assert_eq!(f.bg, [255, 255, 255, 255]);
        assert_eq!(f.frame_rate, AVRational::new(25, 1));
        let f = DrawGraphVideoFilter::parse(
            "m1=x:m2=y:m3=z:m4=w:bg=black:min=-2:max=3:mode=dot:slide=picture:s=32x16:r=10",
        )
        .unwrap();
        assert_eq!(f.key[0], "x");
        assert_eq!(f.key[3], "w");
        assert_eq!(f.bg, [0, 0, 0, 255]);
        assert_eq!(f.min, -2.0);
        assert_eq!(f.max, 3.0);
        assert_eq!(f.mode, 1);
        assert_eq!(f.slide, 4);
        assert_eq!((f.w, f.h), (32, 16));
        assert_eq!(f.frame_rate, AVRational::new(10, 1));
        assert!(DrawGraphVideoFilter::parse("min=1:max=1").is_err());
        assert!(DrawGraphVideoFilter::parse("mode=bogus").is_err());
    }

    #[test]
    fn select_multiple_outputs() {
        let link = video_link();
        // expr=2 routes to output 1: dropped by the single-output model.
        let mut f = SelectVideoFilter::parse("outputs=2:expr=2").unwrap();
        f.configure(&link).unwrap();
        assert!(f.filter_frame(&link, yuv_frame(16, 12, 0, 0)).unwrap().is_none());
        assert_eq!(f.select_out, 1);
        // expr=0.5 -> ceil(0.5) = 1 -> output 0, kept.
        let mut f = SelectVideoFilter::parse("outputs=2:expr=0.5").unwrap();
        f.configure(&link).unwrap();
        assert!(f.filter_frame(&link, yuv_frame(16, 12, 0, 0)).unwrap().is_some());
        assert_eq!(f.select_out, 0);
        // expr=0 drops.
        let mut f = SelectVideoFilter::parse("expr=0").unwrap();
        f.configure(&link).unwrap();
        assert!(f.filter_frame(&link, yuv_frame(16, 12, 0, 0)).unwrap().is_none());
        assert_eq!(f.select_out, -1);
    }

    #[test]
    fn loop_size0_passthrough() {
        let link = video_link();
        let mut f = LoopVideoFilter::parse("loop=2").unwrap();
        assert!(f.check_size());
        let out = f.push_frame(&link, yuv_frame(16, 12, 0, 7)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pts, 7);
    }

    #[test]
    fn reverse_empty_flush() {
        let link = video_link();
        let mut f = ReverseVideoFilter::parse("").unwrap();
        assert!(f.flush(&link, usize::MAX).unwrap().is_empty());
        assert!(ReverseVideoFilter::parse("x=1").is_err());
    }

    #[test]
    fn args_positional() {
        // Bare duration numbers are seconds (av_parse_time).
        let f = TrimVideoFilter::parse("1:4").unwrap();
        assert_eq!(f.start_time, 1_000_000);
        assert_eq!(f.end_time, 4_000_000);
    }
}
