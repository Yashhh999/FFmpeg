//! Filter batch 23: cropdetect, fieldhint, freezedetect, greyedge and il
//! (wave-75).
//!
//! Clean-room ports of `libavfilter/vf_cropdetect.c` (with
//! `libavfilter/edge_common.c`, `libavfilter/edge_template.c`),
//! `libavfilter/vf_fieldhint.c`, `libavfilter/vf_freezedetect.c` (with
//! `libavfilter/scene_sad.c`), `libavfilter/vf_colorconstancy.c` (the
//! `greyedge` filter) and `libavfilter/vf_il.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING, and the system ffmpeg 9.1 on PATH exposes all five filters
//! (`cropdetect`, `fieldhint`, `freezedetect`, `greyedge`, `il`). All five
//! are deterministic scalar filters. `cropdetect` and `freezedetect` are
//! metadata-only filters whose frames pass through unchanged (their
//! computed values are compared against the oracle's own metadata);
//! `fieldhint`, `greyedge` and `il` transform pixels and are compared
//! byte-exactly.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `cropdetect`:
//!   - `limit` (float, default 24/255, range 0..65535) - threshold below
//!     which a pixel counts as black.
//!   - `round` (int, default 16, range 0..INT_MAX) - width/height
//!     divisibility; values `<= 1` become 16 and an odd value is doubled.
//!   - `reset`/`reset_count` (int, default 0, range 0..INT_MAX) - reset the
//!     detection window every N frames.
//!   - `skip` (int, default 2, range 0..INT_MAX) - initial frames skipped.
//!   - `max_outliers` (int, default 0, range 0..INT_MAX) - tolerated
//!     outlier lines.
//!   - `mode` (int, default `black` = 0, range 0..1, unit `mode`):
//!     `black`=0, `mvedges`=1.
//!   - `high`/`low` (float, defaults 25/255 and 15/255, range 0..1) - edge
//!     hysteresis thresholds for `mvedges`.
//!   - `mv_threshold` (int, default 8, range 0..100) - minimum motion
//!     vector magnitude for `mvedges`.
//!   - Positional: `limit round reset skip max_outliers mode high low
//!     mv_threshold`.
//! * `fieldhint`:
//!   - `hint` (string, no default) - hint file path; required.
//!   - `mode` (int, default `absolute` = 0, range 0..2, unit `mode`):
//!     `absolute`=0, `relative`=1, `pattern`=2.
//!   - Positional: `hint mode`.
//! * `freezedetect`:
//!   - `n`/`noise` (double, default 0.001, range 0..1) - noise tolerance.
//!   - `d`/`duration` (duration, default 2 s, range 0..INT64_MAX) - minimum
//!     frozen duration; accepts `av_parse_time` duration syntax.
//!   - Positional: `n d`.
//! * `greyedge` (from `vf_colorconstancy.c`):
//!   - `difford` (int, default 1, range 0..2) - differentiation order.
//!   - `minknorm` (int, default 1, range 0..20) - Minkowski norm (0 = max).
//!   - `sigma` (double, default 1, range 0..1024) - Gaussian sigma.
//!   - Positional: `difford minknorm sigma`.
//! * `il`:
//!   - `luma_mode`/`l` (int, default `none` = 0, range 0..2, unit
//!     `luma_mode`): `none`=0, `interleave`/`i`=1, `deinterleave`/`d`=2.
//!   - `chroma_mode`/`c` (int, default 0, same unit values).
//!   - `alpha_mode`/`a` (int, default 0, same unit values).
//!   - `luma_swap`/`ls`, `chroma_swap`/`cs`, `alpha_swap`/`as` (bool,
//!     default 0).
//!   - Positional: `luma_mode chroma_mode alpha_mode luma_swap
//!     chroma_swap alpha_swap`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `cropdetect`: `yuv420p yuvj420p yuv422p yuvj422p yuv444p yuvj444p
//!   yuv411p gray yuv440p yuv410p nv12 nv21 rgb24 bgr24 rgba bgra` (the
//!   8-bit members of its `pix_fmts[]`; every 9..16-bit member is
//!   rejected, see limits).
//! * `fieldhint`: every format without the BITSTREAM, HWACCEL or PAL
//!   flags; the row copies are bytewise, so the same code covers every
//!   depth (only 8-bit is oracle-tested).
//! * `freezedetect`: `yuv420p yuyv422 rgb24 bgr24 yuv422p yuv444p yuv410p
//!   yuv411p gray yuvj420p yuvj422p yuvj444p uyvy422 nv12 nv21 argb rgba
//!   abgr bgra yuv440p yuvj440p yuva420p ya8 gbrp yuva422p yuva444p nv16
//!   yvyu422 gbrap yuvj411p` (the 8-bit members of its `pix_fmts[]`; the
//!   9..16-bit members are rejected).
//! * `greyedge`: `gbrp` only (upstream `FILTER_SINGLE_PIXFMT`).
//! * `il`: every format without the PALETTE or HWACCEL flags; the row
//!   copies are bytewise, so the same code covers every depth (only 8-bit
//!   is oracle-tested).
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. The skipped template paths are:
//!   `ff_scene_sad16_c` in scene_sad.c, `ff_sobel_16`/`ff_gaussian_blur_16`
//!   in edge_template.c and the `uint16_t` branches of cropdetect's
//!   `checkline`. Formats whose sample depth is above 8 are rejected at
//!   configure time by `cropdetect`, `freezedetect` and `greyedge`; `il`
//!   and `fieldhint` have no depth-specific code (bytewise plane copies),
//!   so they accept every format their upstream flag check allows.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates are not modelled by
//!   this crate's filter API: options apply at configure time.
//! * `cropdetect` writes `lavfi.cropdetect.{x1,x2,y1,y2,w,h,x,y}` metadata
//!   (and `lavfi.cropdetect.limit`, C `%f`) on every processed frame and
//!   exposes the values as public fields. `mode=mvedges` is fully ported
//!   (edge_common included), but the oracle cannot attach motion vectors to
//!   a rawvideo input; the no-motion-vector branch is oracle-tested, the
//!   vector branch only has unit coverage of the edge helpers. For packed
//!   formats (>1 byte per pixel) upstream's `mvedges` path reads bytes the
//!   Gaussian blur never wrote; the port keeps the literal indexing (the
//!   buffer is zero-initialised, upstream's is uninitialised).
//! * `cropdetect`'s `checkline` reads up to three bytes past the last row
//!   for packed formats near the bottom edge (upstream relies on frame
//!   padding); the port treats missing bytes as zero.
//! * `fieldhint` reads the hint file at configure time instead of upstream's
//!   `init` (same EINVAL on a missing/unopenable file). Frames are delayed by
//!   two and one extra frame is flushed at EOF exactly like the C
//!   `request_frame` drain; the single-frame [`FilterInstance`] path returns
//!   `AVERROR(EAGAIN)` while the C filter would emit nothing.
//!   `absolute` mode's frame counters mirror `AVFilterLink.frame_count_in/
//!   out` (input index `k`, already-sent output frames `k-1`). Odd plane
//!   heights make upstream copy one row past the plane (into uninitialised
//!   padding); the port drops those rows and leaves them zeroed.
//! * `freezedetect` models `AVFilterLink.frame_rate` with a public
//!   `frame_rate` field (default `0/1`); it is only consulted when a
//!   timestamp is missing or discontinuous (that path has no oracle case:
//!   rawvideo always carries timestamps). Timestamp metadata strings are
//!   produced by a literal port of `av_ts_make_time_string2()` (including
//!   its trailing-zero stripping quirks).
//! * `greyedge` is slice-threaded in upstream; with one job the per-plane
//!   sums are accumulated in one slice, so the oracle matches. It accepts
//!   only `gbrp` and only 8-bit samples.
//! * `il` leaves the last row untouched for odd plane heights (upstream
//!   leaves it uninitialised); tests use even heights.
//! * Timeline support (`AVFILTER_FLAG_SUPPORT_TIMELINE_*`,
//!   `ctx->is_disabled`) and dynamic frame parameters are not modelled by
//!   this crate's filter API.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision,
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
    clippy::needless_late_init,
    clippy::explicit_iter_loop,
    clippy::must_use_candidate,
    clippy::unnecessary_literal_bound,
    clippy::suboptimal_flops,
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::if_same_then_else,
    clippy::int_plus_one,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::option_if_let_else,
    clippy::struct_excessive_bools,
    clippy::match_same_arms,
    clippy::unused_self,
    clippy::unnecessary_wraps,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::verbose_bit_mask,
    clippy::assert_is_empty,
    clippy::approx_constant,
    clippy::nonminimal_bool,
    clippy::needless_pass_by_value,
    clippy::items_after_statements,
    clippy::redundant_closure,
    clippy::identity_op,
    clippy::erasing_op,
    clippy::eq_op,
    clippy::modulo_one,
    clippy::unnecessary_cast,
    clippy::assign_op_pattern,
    clippy::precedence,
    clippy::upper_case_acronyms,
    clippy::field_reassign_with_default,
    clippy::while_immutable_condition,
    clippy::never_loop
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::{AVERROR_BUG, AVERROR_INVALIDDATA};
use rustmpeg_util::frame_side_data;
use rustmpeg_util::opt::{av_dict_set, av_dict_set_int};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVBuffer, AVFrame, AVRational, av_clip_uint8, av_frame_clone,
    av_frame_copy_props, av_image_fill_linesizes, av_image_get_linesize, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get, av_rescale_q,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const ERANGE: i32 = -34;

const AV_TIME_BASE_Q: AVRational = AVRational {
    num: 1,
    den: 1_000_000,
};

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`avfilter.c:process_options` + `av_opt_set_from_string`).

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

/// `AV_OPT_TYPE_INT` value parsing: the C parses a double expression and
/// stores `llrint(value)` after checking the range against the double.
fn parse_int_opt(s: &str, min: f64, max: f64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked as a double).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_INT` with a named-constant unit (`set_string_number` tries
/// the child constants matching `unit` before parsing a number).
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// `AV_OPT_TYPE_BOOL` value parsing (`0`/`1`, with the `true`/`false` names).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Ok(parse_int_opt(t, 0.0, 1.0)? != 0),
    }
}

/// `AV_OPT_TYPE_DURATION` value parsing: the duration branch of
/// `av_parse_time()` (`[HH:]MM:SS[.m...]`, `MM:SS[.m...]`, `S+[.m...]`
/// with optional `s`/`ms`/`us` suffix, microseconds).
fn parse_duration_opt(s: &str) -> Result<i64, i32> {
    let text = strip_quotes(s);
    let mut p = text.trim();
    let mut negative = false;
    if let Some(rest) = p.strip_prefix('-') {
        negative = true;
        p = rest;
    }

    let mut t: i64;
    let mut q: &str;
    if let Some((h, m, sec, rest)) = parse_hms(p) {
        t = i64::from(h) * 3600 + i64::from(m) * 60 + i64::from(sec);
        q = rest;
    } else if let Some((m, sec, rest)) = parse_ms(p) {
        t = i64::from(m) * 60 + i64::from(sec);
        q = rest;
    } else {
        let (v, rest) = strtoll_prefix(p).ok_or(EINVAL)?;
        t = v;
        q = rest;
    }

    let mut microseconds: i64 = 0;
    if let Some(rest) = q.strip_prefix('.') {
        q = rest;
        let mut n: i64 = 100_000;
        while n >= 1 {
            let Some(c) = q.chars().next() else { break };
            if !c.is_ascii_digit() {
                break;
            }
            microseconds += n * i64::from(c as u8 - b'0');
            q = &q[1..];
            n /= 10;
        }
        while q.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            q = &q[1..];
        }
    }

    let mut suffix: i64 = 1_000_000;
    if let Some(rest) = q.strip_prefix("ms") {
        suffix = 1000;
        microseconds /= 1000;
        q = rest;
    } else if let Some(rest) = q.strip_prefix("us") {
        suffix = 1;
        microseconds = 0;
        q = rest;
    } else if let Some(rest) = q.strip_prefix('s') {
        q = rest;
    }

    if !q.is_empty() {
        return Err(EINVAL);
    }

    t = t.checked_mul(suffix).ok_or(ERANGE)?;
    t = t.checked_add(microseconds).ok_or(ERANGE)?;
    if t == i64::MIN && negative {
        return Err(ERANGE);
    }
    Ok(if negative { -t } else { t })
}

/// `[%J:%M:%S]` prefix parser (`date_get_num(0, INT_MAX, 4)` for J).
fn parse_hms(p: &str) -> Option<(i32, i32, i32, &str)> {
    let (h, rest) = date_get_num(p, 0, i32::MAX, 4)?;
    let rest = rest.strip_prefix(':')?;
    let (m, rest) = date_get_num(rest, 0, 59, 2)?;
    let rest = rest.strip_prefix(':')?;
    let (s, rest) = date_get_num(rest, 0, 59, 2)?;
    Some((h, m, s, rest))
}

fn parse_ms(p: &str) -> Option<(i32, i32, &str)> {
    let (m, rest) = date_get_num(p, 0, 59, 2)?;
    let rest = rest.strip_prefix(':')?;
    let (s, rest) = date_get_num(rest, 0, 59, 2)?;
    Some((m, s, rest))
}

fn date_get_num(p: &str, n_min: usize, n_max: i32, m: usize) -> Option<(i32, &str)> {
    let mut val: i32 = 0;
    let mut i = 0usize;
    let bytes = p.as_bytes();
    while i < m && i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val
            .wrapping_mul(10)
            .wrapping_add(i32::from(bytes[i] - b'0'));
        i += 1;
    }
    if i < n_min || val > n_max {
        return None;
    }
    Some((val, &p[i..]))
}

fn strtoll_prefix(p: &str) -> Option<(i64, &str)> {
    let p = p.trim_start();
    let mut end = 0usize;
    let bytes = p.as_bytes();
    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
        end += 1;
    }
    let start_digits = end;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == start_digits {
        return None;
    }
    let v: i64 = p[..end].parse().ok()?;
    Some((v, &p[end..]))
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:process_options`: a bare segment takes the next positional
/// name (the first option of every distinct offset in table order); once an
/// explicit `key=value` segment is seen all remaining shorthand is rejected.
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

// ------------------------------------------------------- video plumbing

fn is_alpha_plane(d: &rustmpeg_util::PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &rustmpeg_util::PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !is_alpha_plane(d, p) {
        if d.log2_chroma_w > 0 {
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

fn frame_alloc_planes(f: &mut AVFrame, fmt: i32, w: i32, h: i32) -> Result<(), i32> {
    let d = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
    let linesizes = av_image_fill_linesizes(fmt, w).map_err(|_| EINVAL)?;
    f.width = w;
    f.height = h;
    f.format = fmt;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let size = linesizes[p].max(0) as usize * ph;
        f.linesize[p] = linesizes[p];
        f.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; size]));
    }
    Ok(())
}

/// Allocate a zeroed video frame with tight linesizes.
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    let mut f = AVFrame::new();
    frame_alloc_planes(&mut f, fmt, w, h)?;
    Ok(f)
}

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &rustmpeg_util::PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

// ====================================================================== il

const IL_NONE: i32 = 0;
const IL_INTERLEAVE: i32 = 1;
const IL_DEINTERLEAVE: i32 = 2;

const IL_MODE_NAMES: &[(&str, i64)] = &[
    ("none", 0),
    ("interleave", 1),
    ("i", 1),
    ("deinterleave", 2),
    ("d", 2),
];

/// `vf_il.c` - deinterleave or interleave fields.
pub struct IlFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `luma_mode` (0 none, 1 interleave, 2 deinterleave).
    pub luma_mode: i32,
    /// `chroma_mode`.
    pub chroma_mode: i32,
    /// `alpha_mode`.
    pub alpha_mode: i32,
    /// `luma_swap`.
    pub luma_swap: bool,
    /// `chroma_swap`.
    pub chroma_swap: bool,
    /// `alpha_swap`.
    pub alpha_swap: bool,
    nb_planes: usize,
    linesize: [i32; 4],
    chroma_height: i32,
    has_alpha: bool,
    width: i32,
    height: i32,
    format: i32,
    configured: bool,
}

impl IlFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma_mode: IL_NONE,
            chroma_mode: IL_NONE,
            alpha_mode: IL_NONE,
            luma_swap: false,
            chroma_swap: false,
            alpha_swap: false,
            nb_planes: 0,
            linesize: [0; 4],
            chroma_height: 0,
            has_alpha: false,
            width: 0,
            height: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "luma_mode",
                "chroma_mode",
                "alpha_mode",
                "luma_swap",
                "chroma_swap",
                "alpha_swap",
            ],
            |k, v| {
                match k {
                    "luma_mode" | "l" => {
                        s.luma_mode = parse_int_named(v, IL_MODE_NAMES, 0.0, 2.0)? as i32;
                    }
                    "chroma_mode" | "c" => {
                        s.chroma_mode = parse_int_named(v, IL_MODE_NAMES, 0.0, 2.0)? as i32;
                    }
                    "alpha_mode" | "a" => {
                        s.alpha_mode = parse_int_named(v, IL_MODE_NAMES, 0.0, 2.0)? as i32;
                    }
                    "luma_swap" | "ls" => s.luma_swap = parse_bool_opt(v)?,
                    "chroma_swap" | "cs" => s.chroma_swap = parse_bool_opt(v)?,
                    "alpha_swap" | "as" => s.alpha_swap = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }
}

/// `interleave()` from vf_il.c for one plane.
fn il_interleave(
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    w: usize,
    h: usize,
    mode: i32,
    swap: bool,
) -> Result<(), i32> {
    let a = usize::from(swap);
    let b = 1 - a;
    let m = h >> 1;
    let mut copy = |drow: usize, srow: usize| -> Result<(), i32> {
        let d0 = drow.checked_mul(dst_linesize).ok_or(EINVAL)?;
        let s0 = srow.checked_mul(src_linesize).ok_or(EINVAL)?;
        if d0 + w > dst.len() || s0 + w > src.len() {
            return Err(EINVAL);
        }
        dst[d0..d0 + w].copy_from_slice(&src[s0..s0 + w]);
        Ok(())
    };
    match mode {
        IL_DEINTERLEAVE => {
            for y in 0..m {
                copy(y, y * 2 + a)?;
                copy(y + m, y * 2 + b)?;
            }
        }
        IL_NONE => {
            for y in 0..m {
                copy(y * 2, y * 2 + a)?;
                copy(y * 2 + 1, y * 2 + b)?;
            }
        }
        IL_INTERLEAVE => {
            for y in 0..m {
                copy(y * 2 + a, y)?;
                copy(y * 2 + b, y + m)?;
            }
        }
        _ => {}
    }
    Ok(())
}

impl FilterInstance for IlFilter {
    fn name(&self) -> &str {
        "il"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if d.flags & (AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_HWACCEL) != 0 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.has_alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
        self.linesize = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.chroma_height = ceil_rshift(link.h, d.log2_chroma_h);
        self.width = link.w;
        self.height = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.width, self.height)?;
        av_frame_copy_props(&mut out, &frame);
        let h = self.height.max(0) as usize;
        let ch = self.chroma_height.max(0) as usize;
        let nb = self.nb_planes;
        let alpha = usize::from(self.has_alpha);

        {
            let dst_ls = out.linesize[0].max(0) as usize;
            let src_ls = frame.linesize[0].max(0) as usize;
            il_interleave(
                out.plane_mut(0),
                dst_ls,
                frame.plane(0),
                src_ls,
                self.linesize[0].max(0) as usize,
                h,
                self.luma_mode,
                self.luma_swap,
            )?;
        }
        for comp in 1..nb.saturating_sub(alpha) {
            let dst_ls = out.linesize[comp].max(0) as usize;
            let src_ls = frame.linesize[comp].max(0) as usize;
            il_interleave(
                out.plane_mut(comp),
                dst_ls,
                frame.plane(comp),
                src_ls,
                self.linesize[comp].max(0) as usize,
                ch,
                self.chroma_mode,
                self.chroma_swap,
            )?;
        }
        if self.has_alpha {
            let comp = nb - 1;
            let dst_ls = out.linesize[comp].max(0) as usize;
            let src_ls = frame.linesize[comp].max(0) as usize;
            il_interleave(
                out.plane_mut(comp),
                dst_ls,
                frame.plane(comp),
                src_ls,
                self.linesize[comp].max(0) as usize,
                h,
                self.alpha_mode,
                self.alpha_swap,
            )?;
        }
        Ok(out)
    }
}

// ============================================================ freezedetect

/// `ff_scene_sad_c()` (8-bit).
fn scene_sad8(a: &[u8], la: usize, b: &[u8], lb: usize, w: usize, h: usize) -> u64 {
    let mut sad = 0u64;
    for y in 0..h {
        for x in 0..w {
            let d = i32::from(a[y * la + x]) - i32::from(b[y * lb + x]);
            sad += d.unsigned_abs() as u64;
        }
    }
    sad
}

/// 8-bit members of `vf_freezedetect.c`'s `pix_fmts[]`.
const FREEZEDETECT_FORMATS8: &[&str] = &[
    "yuv420p", "yuyv422", "rgb24", "bgr24", "yuv422p", "yuv444p", "yuv410p", "yuv411p", "gray",
    "yuvj420p", "yuvj422p", "yuvj444p", "uyvy422", "nv12", "nv21", "argb", "rgba", "abgr", "bgra",
    "yuv440p", "yuvj440p", "yuva420p", "ya8", "gbrp", "yuva422p", "yuva444p", "nv16", "yvyu422",
    "gbrap", "yuvj411p",
];

const AV_TS_MAX_STRING_SIZE: usize = 32;

/// `av_ts_make_time_string2()` (libavutil/timestamp.c), including its
/// trailing-zero stripping quirks (`buf[0]` in the second loop).
fn av_ts_make_time_string(ts: i64, tb: AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = tb.q2d() * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        ((-log) + 5.0) as usize
    } else {
        6
    };
    let mut buf: Vec<u8> = format!("{val:.precision$}").into_bytes();
    let ret = buf.len();
    let mut last = ret.min(AV_TS_MAX_STRING_SIZE - 1) - 1;
    while last > 0 && buf[last] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last] != b'f' && (buf[last] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    buf.truncate(last + 1);
    String::from_utf8(buf).expect("timestamp is ASCII")
}

/// `vf_freezedetect.c` - detect frozen intervals and attach their metadata.
pub struct FreezeDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `n`/`noise` (0..1, default 0.001).
    pub noise: f64,
    /// `d`/`duration` in AV_TIME_BASE units (default 2 s).
    pub duration: i64,
    /// `AVFilterLink.frame_rate` bookkeeping for the pts-discontinuity path.
    pub frame_rate: AVRational,
    width: [usize; 4],
    height: [usize; 4],
    bitdepth: i32,
    reference_frame: Option<AVFrame>,
    reference_n: i64,
    /// Number of frames seen so far.
    pub n: i64,
    /// Whether the previous frame was frozen.
    pub frozen: bool,
    /// Last metadata values written (`None` when the key was not set).
    pub freeze_start: Option<String>,
    pub freeze_duration: Option<String>,
    pub freeze_end: Option<String>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl FreezeDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            noise: 0.001,
            duration: 2_000_000,
            frame_rate: AVRational { num: 0, den: 1 },
            width: [0; 4],
            height: [0; 4],
            bitdepth: 0,
            reference_frame: None,
            reference_n: 0,
            n: 0,
            frozen: false,
            freeze_start: None,
            freeze_duration: None,
            freeze_end: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["n", "d"], |k, v| {
            match k {
                "n" | "noise" => s.noise = parse_double_opt(v, 0.0, 1.0)?,
                "d" | "duration" => {
                    let d = parse_duration_opt(v)?;
                    if d < 0 {
                        return Err(EINVAL);
                    }
                    s.duration = d;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn is_frozen(&self, reference: &AVFrame, frame: &AVFrame) -> bool {
        let mut sad = 0u64;
        let mut count = 0u64;
        for plane in 0..4 {
            if self.width[plane] > 0 {
                let w = self.width[plane];
                let h = self.height[plane];
                let a = frame.plane(plane);
                let b = reference.plane(plane);
                let la = frame.linesize[plane].max(0) as usize;
                let lb = reference.linesize[plane].max(0) as usize;
                sad += scene_sad8(a, la, b, lb, w, h);
                count += (w as u64) * (h as u64);
            }
        }
        if count == 0 {
            return false;
        }
        let mafd = sad as f64 / count as f64 / ((1u64 << self.bitdepth) as f64);
        mafd <= self.noise
    }

    fn set_meta(frame: &mut AVFrame, key: &str, value: &str) {
        av_dict_set(&mut frame.metadata, Some(key), Some(value), 0);
    }
}

impl FilterInstance for FreezeDetectFilter {
    fn name(&self) -> &str {
        "freezedetect"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, FREEZEDETECT_FORMATS8) {
            return Err(EINVAL);
        }
        self.bitdepth = d.comp[0].depth;
        for plane in 0..4 {
            let line_size =
                av_image_get_linesize(link.format, link.w, plane).map_err(|_| EINVAL)?;
            self.width[plane] = (line_size >> i32::from(self.bitdepth > 8)) as usize;
            self.height[plane] = (link.h
                >> if plane == 1 || plane == 2 {
                    d.log2_chroma_h
                } else {
                    0
                })
            .max(0) as usize;
        }
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.n += 1;
        let mut frozen = false;
        if let Some(reference) = self.reference_frame.as_ref() {
            let duration = if reference.pts == AV_NOPTS_VALUE
                || frame.pts == AV_NOPTS_VALUE
                || frame.pts < reference.pts
            {
                if self.frame_rate.num > 0 {
                    av_rescale_q(
                        self.n - self.reference_n,
                        self.frame_rate.inv_q(),
                        AV_TIME_BASE_Q,
                    )
                } else {
                    0
                }
            } else {
                av_rescale_q(frame.pts - reference.pts, link.time_base, AV_TIME_BASE_Q)
            };

            let frozen_local = self.is_frozen(reference, &frame);
            frozen = frozen_local;
            if duration >= self.duration {
                if !self.frozen {
                    let v = av_ts_make_time_string(reference.pts, link.time_base);
                    Self::set_meta(&mut frame, "lavfi.freezedetect.freeze_start", &v);
                    self.freeze_start = Some(v);
                }
                if !frozen {
                    let v = av_ts_make_time_string(duration, AV_TIME_BASE_Q);
                    Self::set_meta(&mut frame, "lavfi.freezedetect.freeze_duration", &v);
                    self.freeze_duration = Some(v);
                    let v = av_ts_make_time_string(frame.pts, link.time_base);
                    Self::set_meta(&mut frame, "lavfi.freezedetect.freeze_end", &v);
                    self.freeze_end = Some(v);
                }
                self.frozen = frozen;
            }
        }

        if !frozen {
            self.reference_frame = av_frame_clone(&frame);
            if self.reference_frame.is_none() {
                return Err(-12); // ENOMEM
            }
            self.reference_n = self.n;
        }
        Ok(frame)
    }
}

// ============================================================== cropdetect

const MODE_BLACK: i32 = 0;
const MODE_MV_EDGES: i32 = 1;

const DIRECTION_45UP: i8 = 0;
const DIRECTION_45DOWN: i8 = 1;
const DIRECTION_HORIZONTAL: i8 = 2;
const DIRECTION_VERTICAL: i8 = 3;

/// 8-bit members of `vf_cropdetect.c`'s `pix_fmts[]`.
const CROPDETECT_FORMATS8: &[&str] = &[
    "yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv444p", "yuvj444p", "yuv411p", "gray",
    "yuv440p", "yuv410p", "nv12", "nv21", "rgb24", "bgr24", "rgba", "bgra",
];

/// `vf_cropdetect.c` - auto-detect the crop size and attach it as metadata.
pub struct CropDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `limit` (default 24/255).
    pub limit: f32,
    limit_upscaled: f32,
    /// `round` (default 16).
    pub round: i32,
    /// `skip` (default 2).
    pub skip: i32,
    /// `reset`/`reset_count` (default 0).
    pub reset_count: i32,
    /// `max_outliers` (default 0).
    pub max_outliers: i32,
    /// `mode` (`black`=0, `mvedges`=1).
    pub mode: i32,
    /// `mv_threshold` (default 8).
    pub mv_threshold: i32,
    /// `high` (default 25/255).
    pub high: f32,
    /// `low` (default 15/255).
    pub low: f32,
    /// Detected box (before rounding).
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    /// Rounded crop.
    pub w: i32,
    pub h: i32,
    pub x: i32,
    pub y: i32,
    frame_nb: i32,
    max_pixsteps: [i32; 4],
    bitdepth: i32,
    low_u8: u8,
    high_u8: u8,
    window_size: i32,
    filterbuf: Vec<u8>,
    tmpbuf: Vec<u8>,
    gradients: Vec<u16>,
    directions: Vec<i8>,
    bboxes: [Vec<i32>; 4],
    width: i32,
    height: i32,
    format: i32,
    configured: bool,
}

/// `checkline()` from vf_cropdetect.c (8/16-bit); reads past the plane end
/// are treated as zero here (upstream reads frame padding).
fn crop_checkline(src: &[u8], stride: usize, mut pos: usize, len: i32, bpp: i32) -> i32 {
    let mut total: i32 = 0;
    let mut div: i32 = len;
    let mut len = len;
    let at = |i: usize| -> i32 { if i < src.len() { i32::from(src[i]) } else { 0 } };
    let at16 = |i: usize| -> i32 {
        if i + 1 < src.len() {
            i32::from(u16::from_le_bytes([src[i], src[i + 1]]))
        } else {
            0
        }
    };
    match bpp {
        1 => {
            while len >= 8 {
                total = total.wrapping_add(
                    at(pos)
                        .wrapping_add(at(pos + stride))
                        .wrapping_add(at(pos + 2 * stride))
                        .wrapping_add(at(pos + 3 * stride))
                        .wrapping_add(at(pos + 4 * stride))
                        .wrapping_add(at(pos + 5 * stride))
                        .wrapping_add(at(pos + 6 * stride))
                        .wrapping_add(at(pos + 7 * stride)),
                );
                pos += 8 * stride;
                len -= 8;
            }
            while len > 0 {
                total = total.wrapping_add(at(pos));
                pos += stride;
                len -= 1;
            }
        }
        2 => {
            let stride = stride >> 1;
            let mut pos16 = pos / 2;
            while len >= 8 {
                let mut row = 0i32;
                for k in 0..8 {
                    row = row.wrapping_add(at16((pos16 + k * stride) * 2));
                }
                total = total.wrapping_add(row);
                pos16 += 8 * stride;
                len -= 8;
            }
            while len > 0 {
                total = total.wrapping_add(at16(pos16 * 2));
                pos16 += stride;
                len -= 1;
            }
        }
        3 | 4 => {
            while len >= 4 {
                let mut v = 0i32;
                for k in 0..4 {
                    let p = pos + k * stride;
                    v = v
                        .wrapping_add(at(p))
                        .wrapping_add(at(p + 1))
                        .wrapping_add(at(p + 2));
                }
                total = total.wrapping_add(v);
                pos += 4 * stride;
                len -= 4;
            }
            while len > 0 {
                total = total
                    .wrapping_add(at(pos))
                    .wrapping_add(at(pos + 1))
                    .wrapping_add(at(pos + 2));
                pos += stride;
                len -= 1;
            }
            div = div.wrapping_mul(3);
        }
        _ => {}
    }
    if div == 0 {
        return 0;
    }
    total / div
}

/// One `FIND()` loop: returns `Some(last_y)` when the outlier budget is
/// exceeded (C assigns `DST = last_y` and breaks), `None` otherwise.
fn crop_find(
    data: &[u8],
    linesize: usize,
    bpp: i32,
    limit: i32,
    max_outliers: i32,
    from: i32,
    inc: i32,
    bound: i32,
    step0: i32,
    len: i32,
) -> Option<i32> {
    let mut outliers = 0;
    let mut last_y = from;
    let mut y = from;
    loop {
        let keep_going = if inc > 0 { y < bound } else { y > bound };
        if !keep_going {
            break;
        }
        let pos = (i64::from(step0) * i64::from(y)) as usize;
        if crop_checkline(data, linesize, pos, len, bpp) > limit {
            outliers += 1;
            if outliers > max_outliers {
                return Some(last_y);
            }
        } else {
            last_y = y + inc;
        }
        y += inc;
    }
    None
}

/// `checkline_edge()`.
fn crop_checkline_edge(base: &[u8], mut pos: usize, stride: usize, len: i32) -> bool {
    let mut len = len;
    while len > 0 {
        if pos < base.len() && base[pos] != 0 {
            return false;
        }
        pos += stride;
        len -= 1;
    }
    true
}

/// One `FIND_EDGE()` loop (post-loop assignment included).
fn crop_find_edge(
    base: &[u8],
    step0: i32,
    step1: usize,
    len: i32,
    from: i32,
    inc: i32,
    bound: i32,
) -> i32 {
    let mut last_y = from;
    let mut y = from;
    loop {
        let keep_going = if inc > 0 { y < bound } else { y >= bound };
        if !keep_going {
            break;
        }
        let pos = (i64::from(step0) * i64::from(y)) as usize;
        if crop_checkline_edge(base, pos, step1, len) {
            if last_y + inc == y {
                return y;
            }
            last_y = y;
        }
        y += inc;
    }
    y - inc
}

/// `get_rounded_direction()`.
fn get_rounded_direction(mut gx: i32, mut gy: i32) -> i8 {
    if gx != 0 {
        if gx < 0 {
            gx = -gx;
            gy = -gy;
        }
        gy *= 1 << 16;
        let tanpi8gx = 27146 * gx;
        let tan3pi8gx = 158218 * gx;
        if gy > -tan3pi8gx && gy < -tanpi8gx {
            return DIRECTION_45UP;
        }
        if gy > -tanpi8gx && gy < tanpi8gx {
            return DIRECTION_HORIZONTAL;
        }
        if gy > tanpi8gx && gy < tan3pi8gx {
            return DIRECTION_45DOWN;
        }
    }
    DIRECTION_VERTICAL
}

/// `ff_gaussian_blur_8()`. `src_stride` is the pixel step in bytes.
fn gaussian_blur8(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    src_stride: usize,
) {
    let at = |i: usize| -> u8 { if i < src.len() { src[i] } else { 0 } };
    let mut j = 0usize;
    while j < h.min(2) {
        for i in 0..w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
        }
        j += 1;
    }
    while j < h.saturating_sub(2) {
        let mut i = 0usize;
        while i < w.min(2) {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
            i += 1;
        }
        while i < w.saturating_sub(2) {
            let s = |dy: isize, dx: isize| -> i32 {
                let yy = j as isize + dy;
                let xx = i as isize + dx;
                if yy < 0 || xx < 0 {
                    0
                } else {
                    i32::from(at(yy as usize * src_linesize + xx as usize * src_stride))
                }
            };
            let v = ((s(-2, -2) + s(2, -2)) * 2
                + (s(-2, -1) + s(2, -1)) * 4
                + (s(-2, 0) + s(2, 0)) * 5
                + (s(-2, 1) + s(2, 1)) * 4
                + (s(-2, 2) + s(2, 2)) * 2
                + (s(-1, -2) + s(1, -2)) * 4
                + (s(-1, -1) + s(1, -1)) * 9
                + (s(-1, 0) + s(1, 0)) * 12
                + (s(-1, 1) + s(1, 1)) * 9
                + (s(-1, 2) + s(1, 2)) * 4
                + s(0, -2) * 5
                + s(0, -1) * 12
                + s(0, 0) * 15
                + s(0, 1) * 12
                + s(0, 2) * 5)
                / 159;
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = v as u8;
            }
            i += 1;
        }
        while i < w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
            i += 1;
        }
        j += 1;
    }
    while j < h {
        for i in 0..w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
        }
        j += 1;
    }
}

/// `ff_sobel_8()`.
fn sobel8(
    w: usize,
    h: usize,
    dst: &mut [u16],
    dst_linesize: usize,
    dir: &mut [i8],
    dir_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    src_stride: usize,
) {
    let at = |i: usize| -> i32 { if i < src.len() { i32::from(src[i]) } else { 0 } };
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let base = j * src_linesize;
            let up = base - src_linesize;
            let dn = base + src_linesize;
            let gx = -at(up + (i - 1) * src_stride) + at(up + (i + 1) * src_stride)
                - 2 * at(base + (i - 1) * src_stride)
                + 2 * at(base + (i + 1) * src_stride)
                - at(dn + (i - 1) * src_stride)
                + at(dn + (i + 1) * src_stride);
            let gy = -at(up + (i - 1) * src_stride) + at(dn + (i - 1) * src_stride)
                - 2 * at(up + i * src_stride)
                + 2 * at(dn + i * src_stride)
                - at(up + (i + 1) * src_stride)
                + at(dn + (i + 1) * src_stride);
            let di = j * dst_linesize + i;
            if di < dst.len() {
                dst[di] = (gx.abs() + gy.abs()) as u16;
            }
            let ri = j * dir_linesize + i;
            if ri < dir.len() {
                dir[ri] = get_rounded_direction(gx, gy);
            }
        }
    }
}

/// `ff_non_maximum_suppression()`.
fn non_maximum_suppression(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_linesize: usize,
    dir: &[i8],
    dir_linesize: usize,
    src: &[u16],
    src_linesize: usize,
) {
    let s = |y: isize, x: isize| -> u16 {
        let idx = (y as usize) * src_linesize + x as usize;
        if idx < src.len() { src[idx] } else { 0 }
    };
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let di = j * dir_linesize + i;
            if di >= dir.len() {
                continue;
            }
            let cur = src.get(j * src_linesize + i).copied().unwrap_or(0);
            let keep = match dir[di] {
                DIRECTION_45UP => cur > s(1, -1) && cur > s(-1, 1),
                DIRECTION_45DOWN => cur > s(-1, -1) && cur > s(1, 1),
                DIRECTION_HORIZONTAL => cur > s(0, -1) && cur > s(0, 1),
                DIRECTION_VERTICAL => cur > s(-1, 0) && cur > s(1, 0),
                _ => false,
            };
            if keep {
                let oi = j * dst_linesize + i;
                if oi < dst.len() {
                    dst[oi] = av_clip_uint8(i32::from(cur));
                }
            }
        }
    }
}

/// `ff_double_threshold()` (src and dst are the same buffer upstream).
fn double_threshold(low: i32, high: i32, w: usize, h: usize, buf: &mut [u8], linesize: usize) {
    for j in 0..h {
        for i in 0..w {
            let idx = j * linesize + i;
            if idx >= buf.len() {
                continue;
            }
            let cur = buf[idx];
            if i32::from(cur) > high {
                continue;
            }
            let border = i == 0 || i == w - 1 || j == 0 || j == h - 1;
            let ding = |buf: &[u8], y: isize, x: isize| -> u8 {
                if y < 0 || x < 0 {
                    return 0;
                }
                let idx = (y as usize) * linesize + x as usize;
                buf.get(idx).copied().unwrap_or(0)
            };
            if !border
                && i32::from(cur) > low
                && (i32::from(ding(buf, j as isize - 1, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize - 1, i as isize)) > high
                    || i32::from(ding(buf, j as isize - 1, i as isize + 1)) > high
                    || i32::from(ding(buf, j as isize, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize, i as isize + 1)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize + 1)) > high)
            {
                buf[idx] = cur;
            } else {
                buf[idx] = 0;
            }
        }
    }
}

/// `struct AVMotionVector` field reader (layout of libavutil/motion_vector.h,
/// parsed by offset so no `unsafe`/`repr(C)` cast is needed).
struct MotionVector {
    src_x: i32,
    src_y: i32,
    dst_x: i32,
    dst_y: i32,
}

fn parse_motion_vectors(data: &[u8]) -> Vec<MotionVector> {
    const SIZE: usize = 40;
    let i16at = |o: usize| -> i32 { i32::from(i16::from_ne_bytes([data[o], data[o + 1]])) };
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + SIZE <= data.len() {
        // int32 source; uint8 w,h; int16 src_x,src_y,dst_x,dst_y;
        // uint64 flags; int32 motion_x,motion_y; uint16 motion_scale.
        out.push(MotionVector {
            src_x: i16at(off + 6),
            src_y: i16at(off + 8),
            dst_x: i16at(off + 10),
            dst_y: i16at(off + 12),
        });
        off += SIZE;
    }
    out
}

impl CropDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            limit: 24.0 / 255.0,
            limit_upscaled: 0.0,
            round: 16,
            skip: 2,
            reset_count: 0,
            max_outliers: 0,
            mode: MODE_BLACK,
            mv_threshold: 8,
            high: 25.0 / 255.0,
            low: 15.0 / 255.0,
            x1: 0,
            y1: 0,
            x2: 0,
            y2: 0,
            w: 0,
            h: 0,
            x: 0,
            y: 0,
            frame_nb: 0,
            max_pixsteps: [0; 4],
            bitdepth: 0,
            low_u8: 0,
            high_u8: 0,
            window_size: 0,
            filterbuf: Vec::new(),
            tmpbuf: Vec::new(),
            gradients: Vec::new(),
            directions: Vec::new(),
            bboxes: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            width: 0,
            height: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "limit",
                "round",
                "reset",
                "skip",
                "max_outliers",
                "mode",
                "high",
                "low",
                "mv_threshold",
            ],
            |k, v| {
                match k {
                    "limit" => s.limit = parse_float_opt(v, 0.0, 65535.0)?,
                    "round" => s.round = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32,
                    "reset" | "reset_count" => {
                        s.reset_count = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32;
                    }
                    "skip" => s.skip = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32,
                    "max_outliers" => {
                        s.max_outliers = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32;
                    }
                    "mode" => {
                        s.mode =
                            parse_int_named(v, &[("black", 0), ("mvedges", 1)], 0.0, 1.0)? as i32;
                    }
                    "high" => s.high = parse_float_opt(v, 0.0, 1.0)?,
                    "low" => s.low = parse_float_opt(v, 0.0, 1.0)?,
                    "mv_threshold" => s.mv_threshold = parse_int_opt(v, 0.0, 100.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }
}

impl FilterInstance for CropDetectFilter {
    fn name(&self) -> &str {
        "cropdetect"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, CROPDETECT_FORMATS8) {
            return Err(EINVAL);
        }
        self.max_pixsteps = d.max_step;
        self.bitdepth = d.comp[0].depth;
        self.limit_upscaled = if f64::from(self.limit) < 1.0 {
            self.limit * (((1i32 << self.bitdepth) - 1) as f32)
        } else {
            self.limit
        };
        self.x1 = link.w - 1;
        self.y1 = link.h - 1;
        self.x2 = 0;
        self.y2 = 0;
        self.frame_nb = -self.skip;
        self.low_u8 = (f64::from(self.low) * 255.0 + 0.5) as u8;
        self.high_u8 = (f64::from(self.high) * 255.0 + 0.5) as u8;
        self.window_size = self.reset_count.max(15);
        let bufsize = (link.w as usize).saturating_mul(link.h as usize);
        self.filterbuf = vec![0u8; bufsize.saturating_mul(self.max_pixsteps[0].max(1) as usize)];
        self.tmpbuf = vec![0u8; bufsize];
        self.gradients = vec![0u16; bufsize];
        self.directions = vec![0i8; bufsize];
        for b in 0..4 {
            self.bboxes[b] = vec![0i32; self.window_size.max(1) as usize];
        }
        self.width = link.w;
        self.height = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let bpp = self.max_pixsteps[0];
        let limit_upscaled = (f64::from(self.limit_upscaled)).round_ties_even() as i32;

        self.frame_nb += 1;
        if self.frame_nb > 0 {
            // Reset the crop area every reset_count frames, if > 0.
            if self.reset_count > 0 && self.frame_nb > self.reset_count {
                self.x1 = frame.width - 1;
                self.y1 = frame.height - 1;
                self.x2 = 0;
                self.y2 = 0;
                self.frame_nb = 1;
            }

            let inw = self.width;
            let inh = self.height;
            let data0 = frame.plane(0);
            let ls0 = frame.linesize[0].max(0) as usize;

            if self.mode == MODE_BLACK {
                if let Some(v) = crop_find(
                    data0,
                    bpp as usize,
                    bpp,
                    limit_upscaled,
                    self.max_outliers,
                    0,
                    1,
                    self.y1,
                    frame.linesize[0],
                    frame.width,
                ) {
                    self.y1 = v;
                }
                if let Some(v) = crop_find(
                    data0,
                    bpp as usize,
                    bpp,
                    limit_upscaled,
                    self.max_outliers,
                    frame.height - 1,
                    -1,
                    self.y2.max(self.y1),
                    frame.linesize[0],
                    frame.width,
                ) {
                    self.y2 = v;
                }
                if let Some(v) = crop_find(
                    data0,
                    ls0,
                    bpp,
                    limit_upscaled,
                    self.max_outliers,
                    0,
                    1,
                    self.x1,
                    bpp,
                    frame.height,
                ) {
                    self.x1 = v;
                }
                if let Some(v) = crop_find(
                    data0,
                    ls0,
                    bpp,
                    limit_upscaled,
                    self.max_outliers,
                    frame.width - 1,
                    -1,
                    self.x2.max(self.x1),
                    bpp,
                    frame.height,
                ) {
                    self.x2 = v;
                }
            } else {
                debug_assert_eq!(self.mode, MODE_MV_EDGES);
                self.x1 = 0;
                self.y1 = 0;
                self.x2 = inw - 1;
                self.y2 = inh - 1;

                let mvs = frame
                    .side_data
                    .iter()
                    .find(|sd| sd.type_ == frame_side_data::MOTION_VECTORS)
                    .map(|sd| parse_motion_vectors(sd.data()));

                if let Some(mvs) = mvs {
                    let inw_u = inw.max(0) as usize;
                    let inh_u = inh.max(0) as usize;
                    // gaussian filter to reduce noise
                    gaussian_blur8(
                        inw_u,
                        inh_u,
                        &mut self.filterbuf,
                        inw_u * bpp as usize,
                        data0,
                        ls0,
                        bpp as usize,
                    );
                    // compute 16-bit gradients and directions
                    let mut dirs = std::mem::take(&mut self.directions);
                    let mut grads = std::mem::take(&mut self.gradients);
                    sobel8(
                        inw_u,
                        inh_u,
                        &mut grads,
                        inw_u,
                        &mut dirs,
                        inw_u,
                        &self.filterbuf,
                        inw_u * bpp as usize,
                        bpp as usize,
                    );
                    self.directions = dirs;
                    self.gradients = grads;
                    // non-maximum suppression needs a clean output buffer
                    for b in self.tmpbuf.iter_mut() {
                        *b = 0;
                    }
                    non_maximum_suppression(
                        inw_u,
                        inh_u,
                        &mut self.tmpbuf,
                        inw_u,
                        &self.directions,
                        inw_u,
                        &self.gradients,
                        inw_u,
                    );
                    // keep high values, or low values surrounded by high ones
                    double_threshold(
                        i32::from(self.low_u8),
                        i32::from(self.high_u8),
                        inw_u,
                        inh_u,
                        &mut self.tmpbuf,
                        inw_u,
                    );

                    // scan all MVs and store the bounding box
                    self.x1 = inw - 1;
                    self.y1 = inh - 1;
                    self.x2 = 0;
                    self.y2 = 0;
                    for mv in &mvs {
                        let mx = mv.dst_x - mv.src_x;
                        let my = mv.dst_y - mv.src_y;
                        if mv.dst_x >= 0
                            && mv.dst_x < inw
                            && mv.dst_y >= 0
                            && mv.dst_y < inh
                            && mv.src_x >= 0
                            && mv.src_x < inw
                            && mv.src_y >= 0
                            && mv.src_y < inh
                            && mx * mx + my * my >= self.mv_threshold * self.mv_threshold
                        {
                            self.x1 = self.x1.min(mv.dst_x);
                            self.y1 = self.y1.min(mv.dst_y);
                            self.x2 = self.x2.max(mv.dst_x);
                            self.y2 = self.y2.max(mv.dst_y);
                        }
                    }
                    if self.x1 > self.x2 {
                        std::mem::swap(&mut self.x1, &mut self.x2);
                    }
                    if self.y1 > self.y2 {
                        std::mem::swap(&mut self.y1, &mut self.y2);
                    }

                    // scan outward looking for 0-edge-lines in edge image
                    let scan_w = self.x2 - self.x1;
                    let scan_h = self.y2 - self.y1;
                    let x1 = self.x1.max(0) as usize;
                    let y1 = self.y1.max(0) as usize;
                    // C: rows = tmpbuf + x1, cols = tmpbuf + y1*inw.
                    let rows = self.tmpbuf[x1.min(self.tmpbuf.len())..].to_vec();
                    let cols = self.tmpbuf[(y1 * inw_u).min(self.tmpbuf.len())..].to_vec();
                    self.y1 = crop_find_edge(&rows, inw, 1, scan_w, self.y1, -1, 0);
                    self.y2 = crop_find_edge(&rows, inw, 1, scan_w, self.y2, 1, inh);
                    self.x1 = crop_find_edge(&cols, 1, inw_u, scan_h, self.x1, -1, 0);
                    self.x2 = crop_find_edge(&cols, 1, inw_u, scan_h, self.x2, 1, inw);

                    // queue bboxes
                    let mut bboff = ((self.frame_nb - 1) % self.window_size) as usize;
                    self.bboxes[0][bboff] = self.x1;
                    self.bboxes[1][bboff] = self.x2;
                    self.bboxes[2][bboff] = self.y1;
                    self.bboxes[3][bboff] = self.y2;
                    // sort queue
                    bboff = self.frame_nb.min(self.window_size) as usize;
                    for b in 0..4 {
                        self.bboxes[b][..bboff].sort_unstable();
                    }
                    // median of window_size elements
                    self.x1 = self.bboxes[0][bboff / 2];
                    self.x2 = self.bboxes[1][bboff / 2];
                    self.y1 = self.bboxes[2][bboff / 2];
                    self.y2 = self.bboxes[3][bboff / 2];
                }
            }

            // round x and y (up), important for yuv colorspaces
            self.x = (self.x1 + 1) & !1;
            self.y = (self.y1 + 1) & !1;

            self.w = self.x2 - self.x + 1;
            self.h = self.y2 - self.y + 1;

            // w and h must be divisible by 2 as well because of yuv
            // colorspace problems.
            if self.round <= 1 {
                self.round = 16;
            }
            if self.round % 2 != 0 {
                self.round *= 2;
            }

            let shrink_by = self.w % self.round;
            self.w -= shrink_by;
            self.x += (shrink_by / 2 + 1) & !1;

            let shrink_by = self.h % self.round;
            self.h -= shrink_by;
            self.y += (shrink_by / 2 + 1) & !1;

            let meta = &mut frame.metadata;
            av_dict_set_int(meta, Some("lavfi.cropdetect.x1"), i64::from(self.x1), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.x2"), i64::from(self.x2), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.y1"), i64::from(self.y1), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.y2"), i64::from(self.y2), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.w"), i64::from(self.w), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.h"), i64::from(self.h), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.x"), i64::from(self.x), 0);
            av_dict_set_int(meta, Some("lavfi.cropdetect.y"), i64::from(self.y), 0);
            let limit_str = format!("{:.6}", f64::from(self.limit));
            av_dict_set(meta, Some("lavfi.cropdetect.limit"), Some(&limit_str), 0);
        }
        Ok(frame)
    }
}

// ============================================================== fieldhint

const HINT_ABSOLUTE: i32 = 0;
const HINT_RELATIVE: i32 = 1;
const HINT_PATTERN: i32 = 2;

/// `vf_fieldhint.c` - select fields from neighbouring frames using a hint
/// file. Buffers two frames (three including the current one) and flushes
/// one extra frame at EOF.
pub struct FieldHintFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `hint` file path.
    pub hint_file: Option<String>,
    /// `mode` (`absolute`=0, `relative`=1, `pattern`=2).
    pub mode: i32,
    hint_lines: Vec<String>,
    hint_pos: usize,
    frames: [Option<AVFrame>; 3],
    /// Current hint line (1-based, like C).
    pub line: i64,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    /// Number of input frames consumed so far (`inl->frame_count_out`).
    pub input_count: i64,
    /// Number of output frames emitted so far (`outl->frame_count_in`).
    pub output_count: i64,
    eof: bool,
    width: i32,
    height: i32,
    format: i32,
    configured: bool,
}

/// One parsed hint line: `top,bottom [hint [field]]`.
type HintEntry = (i64, i64, Option<char>, Option<char>);

/// `sscanf()`-like parse of one hint line: two int64 separated by ',',
/// then up to two chars (whitespace skipped before each char).
fn parse_hint_line(buf: &str) -> Option<HintEntry> {
    let b = buf.trim_start();
    let (tf, rest) = strtoll_prefix(b)?;
    let rest = rest.strip_prefix(',')?;
    let (bf, rest) = strtoll_prefix(rest)?;
    let rest = rest.trim_start();
    let mut chars = rest.chars();
    let hint = chars.next();
    let rest = chars.as_str();
    let rest = rest.trim_start();
    let field = rest.chars().next();
    Some((tf, bf, hint, field))
}

/// Copy rows of a plane with a row step, stopping at the end of the source
/// (upstream would read into padding; the port leaves the rest zeroed).
fn copy_rows(
    dst: &mut [u8],
    dst_row0: usize,
    src: &[u8],
    src_row0: usize,
    w: usize,
    rows: usize,
    dst_step: usize,
    src_step: usize,
) {
    for r in 0..rows {
        let d = dst_row0 + r * dst_step;
        let s = src_row0 + r * src_step;
        if d + w > dst.len() {
            continue;
        }
        if s + w <= src.len() {
            dst[d..d + w].copy_from_slice(&src[s..s + w]);
        } else {
            for b in dst[d..d + w].iter_mut() {
                *b = 0;
            }
        }
    }
}

impl FieldHintFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hint_file: None,
            mode: HINT_ABSOLUTE,
            hint_lines: Vec::new(),
            hint_pos: 0,
            frames: [None, None, None],
            line: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            input_count: 0,
            output_count: 0,
            eof: false,
            width: 0,
            height: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["hint", "mode"], |k, v| {
            match k {
                "hint" => s.hint_file = Some(strip_quotes(v)),
                "mode" => {
                    s.mode = parse_int_named(
                        v,
                        &[("absolute", 0), ("relative", 1), ("pattern", 2)],
                        0.0,
                        2.0,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // vf_fieldhint.c `init()`: "Hint file must be set."
        if s.hint_file.is_none() {
            return Err(EINVAL);
        }
        Ok(s)
    }

    fn next_hint(&mut self) -> Result<Option<HintEntry>, i32> {
        while self.hint_pos < self.hint_lines.len() {
            let line = self.hint_lines[self.hint_pos].clone();
            self.hint_pos += 1;
            self.line += 1;
            if line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            return parse_hint_line(&line).map(Some).ok_or(AVERROR_INVALIDDATA);
        }
        Ok(None)
    }

    /// `filter_frame()` from vf_fieldhint.c; returns the emitted frames.
    fn push_internal(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.input_count += 1;
        // av_frame_free(&s->frame[0]); s->frame[0] = s->frame[1]; ...
        self.frames[0] = self.frames[1].take();
        self.frames[1] = self.frames[2].take();
        self.frames[2] = Some(frame);
        if self.frames[1].is_none() {
            return Ok(Vec::new());
        }
        if self.frames[0].is_none() {
            self.frames[0] = av_frame_clone(self.frames[1].as_ref().unwrap());
            if self.frames[0].is_none() {
                return Err(-12); // ENOMEM
            }
        }

        let (tf, bf, hint, field) = loop {
            if let Some((tf, bf, hint, field)) = self.next_hint()? {
                match self.mode {
                    HINT_ABSOLUTE => {
                        let out = self.output_count;
                        if tf > out + 1
                            || tf < 0i64.max(out - 1)
                            || bf > out + 1
                            || bf < 0i64.max(out - 1)
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                    HINT_PATTERN | HINT_RELATIVE => {
                        if tf > 1 || tf < -1 || bf > 1 || bf < -1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                    _ => return Err(AVERROR_BUG),
                }
                break (tf, bf, hint, field);
            } else if self.mode == HINT_PATTERN {
                self.hint_pos = 0;
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        };

        let mut out = alloc_video_frame(self.format, self.width, self.height)?;
        av_frame_copy_props(&mut out, self.frames[1].as_ref().unwrap());

        let (mut top_idx, mut bottom_idx) = match self.mode {
            HINT_ABSOLUTE => (
                (tf - self.output_count + 1) as usize,
                (bf - self.output_count + 1) as usize,
            ),
            _ => ((1 + tf) as usize, (1 + bf) as usize),
        };
        let field = field.unwrap_or('=');
        let hint_ch = hint.unwrap_or('=');
        let mut tfactor = 0usize;
        let mut bfactor = 1usize;
        match field {
            'b' => {
                tfactor = 1;
                top_idx = bottom_idx;
            }
            't' => {
                bfactor = 0;
                bottom_idx = top_idx;
            }
            '=' => {}
            _ => return Err(EINVAL),
        }
        match hint_ch {
            '+' => out.flags |= rustmpeg_util::frame_flag::INTERLACED,
            '-' => out.flags &= !rustmpeg_util::frame_flag::INTERLACED,
            '=' => {}
            'b' => {
                tfactor = 1;
                top_idx = bottom_idx;
            }
            't' => {
                bfactor = 0;
                bottom_idx = top_idx;
            }
            _ => return Err(EINVAL),
        }

        if top_idx > 2 || bottom_idx > 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let top = self.frames[top_idx].as_ref().unwrap();
        let bottom = self.frames[bottom_idx].as_ref().unwrap();

        for p in 0..self.nb_planes {
            let pw = self.planewidth[p].max(0) as usize;
            let ph = self.planeheight[p].max(0) as usize;
            let rows = (ph + 1) / 2;
            let src_ls = top.linesize[p].max(0) as usize;
            let dst_ls = out.linesize[p].max(0) as usize;
            let top_data = top.plane(p);
            let bottom_data = bottom.plane(p);
            let dst = out.plane_mut(p);
            copy_rows(
                dst,
                0,
                top_data,
                tfactor * src_ls,
                pw,
                rows,
                dst_ls * 2,
                src_ls * 2,
            );
            copy_rows(
                dst,
                dst_ls,
                bottom_data,
                bfactor * src_ls,
                pw,
                rows,
                dst_ls * 2,
                src_ls * 2,
            );
        }

        self.output_count += 1;
        Ok(vec![out])
    }
}

impl FilterInstance for FieldHintFilter {
    fn name(&self) -> &str {
        "fieldhint"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if d.flags & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            return Err(EINVAL);
        }
        self.planewidth = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.width = link.w;
        self.height = link.h;
        self.format = link.format;

        let path = self.hint_file.clone().ok_or(EINVAL)?;
        let content = std::fs::read_to_string(&path).map_err(|_| EINVAL)?;
        self.hint_lines = content.lines().map(str::to_string).collect();
        self.hint_pos = 0;
        self.line = 0;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_internal(frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for FieldHintFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.push_internal(frame)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.eof {
            return Ok(Vec::new());
        }
        if let Some(cur) = self.frames[2].as_ref() {
            let next = av_frame_clone(cur).ok_or(-12)?;
            let out = self.push_internal(next)?;
            self.eof = true;
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }
}

// ================================================================ greyedge

const GREY_NUM_PLANES: usize = 3;
const SQRT3: f64 = 1.73205080757;
const INDEX_NORM: usize = 1;

/// `GINDX(s, i)`.
fn gindx(s: i32, i: i32) -> i32 {
    i - (s >> 2)
}

/// `vf_colorconstancy.c` - estimate the scene illumination with the grey
/// edge assumption and correct the frame (`greyedge`).
pub struct GreyEdgeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `difford` (0..2, default 1).
    pub difford: i32,
    /// `minknorm` (0..20, default 1; 0 = max).
    pub minknorm: i32,
    /// `sigma` (0..1024, default 1).
    pub sigma: f64,
    filtersize: i32,
    gauss: [Vec<f64>; 3],
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    /// Last estimated illumination after normalization.
    pub white: [f64; GREY_NUM_PLANES],
    width: i32,
    height: i32,
    format: i32,
    configured: bool,
}

/// `CLAMP()` from vf_colorconstancy.c.
fn clamp_idx(x: i32, max: i32) -> usize {
    x.clamp(0, max - 1) as usize
}

impl GreyEdgeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            difford: 1,
            minknorm: 1,
            sigma: 1.0,
            filtersize: 0,
            gauss: [Vec::new(), Vec::new(), Vec::new()],
            planeheight: [0; 4],
            planewidth: [0; 4],
            white: [1.0; GREY_NUM_PLANES],
            width: 0,
            height: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["difford", "minknorm", "sigma"], |k, v| {
            match k {
                "difford" => s.difford = parse_int_opt(v, 0.0, 2.0)? as i32,
                "minknorm" => s.minknorm = parse_int_opt(v, 0.0, 20.0)? as i32,
                "sigma" => s.sigma = parse_double_opt(v, 0.0, 1024.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `set_gauss()`.
    fn set_gauss(&mut self) {
        let filtersize = self.filtersize as usize;
        let difford = self.difford as usize;
        let sigma = self.sigma;

        // Order 0
        let mut sum1 = 0.0f64;
        if sigma == 0.0 {
            self.gauss[0] = vec![0.0; filtersize];
            self.gauss[0][0] = 1.0;
        } else {
            self.gauss[0] = vec![0.0; filtersize];
            for i in 0..filtersize {
                let g = gindx(self.filtersize, i as i32) as f64;
                self.gauss[0][i] = (-g.powf(2.0) / (2.0 * sigma * sigma)).exp()
                    / ((2.0 * std::f64::consts::PI).sqrt() * sigma);
                sum1 += self.gauss[0][i];
            }
            for i in 0..filtersize {
                self.gauss[0][i] /= sum1;
            }
        }
        // Order 1
        if difford > 0 {
            self.gauss[1] = vec![0.0; filtersize];
            sum1 = 0.0;
            for i in 0..filtersize {
                let g = gindx(self.filtersize, i as i32) as f64;
                self.gauss[1][i] = -(g / sigma.powf(2.0)) * self.gauss[0][i];
                sum1 += self.gauss[1][i] * g;
            }
            for i in 0..filtersize {
                self.gauss[1][i] /= sum1;
            }
            // Order 2
            if difford > 1 {
                self.gauss[2] = vec![0.0; filtersize];
                sum1 = 0.0;
                for i in 0..filtersize {
                    let g = gindx(self.filtersize, i as i32) as f64;
                    self.gauss[2][i] =
                        (g.powf(2.0) / sigma.powf(4.0) - 1.0 / sigma.powf(2.0)) * self.gauss[0][i];
                    sum1 += self.gauss[2][i];
                }
                let mut sum2 = 0.0f64;
                for i in 0..filtersize {
                    let g = gindx(self.filtersize, i as i32) as f64;
                    self.gauss[2][i] -= sum1 / filtersize as f64;
                    sum2 += 0.5 * g * g * self.gauss[2][i];
                }
                for i in 0..filtersize {
                    self.gauss[2][i] /= sum2;
                }
            }
        }
    }

    /// `slice_get_derivative()` for one job covering the whole plane.
    fn get_deriv(
        &self,
        data: &mut [Vec<Vec<f64>>],
        frame: &AVFrame,
        ord: usize,
        dir_x: bool,
        src_index: usize,
        dst_index: usize,
    ) {
        let gauss = &self.gauss[ord];
        for plane in 0..GREY_NUM_PLANES {
            let height = self.planeheight[plane] as usize;
            let width = self.planewidth[plane] as usize;
            if dir_x {
                let in_linesize = frame.linesize[plane].max(0) as usize;
                let src = frame.plane(plane);
                for r in 0..height {
                    let row = clamp_idx(r as i32, self.planeheight[plane]) * in_linesize;
                    for c in 0..width {
                        let mut sum = 0.0f64;
                        for (g, &coef) in gauss.iter().enumerate() {
                            let cc = clamp_idx(
                                c as i32 + gindx(self.filtersize, g as i32),
                                self.planewidth[plane],
                            );
                            sum += f64::from(src.get(row + cc).copied().unwrap_or(0)) * coef;
                        }
                        data[dst_index][plane][r * width + c] = sum;
                    }
                }
            } else {
                for c in 0..width {
                    for r in 0..height {
                        let mut sum = 0.0f64;
                        for (g, &coef) in gauss.iter().enumerate() {
                            let rr = clamp_idx(
                                r as i32 + gindx(self.filtersize, g as i32),
                                self.planeheight[plane],
                            );
                            sum += data[src_index][plane][rr * width + c] * coef;
                        }
                        data[dst_index][plane][r * width + c] = sum;
                    }
                }
            }
        }
    }

    /// `get_derivative()`.
    fn get_derivative(&self, data: &mut [Vec<Vec<f64>>], frame: &AVFrame) {
        match self.difford {
            0 => {
                if self.sigma == 0.0 {
                    self.get_deriv(data, frame, 0, true, 0, INDEX_NORM);
                } else {
                    self.get_deriv(data, frame, 0, true, 0, 0);
                    self.get_deriv(data, frame, 0, false, 0, INDEX_NORM);
                }
            }
            1 => {
                self.get_deriv(data, frame, 1, true, 0, 0);
                self.get_deriv(data, frame, 0, false, 0, 1);
                self.get_deriv(data, frame, 0, true, 0, 0);
                self.get_deriv(data, frame, 1, false, 0, 2);
            }
            2 => {
                self.get_deriv(data, frame, 2, true, 0, 0);
                self.get_deriv(data, frame, 0, false, 0, 1);
                self.get_deriv(data, frame, 0, true, 0, 0);
                self.get_deriv(data, frame, 2, false, 0, 2);
                self.get_deriv(data, frame, 1, true, 0, 0);
                self.get_deriv(data, frame, 1, false, 0, 3);
            }
            _ => {}
        }
    }

    /// `slice_normalize()` for one job.
    fn normalize(&self, data: &mut [Vec<Vec<f64>>]) {
        for plane in 0..GREY_NUM_PLANES {
            let n = (self.planewidth[plane] as usize) * (self.planeheight[plane] as usize);
            for i in 0..n {
                let dx = data[1][plane][i];
                let dy = data[2][plane][i];
                data[1][plane][i] = if self.difford == 1 {
                    (dx.powf(2.0) + dy.powf(2.0)).sqrt()
                } else {
                    let dxy = data[3][plane][i];
                    (dx.powf(2.0) + 4.0 * dxy.powf(2.0) + dy.powf(2.0)).sqrt()
                };
            }
        }
    }

    /// `filter_grey_edge()` + `normalize_light()`.
    fn illumination_estimation(&mut self, data: &mut [Vec<Vec<f64>>], frame: &AVFrame) {
        let minknorm = self.minknorm;
        for plane in 0..GREY_NUM_PLANES {
            let height = self.planeheight[plane] as usize;
            let width = self.planewidth[plane] as usize;
            let in_linesize = frame.linesize[plane].max(0) as usize;
            let img = frame.plane(plane);
            // INDEX_DST aliases INDEX_NORM: dst[jobnr] = 0 clobbers the
            // first normalization value before the loop reads it.
            data[INDEX_NORM][plane][0] = 0.0;
            let src = &data[INDEX_NORM][plane];
            let mut dst = 0.0f64;
            if minknorm == 0 {
                for r in 0..height {
                    for c in 0..width {
                        let v = src[r * width + c].abs()
                            * f64::from(u8::from(img[r * in_linesize + c] < 255));
                        dst = dst.max(v);
                    }
                }
            } else {
                for r in 0..height {
                    for c in 0..width {
                        let v = (src[r * width + c].abs() / 255.0).powf(f64::from(minknorm))
                            * f64::from(u8::from(img[r * in_linesize + c] < 255));
                        dst += v;
                    }
                }
            }
            self.white[plane] = if minknorm == 0 {
                dst
            } else {
                dst.powf(1.0 / f64::from(minknorm))
            };
        }
        // normalize_light()
        let abs_val =
            (self.white[0].powf(2.0) + self.white[1].powf(2.0) + self.white[2].powf(2.0)).powf(0.5);
        if abs_val == 0.0 {
            self.white = [1.0; GREY_NUM_PLANES];
        } else {
            for p in 0..GREY_NUM_PLANES {
                self.white[p] /= abs_val;
                if self.white[p] == 0.0 {
                    self.white[p] = 1.0;
                }
            }
        }
    }
}

impl FilterInstance for GreyEdgeFilter {
    fn name(&self) -> &str {
        "greyedge"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format != AV_PIX_FMT_GBRP {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        let break_off_sigma = 3.0f64;
        if (break_off_sigma * self.sigma + 0.5).floor() == 0.0 && self.difford != 0 {
            return Err(EINVAL);
        }
        self.filtersize = 2 * (break_off_sigma * self.sigma + 0.5).floor() as i32 + 1;
        self.set_gauss();
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.width = link.w;
        self.height = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let difford = self.difford as usize;
        let mut data: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); GREY_NUM_PLANES]; difford + 2];
        for buf in data.iter_mut() {
            for (plane, slot) in buf.iter_mut().enumerate() {
                let n = (self.planewidth[plane] as usize) * (self.planeheight[plane] as usize);
                *slot = vec![0.0; n];
            }
        }
        self.get_derivative(&mut data, &frame);
        if self.difford > 0 {
            self.normalize(&mut data);
        }
        self.illumination_estimation(&mut data, &frame);

        // chromatic_adaptation(), in place per pixel (each output pixel
        // only depends on the matching input pixel).
        let mut out = alloc_video_frame(self.format, self.width, self.height)?;
        av_frame_copy_props(&mut out, &frame);
        for plane in 0..GREY_NUM_PLANES {
            let height = self.planeheight[plane] as usize;
            let width = self.planewidth[plane] as usize;
            let src = frame.plane(plane);
            let dst = out.plane_mut(plane);
            for i in 0..width * height {
                let temp = f64::from(src[i]) / (self.white[plane] * SQRT3);
                dst[i] = av_clip_uint8((temp + 0.5) as i32);
            }
        }
        Ok(out)
    }
}

// ==================================================================== factory

fn split_spec(spec: &str) -> (&str, &str) {
    match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    }
}

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "cropdetect" => Ok(CropDetectFilter::parse(args)? as Box<dyn FilterInstance>),
        "fieldhint" => Ok(FieldHintFilter::parse(args)? as Box<dyn FilterInstance>),
        "freezedetect" => Ok(FreezeDetectFilter::parse(args)? as Box<dyn FilterInstance>),
        "greyedge" => Ok(GreyEdgeFilter::parse(args)? as Box<dyn FilterInstance>),
        "il" => Ok(IlFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "fieldhint" => Ok(FieldHintFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duration_parser() {
        // bare numbers are seconds (av_parse_time duration grammar)
        assert_eq!(parse_duration_opt("2000000"), Ok(2_000_000_000_000));
        assert_eq!(parse_duration_opt("2s"), Ok(2_000_000));
        assert_eq!(parse_duration_opt("2ms"), Ok(2000));
        assert_eq!(parse_duration_opt("2us"), Ok(2));
        assert_eq!(parse_duration_opt("1.5s"), Ok(1_500_000));
        assert_eq!(parse_duration_opt("1:02"), Ok(62_000_000));
        assert_eq!(parse_duration_opt("01:02:03"), Ok(3_723_000_000));
        assert!(parse_duration_opt("bogus").is_err());
        assert!(parse_duration_opt("2x").is_err());
    }

    #[test]
    fn timestamp_strings() {
        assert_eq!(
            av_ts_make_time_string(AV_NOPTS_VALUE, AVRational::new(1, 1)),
            "NOPTS"
        );
        assert_eq!(av_ts_make_time_string(0, AVRational::new(1, 1)), "0");
        assert_eq!(av_ts_make_time_string(1, AVRational::new(1, 1)), "1");
        assert_eq!(av_ts_make_time_string(2, AVRational::new(1, 1)), "2");
        assert_eq!(av_ts_make_time_string(2_000_000, AV_TIME_BASE_Q), "2");
        assert_eq!(av_ts_make_time_string(2, AVRational::new(1, 25)), "0.08");
    }

    #[test]
    fn options_and_ranges() {
        assert_eq!(IlFilter::parse("luma_mode=3").err(), Some(EINVAL));
        assert_eq!(IlFilter::parse("luma_mode=bogus").err(), Some(EINVAL));
        assert_eq!(IlFilter::parse("l=deinterleave:cs=1").unwrap().luma_mode, 2);
        assert_eq!(FreezeDetectFilter::parse("n=2").err(), Some(EINVAL));
        assert_eq!(FreezeDetectFilter::parse("d=-1").err(), Some(EINVAL));
        assert_eq!(GreyEdgeFilter::parse("difford=3").err(), Some(EINVAL));
        assert_eq!(GreyEdgeFilter::parse("minknorm=21").err(), Some(EINVAL));
        assert_eq!(GreyEdgeFilter::parse("sigma=1025").err(), Some(EINVAL));
        assert_eq!(CropDetectFilter::parse("mode=2").err(), Some(EINVAL));
        assert_eq!(
            CropDetectFilter::parse("mv_threshold=101").err(),
            Some(EINVAL)
        );
        assert_eq!(CropDetectFilter::parse("high=2").err(), Some(EINVAL));
        assert!(FieldHintFilter::parse("hint=x:mode=relative").is_ok());
        // hint file is mandatory (upstream init())
        assert_eq!(FieldHintFilter::parse("mode=relative").err(), Some(EINVAL));
    }

    #[test]
    fn accepted_formats() {
        let link = |fmt: i32| {
            let mut l = Link::new(MEDIA_VIDEO);
            l.w = 32;
            l.h = 24;
            l.format = fmt;
            l.time_base = AVRational::new(1, 1);
            l
        };
        for name in CROPDETECT_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = CropDetectFilter::parse("").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "cropdetect {name}");
        }
        for name in FREEZEDETECT_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = FreezeDetectFilter::parse("").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "freezedetect {name}");
        }
        for name in ["rgb24", "nv12", "yuva420p", "gray", "yuv420p16le"] {
            if let Some(fmt) = av_pix_fmt_from_name(name) {
                let mut f = IlFilter::parse("").unwrap();
                assert!(f.configure(&link(fmt)).is_ok(), "il {name}");
            }
        }
    }

    #[test]
    fn option_aliases() {
        let a = FreezeDetectFilter::parse("noise=0.5:duration=1s").unwrap();
        assert_eq!(a.noise, 0.5);
        assert_eq!(a.duration, 1_000_000);
        let b = FreezeDetectFilter::parse("n=0.25:d=2s").unwrap();
        assert_eq!(b.noise, 0.25);
        assert_eq!(b.duration, 2_000_000);

        let c = CropDetectFilter::parse(
            "limit=10:round=8:reset_count=3:skip=1:max_outliers=2:mode=mvedges:high=0.5:low=0.25:mv_threshold=4",
        )
        .unwrap();
        assert_eq!(c.limit, 10.0);
        assert_eq!(c.round, 8);
        assert_eq!(c.reset_count, 3);
        assert_eq!(c.skip, 1);
        assert_eq!(c.max_outliers, 2);
        assert_eq!(c.mode, MODE_MV_EDGES);
        assert_eq!(c.high, 0.5);
        assert_eq!(c.low, 0.25);
        assert_eq!(c.mv_threshold, 4);
        let d = CropDetectFilter::parse("reset=3").unwrap();
        assert_eq!(d.reset_count, 3);
        let e = CropDetectFilter::parse("mode=black").unwrap();
        assert_eq!(e.mode, MODE_BLACK);

        let f = IlFilter::parse("l=i:c=d:a=deinterleave:ls=1:cs=true:as=0").unwrap();
        assert_eq!(f.luma_mode, IL_INTERLEAVE);
        assert_eq!(f.chroma_mode, IL_DEINTERLEAVE);
        assert_eq!(f.alpha_mode, IL_DEINTERLEAVE);
        assert!(f.luma_swap);
        assert!(f.chroma_swap);
        assert!(!f.alpha_swap);

        let g = GreyEdgeFilter::parse("0:0:0").unwrap();
        assert_eq!(g.difford, 0);
        assert_eq!(g.minknorm, 0);
        assert_eq!(g.sigma, 0.0);
    }

    #[test]
    fn registration() {
        assert!(create_filter("cropdetect").is_ok());
        assert!(create_filter("freezedetect").is_ok());
        assert!(create_filter("greyedge").is_ok());
        assert!(create_filter("il").is_ok());
        assert!(create_filter("fieldhint=hint=x").is_ok());
        assert!(create_stream_filter("fieldhint=hint=x").is_ok());
        assert!(create_filter("nope").is_err());
    }
}
