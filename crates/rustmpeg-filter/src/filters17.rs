//! Filter batch 17: midequalizer, mix/tmix, monochrome, neighbor
//! (erosion/dilation/deflate/inflate) and noise (wave-67).
//!
//! Clean-room ports of `libavfilter/vf_midequalizer.c`,
//! `libavfilter/vf_mix.c` (the `mix` and `tmix` filters),
//! `libavfilter/vf_monochrome.c`, `libavfilter/vf_neighbor.c` (the
//! `erosion`, `dilation`, `deflate` and `inflate` filters) and
//! `libavfilter/vf_noise.c` (+ `vf_noise.h`), against FFmpeg `release/9.1`.
//!
//! All five files exist as filters in `release/9.1`; no substitution was
//! needed.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `midequalizer`:
//!   - `planes` (int, default 0xF, range 0..0xF) - which planes get the
//!     histogram equalization (the others are copied from in0).
//!   - Positional: `planes`.
//! * `mix`:
//!   - `inputs` (int, default 2, range 2..INT16_MAX) - number of inputs.
//!   - `weights` (string, default `"1 1"`) - per-input weights, tokens split
//!     on spaces or `|`, parsed with C `sscanf("%f")` prefix semantics; the
//!     last parsed weight fills the remaining inputs.
//!   - `scale` (float, default 0, range 0..INT16_MAX) - 0 means
//!     `1/sum(weights)`.
//!   - `planes` (flags, default 15, range 0..15).
//!   - `duration` (int, default 0, range 0..2, unit `duration`, named
//!     `longest`=0/`shortest`=1/`first`=2) - framesync end-of-stream policy
//!     (not modelled by the paired-frame API here, see limits).
//!   - Positional: `inputs weights scale planes duration`.
//! * `tmix` (same C file):
//!   - `frames` (int, default 3, range 1..1024) - `nb_inputs` in the shared
//!     context.
//!   - `weights` (string, default `"1 1 1"`), `scale` (float, default 0,
//!     range 0..INT16_MAX), `planes` (flags, default 15, range 0..15).
//!   - Positional: `frames weights scale planes`.
//! * `monochrome`:
//!   - `cb` (float, default 0, range -1..1) - chroma blue spot.
//!   - `cr` (float, default 0, range -1..1) - chroma red spot.
//!   - `size` (float, default 1, range 0.1..10) - colour filter size.
//!   - `high` (float, default 0, range 0..1) - highlights strength.
//!   - Positional: `cb cr size high`.
//! * `erosion` / `dilation`:
//!   - `coordinates` (int, default 255, range 0..255) - neighbour bitmask.
//!   - `threshold0`..`threshold3` (int, default 65535, range 0..65535).
//!   - Positional: `coordinates threshold0 threshold1 threshold2 threshold3`.
//! * `deflate` / `inflate`:
//!   - `threshold0`..`threshold3` (int, default 65535, range 0..65535).
//!   - Positional: `threshold0 threshold1 threshold2 threshold3`
//!     (`coordinates` is not an option of these two: upstream starts their
//!     `AVOption` table at `threshold0`).
//! * `noise`:
//!   - `all_seed`/`all_strength`/`all_flags` (aliases `all_seed`, `alls`,
//!     `allf`), and `c0_seed`..`c3_seed`, `c0_strength`..`c3_strength`
//!     (aliases `c0s`..`c3s`), `c0_flags`..`c3_flags` (aliases `c0f`..`c3f`).
//!   - seeds: int, default -1, range -1..INT_MAX.
//!   - strengths: int, default 0, range 0..100.
//!   - flags: flags, default 0, range 0..31, unit `flags` with constants
//!     `a`=8 (averaged), `p`=16 (pattern), `t`=2 (temporal), `u`=1 (uniform).
//!   - Positional order is the declaration order: `all_seed all_strength
//!     alls all_flags allf c0_seed c0_strength c0s c0_flags c0f c1_...`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `midequalizer`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (+ 9/10/12/14/16-bit members, rejected here).
//! * `mix` / `tmix`: every format whose descriptor is not
//!   bitstream/hwaccel/paletted/big-endian (so packed RGB, e.g. `rgb24`, is
//!   accepted); this port additionally requires an 8-bit sample depth.
//! * `monochrome`: `yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p
//!   yuvj422p yuvj440p yuvj444p yuvj411p yuva420p yuva422p yuva444p`
//!   (+ 9/10/12/14/16-bit members, rejected here).
//! * `neighbor`: `yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p
//!   yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap
//!   gray` (+ 9/10/12/14/16-bit members, rejected here).
//! * `noise`: every planar format whose component depth is a multiple of 8
//!   (`depth & 7 == 0`), exactly the upstream `query_formats` predicate; the
//!   byte-wise processing is depth-agnostic, so 16/32-bit planar formats are
//!   accepted too (each byte gets independent noise, like the C). Note that
//!   `gray` (gray8) has no `AV_PIX_FMT_FLAG_PLANAR` upstream and is therefore
//!   *not* accepted by `noise` (the C graph inserts a scale filter); `mix`
//!   does accept it.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only for `midequalizer`, `mix`/`tmix`, `monochrome` and
//!   `neighbor`. The higher-depth template instantiations in the upstream
//!   lists (`midequalizer16`, `MIX_SLICE(uint16_t)`/float, `monochrome_slice16`,
//!   `erosion16`/`dilation16`/`deflate16`/`inflate16`) are rejected at
//!   configure time. `noise` has no template: its byte-wise code is ported
//!   for every depth the upstream `query_formats` accepts.
//! * x86 SIMD init hooks (`ff_noise_init_x86`) are not ported: the oracle
//!   runs with `-cpuflags 0`, i.e. the scalar C reference
//!   (`ff_line_noise_c`/`ff_line_noise_avg_c`).
//! * Slice threading collapses to one job (`-filter_threads 1` in the
//!   oracle): `ff_filter_execute` with `jobnr == 0`, `nb_jobs == 1`. The
//!   `noise` filter's `slice_threading_impossible` flag is kept for parity.
//! * `mix`/`midequalizer` are framesync filters with 2+ inputs. The graph
//!   [`FilterInstance`] API is single-input, so the 1:1 entry points are
//!   [`MixFilter::filter_frames`] / [`MixFilter::filter_pair`] and
//!   [`MidEqualizerFilter::filter_pair`]; `filter_frame` uses the auxiliary
//!   frames stored by `set_input` / `set_second`. The framesync scheduling
//!   options (`duration`, `after` repeating the last frame, pts pairing) are
//!   not modelled by the paired-frame API: frames are paired by index, as the
//!   framesync `sync = 1` test does for equal-rate inputs.
//! * `noise`'s `init()` overwrites every component seed with `all_seed` when
//!   it is >= 0 and with 123457 otherwise (upstream quirk: `c0_seed`.. alone
//!   has no effect). Ported literally.
//! * `noise`'s `prev_shift` pointers into the noise table are indices here.
//! * `neighbor` at `width == 1` reads one pixel past the row in the C (the
//!   left-edge coordinate table addresses column 1 regardless); this port
//!   clamps the column index to the last valid column as a memory-safety
//!   guard. Widths >= 2 are byte-identical.
//! * Runtime option updates (`process_command`) are not modelled by this
//!   crate's filter API; options are applied at configure time.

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
    clippy::assert_is_empty
)]

use crate::filters14::AvLfg;
use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip_uint8, av_image_fill_linesizes, av_pix_fmt_desc_get, AVBuffer, AVFrame, PixDesc,
};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`ff_filter_opt_parse`).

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

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked on the double, stored
/// as float).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_FLAGS` value parsing (`set_string_number`): sequences of
/// `+`/`-`-separated constant names or numbers, combined with the field's
/// current value (`|` / `& ~`).
fn parse_flags_opt(s: &str, names: &[(&str, i64)], min: f64, max: f64, cur: i64) -> Result<i64, i32> {
    let val = strip_quotes(s);
    let val = val.trim();
    if val.is_empty() {
        return Err(EINVAL);
    }
    let mut intnum = cur as u32;
    let bytes = val.as_bytes();
    let mut pos = 0usize;
    loop {
        let mut cmd = 0u8;
        if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
            cmd = bytes[pos];
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos] != b'+' && bytes[pos] != b'-' {
            pos += 1;
        }
        let tok = &val[start..pos];
        if tok.is_empty() {
            return Err(EINVAL);
        }
        let d: f64 = if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            *v as f64
        } else if tok == "default" || tok == "none" {
            0.0
        } else if tok == "max" {
            max
        } else if tok == "min" {
            min
        } else if tok == "all" {
            -1.0
        } else {
            tok.parse::<f64>().map_err(|_| EINVAL)?
        };
        let d = match cmd {
            b'+' => f64::from(intnum | (d as u32)),
            b'-' => f64::from(intnum & !(d as u32)),
            _ => d,
        };
        if d < min || d > max {
            return Err(EINVAL);
        }
        intnum = d as u32;
        if pos >= bytes.len() {
            return Ok(d as i64);
        }
    }
}

/// Walk `args` segment by segment with the exact `ff_filter_opt_parse`
/// shorthand rules: the next non-const AVOption is the shorthand for a bare
/// segment; once an explicit `key=value` segment is seen all remaining
/// shorthand is rejected.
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

/// C `sscanf("%f")` prefix parse: longest strtod-shaped prefix.
fn c_float_prefix(s: &str) -> Option<f32> {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut i = 0usize;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    if i < b.len() && !b[i].is_ascii_digit() && b[i] != b'.' {
        for word in ["infinity", "inf", "nan"] {
            if t.len() >= i + word.len() && t[i..i + word.len()].eq_ignore_ascii_case(word) {
                return t[..i + word.len()].parse::<f32>().ok();
            }
        }
        return None;
    }
    let mut digits = 0usize;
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
    let mut j = i;
    if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
        let mut k = j + 1;
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
            k += 1;
        }
        let mut ed = 0usize;
        while k < b.len() && b[k].is_ascii_digit() {
            k += 1;
            ed += 1;
        }
        if ed > 0 {
            j = k;
        }
    }
    t[..j].parse::<f32>().ok()
}

// ------------------------------------------------------------- float math
//
// The C uses FFMIN/FFMAX (macros that compare with `>`), and lrintf rounds
// with the current mode, i.e. to nearest, ties to even.

fn ffmaxf(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn ffminf(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}

/// `av_clipf(a, amin, amax)` = `FFMIN(FFMAX(a, amin), amax)`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffminf(ffmaxf(a, amin), amax)
}

/// `lrintf(x)` under the default `FE_TONEAREST` rounding mode.
fn lrintf(x: f32) -> i32 {
    x.round_ties_even() as i32
}

// ------------------------------------------------------- video plumbing

fn is_alpha_plane(d: &PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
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

/// Number of distinct data planes (`av_pix_fmt_count_planes` without the
/// palette special case).
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

/// `AV_CEIL_RSHIFT` for the positive dimensions used here.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// Bytes needed to address a `w x h` region with stride `ls`.
fn plane_need(ls: usize, w: usize, h: usize) -> usize {
    if h == 0 { 0 } else { (h - 1) * ls + w }
}

/// Validated view of one frame plane: data and stride.
fn plane_view(f: &AVFrame, p: usize, w: usize, h: usize) -> Result<(&[u8], usize), i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ls = if ls_raw == 0 { w } else { ls_raw as usize };
    if ls < w || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    if data.len() < plane_need(ls, w, h) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((data, ls))
}

/// Copy one plane into a tightly packed buffer (active width only).
fn tight_plane(f: &AVFrame, p: usize, d: &PixDesc) -> Result<Vec<u8>, i32> {
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let (data, ls) = plane_view(f, p, pw, ph)?;
    let mut out = Vec::with_capacity(pw * ph);
    for y in 0..ph {
        out.extend_from_slice(&data[y * ls..y * ls + pw]);
    }
    Ok(out)
}

/// Copy every plane of `f` into tightly packed buffers; returns the planes
/// and their active linesizes.
fn copy_planes(f: &AVFrame, d: &PixDesc) -> Result<(Vec<Vec<u8>>, Vec<i32>), i32> {
    let linesizes = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    let n = plane_count(d);
    let mut planes = Vec::with_capacity(n);
    let mut ls = Vec::with_capacity(n);
    for p in 0..n {
        planes.push(tight_plane(f, p, d)?);
        ls.push(linesizes[p]);
    }
    Ok((planes, ls))
}

fn make_video_output(
    src: &AVFrame,
    w: i32,
    h: i32,
    planes: Vec<Vec<u8>>,
    linesizes: &[i32],
) -> AVFrame {
    let mut out = AVFrame::new();
    out.width = w;
    out.height = h;
    out.format = src.format;
    out.pts = src.pts;
    out.pkt_duration = src.pkt_duration;
    out.time_base = src.time_base;
    out.flags = src.flags;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.channels = src.channels;
    out.nb_samples = src.nb_samples;
    for (i, buf) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

// ============================================================= monochrome

/// 8-bit entries of the `pix_fmts[]` list of `vf_monochrome.c`.
const MONOCHROME_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p", "yuvj422p",
    "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
];

/// `envelope()` of `vf_monochrome.c` (all f32 arithmetic).
fn envelope(x: f32) -> f32 {
    const BETA: f32 = 0.6;
    if x < BETA {
        let tmp = (x / BETA - 1.0).abs();
        1.0 - tmp * tmp
    } else {
        let tmp = (1.0 - x) / (1.0 - BETA);
        tmp * tmp * (3.0 - 2.0 * tmp)
    }
}

/// `filter()` of `vf_monochrome.c`.
fn mono_spot(b: f32, r: f32, u: f32, v: f32, size: f32) -> f32 {
    (-av_clipf(((b - u) * (b - u) + (r - v) * (r - v)) * size, 0.0, 1.0)).exp()
}

/// `vf_monochrome.c` monochrome (convert to gray around a chroma spot).
pub struct MonochromeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub cb: f32,
    pub cr: f32,
    pub size: f32,
    pub high: f32,
    pub depth: i32,
    pub subw: i32,
    pub subh: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MonochromeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cb: 0.0,
            cr: 0.0,
            size: 1.0,
            high: 0.0,
            depth: 8,
            subw: 0,
            subh: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["cb", "cr", "size", "high"], |key, val| {
            match key {
                "cb" => s.cb = parse_float_opt(val, -1.0, 1.0)?,
                "cr" => s.cr = parse_float_opt(val, -1.0, 1.0)?,
                "size" => s.size = parse_float_opt(val, 0.1, 10.0)?,
                "high" => s.high = parse_float_opt(val, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MONOCHROME_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.subw = d.log2_chroma_w;
        self.subh = d.log2_chroma_h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `filter_frame`: one pass over luma reading the original chroma, then
    /// a second pass clearing chroma to the neutral value (`clear_uv`).
    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MONOCHROME_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let (mut planes, ls) = copy_planes(frame, &d)?;
        let width = frame.width as usize;
        let height = frame.height as usize;
        let subw = self.subw as usize;
        let subh = self.subh as usize;
        let max = 255.0f32;
        let imax = 1.0f32 / max;
        let ihigh = 1.0 - self.high;
        let size = 1.0 / self.size;
        let b = self.cb * 0.5;
        let r = self.cr * 0.5;
        let (cw, ch) = plane_dims(&d, frame.width, frame.height, 1);
        for y in 0..height {
            let cy = y >> subh;
            for x in 0..width {
                let cx = x >> subw;
                let yv = f32::from(planes[0][y * width + x]) * imax;
                let u = f32::from(planes[1][cy * cw + cx]) * imax - 0.5;
                let v = f32::from(planes[2][cy * cw + cx]) * imax - 0.5;
                let ny = mono_spot(b, r, u, v, size);
                let tt = envelope(yv);
                let t = tt + (1.0 - tt) * ihigh;
                let ny = (1.0 - t) * yv + t * ny * yv;
                planes[0][y * width + x] = av_clip_uint8(lrintf(ny * max));
            }
        }
        // clear_uv runs after the whole luma pass (it destroys the chroma
        // the luma pass reads).
        for y in 0..ch {
            for x in 0..cw {
                planes[1][y * cw + x] = 128;
                planes[2][y * cw + x] = 128;
            }
        }
        Ok(make_video_output(frame, frame.width, frame.height, planes, &ls))
    }
}

impl FilterInstance for MonochromeFilter {
    fn name(&self) -> &str {
        "monochrome"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

// ================================================================ neighbor

/// The four filters of `vf_neighbor.c`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NeighborKind {
    Erosion,
    Dilation,
    Deflate,
    Inflate,
}

impl NeighborKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Erosion => "erosion",
            Self::Dilation => "dilation",
            Self::Deflate => "deflate",
            Self::Inflate => "inflate",
        }
    }

    /// `coordinates` is only declared for erosion/dilation.
    pub fn has_coordinates(self) -> bool {
        matches!(self, Self::Erosion | Self::Dilation)
    }
}

/// 8-bit entries of the `pix_fmts[]` list of `vf_neighbor.c`.
const NEIGHBOR_FORMATS8: &[&str] = &[
    "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p", "yuv420p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// Neighbour position class of a pixel within a row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    Left,
    Mid,
    Right,
}

/// `vf_neighbor.c` erosion/dilation/deflate/inflate.
pub struct NeighborFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub kind: NeighborKind,
    pub coordinates: i32,
    pub threshold: [i32; 4],
    pub planewidth: [i32; 4],
    pub planeheight: [i32; 4],
    pub nb_planes: usize,
    pub depth: i32,
    pub max: i32,
    pub bpc: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl NeighborFilter {
    pub fn parse(kind: NeighborKind, args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind,
            coordinates: 255,
            threshold: [65535; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            depth: 8,
            max: 255,
            bpc: 1,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        let positional: &[&str] = if kind.has_coordinates() {
            &[
                "coordinates",
                "threshold0",
                "threshold1",
                "threshold2",
                "threshold3",
            ]
        } else {
            &["threshold0", "threshold1", "threshold2", "threshold3"]
        };
        walk_opts(args, positional, |key, val| {
            match key {
                "coordinates" if kind.has_coordinates() => {
                    s.coordinates = parse_int_opt(val, 0.0, 255.0)? as i32;
                }
                "threshold0" => s.threshold[0] = parse_int_opt(val, 0.0, 65535.0)? as i32,
                "threshold1" => s.threshold[1] = parse_int_opt(val, 0.0, 65535.0)? as i32,
                "threshold2" => s.threshold[2] = parse_int_opt(val, 0.0, 65535.0)? as i32,
                "threshold3" => s.threshold[3] = parse_int_opt(val, 0.0, 65535.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, NEIGHBOR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.bpc = (self.depth + 7) / 8;
        let cw = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[1] = cw;
        self.planewidth[2] = cw;
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        let ch = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[1] = ch;
        self.planeheight[2] = ch;
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.nb_planes = plane_count(&d);
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// Neighbour sample `i` of pixel `(x, y)` for the given edge class,
    /// mirroring the pointer tables of `filter_slice()`.
    #[inline]
    fn neighbor_at(
        &self,
        src: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        edge: Edge,
        i: usize,
    ) -> i32 {
        let (dx, dy): (i32, i32) = match edge {
            Edge::Mid => match i {
                0 => (-1, -1),
                1 => (0, -1),
                2 => (1, -1),
                3 => (-1, 0),
                4 => (1, 0),
                5 => (-1, 1),
                6 => (0, 1),
                _ => (1, 1),
            },
            Edge::Left => match i {
                0 => (1, -1),
                1 => (0, -1),
                2 => (1, -1),
                3 => (1, 0),
                4 => (1, 0),
                5 => (1, 1),
                6 => (0, 1),
                _ => (1, 1),
            },
            Edge::Right => match i {
                0 => (-1, -1),
                1 => (0, -1),
                2 => (-1, -1),
                3 => (-1, 0),
                4 => (-1, 0),
                5 => (-1, 1),
                6 => (0, 1),
                _ => (-1, 1),
            },
        };
        let nh = y > 0;
        let ph = y < height - 1;
        let sx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
        let sy = if dy < 0 {
            if nh { y - 1 } else { y }
        } else if dy > 0 {
            if ph { y + 1 } else { y }
        } else {
            y
        };
        i32::from(src[sy * stride + sx])
    }

    /// Apply the kind's 8-bit kernel at one pixel.
    fn apply_pixel(
        &self,
        src: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        edge: Edge,
        threshold: i32,
    ) -> u8 {
        let p1 = i32::from(src[y * stride + x]);
        match self.kind {
            NeighborKind::Erosion => {
                let mut min = p1;
                let limit = (min - threshold).max(0);
                for i in 0..8 {
                    if self.coordinates & (1 << i) != 0 {
                        min = min.min(self.neighbor_at(src, stride, width, height, x, y, edge, i));
                    }
                    min = min.max(limit);
                }
                min as u8
            }
            NeighborKind::Dilation => {
                let mut max = p1;
                let limit = (max + threshold).min(255);
                for i in 0..8 {
                    if self.coordinates & (1 << i) != 0 {
                        max = max.max(self.neighbor_at(src, stride, width, height, x, y, edge, i));
                    }
                    max = max.min(limit);
                }
                max as u8
            }
            NeighborKind::Deflate => {
                let mut sum = 0i32;
                let limit = (p1 - threshold).max(0);
                for i in 0..8 {
                    sum += self.neighbor_at(src, stride, width, height, x, y, edge, i);
                }
                (sum / 8).min(p1).max(limit) as u8
            }
            NeighborKind::Inflate => {
                let mut sum = 0i32;
                let limit = (p1 + threshold).min(255);
                for i in 0..8 {
                    sum += self.neighbor_at(src, stride, width, height, x, y, edge, i);
                }
                (sum / 8).max(p1).min(limit) as u8
            }
        }
    }

    /// `filter_slice` for one plane.
    fn process_plane(&self, src: &[u8], dst: &mut [u8], width: usize, height: usize, threshold: i32) {
        if threshold == 0 {
            dst[..width * height].copy_from_slice(&src[..width * height]);
            return;
        }
        for y in 0..height {
            for x in 0..width {
                let edge = if x == 0 {
                    Edge::Left
                } else if x == width - 1 {
                    Edge::Right
                } else {
                    Edge::Mid
                };
                dst[y * width + x] = self.apply_pixel(src, width, width, height, x, y, edge, threshold);
            }
        }
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, NEIGHBOR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let linesizes = av_image_fill_linesizes(frame.format, frame.width)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        let mut planes = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            let (pw, ph) = plane_dims(&d, frame.width, frame.height, p);
            let src = tight_plane(frame, p, &d)?;
            let mut dst = vec![0u8; pw * ph];
            self.process_plane(&src, &mut dst, pw, ph, self.threshold[p]);
            planes.push(dst);
        }
        Ok(make_video_output(frame, frame.width, frame.height, planes, &linesizes))
    }
}

impl FilterInstance for NeighborFilter {
    fn name(&self) -> &str {
        self.kind.name()
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

// =================================================================== noise

const MAX_NOISE: usize = 5120;
const MAX_SHIFT: usize = 1024;
const MAX_RES: usize = MAX_NOISE - MAX_SHIFT;

const NOISE_UNIFORM: u32 = 1;
const NOISE_TEMPORAL: u32 = 2;
const NOISE_AVERAGED: u32 = 8;
const NOISE_PATTERN: u32 = 16;

/// `patt[4]` of `vf_noise.c`.
const PATT: [i32; 4] = [-1, 0, 1, 0];

const NOISE_FLAG_NAMES: &[(&str, i64)] = &[("a", 8), ("p", 16), ("t", 2), ("u", 1)];

/// `FilterParams` of `vf_noise.h` (pointer fields are indices here).
pub struct NoiseParam {
    pub seed: i32,
    pub strength: i32,
    pub flags: u32,
    pub lfg: Option<AvLfg>,
    pub noise: Vec<i8>,
    /// `prev_shift[MAX_RES][3]`: offsets into `noise`.
    pub prev_shift: Vec<[usize; 3]>,
    pub rand_shift: Vec<i32>,
    pub rand_shift_init: bool,
}

impl NoiseParam {
    fn new() -> Self {
        Self {
            seed: -1,
            strength: 0,
            flags: 0,
            lfg: None,
            noise: Vec::new(),
            prev_shift: vec![[0usize; 3]; MAX_RES],
            rand_shift: vec![0i32; MAX_RES],
            rand_shift_init: false,
        }
    }
}

/// `RAND_N(range)` of `vf_noise.c`.
fn rand_n(lfg: &mut AvLfg, range: i32) -> i32 {
    (f64::from(range) * f64::from(lfg.get()) / (f64::from(u32::MAX) + 1.0)) as i32
}

/// `vf_noise.c` noise (add pseudo-random noise).
pub struct NoiseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub all_seed: i32,
    pub all_strength: i32,
    pub all_flags: u32,
    pub param: [NoiseParam; 4],
    pub nb_planes: usize,
    pub bytewidth: [i32; 4],
    pub height: [i32; 4],
    pub slice_threading_impossible: bool,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl NoiseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            all_seed: -1,
            all_strength: 0,
            all_flags: 0,
            param: std::array::from_fn(|_| NoiseParam::new()),
            nb_planes: 0,
            bytewidth: [0; 4],
            height: [0; 4],
            slice_threading_impossible: false,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "all_seed",
                "all_strength",
                "alls",
                "all_flags",
                "allf",
                "c0_seed",
                "c0_strength",
                "c0s",
                "c0_flags",
                "c0f",
                "c1_seed",
                "c1_strength",
                "c1s",
                "c1_flags",
                "c1f",
                "c2_seed",
                "c2_strength",
                "c2s",
                "c2_flags",
                "c2f",
                "c3_seed",
                "c3_strength",
                "c3s",
                "c3_flags",
                "c3f",
            ],
            |key, val| {
                match key {
                    "all_seed" => s.all_seed = parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32,
                    "all_strength" | "alls" => {
                        s.all_strength = parse_int_opt(val, 0.0, 100.0)? as i32;
                    }
                    "all_flags" | "allf" => {
                        s.all_flags = parse_flags_opt(val, NOISE_FLAG_NAMES, 0.0, 31.0, 0)? as u32;
                    }
                    _ => {
                        let b = key.as_bytes();
                        let mut handled = false;
                        if b.len() >= 3
                            && b[0] == b'c'
                            && b[1].is_ascii_digit()
                            && b[1] <= b'3'
                        {
                            let comp = (b[1] - b'0') as usize;
                            match &key[2..] {
                                "_seed" => {
                                    s.param[comp].seed =
                                        parse_int_opt(val, -1.0, f64::from(i32::MAX))? as i32;
                                    handled = true;
                                }
                                "_strength" | "s" => {
                                    s.param[comp].strength =
                                        parse_int_opt(val, 0.0, 100.0)? as i32;
                                    handled = true;
                                }
                                "_flags" | "f" => {
                                    s.param[comp].flags = parse_flags_opt(
                                        val,
                                        NOISE_FLAG_NAMES,
                                        0.0,
                                        31.0,
                                        0,
                                    )? as u32;
                                    handled = true;
                                }
                                _ => {}
                            }
                        }
                        if !handled {
                            return Err(EINVAL);
                        }
                    }
                }
                Ok(())
            },
        )?;
        s.init();
        Ok(s)
    }

    /// `init()`: the `all_*` overrides, then noise table generation.
    fn init(&mut self) {
        for i in 0..4 {
            if self.all_seed >= 0 {
                self.param[i].seed = self.all_seed;
            } else {
                self.param[i].seed = 123457;
            }
            if self.all_strength != 0 {
                self.param[i].strength = self.all_strength;
            }
            if self.all_flags != 0 {
                self.param[i].flags = self.all_flags;
            }
        }
        for i in 0..4 {
            if self.param[i].strength != 0 {
                self.init_noise(i);
            }
        }
    }

    /// `init_noise()` for component `comp`.
    fn init_noise(&mut self, comp: usize) {
        let p = &mut self.param[comp];
        let strength = p.strength;
        let flags = p.flags;
        // C: fp->seed + comp*31415U (unsigned arithmetic).
        let seed = (p.seed as u32).wrapping_add((comp as u32).wrapping_mul(31415));
        let mut lfg = AvLfg::init(seed);
        let mut noise = vec![0i8; MAX_NOISE];
        let mut j: i32 = 0;
        for i in 0..MAX_NOISE {
            if flags & NOISE_UNIFORM != 0 {
                if flags & NOISE_AVERAGED != 0 {
                    if flags & NOISE_PATTERN != 0 {
                        let v = (rand_n(&mut lfg, strength) - strength / 2) / 6;
                        let d = f64::from(PATT[(j % 4) as usize]) * f64::from(strength)
                            * 0.25
                            / 3.0;
                        noise[i] = ((f64::from(v) + d) as i32 as u8) as i8;
                    } else {
                        noise[i] = ((rand_n(&mut lfg, strength) - strength / 2) / 3) as i8;
                    }
                } else if flags & NOISE_PATTERN != 0 {
                    let v = (rand_n(&mut lfg, strength) - strength / 2) / 2;
                    let d = f64::from(PATT[(j % 4) as usize]) * f64::from(strength) * 0.25;
                    noise[i] = ((f64::from(v) + d) as i32 as u8) as i8;
                } else {
                    noise[i] = (rand_n(&mut lfg, strength) - strength / 2) as i8;
                }
            } else {
                let (mut x1, mut x2, mut w);
                loop {
                    x1 = 2.0 * f64::from(lfg.get()) / f64::from(u32::MAX as f32) - 1.0;
                    x2 = 2.0 * f64::from(lfg.get()) / f64::from(u32::MAX as f32) - 1.0;
                    w = x1 * x1 + x2 * x2;
                    if w < 1.0 {
                        break;
                    }
                }
                w = ((-2.0 * w.ln()) / w).sqrt();
                let mut y1 = x1 * w;
                y1 *= f64::from(strength) / 3.0f64.sqrt();
                if flags & NOISE_PATTERN != 0 {
                    y1 /= 2.0;
                    y1 += f64::from(PATT[(j % 4) as usize]) * f64::from(strength) * 0.35;
                }
                // av_clipf takes float: the double is rounded to float first.
                let mut y1 = f64::from(av_clipf(y1 as f32, -128.0, 127.0));
                if flags & NOISE_AVERAGED != 0 {
                    y1 /= 3.0;
                }
                noise[i] = ((y1 as i32) as u8) as i8;
            }
            if rand_n(&mut lfg, 6) == 0 {
                j -= 1;
            }
            j += 1;
        }
        for i in 0..MAX_RES {
            for k in 0..3 {
                p.prev_shift[i][k] = (lfg.get() & (MAX_SHIFT as u32 - 1)) as usize;
            }
        }
        p.noise = noise;
        p.lfg = Some(lfg);
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !noise_format_ok(&d) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        self.bytewidth = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        let ch = ceil_rshift(h, d.log2_chroma_h);
        self.height[1] = ch;
        self.height[2] = ch;
        self.height[0] = h;
        self.height[3] = h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `filter_frame`'s rand_shift refresh loop (all four components).
    fn refresh_rand_shift(&mut self, h: i32) {
        for comp in 0..4 {
            let p = &mut self.param[comp];
            if (!p.rand_shift_init || (p.flags & NOISE_TEMPORAL) != 0) && p.strength != 0 {
                let lfg = p.lfg.as_mut().expect("lfg initialized with strength");
                for i in 0..MAX_RES {
                    p.rand_shift[i] = (lfg.get() & (MAX_SHIFT as u32 - 1)) as i32;
                }
                p.rand_shift_init = true;
                if p.flags & NOISE_AVERAGED != 0 && h > MAX_RES as i32 {
                    self.slice_threading_impossible = true;
                }
            }
        }
    }

    /// `noise()` for one plane (`start = 0`, `end = height`).
    fn process_plane(&mut self, plane: usize, dst: &mut [u8], src: &[u8], width: usize, height: usize) {
        let p = &mut self.param[plane];
        if p.noise.is_empty() {
            dst[..width * height].copy_from_slice(&src[..width * height]);
            return;
        }
        let flags = p.flags;
        for y in 0..height {
            let ix = y & (MAX_RES - 1);
            let row = y * width;
            let mut x = 0usize;
            while x < width {
                let w = (width - x).min(MAX_RES);
                let shift = p.rand_shift[ix] as usize;
                if flags & NOISE_AVERAGED != 0 {
                    let s0 = p.prev_shift[ix][0];
                    let s1 = p.prev_shift[ix][1];
                    let s2 = p.prev_shift[ix][2];
                    for i in 0..w {
                        let n = i32::from(p.noise[s0 + i])
                            + i32::from(p.noise[s1 + i])
                            + i32::from(p.noise[s2 + i]);
                        let sv = src[row + x + i] as i8;
                        dst[row + x + i] = (i32::from(sv) + ((n * i32::from(sv)) >> 7)) as u8;
                    }
                    p.prev_shift[ix][shift % 3] = shift;
                } else {
                    for i in 0..w {
                        let v = i32::from(src[row + x + i]) + i32::from(p.noise[shift + i]);
                        dst[row + x + i] = av_clip_uint8(v);
                    }
                }
                x += MAX_RES;
            }
        }
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !noise_format_ok(&d) {
            return Err(EINVAL);
        }
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        self.refresh_rand_shift(frame.height);
        let linesizes = av_image_fill_linesizes(frame.format, frame.width)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        let mut planes = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            // vf_noise.c works in bytes: width = av_image_fill_linesizes(),
            // height = the plane height array (chroma-subsampled except for
            // luma and alpha planes).
            let pw = linesizes[p] as usize;
            let ph = if p > 0 && !is_alpha_plane(&d, p) {
                ceil_rshift(frame.height, d.log2_chroma_h) as usize
            } else {
                frame.height as usize
            };
            let src = tight_plane_bytes(frame, p, pw, ph)?;
            let mut dst = vec![0u8; pw * ph];
            self.process_plane(p, &mut dst, &src, pw, ph);
            planes.push(dst);
        }
        Ok(make_video_output(frame, frame.width, frame.height, planes, &linesizes))
    }
}

/// Copy `h` rows of `w` bytes into a tight buffer (byte-addressed planes,
/// needed for interleaved formats like NV12 where the chroma plane width is
/// the luma byte width).
fn tight_plane_bytes(f: &AVFrame, p: usize, w: usize, h: usize) -> Result<Vec<u8>, i32> {
    let (data, ls) = plane_view(f, p, w, h)?;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&data[y * ls..y * ls + w]);
    }
    Ok(out)
}

/// The upstream `query_formats` predicate of `vf_noise.c`: planar and
/// component depth a multiple of 8.
fn noise_format_ok(d: &PixDesc) -> bool {
    d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 && d.comp[0].depth & 7 == 0
}

impl FilterInstance for NoiseFilter {
    fn name(&self) -> &str {
        "noise"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

// ===================================================================== mix

/// The upstream `query_formats` predicate of `vf_mix.c`: reject bitstream,
/// hwaccel, paletted and big-endian formats (HAVE_BIGENDIAN is false on the
/// oracle/x86 target).
fn mix_format_ok(d: &PixDesc) -> bool {
    let reject = AV_PIX_FMT_FLAG_BITSTREAM
        | AV_PIX_FMT_FLAG_HWACCEL
        | AV_PIX_FMT_FLAG_PALETTE
        | AV_PIX_FMT_FLAG_BE;
    d.flags & reject == 0
}

/// `vf_mix.c` mix (weighted average of N video inputs).
pub struct MixFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub inputs: i32,
    pub weights_str: String,
    pub scale: f32,
    pub planes: i32,
    pub duration: i32,
    pub weights: Vec<f32>,
    pub wfactor: f32,
    pub fast: bool,
    pub depth: i32,
    pub max: i32,
    pub nb_planes: usize,
    pub linesizes: [i32; 4],
    pub height: [i32; 4],
    aux: Vec<Option<AVFrame>>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MixFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            inputs: 2,
            weights_str: "1 1".to_string(),
            scale: 0.0,
            planes: 15,
            duration: 0,
            weights: Vec::new(),
            wfactor: 0.0,
            fast: true,
            depth: 8,
            max: 255,
            nb_planes: 0,
            linesizes: [0; 4],
            height: [0; 4],
            aux: Vec::new(),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["inputs", "weights", "scale", "planes", "duration"],
            |key, val| {
                match key {
                    "inputs" => s.inputs = parse_int_opt(val, 2.0, f64::from(i16::MAX))? as i32,
                    "weights" => s.weights_str = strip_quotes(val),
                    "scale" => s.scale = parse_float_opt(val, 0.0, f64::from(i16::MAX))?,
                    "planes" => s.planes = parse_flags_opt(val, &[], 0.0, 15.0, 15)? as i32,
                    "duration" => {
                        s.duration = parse_int_named(
                            val,
                            &[("longest", 0), ("shortest", 1), ("first", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        for i in 0..s.inputs {
            s.in_pads.push(FilterPad::new(&format!("input{i}"), MEDIA_VIDEO));
        }
        s.aux = vec![None; s.inputs as usize];
        s.parse_weights()?;
        Ok(s)
    }

    /// `parse_weights()`.
    fn parse_weights(&mut self) -> Result<(), i32> {
        self.fast = true;
        self.wfactor = 0.0;
        let n = self.inputs as usize;
        self.weights = vec![0.0f32; n];
        let mut last = 0usize;
        let mut i = 0usize;
        // av_strtok(p, " |", &saveptr): delimiters are space and '|'.
        for tok in self
            .weights_str
            .split([' ', '|'])
            .filter(|t| !t.is_empty())
        {
            if i >= n {
                break;
            }
            let v = c_float_prefix(tok).ok_or(EINVAL)?;
            self.weights[i] = v;
            self.wfactor += v;
            if i > 0 {
                self.fast &= self.weights[i] == self.weights[0];
            }
            last = i;
            i += 1;
        }
        while i < n {
            self.weights[i] = self.weights[last];
            self.wfactor += self.weights[i];
            i += 1;
        }
        if self.scale == 0.0 {
            self.wfactor = 1.0 / self.wfactor;
        } else {
            if self.scale != 1.0 / self.wfactor {
                self.fast = false;
            }
            self.wfactor = self.scale;
        }
        Ok(())
    }

    /// Store an auxiliary input frame (index >= 1) for the single-input
    /// [`FilterInstance::filter_frame`] entry point.
    pub fn set_input(&mut self, idx: usize, frame: AVFrame) {
        if idx < self.aux.len() {
            self.aux[idx] = Some(frame);
        }
    }

    /// `config_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !mix_format_ok(&d) {
            return Err(EINVAL);
        }
        if d.comp[0].depth != 8 {
            // Documented limit: the uint16/float MIX_SLICE variants are not
            // ported.
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.nb_planes = plane_count(&d);
        self.linesizes = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        let ch = ceil_rshift(h, d.log2_chroma_h);
        self.height[1] = ch;
        self.height[2] = ch;
        self.height[0] = h;
        self.height[3] = h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `mix_frames()` (8-bit `MIX_SLICE(uint8_t, lrintf, CLIP8)`), one job.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if frames.len() != self.inputs as usize {
            return Err(EINVAL);
        }
        let first = &frames[0];
        let d = av_pix_fmt_desc_get(first.format).ok_or(AVERROR_INVALIDDATA)?;
        if !mix_format_ok(&d) {
            return Err(EINVAL);
        }
        for f in frames {
            if f.format != first.format || f.width != first.width || f.height != first.height {
                return Err(EINVAL);
            }
        }
        if !self.configured
            || self.format != first.format
            || self.w != first.width
            || self.h != first.height
        {
            self.setup(first.format, first.width, first.height)?;
        }
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            let row = self.linesizes[p] as usize;
            let hh = self.height[p] as usize;
            let mut dst = vec![0u8; row * hh];
            if (1 << p) & self.planes == 0 {
                let (data, ls) = plane_view(first, p, row, hh)?;
                for y in 0..hh {
                    dst[y * row..(y + 1) * row].copy_from_slice(&data[y * ls..y * ls + row]);
                }
                planes.push(dst);
                continue;
            }
            let mut views = Vec::with_capacity(frames.len());
            for f in frames {
                views.push(plane_view(f, p, row, hh)?);
            }
            for y in 0..hh {
                for x in 0..row {
                    let mut val = 0.0f32;
                    for (i, (data, ls)) in views.iter().enumerate() {
                        let src = f32::from(data[y * ls + x]);
                        val += src * self.weights[i];
                    }
                    dst[y * row + x] = av_clip_uint8(lrintf(val * self.wfactor));
                }
            }
            planes.push(dst);
        }
        Ok(make_video_output(first, first.width, first.height, planes, &self.linesizes))
    }

    /// Two-input mix (the common case).
    pub fn filter_pair(&mut self, a: &AVFrame, b: &AVFrame) -> Result<AVFrame, i32> {
        if self.inputs != 2 {
            return Err(EINVAL);
        }
        self.filter_frames(&[a.clone_ref(), b.clone_ref()])
    }
}

impl FilterInstance for MixFilter {
    fn name(&self) -> &str {
        "mix"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    /// Single-input fallback: the passed frame is input 0, the others must
    /// have been stored with [`MixFilter::set_input`].
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut frames = Vec::with_capacity(self.inputs as usize);
        frames.push(frame);
        for i in 1..self.inputs as usize {
            frames.push(self.aux[i].clone().ok_or(EINVAL)?);
        }
        if !self.configured {
            self.setup(link.format, link.w, link.h)?;
        }
        self.filter_frames(&frames)
    }
}

// ==================================================================== tmix

/// `vf_mix.c` tmix (mix successive frames), 8-bit path.
pub struct TmixFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub frames: i32,
    pub weights_str: String,
    pub scale: f32,
    pub planes: i32,
    pub weights: Vec<f32>,
    pub wfactor: f32,
    pub fast: bool,
    pub depth: i32,
    pub max: i32,
    pub nb_planes: usize,
    pub linesizes: [i32; 4],
    pub height: [i32; 4],
    pub sum: [Vec<u16>; 4],
    frame_buf: Vec<Option<AVFrame>>,
    nb_frames: usize,
    nb_unique_frames: usize,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl TmixFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frames: 3,
            weights_str: "1 1 1".to_string(),
            scale: 0.0,
            planes: 15,
            weights: Vec::new(),
            wfactor: 0.0,
            fast: true,
            depth: 8,
            max: 255,
            nb_planes: 0,
            linesizes: [0; 4],
            height: [0; 4],
            sum: std::array::from_fn(|_| Vec::new()),
            frame_buf: Vec::new(),
            nb_frames: 0,
            nb_unique_frames: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["frames", "weights", "scale", "planes"], |key, val| {
            match key {
                "frames" => s.frames = parse_int_opt(val, 1.0, 1024.0)? as i32,
                "weights" => s.weights_str = strip_quotes(val),
                "scale" => s.scale = parse_float_opt(val, 0.0, f64::from(i16::MAX))?,
                "planes" => s.planes = parse_flags_opt(val, &[], 0.0, 15.0, 15)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.frame_buf = vec![None; s.frames as usize];
        s.parse_weights()?;
        Ok(s)
    }

    /// Same weight parsing as `parse_weights()` in the mix context.
    fn parse_weights(&mut self) -> Result<(), i32> {
        self.fast = true;
        self.wfactor = 0.0;
        let n = self.frames as usize;
        self.weights = vec![0.0f32; n];
        let mut last = 0usize;
        let mut i = 0usize;
        for tok in self
            .weights_str
            .split([' ', '|'])
            .filter(|t| !t.is_empty())
        {
            if i >= n {
                break;
            }
            let v = c_float_prefix(tok).ok_or(EINVAL)?;
            self.weights[i] = v;
            self.wfactor += v;
            if i > 0 {
                self.fast &= self.weights[i] == self.weights[0];
            }
            last = i;
            i += 1;
        }
        while i < n {
            self.weights[i] = self.weights[last];
            self.wfactor += self.weights[i];
            i += 1;
        }
        if self.scale == 0.0 {
            self.wfactor = 1.0 / self.wfactor;
        } else {
            if self.scale != 1.0 / self.wfactor {
                self.fast = false;
            }
            self.wfactor = self.scale;
        }
        Ok(())
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !mix_format_ok(&d) {
            return Err(EINVAL);
        }
        if d.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.nb_planes = plane_count(&d);
        self.linesizes = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        let ch = ceil_rshift(h, d.log2_chroma_h);
        self.height[1] = ch;
        self.height[2] = ch;
        self.height[0] = h;
        self.height[3] = h;
        for p in 0..4usize {
            self.sum[p] = vec![0u16; (self.linesizes[p] as usize) * (self.height[p] as usize)];
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `mix_frames()` given the current window (`nb_unique` relevant).
    fn mix_frames(&mut self, out: &mut AVFrame, nb_unique: usize) -> Result<(), i32> {
        if self.fast {
            self.fast_tmix_slice(out, nb_unique);
        } else {
            self.mix_slice(out, nb_unique);
        }
        Ok(())
    }

    /// `FAST_TMIX_SLICE(uint8_t, uint16_t, nb_inputs >> 1)`.
    fn fast_tmix_slice(&mut self, out: &mut AVFrame, nb_unique: usize) {
        let nb_inputs = self.frames as usize;
        let idx = nb_inputs.saturating_sub(nb_unique);
        let round = (nb_inputs >> 1) as u32;
        let mult = 1 + (nb_inputs - 1) * usize::from(idx == nb_inputs - 1);
        for p in 0..self.nb_planes {
            let width = self.linesizes[p] as usize;
            let hh = self.height[p] as usize;
            let dst = out.buf[p].as_mut().unwrap();
            let dst = dst.make_mut();
            let src0 = self.frame_buf[idx].as_ref().unwrap();
            let src1 = self.frame_buf[nb_inputs - 1].as_ref().unwrap();
            let (d0, ls0) = (src0.plane(p), src0.linesize[p] as usize);
            let (d1, ls1) = (src1.plane(p), src1.linesize[p] as usize);
            let sum = &mut self.sum[p];
            for y in 0..hh {
                for x in 0..width {
                    let si = y * width + x;
                    sum[si] = sum[si]
                        .wrapping_add((u16::from(d1[y * ls1 + x])).wrapping_mul(mult as u16));
                    let v = (u32::from(sum[si]) + round) / nb_inputs as u32;
                    dst[y * width + x] = v as u8;
                    sum[si] = sum[si].wrapping_sub(u16::from(d0[y * ls0 + x]));
                }
            }
        }
    }

    /// `MIX_SLICE(uint8_t, lrintf, CLIP8)` over the window.
    fn mix_slice(&mut self, out: &mut AVFrame, nb_unique: usize) {
        let nb_inputs = self.frames as usize;
        for p in 0..self.nb_planes {
            let width = self.linesizes[p] as usize;
            let hh = self.height[p] as usize;
            let dst = out.buf[p].as_mut().unwrap();
            let dst = dst.make_mut();
            if (1 << p) & self.planes == 0 {
                let src = self.frame_buf[0].as_ref().unwrap();
                let (data, ls) = (src.plane(p), src.linesize[p] as usize);
                for y in 0..hh {
                    dst[y * width..(y + 1) * width]
                        .copy_from_slice(&data[y * ls..y * ls + width]);
                }
                continue;
            }
            let mut views = Vec::with_capacity(nb_inputs);
            for i in 0..nb_inputs {
                let f = self.frame_buf[i].as_ref().unwrap();
                views.push((f.plane(p), f.linesize[p] as usize));
            }
            let _ = nb_unique;
            for y in 0..hh {
                for x in 0..width {
                    let mut val = 0.0f32;
                    for (i, (data, ls)) in views.iter().enumerate() {
                        val += f32::from(data[y * ls + x]) * self.weights[i];
                    }
                    dst[y * width + x] = av_clip_uint8(lrintf(val * self.wfactor));
                }
            }
        }
    }

    fn alloc_output(&self, src: &AVFrame) -> AVFrame {
        let mut out = AVFrame::new();
        out.width = src.width;
        out.height = src.height;
        out.format = src.format;
        out.pts = src.pts;
        out.time_base = src.time_base;
        for p in 0..self.nb_planes {
            out.linesize[p] = self.linesizes[p];
            out.buf[p] = Some(AVBuffer::new(
                (self.linesizes[p] as usize) * (self.height[p] as usize),
            ));
        }
        out
    }

    /// `tmix_filter_frame`: returns exactly one output frame per input.
    pub fn push(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let nb_inputs = self.frames as usize;
        if nb_inputs == 1 {
            return Ok(frame);
        }
        if self.nb_frames < nb_inputs {
            self.frame_buf[self.nb_frames] = Some(frame);
            self.nb_frames += 1;
            self.nb_unique_frames += 1;
            while self.nb_frames < nb_inputs {
                let prev = self.frame_buf[self.nb_frames - 1].as_ref().unwrap().clone_ref();
                self.frame_buf[self.nb_frames] = Some(prev);
                self.nb_frames += 1;
            }
        } else {
            self.nb_unique_frames = (self.nb_unique_frames + 1).min(nb_inputs);
            self.frame_buf[0] = None;
            for i in 1..nb_inputs {
                self.frame_buf[i - 1] = self.frame_buf[i].take();
            }
            self.frame_buf[nb_inputs - 1] = Some(frame);
        }
        let nb_unique = self.nb_unique_frames;
        let last = self.frame_buf[self.nb_frames - 1].as_ref().unwrap().clone_ref();
        let mut out = self.alloc_output(&last);
        out.pts = last.pts;
        self.mix_frames(&mut out, nb_unique)?;
        Ok(out)
    }
}

impl FilterInstance for TmixFilter {
    fn name(&self) -> &str {
        "tmix"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.push(frame)
    }
}

impl StreamFilter for TmixFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.push(frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================ midequalizer

/// 8-bit entries of the `pix_fmts[]` list of `vf_midequalizer.c`.
const MIDEOUALIZER_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `compute_histogram8()`.
fn compute_histogram8(
    src: &[u8],
    linesize: usize,
    w: usize,
    h: usize,
    histogram: &mut [f32],
    hsize: usize,
) {
    for v in histogram.iter_mut() {
        *v = 0.0;
    }
    for y in 0..h {
        for x in 0..w {
            histogram[src[y * linesize + x] as usize] += 1.0;
        }
    }
    let hf = hsize as f32;
    for x in 0..hsize - 1 {
        histogram[x + 1] += histogram[x];
        histogram[x] /= hf;
    }
    histogram[hsize - 1] /= hf;
}

/// `compute_contrast_change()`.
fn compute_contrast_change(histogram1: &[f32], histogram2: &[f32], cchange: &mut [u32], hsize: usize) {
    for i in 0..hsize {
        let mut j = 0usize;
        while j < hsize && histogram2[j] < histogram1[i] {
            j += 1;
        }
        cchange[i] = ((i + j) / 2) as u32;
    }
}

/// `vf_midequalizer.c` midequalizer (midway histogram equalization of two
/// inputs).
pub struct MidEqualizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub width: [[i32; 4]; 2],
    pub height: [[i32; 4]; 2],
    pub nb_planes: usize,
    pub histogram_size: usize,
    pub histogram: [Vec<f32>; 2],
    pub cchange: Vec<u32>,
    second: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MidEqualizerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("in0", MEDIA_VIDEO),
                FilterPad::new("in1", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            width: [[0; 4]; 2],
            height: [[0; 4]; 2],
            nb_planes: 0,
            histogram_size: 256,
            histogram: [Vec::new(), Vec::new()],
            cchange: Vec::new(),
            second: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["planes"], |key, val| {
            match key {
                "planes" => s.planes = parse_flags_opt(val, &[], 0.0, 15.0, 15)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Store the in1 frame for the single-input [`FilterInstance`] entry.
    pub fn set_second(&mut self, frame: AVFrame) {
        self.second = Some(frame);
    }

    /// `config_input0`.
    fn setup0(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MIDEOUALIZER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[0][0] = h;
        self.height[0][3] = h;
        self.width[0][0] = w;
        self.width[0][3] = w;
        self.height[0][1] = ceil_rshift(h, vsub);
        self.height[0][2] = self.height[0][1];
        self.width[0][1] = ceil_rshift(w, hsub);
        self.width[0][2] = self.width[0][1];
        self.histogram_size = 1 << d.comp[0].depth;
        self.histogram[0] = vec![0.0f32; self.histogram_size];
        self.histogram[1] = vec![0.0f32; self.histogram_size];
        self.cchange = vec![0u32; self.histogram_size];
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `config_input1`.
    fn setup1(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MIDEOUALIZER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1][0] = h;
        self.height[1][3] = h;
        self.width[1][0] = w;
        self.width[1][3] = w;
        self.height[1][1] = ceil_rshift(h, vsub);
        self.height[1][2] = self.height[1][1];
        self.width[1][1] = ceil_rshift(w, hsub);
        self.width[1][2] = self.width[1][1];
        Ok(())
    }

    /// `process_frame`: equalize in0 against in1.
    pub fn filter_pair(&mut self, in0: &AVFrame, in1: &AVFrame) -> Result<AVFrame, i32> {
        if in0.format != in1.format {
            // memory-safety guard; upstream negotiates a common format
            return Err(EINVAL);
        }
        if !self.configured
            || self.format != in0.format
            || self.w != in0.width
            || self.h != in0.height
        {
            self.setup0(in0.format, in0.width, in0.height)?;
        }
        self.setup1(in1.format, in1.width, in1.height)?;
        let linesizes =
            av_image_fill_linesizes(in0.format, in0.width).map_err(|_| AVERROR_INVALIDDATA)?;
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            let w0 = self.width[0][p] as usize;
            let h0 = self.height[0][p] as usize;
            let (src0, ls0) = plane_view(in0, p, w0, h0)?;
            let mut dst = vec![0u8; w0 * h0];
            if (1 << p) & self.planes == 0 {
                for y in 0..h0 {
                    dst[y * w0..(y + 1) * w0].copy_from_slice(&src0[y * ls0..y * ls0 + w0]);
                }
                planes.push(dst);
                continue;
            }
            let w1 = self.width[1][p] as usize;
            let h1 = self.height[1][p] as usize;
            let (src1, ls1) = plane_view(in1, p, w1, h1)?;
            let hsize = self.histogram_size;
            compute_histogram8(src0, ls0, w0, h0, &mut self.histogram[0], hsize);
            compute_histogram8(src1, ls1, w1, h1, &mut self.histogram[1], hsize);
            compute_contrast_change(
                &self.histogram[0],
                &self.histogram[1],
                &mut self.cchange,
                hsize,
            );
            for y in 0..h0 {
                for x in 0..w0 {
                    dst[y * w0 + x] = av_clip_uint8(self.cchange[src0[y * ls0 + x] as usize] as i32);
                }
            }
            planes.push(dst);
        }
        Ok(make_video_output(in0, in0.width, in0.height, planes, &linesizes))
    }
}

impl FilterInstance for MidEqualizerFilter {
    fn name(&self) -> &str {
        "midequalizer"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup0(link.format, link.w, link.h)
    }
    /// Single-input fallback: in0 is the passed frame, in1 the frame stored
    /// with [`MidEqualizerFilter::set_second`].
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup0(link.format, link.w, link.h)?;
        }
        let second = self.second.clone().ok_or(EINVAL)?;
        self.filter_pair(&frame, &second)
    }
}

// ---------------------------------------------------------- stream driver

macro_rules! passthrough_stream {
    ($($t:ty),* $(,)?) => {$(
        impl StreamFilter for $t {
            fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
                Ok(vec![self.filter_frame(link, frame)?])
            }
            fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
                Ok(Vec::new())
            }
        }
    )*};
}

passthrough_stream!(
    MonochromeFilter,
    NeighborFilter,
    NoiseFilter,
    MixFilter,
    MidEqualizerFilter
);

// ==================================================================== factory

fn split_spec(spec: &str) -> (&str, &str) {
    match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    }
}

fn create_named(name: &str, args: &str) -> Result<Box<dyn FilterInstance>, i32> {
    match name {
        "midequalizer" => Ok(MidEqualizerFilter::parse(args)? as Box<dyn FilterInstance>),
        "mix" => Ok(MixFilter::parse(args)? as Box<dyn FilterInstance>),
        "tmix" => Ok(TmixFilter::parse(args)? as Box<dyn FilterInstance>),
        "monochrome" => Ok(MonochromeFilter::parse(args)? as Box<dyn FilterInstance>),
        "erosion" => Ok(NeighborFilter::parse(NeighborKind::Erosion, args)? as Box<dyn FilterInstance>),
        "dilation" => Ok(NeighborFilter::parse(NeighborKind::Dilation, args)? as Box<dyn FilterInstance>),
        "deflate" => Ok(NeighborFilter::parse(NeighborKind::Deflate, args)? as Box<dyn FilterInstance>),
        "inflate" => Ok(NeighborFilter::parse(NeighborKind::Inflate, args)? as Box<dyn FilterInstance>),
        "noise" => Ok(NoiseFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

fn create_named_stream(name: &str, args: &str) -> Result<Box<dyn StreamFilter>, i32> {
    match name {
        "midequalizer" => Ok(MidEqualizerFilter::parse(args)? as Box<dyn StreamFilter>),
        "mix" => Ok(MixFilter::parse(args)? as Box<dyn StreamFilter>),
        "tmix" => Ok(TmixFilter::parse(args)? as Box<dyn StreamFilter>),
        "monochrome" => Ok(MonochromeFilter::parse(args)? as Box<dyn StreamFilter>),
        "erosion" => Ok(NeighborFilter::parse(NeighborKind::Erosion, args)? as Box<dyn StreamFilter>),
        "dilation" => Ok(NeighborFilter::parse(NeighborKind::Dilation, args)? as Box<dyn StreamFilter>),
        "deflate" => Ok(NeighborFilter::parse(NeighborKind::Deflate, args)? as Box<dyn StreamFilter>),
        "inflate" => Ok(NeighborFilter::parse(NeighborKind::Inflate, args)? as Box<dyn StreamFilter>),
        "noise" => Ok(NoiseFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    create_named(name, args)
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    create_named_stream(name, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monochrome_option_ranges() {
        let f = MonochromeFilter::parse("").unwrap();
        assert_eq!((f.cb, f.cr, f.size, f.high), (0.0, 0.0, 1.0, 0.0));
        assert!(MonochromeFilter::parse("cb=1.5").is_err());
        assert!(MonochromeFilter::parse("size=0").is_err());
        assert!(MonochromeFilter::parse("size=10").is_ok());
        assert!(MonochromeFilter::parse("high=1").is_ok());
        let f = MonochromeFilter::parse("0.5:-0.5:2:0.25").unwrap();
        assert_eq!((f.cb, f.cr, f.size, f.high), (0.5, -0.5, 2.0, 0.25));
    }

    #[test]
    fn neighbor_option_handling() {
        let f = NeighborFilter::parse(NeighborKind::Erosion, "").unwrap();
        assert_eq!(f.coordinates, 255);
        assert_eq!(f.threshold, [65535; 4]);
        assert!(NeighborFilter::parse(NeighborKind::Erosion, "coordinates=256").is_err());
        // deflate/inflate have no coordinates option.
        assert!(NeighborFilter::parse(NeighborKind::Deflate, "coordinates=1").is_err());
        let f = NeighborFilter::parse(NeighborKind::Deflate, "5:6:7:8").unwrap();
        assert_eq!(f.threshold, [5, 6, 7, 8]);
        // erosion positional starts with coordinates.
        let f = NeighborFilter::parse(NeighborKind::Erosion, "1:5").unwrap();
        assert_eq!(f.coordinates, 1);
        assert_eq!(f.threshold[0], 5);
    }

    #[test]
    fn noise_all_override_and_flags() {
        let f = NoiseFilter::parse("alls=20:allf=t:all_seed=7").unwrap();
        assert_eq!(f.param[0].strength, 20);
        assert_eq!(f.param[3].strength, 20);
        assert_eq!(f.param[0].flags, NOISE_TEMPORAL);
        assert_eq!(f.param[0].seed, 7);
        // Upstream quirk: c0_seed alone is overwritten by init().
        let f = NoiseFilter::parse("c0_seed=5:c0s=10").unwrap();
        assert_eq!(f.param[0].seed, 123457);
        assert_eq!(f.param[0].strength, 10);
        let f = NoiseFilter::parse("allf=t+u").unwrap();
        assert_eq!(f.all_flags, NOISE_TEMPORAL | NOISE_UNIFORM);
        assert!(NoiseFilter::parse("allf=at").is_err());
        assert!(NoiseFilter::parse("allf=32").is_err());
        assert!(NoiseFilter::parse("alls=101").is_err());
        // Default: no noise tables.
        let f = NoiseFilter::parse("").unwrap();
        assert!(f.param.iter().all(|p| p.noise.is_empty()));
    }

    #[test]
    fn noise_seed_arithmetic() {
        // Two components with the same explicit all_seed get different LFG
        // streams because of the comp*31415 offset.
        let f = NoiseFilter::parse("alls=5:all_seed=0").unwrap();
        assert_eq!(f.param[0].noise[..8], f.param[0].noise[..8]);
        assert_ne!(f.param[0].noise[..8], f.param[1].noise[..8]);
        // Uniform strength 0 never generates noise.
        let f = NoiseFilter::parse("alls=0").unwrap();
        assert!(f.param[0].noise.is_empty());
    }

    #[test]
    fn mix_weights_and_defaults() {
        let f = MixFilter::parse("").unwrap();
        assert_eq!(f.inputs, 2);
        assert_eq!(f.weights, vec![1.0, 1.0]);
        assert_eq!(f.wfactor, 0.5);
        assert!(f.fast);
        let f = MixFilter::parse("weights=0.25 0.75").unwrap();
        assert_eq!(f.weights, vec![0.25, 0.75]);
        assert_eq!(f.wfactor, 1.0);
        assert!(!f.fast);
        // Scale overrides the normalization.
        let f = MixFilter::parse("weights=1 1:scale=2").unwrap();
        assert_eq!(f.wfactor, 2.0);
        // Fewer weights than inputs: the last one fills the rest.
        let f = MixFilter::parse("inputs=3:weights=2").unwrap();
        assert_eq!(f.weights, vec![2.0, 2.0, 2.0]);
        assert!(MixFilter::parse("weights=x").is_err());
        assert!(MixFilter::parse("inputs=1").is_err());
        assert!(MixFilter::parse("duration=bogus").is_err());
        let f = MixFilter::parse("duration=shortest").unwrap();
        assert_eq!(f.duration, 1);
    }

    #[test]
    fn tmix_defaults() {
        let f = TmixFilter::parse("").unwrap();
        assert_eq!(f.frames, 3);
        assert_eq!(f.weights, vec![1.0, 1.0, 1.0]);
        assert!(TmixFilter::parse("frames=0").is_err());
        assert!(TmixFilter::parse("frames=1025").is_err());
    }

    #[test]
    fn midequalizer_planes() {
        let f = MidEqualizerFilter::parse("").unwrap();
        assert_eq!(f.planes, 0xF);
        let f = MidEqualizerFilter::parse("planes=1").unwrap();
        assert_eq!(f.planes, 1);
        assert!(MidEqualizerFilter::parse("planes=16").is_err());
    }

    #[test]
    fn factories_dispatch() {
        for spec in [
            "monochrome",
            "erosion",
            "dilation",
            "deflate=10",
            "inflate",
            "noise=alls=20:allf=t",
            "mix=weights=1 1",
            "tmix=frames=2",
            "midequalizer",
        ] {
            assert!(create_filter(spec).is_ok(), "{spec}");
            assert!(create_stream_filter(spec).is_ok(), "{spec}");
        }
        assert!(create_filter("bogus").is_err());
    }
}
