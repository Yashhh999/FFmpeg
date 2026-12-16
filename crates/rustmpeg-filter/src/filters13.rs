//! Filter batch 13: colorlevels, deblock, dedot, deflicker and dejudder
//! (wave-63).
//!
//! Clean-room ports of `libavfilter/vf_colorlevels.c` (with
//! `libavfilter/preserve_color.h` and the `ff_fill_rgba_map` helper from
//! `libavfilter/drawutils.c`), `libavfilter/vf_deblock.c`,
//! `libavfilter/vf_dedot.c`, `libavfilter/vf_deflicker.c` and
//! `libavfilter/vf_dejudder.c` against FFmpeg `release/9.1`.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `colorlevels`:
//!   - `rimin rimax gimin gimax bimin bimax aimin aimax` (double, default
//!     0 / 1, range -1..1) and `romin romax gomin gomax bomin bomax aomin
//!     aomax` (double, default 0 / 1, range 0..1).
//!   - `preserve` (int, default `none`, range 0..6, unit `preserve`, named
//!     `none`/`lum`/`max`/`avg`/`sum`/`nrm`/`pwr`).
//!   - Positional shorthand is the AVOption declaration order with the named
//!     constants skipped: `rimin gimin bimin aimin rimax gimax bimax aimax
//!     romin gomin bomin aomin romax gomax bomax aomax preserve`.
//!   - A negative `in_min`/`in_max` switches that component's black/white
//!     point to an automatic scan of the frame (`lrint(x * 255) < 0`).
//! * `deblock`:
//!   - `filter` (int, default `strong` = 1, range 0..1, unit `filter`,
//!     named `weak`=0/`strong`=1).
//!   - `block` (int, default 8, range 4..512).
//!   - `alpha`, `beta`, `gamma`, `delta` (float, defaults .098/.05/.05/.05,
//!     range 0..1) - the four detection thresholds, scaled by the format's
//!     maximum sample value.
//!   - `planes` (int, default 15, range 0..15) - bitmask of planes to filter.
//!   - Positional: `filter block alpha beta gamma delta planes`.
//! * `dedot`:
//!   - `m` (flags, default 3, unit `m`, named `dotcrawl`=1/`rainbows`=2;
//!     flags values are not range-clamped upstream).
//!   - `lt` (float, default .079), `tl` (.079), `tc` (.058), `ct` (.019),
//!     all range 0..1.
//!   - Positional: `m lt tl tc ct`.
//! * `deflicker`:
//!   - `size`/`s` (int, default 5, range 2..129 - the alias shares the same
//!     field, so positional shorthand only lists `size`).
//!   - `mode`/`m` (int, default `am` = 0, range 0..6, unit `mode`, named
//!     `am`/`gm`/`hm`/`qm`/`cm`/`pm`/`median`).
//!   - `bypass` (bool, default 0).
//!   - Positional: `size mode bypass`.
//! * `dejudder`:
//!   - `cycle` (int, default 4, range 2..240).
//!   - Positional: `cycle`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `colorlevels`: `0rgb 0bgr argb abgr rgb0 bgr0 rgb24 bgr24 rgba bgra gbrp
//!   gbrap` (plus 16-bit/float members below).
//! * `deblock`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p
//!   yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap
//!   gray`.
//! * `dedot`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p
//!   yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap`.
//! * `deflicker`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p
//!   yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p yuva420p yuva422p
//!   yuva444p`.
//! * `dejudder`: any video format (no `pix_fmts[]` list).
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian). Every filter
//!   also lists higher-bit formats upstream: `colorlevels` has 16-bit and
//!   float planar/packed variants (GBRP9/10/12/14/16, GBRAP10/12/16,
//!   GBRPF32/GBRAPF32, RGB48/BGR48/RGBA64/BGRA64); `deblock`, `dedot` and
//!   `deflicker` have 9/10/12/14/16-bit variants (16-bit only for
//!   `dedot`/`deflicker`). Those formats appear in the upstream lists but
//!   are rejected at configure time here.
//! * Runtime option updates (`process_command`) are not exposed by this
//!   crate's filter API; options are read once at parse/configure time.
//! * `dedot` and `deflicker` are frame-delayed filters (a 5-frame window and
//!   a `size`-frame queue respectively). The push-based [`FilterInstance`]
//!   API cannot express "consumed the frame, produced nothing yet", so
//!   `filter_frame` returns `AVERROR(EAGAIN)` for input frames that only fill
//!   the delay, and the tail frames can only be obtained through
//!   [`StreamFilter::flush`]. Oracle tests drive those two through
//!   [`StreamFilter`]. `dedot` also does not emit anything for inputs shorter
//!   than its window tail, exactly like the C activate path.
//! * `deflicker` writes frame metadata (`lavfi.deflicker.luminance`,
//!   `new_luminance`, `relative_change`) upstream; [`AVFrame`] has no
//!   metadata dictionary, so that side effect is not modelled.
//! * `deflicker`'s median mode ports the C comparator literally: it compares
//!   element *addresses* (`round(aa - bb)` on `float*`), which is a total
//!   order equal to the initial index order, so `qsort` leaves the array
//!   unchanged and the median is `luminance[size >> 1] / luminance[0]`.
//! * `deflicker`'s geometric and power means call double `pow` in C (float
//!   arguments promoted); the port evaluates them in `f64` and rounds back to
//!   `f32`. `sqrtf`/`cbrtf`/`powf` stay `f32`.
//! * `colorlevels` with a negative black/white point scans `in->data[0]`
//!   with component offsets even for planar formats (upstream quirk: for
//!   GBRP the scan reads the green plane with red/blue offsets, crossing row
//!   boundaries and, on the last row, reading past the plane). The port
//!   reproduces the cross-row reads inside the active plane and skips reads
//!   past its end (upstream reads buffer padding there).
//! * `deblock` port notes: the C pointer walks can read/write the two rows
//!   past the bottom of a plane in the final vertical pass; the port bounds
//!   those accesses to the plane (upstream touches the AVFrame padding).
//!   Row padding is not modelled: planes are copied with their active
//!   linesize only.
//! * Float-to-int conversions follow the x86-64 `cvttss2si` behaviour of the
//!   oracle build: out-of-range/NaN become `INT_MIN` (then `av_clip_uint8`
//!   maps to 0), not Rust's saturating cast.
//! * `dejudder` changes only timestamps; pixels pass through untouched. Its
//!   output time base is `in_time_base / (2 * cycle)` and frame rate is
//!   multiplied by `2 * cycle` upstream (the port stores the time base; the
//!   graph [`Link`] has no frame-rate field).
//! * `colorlevels`/`deblock` assume the writable-input path (upstream
//!   processes in place when the frame is writable and allocates otherwise;
//!   the port always behaves like the writable path, preserving bytes the C
//!   does not write).

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::manual_memcpy,
    clippy::manual_range_contains,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::wildcard_imports,
    clippy::unreadable_literal
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_image_fill_linesizes, av_pix_fmt_desc_get, AVBuffer, AVFrame,
    AVRational, PixDesc,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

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
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                    && key.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '/' || c == '.'
                    });
                if valid {
                    return Some((key.to_string(), strip_quotes(&seg[i + 1..])));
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

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked on the double, stored
/// as float).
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

/// `AV_OPT_TYPE_BOOL` value parsing (`set_string_bool`: named values or a
/// plain integer).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let lower = t.to_ascii_lowercase();
    match lower.as_str() {
        "true" | "y" | "yes" | "enable" | "enabled" | "on" => Ok(true),
        "false" | "n" | "no" | "disable" | "disabled" | "off" => Ok(false),
        _ => {
            let v: i64 = t.parse().map_err(|_| EINVAL)?;
            match v {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(EINVAL),
            }
        }
    }
}

/// `AV_OPT_TYPE_FLAGS` value parsing (`set_string_number`): a leading
/// numeric value sets the flags, `+name`/`-name` set/clear named constants.
/// Flags are not range-clamped upstream.
fn parse_flags_opt(s: &str, names: &[(&str, i64)], cur: i64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if t.is_empty() {
        return Err(EINVAL);
    }
    let mut val = cur;
    let mut first = true;
    let bytes = t.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut op = b'+';
        if bytes[i] == b'+' || bytes[i] == b'-' {
            op = bytes[i];
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != b'+' && bytes[i] != b'-' {
            i += 1;
        }
        let tok = &t[start..i];
        let operand: i64 = if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            *v
        } else if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            i64::from_str_radix(hex, 16).map_err(|_| EINVAL)?
        } else {
            parse_f64(tok)?.round_ties_even() as i64
        };
        if first && op == b'+' {
            val = operand;
        } else if op == b'+' {
            val |= operand;
        } else {
            val &= !operand;
        }
        first = false;
    }
    Ok(val)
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
        let (key, val) = match segment_kv(&seg) {
            Some((k, v)) => {
                no_more_shorthand = true;
                (k, v)
            }
            None => {
                if no_more_shorthand {
                    return Err(EINVAL);
                }
                let k = *positional.get(pos).ok_or(EINVAL)?;
                pos += 1;
                (k.to_string(), strip_quotes(&seg))
            }
        };
        set(&key, &val)?;
    }
    Ok(())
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

/// `AV_CEIL_RSHIFT` (libavutil/common.h).
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// Copy one plane into a tightly packed buffer (active width only).
fn tight_plane(f: &AVFrame, p: usize, d: &PixDesc) -> Result<Vec<u8>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (_, ph) = plane_dims(d, f.width, f.height, p);
    let linesizes = av_image_fill_linesizes(f.format, f.width)
        .map_err(|_| AVERROR_INVALIDDATA)?;
    let row = linesizes[p] as usize;
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 { row } else { ls_raw as usize };
    if linesize < row || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    let need = if ph == 0 {
        0
    } else {
        (ph - 1)
            .checked_mul(linesize)
            .and_then(|v| v.checked_add(row))
            .ok_or(AVERROR_INVALIDDATA)?
    };
    if data.len() < need {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut out = Vec::with_capacity(row * ph);
    for y in 0..ph {
        out.extend_from_slice(&data[y * linesize..y * linesize + row]);
    }
    Ok(out)
}

/// Copy every plane of `f` into tightly packed buffers; returns the planes
/// and their active linesizes.
fn copy_planes(f: &AVFrame, d: &PixDesc) -> Result<(Vec<Vec<u8>>, Vec<i32>), i32> {
    let linesizes = av_image_fill_linesizes(f.format, f.width)
        .map_err(|_| AVERROR_INVALIDDATA)?;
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

/// `fill_map` from drawutils.c (packed and planar RGB formats).
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        map[0] = d.comp[0].plane as u8;
        map[1] = d.comp[1].plane as u8;
        map[2] = d.comp[2].plane as u8;
        map[3] = if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            d.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = false;
        let mut depthb = 0i32;
        for i in 0..d.nb_components.max(0) as usize {
            let db = (d.comp[i].depth + 7) / 8;
            if db <= 0 || d.comp[i].offset % db != 0 {
                return Err(EINVAL);
            }
            if depthb != 0 && depthb != db {
                return Err(EINVAL);
            }
            let pos = d.comp[i].offset / db;
            had0 |= pos == 0;
            map[i] = pos as u8;
            depthb = db;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    Ok(map)
}

// --------------------------------------------------------- libavutil math

fn ffmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn ffmin(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}

fn ffmax3(a: f32, b: f32, c: f32) -> f32 {
    ffmax(ffmax(a, b), c)
}

fn ffmin3(a: f32, b: f32, c: f32) -> f32 {
    ffmin(ffmin(a, b), c)
}

/// `av_clipf_c` (libavutil/common.h): `FFMIN(FFMAX(a, amin), amax)`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffmin(ffmax(a, amin), amax)
}

/// `lrint` in the default (round-to-nearest-even) rounding mode.
fn lrint(x: f64) -> i32 {
    x.round_ties_even() as i32
}

/// x86-64 `cvttss2si` conversion of a float to int, as produced by the C
/// casts in the oracle build: out-of-range and NaN become `INT_MIN`.
fn c_ftoi(x: f32) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

// ============================================================ colorlevels

// preserve_color.h modes.
pub const P_NONE: i32 = 0;
pub const P_LUM: i32 = 1;
pub const P_MAX: i32 = 2;
pub const P_AVG: i32 = 3;
pub const P_SUM: i32 = 4;
pub const P_NRM: i32 = 5;
pub const P_PWR: i32 = 6;
pub const NB_PRESERVE: i32 = 7;

/// One `Range` of `vf_colorlevels.c`.
#[derive(Clone, Copy)]
pub struct Range {
    pub in_min: f64,
    pub in_max: f64,
    pub out_min: f64,
    pub out_max: f64,
}

impl Default for Range {
    fn default() -> Self {
        Self {
            in_min: 0.0,
            in_max: 1.0,
            out_min: 0.0,
            out_max: 1.0,
        }
    }
}

/// 8-bit entries of the `pix_fmts[]` list of `vf_colorlevels.c`.
const COLORLEVELS_FORMATS8: &[&str] = &[
    "0rgb", "0bgr", "argb", "abgr", "rgb0", "bgr0", "rgb24", "bgr24", "rgba", "bgra", "gbrp",
    "gbrap",
];

fn normalize(r: f32, g: f32, b: f32, max: f32) -> f32 {
    let (r, g, b) = (r / max, g / max, b / max);
    (r * r + g * g + b * b).sqrt()
}

fn power(r: f32, g: f32, b: f32, max: f32) -> f32 {
    let (r, g, b) = (r / max, g / max, b / max);
    (r * r * r + g * g * g + b * b * b).cbrt()
}

/// `preserve_color` from preserve_color.h. Returns `(icolor, ocolor)`.
fn preserve_color(
    mode: i32,
    ir: f32,
    ig: f32,
    ib: f32,
    r: f32,
    g: f32,
    b: f32,
    max: f32,
) -> (f32, f32) {
    match mode {
        P_LUM => (
            ffmax3(ir, ig, ib) + ffmin3(ir, ig, ib),
            ffmax3(r, g, b) + ffmin3(r, g, b),
        ),
        P_MAX => (ffmax3(ir, ig, ib), ffmax3(r, g, b)),
        P_AVG => ((ir + ig + ib + 1.0) / 3.0, (r + g + b + 1.0) / 3.0),
        P_SUM => (ir + ig + ib, r + g + b),
        P_NRM => (normalize(ir, ig, ib, max), normalize(r, g, b, max)),
        P_PWR => (power(ir, ig, ib, max), power(r, g, b, max)),
        _ => (0.0, 0.0),
    }
}

/// `vf_colorlevels.c` colorlevels (8-bit paths).
pub struct ColorLevelsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub range: [Range; 4],
    pub preserve_color: i32,
    nb_comp: usize,
    depth: i32,
    max: i32,
    planar: bool,
    bpp: i32,
    step: i32,
    rgba_map: [u8; 4],
    linesize: i32,
    format: i32,
    configured: bool,
}

impl ColorLevelsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            range: [Range::default(); 4],
            preserve_color: 0,
            nb_comp: 0,
            depth: 0,
            max: 0,
            planar: false,
            bpp: 0,
            step: 0,
            rgba_map: [0; 4],
            linesize: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "rimin", "gimin", "bimin", "aimin", "rimax", "gimax", "bimax", "aimax", "romin",
                "gomin", "bomin", "aomin", "romax", "gomax", "bomax", "aomax", "preserve",
            ],
            |key, val| {
                if key == "preserve" {
                    s.preserve_color = parse_preserve_color(val)?;
                    return Ok(());
                }
                let (comp, slot) = match key.as_bytes() {
                    [c, b'i', b'm', b'i', b'n'] => (*c, 0),
                    [c, b'i', b'm', b'a', b'x'] => (*c, 1),
                    [c, b'o', b'm', b'i', b'n'] => (*c, 2),
                    [c, b'o', b'm', b'a', b'x'] => (*c, 3),
                    _ => return Err(EINVAL),
                };
                let ci = match comp {
                    b'r' => 0usize,
                    b'g' => 1,
                    b'b' => 2,
                    b'a' => 3,
                    _ => return Err(EINVAL),
                };
                let v = if slot < 2 {
                    parse_double_opt(val, -1.0, 1.0)?
                } else {
                    parse_double_opt(val, 0.0, 1.0)?
                };
                let r = &mut s.range[ci];
                match slot {
                    0 => r.in_min = v,
                    1 => r.in_max = v,
                    2 => r.out_min = v,
                    _ => r.out_max = v,
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// Plane index holding component `c` (RGB order).
    fn plane_of(&self, c: usize) -> usize {
        if self.planar {
            [2usize, 0, 1, 3][c]
        } else {
            0
        }
    }

    fn offset_of(&self, c: usize) -> usize {
        if self.planar {
            0
        } else {
            self.rgba_map[c] as usize
        }
    }

    fn stride(&self) -> usize {
        self.step as usize
    }
}

fn parse_preserve_color(s: &str) -> Result<i32, i32> {
    let t = strip_quotes(s);
    let v = match t.trim() {
        "none" => P_NONE,
        "lum" => P_LUM,
        "max" => P_MAX,
        "avg" => P_AVG,
        "sum" => P_SUM,
        "nrm" => P_NRM,
        "pwr" => P_PWR,
        other => {
            let n = parse_f64(other)? as i64;
            if !(0..NB_PRESERVE as i64).contains(&n) {
                return Err(EINVAL);
            }
            n as i32
        }
    };
    Ok(v)
}

impl FilterInstance for ColorLevelsFilter {
    fn name(&self) -> &str {
        "colorlevels"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, COLORLEVELS_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.nb_comp = d.nb_components.max(0) as usize;
        self.planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.bpp = (self.depth + 7) >> 3;
        self.step = if self.planar {
            1
        } else {
            rustmpeg_util::av_get_padded_bits_per_pixel(link.format) >> (3 + i32::from(self.bpp == 2))
        };
        self.linesize = link.w * self.step;
        self.rgba_map = fill_rgba_map(d)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let h = f.height.max(0) as usize;
        if h == 0 || f.width <= 0 {
            return Ok(make_video_output(&f, f.width, f.height, planes, &linesizes));
        }
        let row0 = linesizes[0] as usize;
        let step = self.stride();

        // Per-component range setup (the C `switch (s->bpp)` case 1).
        let mut coeff = [0f32; 4];
        let mut imins = [0i32; 4];
        let mut omins = [0i32; 4];
        for i in 0..self.nb_comp {
            let r = self.range[i];
            let mut imin = lrint(r.in_min * 255.0);
            let mut imax = lrint(r.in_max * 255.0);
            let omin = lrint(r.out_min * 255.0);
            let omax = lrint(r.out_max * 255.0);
            if imin < 0 {
                imin = {
                    let base = &planes[0];
                    let mut val = 255i32;
                    for y in 0..h {
                        for x in (0..self.linesize as usize).step_by(step) {
                            let idx = y * row0 + x + self.rgba_map[i] as usize;
                            if idx < base.len() {
                                val = val.min(base[idx] as i32);
                            }
                        }
                    }
                    val
                };
            }
            if imax < 0 {
                imax = {
                    let base = &planes[0];
                    let mut val = 0i32;
                    for y in 0..h {
                        for x in (0..self.linesize as usize).step_by(step) {
                            let idx = y * row0 + x + self.rgba_map[i] as usize;
                            if idx < base.len() {
                                val = val.max(base[idx] as i32);
                            }
                        }
                    }
                    val
                };
            }
            coeff[i] = ((omax - omin) as f64 / (imax - imin) as f64) as f32;
            imins[i] = imin;
            omins[i] = omin;
        }

        let rows: Vec<usize> = (0..4)
            .map(|c| if c < self.nb_comp { linesizes[self.plane_of(c)] as usize } else { 0 })
            .collect();
        let preserve = self.preserve_color > 0;

        for y in 0..h {
            let mut x = 0usize;
            while x < self.linesize as usize {
                let idx = |c: usize| -> usize {
                    y * rows[c] + x + self.offset_of(c)
                };
                let pr = self.plane_of(0);
                let pg = self.plane_of(1);
                let pb = self.plane_of(2);
                let ir = planes[pr][idx(0)] as i32;
                let ig = planes[pg][idx(1)] as i32;
                let ib = planes[pb][idx(2)] as i32;
                if preserve {
                    let mut or = c_ftoi((ir - imins[0]) as f32 * coeff[0] + omins[0] as f32);
                    let mut og = c_ftoi((ig - imins[1]) as f32 * coeff[1] + omins[1] as f32);
                    let mut ob = c_ftoi((ib - imins[2]) as f32 * coeff[2] + omins[2] as f32);
                    let (icolor, ocolor) = preserve_color(
                        self.preserve_color,
                        ir as f32,
                        ig as f32,
                        ib as f32,
                        or as f32,
                        og as f32,
                        ob as f32,
                        self.max as f32,
                    );
                    if ocolor > 0.0 {
                        let ratio = icolor / ocolor;
                        or = c_ftoi(or as f32 * ratio);
                        og = c_ftoi(og as f32 * ratio);
                        ob = c_ftoi(ob as f32 * ratio);
                    }
                    planes[pr][idx(0)] = av_clip_uint8(or);
                    planes[pg][idx(1)] = av_clip_uint8(og);
                    planes[pb][idx(2)] = av_clip_uint8(ob);
                } else {
                    planes[pr][idx(0)] =
                        av_clip_uint8(c_ftoi((ir - imins[0]) as f32 * coeff[0] + omins[0] as f32));
                    planes[pg][idx(1)] =
                        av_clip_uint8(c_ftoi((ig - imins[1]) as f32 * coeff[1] + omins[1] as f32));
                    planes[pb][idx(2)] =
                        av_clip_uint8(c_ftoi((ib - imins[2]) as f32 * coeff[2] + omins[2] as f32));
                }
                x += step;
            }
            if self.nb_comp == 4 {
                let pa = self.plane_of(3);
                let mut x = 0usize;
                while x < self.linesize as usize {
                    let i = y * rows[3] + x + self.offset_of(3);
                    let ia = planes[pa][i] as i32;
                    planes[pa][i] =
                        av_clip_uint8(c_ftoi((ia - imins[3]) as f32 * coeff[3] + omins[3] as f32));
                    x += step;
                }
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ================================================================ deblock

pub const DEBLOCK_WEAK: i32 = 0;
pub const DEBLOCK_STRONG: i32 = 1;

/// 8-bit entries of the `pixel_fmts[]` list of `vf_deblock.c`.
const DEBLOCK_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

#[inline]
fn db_get(buf: &[u8], i: isize) -> i32 {
    if i >= 0 && (i as usize) < buf.len() {
        buf[i as usize] as i32
    } else {
        0
    }
}

#[inline]
fn db_set(buf: &mut [u8], i: isize, v: i32) {
    if i >= 0 && (i as usize) < buf.len() {
        buf[i as usize] = v as u8;
    }
}

/// `deblockh8_weak` / `deblockh8_strong`.
fn deblock_h(
    buf: &mut [u8],
    ls: isize,
    base: isize,
    block: i32,
    ath: i32,
    bth: i32,
    gth: i32,
    dth: i32,
    max: i32,
    strong: bool,
) {
    for x in 0..block.max(0) as isize {
        let i = base + x;
        if strong {
            let delta = db_get(buf, i) - db_get(buf, i - ls);
            if delta.abs() >= ath
                || (db_get(buf, i - ls) - db_get(buf, i - 2 * ls)).abs() >= bth
                || (db_get(buf, i + ls) - db_get(buf, i + 2 * ls)).abs() >= gth
                || (db_get(buf, i) - db_get(buf, i + ls)).abs() >= dth
            {
                continue;
            }
            let a0 = db_get(buf, i - 3 * ls);
            let b0 = db_get(buf, i - 2 * ls);
            let c0 = db_get(buf, i - ls);
            let d0 = db_get(buf, i);
            let e0 = db_get(buf, i + ls);
            let f0 = db_get(buf, i + 2 * ls);
            let a = a0 + delta / 8;
            let b = b0 + delta / 4;
            let c = c0 + delta / 2;
            let d = d0 - delta / 2;
            let e = e0 - delta / 4;
            let f = f0 - delta / 8;
            db_set(buf, i - 3 * ls, av_clip(a, 0, max));
            db_set(buf, i - 2 * ls, av_clip(b, 0, max));
            db_set(buf, i - ls, av_clip(c, 0, max));
            db_set(buf, i, av_clip(d, 0, max));
            db_set(buf, i + ls, av_clip(e, 0, max));
            db_set(buf, i + 2 * ls, av_clip(f, 0, max));
        } else {
            let delta = db_get(buf, i) - db_get(buf, i - ls);
            if delta.abs() >= ath
                || (db_get(buf, i - ls) - db_get(buf, i - 2 * ls)).abs() >= bth
                || (db_get(buf, i) - db_get(buf, i + ls)).abs() >= gth
            {
                continue;
            }
            let a0 = db_get(buf, i - 2 * ls);
            let b0 = db_get(buf, i - ls);
            let c0 = db_get(buf, i);
            let d0 = db_get(buf, i + ls);
            let a = a0 + delta / 8;
            let b = b0 + delta / 2;
            let c = c0 - delta / 2;
            let d = d0 - delta / 8;
            db_set(buf, i - 2 * ls, av_clip(a, 0, max));
            db_set(buf, i - ls, av_clip(b, 0, max));
            db_set(buf, i, av_clip(c, 0, max));
            db_set(buf, i + ls, av_clip(d, 0, max));
        }
    }
}

/// `deblockv8_weak` / `deblockv8_strong`. Note the C `continue` skips the
/// trailing `dst += dst_linesize`, so a row that fails the detection
/// thresholds is retried with every remaining loop iteration and the row
/// pointer only advances after a successful filter pass.
fn deblock_v(
    buf: &mut [u8],
    ls: isize,
    base: isize,
    block: i32,
    ath: i32,
    bth: i32,
    gth: i32,
    dth: i32,
    max: i32,
    strong: bool,
) {
    let mut row = 0isize;
    let mut y = 0i32;
    while y < block {
        let i = base + row;
        y += 1;
        if strong {
            let delta = db_get(buf, i) - db_get(buf, i - 1);
            if delta.abs() >= ath
                || (db_get(buf, i - 1) - db_get(buf, i - 2)).abs() >= bth
                || (db_get(buf, i + 1) - db_get(buf, i + 2)).abs() >= gth
                || (db_get(buf, i) - db_get(buf, i + 1)).abs() >= dth
            {
                continue;
            }
            let a0 = db_get(buf, i - 3);
            let b0 = db_get(buf, i - 2);
            let c0 = db_get(buf, i - 1);
            let d0 = db_get(buf, i);
            let e0 = db_get(buf, i + 1);
            let f0 = db_get(buf, i + 2);
            let a = a0 + delta / 8;
            let b = b0 + delta / 4;
            let c = c0 + delta / 2;
            let d = d0 - delta / 2;
            let e = e0 - delta / 4;
            let f = f0 - delta / 8;
            db_set(buf, i - 3, av_clip(a, 0, max));
            db_set(buf, i - 2, av_clip(b, 0, max));
            db_set(buf, i - 1, av_clip(c, 0, max));
            db_set(buf, i, av_clip(d, 0, max));
            db_set(buf, i + 1, av_clip(e, 0, max));
            db_set(buf, i + 2, av_clip(f, 0, max));
            row += ls;
        } else {
            let delta = db_get(buf, i) - db_get(buf, i - 1);
            if delta.abs() >= ath
                || (db_get(buf, i - 1) - db_get(buf, i - 2)).abs() >= bth
                || (db_get(buf, i) - db_get(buf, i + 1)).abs() >= gth
            {
                continue;
            }
            let a0 = db_get(buf, i - 2);
            let b0 = db_get(buf, i - 1);
            let c0 = db_get(buf, i);
            let d0 = db_get(buf, i + 1);
            let a = a0 + delta / 8;
            let b = b0 + delta / 2;
            let c = c0 - delta / 2;
            let d = d0 - delta / 8;
            db_set(buf, i - 2, av_clip(a, 0, max));
            db_set(buf, i - 1, av_clip(b, 0, max));
            db_set(buf, i, av_clip(c, 0, max));
            db_set(buf, i + 1, av_clip(d, 0, max));
            row += ls;
        }
    }
}

/// `vf_deblock.c` deblock (8-bit paths).
pub struct DeblockFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub filter: i32,
    pub block: i32,
    pub planes: i32,
    pub alpha: f32,
    pub beta: f32,
    pub gamma: f32,
    pub delta: f32,
    ath: i32,
    bth: i32,
    gth: i32,
    dth: i32,
    max: i32,
    depth: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    format: i32,
    configured: bool,
}

impl DeblockFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            filter: DEBLOCK_STRONG,
            block: 8,
            planes: 15,
            alpha: 0.098,
            beta: 0.05,
            gamma: 0.05,
            delta: 0.05,
            ath: 0,
            bth: 0,
            gth: 0,
            dth: 0,
            max: 0,
            depth: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["filter", "block", "alpha", "beta", "gamma", "delta", "planes"],
            |key, val| {
                match key {
                    "filter" => {
                        let t = strip_quotes(val);
                        s.filter = match t.trim() {
                            "weak" => DEBLOCK_WEAK,
                            "strong" => DEBLOCK_STRONG,
                            other => parse_int_opt(other, 0.0, 1.0)? as i32,
                        };
                    }
                    "block" => s.block = parse_int_opt(val, 4.0, 512.0)? as i32,
                    "alpha" => s.alpha = parse_float_opt(val, 0.0, 1.0)?,
                    "beta" => s.beta = parse_float_opt(val, 0.0, 1.0)?,
                    "gamma" => s.gamma = parse_float_opt(val, 0.0, 1.0)?,
                    "delta" => s.delta = parse_float_opt(val, 0.0, 1.0)?,
                    "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }
}

impl FilterInstance for DeblockFilter {
    fn name(&self) -> &str {
        "deblock"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, DEBLOCK_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.nb_planes = plane_count(d);
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.ath = (self.alpha * self.max as f32) as i32;
        self.bth = (self.beta * self.max as f32) as i32;
        self.gth = (self.gamma * self.max as f32) as i32;
        self.dth = (self.delta * self.max as f32) as i32;
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let block = self.block;
        let strong = self.filter != DEBLOCK_WEAK;
        for plane in 0..self.nb_planes {
            let width = self.planewidth[plane];
            let height = self.planeheight[plane];
            if (1i32 << plane) & self.planes == 0 {
                continue;
            }
            let ls = linesizes[plane] as isize;
            let buf = &mut planes[plane];
            let mut x = block;
            while x < width {
                deblock_v(
                    buf,
                    ls,
                    x as isize,
                    ffmin_i32(block, height),
                    self.ath,
                    self.bth,
                    self.gth,
                    self.dth,
                    self.max,
                    strong,
                );
                x += block;
            }
            let mut row = 0isize;
            let mut y = block;
            while y < height - block {
                row += ls * block as isize;
                deblock_h(
                    buf,
                    ls,
                    row,
                    ffmin_i32(block, width),
                    self.ath,
                    self.bth,
                    self.gth,
                    self.dth,
                    self.max,
                    strong,
                );
                let mut x = block;
                while x < width {
                    deblock_h(
                        buf,
                        ls,
                        row + x as isize,
                        ffmin_i32(block, width - x),
                        self.ath,
                        self.bth,
                        self.gth,
                        self.dth,
                        self.max,
                        strong,
                    );
                    deblock_v(
                        buf,
                        ls,
                        row + x as isize,
                        ffmin_i32(block, height - y),
                        self.ath,
                        self.bth,
                        self.gth,
                        self.dth,
                        self.max,
                        strong,
                    );
                    x += block;
                }
                y += block;
            }
            row += ls * block as isize;
            let mut x = block;
            while x < width {
                deblock_v(
                    buf,
                    ls,
                    row + x as isize,
                    ffmin_i32(block, height - y),
                    self.ath,
                    self.bth,
                    self.gth,
                    self.dth,
                    self.max,
                    strong,
                );
                x += block;
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

#[inline]
fn ffmin_i32(a: i32, b: i32) -> i32 {
    if a > b { b } else { a }
}

// ================================================================== dedot

pub const DEDOT_DOTCRAWL: i32 = 1;
pub const DEDOT_RAINBOWS: i32 = 2;

/// 8-bit entries of the `pixel_fmts[]` list of `vf_dedot.c`.
const DEDOT_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap",
];

/// `vf_dedot.c` dedot (8-bit paths). Frame-delayed: drive it through
/// [`StreamFilter`] to get the flushed tail frames.
pub struct DedotFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub m: i32,
    pub lt: f32,
    pub tl: f32,
    pub tc: f32,
    pub ct: f32,
    depth: i32,
    max: i32,
    luma2d: i32,
    luma_t: i32,
    chroma_t1: i32,
    chroma_t2: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    frames: [Option<AVFrame>; 5],
    eof: bool,
    eof_frames: i32,
    format: i32,
    configured: bool,
}

impl DedotFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            m: 3,
            lt: 0.079,
            tl: 0.079,
            tc: 0.058,
            ct: 0.019,
            depth: 0,
            max: 0,
            luma2d: 0,
            luma_t: 0,
            chroma_t1: 0,
            chroma_t2: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            frames: [None, None, None, None, None],
            eof: false,
            eof_frames: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["m", "lt", "tl", "tc", "ct"], |key, val| {
            match key {
                "m" => {
                    s.m = parse_flags_opt(
                        val,
                        &[("dotcrawl", DEDOT_DOTCRAWL as i64), ("rainbows", DEDOT_RAINBOWS as i64)],
                        s.m as i64,
                    )? as i32
                }
                "lt" => s.lt = parse_float_opt(val, 0.0, 1.0)?,
                "tl" => s.tl = parse_float_opt(val, 0.0, 1.0)?,
                "tc" => s.tc = parse_float_opt(val, 0.0, 1.0)?,
                "ct" => s.ct = parse_float_opt(val, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn shift(&mut self) {
        self.frames[0] = self.frames[1].take();
        self.frames[1] = self.frames[2].take();
        self.frames[2] = self.frames[3].take();
        self.frames[3] = self.frames[4].take();
        self.frames[4] = None;
    }

    fn all_present(&self) -> bool {
        self.frames.iter().all(Option::is_some)
    }

    /// The dedotcrawl/derainbow pass on the 5-frame window.
    fn process(&mut self) -> Result<AVFrame, i32> {
        let src = self.frames[2].as_ref().ok_or(AVERROR_INVALIDDATA)?.clone();
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&src, d)?;
        let mut fplanes: Vec<Vec<Vec<u8>>> = Vec::with_capacity(5);
        let mut flines: Vec<Vec<i32>> = Vec::with_capacity(5);
        for fr in &self.frames {
            let (p, l) = copy_planes(fr.as_ref().ok_or(AVERROR_INVALIDDATA)?, d)?;
            fplanes.push(p);
            flines.push(l);
        }

        if self.m & DEDOT_DOTCRAWL != 0 {
            let w = self.planewidth[0].max(0) as usize;
            let h = self.planeheight[0].max(0) as usize;
            let ls = flines[2][0] as usize;
            let p0 = &fplanes[0][0];
            let p1 = &fplanes[1][0];
            let srcp = &fplanes[2][0];
            let p3 = &fplanes[3][0];
            let p4 = &fplanes[4][0];
            let dst = &mut planes[0];
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    let i = y * ls + x;
                    let above = srcp[i - ls] as i32;
                    let below = srcp[i + ls] as i32;
                    let cur = srcp[i] as i32;
                    let left = srcp[i - 1] as i32;
                    let right = srcp[i + 1] as i32;
                    if (above + below - 2 * cur).abs() <= self.luma2d
                        && (left + right - 2 * cur).abs() <= self.luma2d
                    {
                        continue;
                    }
                    if (cur - p0[i] as i32).abs() <= self.luma_t
                        && (cur - p4[i] as i32).abs() <= self.luma_t
                        && (p1[i] as i32 - p3[i] as i32).abs() <= self.luma_t
                    {
                        let diff1 = (cur - p1[i] as i32).abs();
                        let diff2 = (cur - p3[i] as i32).abs();
                        dst[i] = if diff1 < diff2 {
                            ((srcp[i] as i32 + p1[i] as i32 + 1) >> 1) as u8
                        } else {
                            ((srcp[i] as i32 + p3[i] as i32 + 1) >> 1) as u8
                        };
                    }
                }
            }
        }

        if self.m & DEDOT_RAINBOWS != 0 {
            for plane in 1..3usize {
                if plane >= self.nb_planes {
                    continue;
                }
                let w = if plane == 1 {
                    self.planewidth[1].max(0) as usize
                } else {
                    self.planewidth[2].max(0) as usize
                };
                let h = if plane == 1 {
                    self.planeheight[1].max(0) as usize
                } else {
                    self.planeheight[2].max(0) as usize
                };
                let ls = flines[2][plane] as usize;
                let p0 = &fplanes[0][plane];
                let p1 = &fplanes[1][plane];
                let srcp = &fplanes[2][plane];
                let p3 = &fplanes[3][plane];
                let p4 = &fplanes[4][plane];
                let dst = &mut planes[plane];
                for y in 0..h {
                    for x in 0..w {
                        let i = y * ls + x;
                        let cur = srcp[i] as i32;
                        if (cur - p0[i] as i32).abs() <= self.chroma_t1
                            && (cur - p4[i] as i32).abs() <= self.chroma_t1
                            && (p1[i] as i32 - p3[i] as i32).abs() <= self.chroma_t1
                            && (cur - p1[i] as i32).abs() > self.chroma_t2
                            && (cur - p3[i] as i32).abs() > self.chroma_t2
                        {
                            let diff1 = (cur - p1[i] as i32).abs();
                            let diff2 = (cur - p3[i] as i32).abs();
                            dst[i] = if diff1 < diff2 {
                                ((srcp[i] as i32 + p1[i] as i32 + 1) >> 1) as u8
                            } else {
                                ((srcp[i] as i32 + p3[i] as i32 + 1) >> 1) as u8
                            };
                        }
                    }
                }
            }
        }

        Ok(make_video_output(&src, src.width, src.height, planes, &linesizes))
    }
}

impl FilterInstance for DedotFilter {
    fn name(&self) -> &str {
        "dedot"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, DEDOT_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.nb_planes = plane_count(d);
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        self.luma2d = (self.lt * self.max as f32) as i32;
        self.luma_t = (self.tl * self.max as f32) as i32;
        self.chroma_t1 = (self.tc * self.max as f32) as i32;
        self.chroma_t2 = (self.ct * self.max as f32) as i32;
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = <Self as StreamFilter>::push_frame(self, link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

// ============================================================== deflicker

pub const SMOOTH_ARITHMETIC_MEAN: i32 = 0;
pub const SMOOTH_GEOMETRIC_MEAN: i32 = 1;
pub const SMOOTH_HARMONIC_MEAN: i32 = 2;
pub const SMOOTH_QUADRATIC_MEAN: i32 = 3;
pub const SMOOTH_CUBIC_MEAN: i32 = 4;
pub const SMOOTH_POWER_MEAN: i32 = 5;
pub const SMOOTH_MEDIAN: i32 = 6;
pub const NB_SMOOTH_MODE: i32 = 7;

/// `FF_BUFQUEUE_SIZE` of vf_deflicker.c.
const DEFLICKER_SIZE: usize = 129;

/// 8-bit entries of the `pixel_fmts[]` list of `vf_deflicker.c`.
const DEFLICKER_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
];

/// `AV_QSORT` from libavutil/qsort.h, specialized to `float` elements and
/// the `comparef` comparator of vf_deflicker.c. `comparef` compares element
/// *addresses* (`round(aa - bb)` on `float *`), i.e. the slot-index
/// difference, so the comparator is modelled on indices; the algorithm is
/// the exact FFmpeg quicksort, including its swaps of "already ordered"
/// slots (which is why the median is not simply `luminance[size >> 1]`).
fn av_qsort_f32(p: &mut [f32]) {
    let n = p.len() as isize;
    if n <= 0 {
        return;
    }
    let cmp = |a: isize, b: isize| -> i64 { (a - b) as i64 };
    let mut stack: Vec<(isize, isize)> = vec![(0, n - 1)];
    while let Some((mut start, mut end)) = stack.pop() {
        while start < end {
            if start < end - 1 {
                let mut checksort = false;
                let mut right = end - 2;
                let mut left = start + 1;
                let mut mid = start + ((end - start) >> 1);
                if cmp(start, end) > 0 {
                    if cmp(end, mid) > 0 {
                        p.swap(start as usize, mid as usize);
                    } else {
                        p.swap(start as usize, end as usize);
                    }
                } else if cmp(start, mid) > 0 {
                    p.swap(start as usize, mid as usize);
                } else {
                    checksort = true;
                }
                if cmp(mid, end) > 0 {
                    p.swap(mid as usize, end as usize);
                    checksort = false;
                }
                if start == end - 2 {
                    break;
                }
                p.swap((end - 1) as usize, mid as usize);
                while left <= right {
                    while left <= right && cmp(left, end - 1) < 0 {
                        left += 1;
                    }
                    while left <= right && cmp(right, end - 1) > 0 {
                        right -= 1;
                    }
                    if left <= right {
                        p.swap(left as usize, right as usize);
                        left += 1;
                        right -= 1;
                    }
                }
                p.swap((end - 1) as usize, left as usize);
                if checksort && (mid == left - 1 || mid == left) {
                    mid = start;
                    while mid < end && cmp(mid, mid + 1) <= 0 {
                        mid += 1;
                    }
                    if mid == end {
                        break;
                    }
                }
                if end - left < left - start {
                    stack.push((start, right));
                    start = left + 1;
                } else {
                    stack.push((left + 1, end));
                    end = right;
                }
            } else {
                if cmp(start, end) > 0 {
                    p.swap(start as usize, end as usize);
                }
                break;
            }
        }
    }
}

/// `vf_deflicker.c` deflicker (8-bit paths). Frame-delayed: drive it
/// through [`StreamFilter`] to get the flushed tail frames.
pub struct DeflickerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub size: i32,
    pub mode: i32,
    pub bypass: bool,
    depth: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    histogram: Vec<u64>,
    luminance: [f32; DEFLICKER_SIZE],
    sorted: [f32; DEFLICKER_SIZE],
    queue: VecDeque<AVFrame>,
    available: usize,
    eof: bool,
    format: i32,
    configured: bool,
}

impl DeflickerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            size: 5,
            mode: SMOOTH_ARITHMETIC_MEAN,
            bypass: false,
            depth: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            histogram: Vec::new(),
            luminance: [0.0; DEFLICKER_SIZE],
            sorted: [0.0; DEFLICKER_SIZE],
            queue: VecDeque::new(),
            available: 0,
            eof: false,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["size", "mode", "bypass"], |key, val| {
            match key {
                "size" | "s" => s.size = parse_int_opt(val, 2.0, DEFLICKER_SIZE as f64)? as i32,
                "mode" | "m" => {
                    let t = strip_quotes(val);
                    s.mode = match t.trim() {
                        "am" => SMOOTH_ARITHMETIC_MEAN,
                        "gm" => SMOOTH_GEOMETRIC_MEAN,
                        "hm" => SMOOTH_HARMONIC_MEAN,
                        "qm" => SMOOTH_QUADRATIC_MEAN,
                        "cm" => SMOOTH_CUBIC_MEAN,
                        "pm" => SMOOTH_POWER_MEAN,
                        "median" => SMOOTH_MEDIAN,
                        other => parse_int_opt(other, 0.0, (NB_SMOOTH_MODE - 1) as f64)? as i32,
                    };
                }
                "bypass" => s.bypass = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `calc_avgy8`: average luma of plane 0 through a histogram.
    fn calc_avgy(&mut self, frame: &AVFrame) -> f32 {
        let h = self.planeheight[0].max(0) as usize;
        let w = self.planewidth[0].max(0) as usize;
        for v in self.histogram.iter_mut() {
            *v = 0;
        }
        let ls = frame.linesize[0].max(0) as usize;
        let data = frame.plane(0);
        for y in 0..h {
            for x in 0..w {
                let idx = y * ls + x;
                if idx < data.len() {
                    self.histogram[data[idx] as usize] += 1;
                }
            }
        }
        let mut sum: i64 = 0;
        for (y, &cnt) in self.histogram.iter().enumerate() {
            sum = sum.wrapping_add((cnt as i64).wrapping_mul(y as i64));
        }
        (sum as f32) / ((h * w) as f32)
    }

    /// The `get_*_factor` family. `self.luminance[0..size]` is the window.
    fn get_factor(&mut self) -> f32 {        let n = self.size.max(1) as usize;
        let mut f = 0.0f32;
        match self.mode {
            SMOOTH_ARITHMETIC_MEAN => {
                for y in 0..n {
                    f += self.luminance[y];
                }
                f /= n as f32;
                f /= self.luminance[0];
            }
            SMOOTH_GEOMETRIC_MEAN => {
                f = 1.0;
                for y in 0..n {
                    f *= self.luminance[y];
                }
                f = (f as f64).powf((1.0f32 / n as f32) as f64) as f32;
                f /= self.luminance[0];
            }
            SMOOTH_HARMONIC_MEAN => {
                for y in 0..n {
                    f += 1.0 / self.luminance[y];
                }
                f = n as f32 / f;
                f /= self.luminance[0];
            }
            SMOOTH_QUADRATIC_MEAN => {
                for y in 0..n {
                    f += self.luminance[y] * self.luminance[y];
                }
                f /= n as f32;
                f = f.sqrt();
                f /= self.luminance[0];
            }
            SMOOTH_CUBIC_MEAN => {
                for y in 0..n {
                    f += self.luminance[y] * self.luminance[y] * self.luminance[y];
                }
                f /= n as f32;
                f = f.cbrt();
                f /= self.luminance[0];
            }
            SMOOTH_POWER_MEAN => {
                for y in 0..n {
                    f += self.luminance[y].powf(n as f32);
                }
                f /= n as f32;
                f = f.powf(1.0f32 / n as f32);
                f /= self.luminance[0];
            }
            SMOOTH_MEDIAN => {
                self.sorted[..n].copy_from_slice(&self.luminance[..n]);
                av_qsort_f32(&mut self.sorted[..n]);
                f = self.sorted[n >> 1] / self.luminance[0];
            }
            _ => {}
        }
        f
    }

    /// The body of the C `filter_frame` after the queueing branch.
    fn process(&mut self, buf: AVFrame) -> Result<AVFrame, i32> {
        let in_frame = self.queue.front().cloned().ok_or(AVERROR_INVALIDDATA)?;
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&in_frame, d)?;
        let mut factor = self.get_factor();
        factor = av_clipf(factor, 0.0, ((1i32 << self.depth) - 1) as f32);
        if !self.bypass {
            let w = self.planewidth[0].max(0) as usize;
            let h = self.planeheight[0].max(0) as usize;
            let src_ls = in_frame.linesize[0].max(0) as usize;
            let dst_ls = linesizes[0] as usize;
            let src = &in_frame.plane(0);
            let dst = &mut planes[0];
            for y in 0..h {
                for x in 0..w {
                    let si = y * src_ls + x;
                    let di = y * dst_ls + x;
                    if si < src.len() && di < dst.len() {
                        dst[di] = av_clip_uint8((src[si] as f32 * factor) as i32);
                    }
                }
            }
        }
        self.queue.pop_front();
        self.luminance.copy_within(1..self.size as usize, 0);
        let idx = self.available.saturating_sub(1);
        self.luminance[idx] = self.calc_avgy(&buf);
        self.queue.push_back(buf);
        Ok(make_video_output(
            &in_frame,
            in_frame.width,
            in_frame.height,
            planes,
            &linesizes,
        ))
    }
}

impl FilterInstance for DeflickerFilter {
    fn name(&self) -> &str {
        "deflicker"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, DEFLICKER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.nb_planes = d.nb_components.max(0) as usize;
        self.depth = d.comp[0].depth;
        self.histogram = vec![0u64; 1usize << self.depth];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = <Self as StreamFilter>::push_frame(self, link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

// =============================================================== dejudder

/// `vf_dejudder.c` dejudder. Changes timestamps only.
pub struct DejudderFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub cycle: i32,
    ringbuff: Vec<i64>,
    i1: usize,
    i2: usize,
    i3: usize,
    i4: usize,
    new_pts: i64,
    start_count: i32,
    out_time_base: AVRational,
}

impl DejudderFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cycle: 4,
            ringbuff: Vec::new(),
            i1: 0,
            i2: 1,
            i3: 2,
            i4: 3,
            new_pts: 0,
            start_count: 0,
            out_time_base: AVRational::new(0, 1),
        });
        walk_opts(args, &["cycle"], |key, val| {
            if key == "cycle" {
                s.cycle = parse_int_opt(val, 2.0, 240.0)? as i32;
            } else {
                return Err(EINVAL);
            }
            Ok(())
        })?;
        s.ringbuff = vec![0i64; s.cycle as usize + 2];
        s.start_count = s.cycle + 2;
        Ok(s)
    }

    /// The output link time base set by `config_out_props`.
    pub fn output_time_base(&self) -> AVRational {
        self.out_time_base
    }
}

impl FilterInstance for DejudderFilter {
    fn name(&self) -> &str {
        "dejudder"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.out_time_base = link.time_base.mul_q(AVRational::new(1, 2 * self.cycle));
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut frame = frame;
        let next_pts = frame.pts;
        if next_pts == rustmpeg_util::error::AV_NOPTS_VALUE {
            return Ok(frame);
        }
        if self.start_count != 0 {
            self.start_count -= 1;
            self.new_pts = next_pts
                .wrapping_mul(2)
                .wrapping_mul(self.cycle as i64);
        } else {
            if next_pts < self.ringbuff[self.i2] {
                let offset = next_pts
                    .wrapping_add(self.ringbuff[self.i3])
                    .wrapping_sub(self.ringbuff[self.i4])
                    .wrapping_sub(self.ringbuff[self.i1]);
                for k in 0..self.cycle as usize + 2 {
                    self.ringbuff[k] = self.ringbuff[k].wrapping_add(offset);
                }
            }
            self.new_pts = self
                .new_pts
                .wrapping_add(
                    (self.cycle as i64 - 1)
                        .wrapping_mul(self.ringbuff[self.i3].wrapping_sub(self.ringbuff[self.i1])),
                )
                .wrapping_add(
                    (self.cycle as i64 + 1)
                        .wrapping_mul(next_pts.wrapping_sub(self.ringbuff[self.i4])),
                );
        }
        self.ringbuff[self.i2] = next_pts;
        self.i1 = self.i2;
        self.i2 = self.i3;
        self.i3 = self.i4;
        self.i4 = (self.i4 + 1) % (self.cycle as usize + 2);
        frame.pts = self.new_pts;
        Ok(frame)
    }
}

// ---------------------------------------------------------- stream driver

/// Exact-mirror streaming API for filters with frame delay: `push_frame`
/// per input frame, `flush` at EOF (the graph [`FilterInstance`] path cannot
/// express "no output yet").
pub trait StreamFilter: FilterInstance {
    /// Consume one input frame, returning the frames the C filter would emit
    /// from it (in order).
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32>;
    /// EOF: drain every buffered frame.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32>;
}

/// Feed a whole stream through a [`StreamFilter`] and flush at EOF.
pub fn run_stream<F: StreamFilter + ?Sized>(
    f: &mut F,
    link: &Link,
    input: Vec<AVFrame>,
) -> Result<Vec<AVFrame>, i32> {
    let mut out = Vec::new();
    for fr in input {
        out.extend(f.push_frame(link, fr)?);
    }
    out.extend(f.flush(link)?);
    Ok(out)
}

impl StreamFilter for ColorLevelsFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

impl StreamFilter for DeblockFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

impl StreamFilter for DedotFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.eof {
            for i in 2..5 {
                if self.frames[i].is_none() {
                    self.frames[i] = Some(frame.clone());
                }
            }
        }
        let mut out = Vec::new();
        if self.all_present() {
            out.push(self.process()?);
        }
        self.shift();
        Ok(out)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        self.eof = true;
        self.eof_frames = i32::from(self.frames[0].is_some()) + i32::from(self.frames[1].is_some());
        let mut out = Vec::new();
        while self.eof_frames > 0 {
            if self.frames[3].is_some() {
                self.eof_frames -= 1;
                self.frames[4] = self.frames[3].clone();
            } else {
                break;
            }
            if self.all_present() {
                out.push(self.process()?);
            }
            self.shift();
        }
        Ok(out)
    }
}

impl StreamFilter for DeflickerFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if self.queue.len() < self.size as usize && !self.eof {
            self.luminance[self.available] = self.calc_avgy(&frame);
            self.queue.push_back(frame);
            self.available += 1;
            return Ok(Vec::new());
        }
        let o = self.process(frame)?;
        Ok(vec![o])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        self.eof = true;
        let mut out = Vec::new();
        while self.available > 0 {
            let buf = self
                .queue
                .get(self.available - 1)
                .cloned()
                .ok_or(AVERROR_INVALIDDATA)?;
            let o = self.process(buf)?;
            self.available -= 1;
            out.push(o);
        }
        Ok(out)
    }
}

impl StreamFilter for DejudderFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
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
        "colorlevels" => Ok(ColorLevelsFilter::parse(args)? as Box<dyn FilterInstance>),
        "deblock" => Ok(DeblockFilter::parse(args)? as Box<dyn FilterInstance>),
        "dedot" => Ok(DedotFilter::parse(args)? as Box<dyn FilterInstance>),
        "deflicker" => Ok(DeflickerFilter::parse(args)? as Box<dyn FilterInstance>),
        "dejudder" => Ok(DejudderFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "colorlevels" => Ok(ColorLevelsFilter::parse(args)? as Box<dyn StreamFilter>),
        "deblock" => Ok(DeblockFilter::parse(args)? as Box<dyn StreamFilter>),
        "dedot" => Ok(DedotFilter::parse(args)? as Box<dyn StreamFilter>),
        "deflicker" => Ok(DeflickerFilter::parse(args)? as Box<dyn StreamFilter>),
        "dejudder" => Ok(DejudderFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(fmt: i32, w: i32, h: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = fmt;
        l.w = w;
        l.h = h;
        l.time_base = AVRational::new(1, 24);
        l
    }

    #[test]
    fn colorlevels_options() {
        let f = ColorLevelsFilter::parse("").unwrap();
        assert_eq!(f.range[0].in_min, 0.0);
        assert_eq!(f.range[0].in_max, 1.0);
        assert_eq!(f.range[0].out_min, 0.0);
        assert_eq!(f.range[0].out_max, 1.0);
        assert_eq!(f.preserve_color, P_NONE);
        let f = ColorLevelsFilter::parse("0.1:0.2:0.05:0:0.9:0.85:0.8:1:0.1:0.15:0.2:0:0.9:0.8:0.95:1:lum")
            .unwrap();
        assert_eq!(f.range[0].in_min, 0.1);
        assert_eq!(f.range[1].in_min, 0.2);
        assert_eq!(f.range[2].in_min, 0.05);
        assert_eq!(f.range[0].in_max, 0.9);
        assert_eq!(f.range[0].out_min, 0.1);
        assert_eq!(f.range[0].out_max, 0.9);
        assert_eq!(f.preserve_color, P_LUM);
        assert!(ColorLevelsFilter::parse("rimin=2").is_err());
        assert!(ColorLevelsFilter::parse("romin=-0.1").is_err());
        assert!(ColorLevelsFilter::parse("preserve=7").is_err());
        assert!(ColorLevelsFilter::parse("rimin=0.1:0.2").is_err());
    }

    #[test]
    fn colorlevels_formats() {
        let mut f = ColorLevelsFilter::parse("").unwrap();
        for name in COLORLEVELS_FORMATS8 {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            assert!(f.configure(&link(fmt, 4, 2)).is_ok(), "{name}");
        }
        for name in ["yuv420p", "gray", "rgb48le"] {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            assert!(f.configure(&link(fmt, 4, 2)).is_err(), "{name}");
        }
    }

    #[test]
    fn deblock_options() {
        let f = DeblockFilter::parse("").unwrap();
        assert_eq!(f.filter, DEBLOCK_STRONG);
        assert_eq!(f.block, 8);
        assert_eq!(f.planes, 15);
        assert_eq!(f.alpha, 0.098f32);
        assert_eq!(f.beta, 0.05f32);
        let f = DeblockFilter::parse("weak:4:0.2:0.1:0.1:0.1:1").unwrap();
        assert_eq!(f.filter, DEBLOCK_WEAK);
        assert_eq!(f.block, 4);
        assert_eq!(f.planes, 1);
        assert!(DeblockFilter::parse("block=3").is_err());
        assert!(DeblockFilter::parse("block=513").is_err());
        assert!(DeblockFilter::parse("alpha=1.5").is_err());
        assert!(DeblockFilter::parse("planes=16").is_err());
        assert!(DeblockFilter::parse("filter=weak").is_ok());
    }

    #[test]
    fn dedot_options() {
        let f = DedotFilter::parse("").unwrap();
        assert_eq!(f.m, 3);
        assert_eq!(f.lt, 0.079f32);
        assert_eq!(f.tl, 0.079f32);
        assert_eq!(f.tc, 0.058f32);
        assert_eq!(f.ct, 0.019f32);
        assert_eq!(DedotFilter::parse("m=dotcrawl").unwrap().m, 1);
        assert_eq!(DedotFilter::parse("m=rainbows").unwrap().m, 2);
        assert_eq!(DedotFilter::parse("m=dotcrawl+rainbows").unwrap().m, 3);
        assert_eq!(DedotFilter::parse("m=-dotcrawl").unwrap().m, 2);
        assert_eq!(DedotFilter::parse("m=0").unwrap().m, 0);
        // flags are not range-clamped upstream
        assert_eq!(DedotFilter::parse("m=255").unwrap().m, 255);
        assert!(DedotFilter::parse("lt=2").is_err());
        assert!(DedotFilter::parse("m=bogus").is_err());
    }

    #[test]
    fn deflicker_options() {
        let f = DeflickerFilter::parse("").unwrap();
        assert_eq!(f.size, 5);
        assert_eq!(f.mode, SMOOTH_ARITHMETIC_MEAN);
        assert!(!f.bypass);
        assert_eq!(DeflickerFilter::parse("s=2").unwrap().size, 2);
        assert_eq!(DeflickerFilter::parse("129").unwrap().size, 129);
        assert!(DeflickerFilter::parse("s=1").is_err());
        assert!(DeflickerFilter::parse("s=130").is_err());
        assert_eq!(DeflickerFilter::parse("m=gm").unwrap().mode, 1);
        assert_eq!(DeflickerFilter::parse("m=median").unwrap().mode, 6);
        assert!(DeflickerFilter::parse("m=7").is_err());
        assert!(DeflickerFilter::parse("bypass=true").unwrap().bypass);
        assert!(DeflickerFilter::parse("bypass=1").unwrap().bypass);
        assert!(DeflickerFilter::parse("bypass=2").is_err());
    }

    #[test]
    fn dejudder_options() {
        let f = DejudderFilter::parse("").unwrap();
        assert_eq!(f.cycle, 4);
        assert_eq!(f.ringbuff.len(), 6);
        assert_eq!(f.start_count, 6);
        assert_eq!(DejudderFilter::parse("2").unwrap().cycle, 2);
        assert_eq!(DejudderFilter::parse("cycle=240").unwrap().cycle, 240);
        assert!(DejudderFilter::parse("cycle=1").is_err());
        assert!(DejudderFilter::parse("cycle=241").is_err());
        let mut f = DejudderFilter::parse("cycle=3").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P, 64, 48)).unwrap();
        assert_eq!(f.output_time_base(), AVRational::new(1, 144));
    }

    #[test]
    fn dejudder_pts_sequence() {
        // 2:3 juddered input pts (1/24 time base), cycle=3.
        let pts = [0i64, 1, 3, 4, 6, 7, 9, 10, 12, 13];
        let mut f = DejudderFilter::parse("cycle=3").unwrap();
        let l = link(AV_PIX_FMT_YUV420P, 64, 48);
        f.configure(&l).unwrap();
        let mut out = Vec::new();
        for &p in &pts {
            let mut fr = AVFrame::new();
            fr.pts = p;
            out.push(f.filter_frame(&l, fr).unwrap().pts);
        }
        assert_eq!(out, vec![0i64, 6, 18, 24, 36, 42, 54, 60, 72, 78]);
    }

    #[test]
    fn deblock_thresholds() {
        let mut f = DeblockFilter::parse("alpha=0.5:beta=0.25").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P, 64, 48)).unwrap();
        assert_eq!(f.max, 255);
        assert_eq!(f.ath, 127); // (0.5 * 255) truncated
        assert_eq!(f.bth, 63); // (0.25 * 255) truncated
        assert_eq!(f.nb_planes, 3);
        assert_eq!(f.planewidth[1], 32);
        assert_eq!(f.planeheight[1], 24);
    }

    #[test]
    fn dedot_thresholds() {
        let mut f = DedotFilter::parse("lt=0.5:tl=0.25:tc=0.5:ct=0.5").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P, 64, 48)).unwrap();
        assert_eq!(f.luma2d, 127);
        assert_eq!(f.luma_t, 63);
        assert_eq!(f.chroma_t1, 127);
        assert_eq!(f.chroma_t2, 127);
    }
}
