//! Filter batch 16: lenscorrection, limiter, maskedclamp, maskedmin/max and
//! median (wave-66).
//!
//! Clean-room ports of `libavfilter/vf_lenscorrection.c`,
//! `libavfilter/vf_limiter.c`, `libavfilter/vf_maskedclamp.c`,
//! `libavfilter/vf_maskedminmax.c` (the `maskedmin` and `maskedmax` filters)
//! and `libavfilter/vf_median.c` (+ `median.h`, `median_template.c`) against
//! FFmpeg `release/9.1`, with the `ff_fill_rgba_map` helper from
//! `libavfilter/drawutils.c` and the `RGB_TO_*_BT709` macros from
//! `libavutil/colorspace.h`.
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
//! * `lenscorrection`:
//!   - `cx` (double, default 0.5, range 0..1), `cy` (double, default 0.5,
//!     range 0..1) - relative centre.
//!   - `k1` (double, default 0, range -1..1), `k2` (double, default 0,
//!     range -1..1) - distortion factors.
//!   - `i` (int, default `nearest` = 0, range 0..64, unit `i`, named
//!     `nearest`=0/`bilinear`=1; any non-zero value selects bilinear).
//!   - `fc` (color, default `black@0`) - colour of unmapped pixels. Note the
//!     default resolves to opaque black RGB with alpha 0, so for YUV formats
//!     the fill is (16,128,128) and the alpha fill is 0, not 0/0/0.
//!   - Positional: `cx cy k1 k2 i fc`.
//! * `limiter`:
//!   - `min` (int, default 0, range -1..65535, unit `value`; the constant
//!     `auto` = -1 uses the tagged signal range), `max` (int, default 65535,
//!     range -1..65535, same unit).
//!   - `planes` (int, default 15, range 0..15).
//!   - Positional: `min max planes`.
//! * `maskedclamp`:
//!   - `undershoot` (int, default 0, range 0..UINT16_MAX), `overshoot`
//!     (int, default 0, range 0..UINT16_MAX) - both clipped to
//!     `(1 << depth) - 1` at configure time.
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - Positional: `undershoot overshoot planes`.
//! * `maskedmin` / `maskedmax`:
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - Positional: `planes`.
//! * `median`:
//!   - `radius` (int, default 1, range 1..127) - horizontal radius.
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - `radiusV` (int, default 0, range 0..127) - vertical radius; 0 means
//!     "same as `radius`" (resolved in `config_input`).
//!   - `percentile` (float, default 0.5, range 0..1).
//!   - Positional: `radius planes radiusV percentile`.
//!   - `check_params()` clips `radius`/`radiusV` per plane (mutating the
//!     shared values, exactly like the C) and computes the histogram
//!     threshold `t = (2*r*rV + rV + r) * 2.f * percentile`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `lenscorrection`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p
//!   yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p
//!   yuva444p gbrap`.
//! * `limiter`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p
//!   yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap
//!   gray`.
//! * `maskedclamp`, `maskedmin`, `maskedmax`: `yuva444p yuv444p yuv440p
//!   yuvj444p yuvj440p yuva422p yuv422p yuva420p yuv420p yuvj422p yuvj420p
//!   yuvj411p yuv411p yuv410p gbrp gbrap gray`.
//! * `median`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p
//!   yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap
//!   gray`.
//!
//! None of the five accepts `rgb24` (or any other packed RGB format).
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian). The higher-depth
//!   template instantiations present in the upstream lists are rejected at
//!   configure time: `lenscorrection` `filter16*`, `limiter` `limiter16`,
//!   `maskedclamp` `maskedclamp16`, `maskedmin/max` `masked{min,max}16` and
//!   the float32 variants (`masked{min,max}32` for `grayf32`/`gbrpf32`/
//!   `gbrapf32`), and `median`'s 9/10/12/14/16-bit `median_template.c`
//!   instantiations (which also switch to `uint16_t` pixels and larger
//!   histogram bins).
//! * The x86 SIMD init hooks (`ff_limiter_init_x86`,
//!   `ff_maskedclamp_init_x86`, ...) are not ported: the oracle runs with
//!   `-cpuflags 0`, i.e. the scalar C reference.
//! * Runtime option updates (`process_command` -> `config_output`/
//!   `config_input`/`check_params`) are not modelled by this crate's filter
//!   API; options are applied at configure time.
//! * `maskedclamp`, `maskedmin` and `maskedmax` are framesync filters with
//!   three inputs. The graph [`FilterInstance`] API is single-input, so the
//!   1:1 entry points are [`MaskedClampFilter::filter_triple`] and
//!   [`MaskedMinMaxFilter::filter_triple`] (inputs paired by index, as the
//!   framesync `sync=1` test does). `filter_frame` uses the auxiliary frames
//!   stored by `set_dark`/`set_bright` (maskedclamp) or `set_f1`/`set_f2`
//!   (maskedmin/max), like the `maskedmerge` port. All three inputs must
//!   share size and pixel format; upstream only checks the sizes (the format
//!   is normally forced equal by negotiation) - the equal-format requirement
//!   is a memory-safety guard of this port.
//! * `limiter`'s `auto` (`min`/`max` = -1) depends on `AVFrame.color_range`.
//!   This port's `AVFrame` has no color-range field, so [`LimiterFilter`]
//!   carries a public `color_range` field (`AVCOL_RANGE_*` values, default
//!   `AVCOL_RANGE_UNSPECIFIED`) that the caller sets to model the frame tag;
//!   `is_mpeg = color_range == AVCOL_RANGE_MPEG && !rgb`.
//! * `median` is single-threaded: upstream splits rows into slice jobs
//!   (`filter_threads`), this port runs the `jobnr == 0` single-job path
//!   (`-filter_threads 1` in the oracle). The output is row-slice
//!   independent by construction; the threading bookkeeping (`nb_threads`,
//!   per-thread histograms) collapses to one job.
//! * `median`'s `check_params` warning path only logs in the C; the
//!   mutations (`radius`, `radiusV` clipped) are what the output depends on
//!   and are ported.
//! * `lenscorrection`'s correction table is `int32_t` per pixel and plane;
//!   the arithmetic (`int64_t` intermediate with `(1<<24)` fixed point)
//!   follows the C expression order with wrapping integer ops where the C
//!   would overflow (`wrapping_*`).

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
    clippy::too_many_lines
)]

use crate::filters2::parse_color;
use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, PixDesc, av_clip, av_clip_uint8, av_image_fill_linesizes,
    av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;

/// `AVCOL_RANGE_*` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;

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

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_COLOR` value parsing (`av_parse_color`): the color body is
/// parsed like the other batches, but the `@alpha` suffix keeps the C's
/// truncation (`rgba[3] = 255 * norm_alpha;` stores a double into uint8_t)
/// instead of rounding.
fn parse_color_opt(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let (body, alpha) = match text.split_once('@') {
        Some((b, a)) => (b, Some(a.trim())),
        None => (text, None),
    };
    let mut rgba = parse_color(body)?;
    if let Some(a) = alpha {
        let alpha_val: f64 = if let Some(hex) = a.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).map_err(|_| EINVAL)? as f64
        } else {
            let v: f64 = a.parse().map_err(|_| EINVAL)?;
            if v < 0.0 || v > 1.0 { 256.0 } else { 255.0 * v }
        };
        if !(0.0..=255.0).contains(&alpha_val) {
            return Err(EINVAL);
        }
        rgba[3] = alpha_val as u8;
    }
    Ok(rgba)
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

/// Copy one plane into a tightly packed buffer (active width only).
fn tight_plane(f: &AVFrame, p: usize, d: &PixDesc) -> Result<Vec<u8>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (_, ph) = plane_dims(d, f.width, f.height, p);
    let linesizes = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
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

// --------------------------------------------- colorspace (colorspace.h)

/// `SCALEBITS` of libavutil/colorspace.h.
const SCALEBITS: i32 = 10;

/// `FIX(x)`: `(int)((x) * (1 << SCALEBITS) + 0.5)`.
fn fix(x: f64) -> i32 {
    (x * f64::from(1 << SCALEBITS) + 0.5) as i32
}

/// `RGB_TO_Y_BT709`.
fn rgb_to_y_bt709(r: i32, g: i32, b: i32) -> i32 {
    (fix(0.21260 * 219.0 / 255.0) * r
        + fix(0.71520 * 219.0 / 255.0) * g
        + fix(0.07220 * 219.0 / 255.0) * b
        + (512 + (16 << SCALEBITS)))
        >> SCALEBITS
}

/// `RGB_TO_U_BT709`.
fn rgb_to_u_bt709(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((-fix(0.11457 * 224.0 / 255.0) * r - fix(0.38543 * 224.0 / 255.0) * g
        + fix(0.50000 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (SCALEBITS + shift))
        + 128
}

/// `RGB_TO_V_BT709`.
fn rgb_to_v_bt709(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((fix(0.50000 * 224.0 / 255.0) * r
        - fix(0.45415 * 224.0 / 255.0) * g
        - fix(0.04585 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (SCALEBITS + shift))
        + 128
}

// ========================================================== lenscorrection

/// 8-bit entries of the `pix_fmts[]` list of `vf_lenscorrection.c`.
const LENSCORRECTION_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `vf_lenscorrection.c` lenscorrection (radial distortion correction).
pub struct LenscorrectionFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planewidth: [i32; 4],
    pub planeheight: [i32; 4],
    pub depth: i32,
    pub nb_planes: usize,
    pub cx: f64,
    pub cy: f64,
    pub k1: f64,
    pub k2: f64,
    pub interpolation: i32,
    pub fill_rgba: [u8; 4],
    pub fill_color: [i32; 4],
    /// `correction[plane]`: per-pixel 24-bit fixed-point radius multiplier.
    pub correction: [Vec<i32>; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl LenscorrectionFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planewidth: [0; 4],
            planeheight: [0; 4],
            depth: 8,
            nb_planes: 0,
            cx: 0.5,
            cy: 0.5,
            k1: 0.0,
            k2: 0.0,
            interpolation: 0,
            fill_rgba: [0, 0, 0, 0],
            fill_color: [0; 4],
            correction: std::array::from_fn(|_| Vec::new()),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["cx", "cy", "k1", "k2", "i", "fc"], |key, val| {
            match key {
                "cx" => s.cx = parse_double_opt(val, 0.0, 1.0)?,
                "cy" => s.cy = parse_double_opt(val, 0.0, 1.0)?,
                "k1" => s.k1 = parse_double_opt(val, -1.0, 1.0)?,
                "k2" => s.k2 = parse_double_opt(val, -1.0, 1.0)?,
                "i" => {
                    s.interpolation =
                        parse_int_named(val, &[("nearest", 0), ("bilinear", 1)], 0.0, 64.0)? as i32;
                }
                "fc" => s.fill_rgba = parse_color_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output` (also re-run by `process_command` upstream).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, LENSCORRECTION_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let is_rgb = d.flags & AV_PIX_FMT_FLAG_RGB != 0;
        // ff_fill_rgba_map's return value is ignored in the C; the map is
        // only read when is_rgb is true.
        let rgba_map = fill_rgba_map(&d).unwrap_or([0, 1, 2, 3]);
        self.depth = d.comp[0].depth;
        let factor = 1i32 << (self.depth - 8);
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.nb_planes = plane_count(&d);
        if is_rgb {
            for i in 0..4 {
                self.fill_color[rgba_map[i] as usize] = i32::from(self.fill_rgba[i]) * factor;
            }
        } else {
            let (r, g, b) = (
                i32::from(self.fill_rgba[0]),
                i32::from(self.fill_rgba[1]),
                i32::from(self.fill_rgba[2]),
            );
            self.fill_color[0] = rgb_to_y_bt709(r, g, b) * factor;
            self.fill_color[1] = rgb_to_u_bt709(r, g, b, 0) * factor;
            self.fill_color[2] = rgb_to_v_bt709(r, g, b, 0) * factor;
            self.fill_color[3] = i32::from(self.fill_rgba[3]) * factor;
        }
        for plane in 0..self.nb_planes {
            let pw = self.planewidth[plane];
            let ph = self.planeheight[plane];
            self.correction[plane] = vec![0i32; (pw * ph) as usize];
            self.calc_correction(plane);
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `calc_correction()`.
    fn calc_correction(&mut self, plane: usize) {
        let w = self.planewidth[plane];
        let h = self.planeheight[plane];
        let xcenter = (self.cx * f64::from(w)) as i32;
        let ycenter = (self.cy * f64::from(h)) as i32;
        let k1 = (self.k1 * f64::from(1 << 24)) as i32;
        let k2 = (self.k2 * f64::from(1 << 24)) as i32;
        let r2inv: i64 = (4i64 << 60) / (i64::from(w) * i64::from(w) + i64::from(h) * i64::from(h));
        for j in 0..h {
            let off_y = j - ycenter;
            let off_y2 = off_y.wrapping_mul(off_y);
            for i in 0..w {
                let off_x = i - xcenter;
                let r2 = (i64::from(off_x.wrapping_mul(off_x).wrapping_add(off_y2))
                    .wrapping_mul(r2inv)
                    .wrapping_add(1i64 << 31))
                    >> 32;
                let r4 = r2.wrapping_mul(r2).wrapping_add(1 << 27) >> 28;
                let radius_mult = (r2
                    .wrapping_mul(i64::from(k1))
                    .wrapping_add(r4.wrapping_mul(i64::from(k2)))
                    .wrapping_add(1 << 27)
                    .wrapping_add(1i64 << 52))
                    >> 28;
                self.correction[plane][(j * w + i) as usize] = radius_mult as i32;
            }
        }
    }

    /// `filter8_slice` (nearest neighbour).
    fn filter8_slice(&self, plane: usize, src: &[u8], dst: &mut [u8], w: usize, h: usize) {
        let xcenter = (self.cx * w as f64) as i32;
        let ycenter = (self.cy * h as f64) as i32;
        let fill_color = self.fill_color[plane] as u8;
        let correction = &self.correction[plane];
        for i in 0..h {
            let off_y = i as i32 - ycenter;
            for j in 0..w {
                let off_x = j as i32 - xcenter;
                let radius_mult = i64::from(correction[j + i * w]);
                let x = xcenter
                    + ((radius_mult
                        .wrapping_mul(i64::from(off_x))
                        .wrapping_add(1 << 23))
                        >> 24) as i32;
                let y = ycenter
                    + ((radius_mult
                        .wrapping_mul(i64::from(off_y))
                        .wrapping_add(1 << 23))
                        >> 24) as i32;
                let isvalid = x >= 0 && x < w as i32 && y >= 0 && y < h as i32;
                dst[j + i * w] = if isvalid {
                    src[y as usize * w + x as usize]
                } else {
                    fill_color
                };
            }
        }
    }

    /// `filter8_slice_bilinear`.
    fn filter8_slice_bilinear(&self, plane: usize, src: &[u8], dst: &mut [u8], w: usize, h: usize) {
        let max: u64 = (1 << 24) - 1;
        let add: u64 = 1 << 23;
        let xcenter = (self.cx * w as f64) as i32;
        let ycenter = (self.cy * h as f64) as i32;
        let fill_color = self.fill_color[plane] as u8;
        let correction = &self.correction[plane];
        for i in 0..h {
            let off_y = i as i32 - ycenter;
            for j in 0..w {
                let off_x = j as i32 - xcenter;
                let radius_mult = i64::from(correction[j + i * w]);
                let x = xcenter
                    + ((radius_mult
                        .wrapping_mul(i64::from(off_x))
                        .wrapping_add(1 << 23))
                        >> 24) as i32;
                let y = ycenter
                    + ((radius_mult
                        .wrapping_mul(i64::from(off_y))
                        .wrapping_add(1 << 23))
                        >> 24) as i32;
                let isvalid = x >= 0 && x <= w as i32 - 1 && y >= 0 && y <= h as i32 - 1;
                if isvalid {
                    let nx = (x + 1).min(w as i32 - 1);
                    let ny = (y + 1).min(h as i32 - 1);
                    let du = if off_x >= 0 {
                        (radius_mult.wrapping_mul(i64::from(off_x)) as u64).wrapping_add(add) & max
                    } else {
                        max.wrapping_sub(
                            (radius_mult.wrapping_mul(i64::from(-off_x)) as u64).wrapping_add(add)
                                & max,
                        )
                    };
                    let dv = if off_y >= 0 {
                        (radius_mult.wrapping_mul(i64::from(off_y)) as u64).wrapping_add(add) & max
                    } else {
                        max.wrapping_sub(
                            (radius_mult.wrapping_mul(i64::from(-off_y)) as u64).wrapping_add(add)
                                & max,
                        )
                    };
                    let p0 = u64::from(src[y as usize * w + x as usize]);
                    let p1 = u64::from(src[y as usize * w + nx as usize]);
                    let p2 = u64::from(src[ny as usize * w + x as usize]);
                    let p3 = u64::from(src[ny as usize * w + nx as usize]);
                    let mut sum: u64 = 0;
                    sum = sum.wrapping_add(
                        max.wrapping_sub(du)
                            .wrapping_mul(max.wrapping_sub(dv))
                            .wrapping_mul(p0),
                    );
                    sum = sum.wrapping_add(du.wrapping_mul(max.wrapping_sub(dv)).wrapping_mul(p1));
                    sum = sum.wrapping_add(max.wrapping_sub(du).wrapping_mul(dv).wrapping_mul(p2));
                    sum = sum.wrapping_add(du.wrapping_mul(dv).wrapping_mul(p3));
                    dst[j + i * w] = av_clip_uint8(((sum.wrapping_add(1u64 << 47)) >> 48) as i32);
                } else {
                    dst[j + i * w] = fill_color;
                }
            }
        }
    }
}

impl FilterInstance for LenscorrectionFilter {
    fn name(&self) -> &str {
        "lenscorrection"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_output`.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, LENSCORRECTION_FORMATS8) {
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
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        for p in 0..self.nb_planes {
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            if w == 0 || h == 0 {
                continue;
            }
            let mut dst = vec![0u8; w * h];
            if self.interpolation != 0 {
                self.filter8_slice_bilinear(p, &planes[p], &mut dst, w, h);
            } else {
                self.filter8_slice(p, &planes[p], &mut dst, w, h);
            }
            planes[p] = dst;
        }
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
    }
}

// ================================================================= limiter

/// 8-bit entries of the `pix_fmts[]` list of `vf_limiter.c`.
const LIMITER_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_limiter.c` limiter (clip every plane component to `[min, max]`).
pub struct LimiterFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub min: i32,
    pub max: i32,
    pub planes: i32,
    /// `AVFrame.color_range` analogue (the port's frame has no such field).
    pub color_range: i32,
    pub nb_planes: usize,
    pub plane_min: [i32; 4],
    pub plane_max: [i32; 4],
    pub width: [i32; 4],
    pub height: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl LimiterFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            min: 0,
            max: 65535,
            planes: 15,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            nb_planes: 0,
            plane_min: [0; 4],
            plane_max: [0; 4],
            width: [0; 4],
            height: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["min", "max", "planes"], |key, val| {
            match key {
                "min" => {
                    s.min = parse_int_named(val, &[("auto", -1)], -1.0, 65535.0)? as i32;
                }
                "max" => {
                    s.max = parse_int_named(val, &[("auto", -1)], -1.0, 65535.0)? as i32;
                }
                "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, LIMITER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1] = ceil_rshift(h, vsub);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, hsub);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for LimiterFilter {
    fn name(&self) -> &str {
        "limiter"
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
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, LIMITER_FORMATS8) {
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
        // filter_frame(): resolve the per-plane limits for this frame.
        let is_mpeg = self.color_range == AVCOL_RANGE_MPEG && d.flags & AV_PIX_FMT_FLAG_RGB == 0;
        let full_range: i32 = 255;
        let max = self.max.min(full_range);
        let min = self.min.min(full_range);
        for p in 0..self.nb_planes {
            let mpeg_min = 16;
            let mpeg_max = if p != 0 { 240 } else { 235 };
            self.plane_min[p] = min;
            self.plane_max[p] = max;
            if min < 0 {
                self.plane_min[p] = if is_mpeg && p != 3 { mpeg_min } else { 0 };
            }
            if max < 0 {
                self.plane_max[p] = if is_mpeg && p != 3 {
                    mpeg_max
                } else {
                    full_range
                };
            }
            if (1i32 << p) & self.planes != 0 && self.plane_max[p] < self.plane_min[p] {
                return Err(EINVAL);
            }
        }
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        for p in 0..self.nb_planes {
            let min = self.plane_min[p];
            let max = self.plane_max[p];
            if (1i32 << p) & self.planes == 0 || (min == 0 && max == full_range) {
                continue;
            }
            for v in planes[p].iter_mut() {
                *v = av_clip(i32::from(*v), min, max) as u8;
            }
        }
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
    }
}

// ============================================================ maskedclamp

/// 8-bit entries of the `pix_fmts[]` list of `vf_maskedclamp.c` (shared by
/// maskedclamp, maskedmin and maskedmax).
const MASKED_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_maskedclamp.c` maskedclamp (three inputs: base, dark, bright).
pub struct MaskedClampFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub undershoot: i32,
    pub overshoot: i32,
    pub width: [i32; 4],
    pub height: [i32; 4],
    pub nb_planes: usize,
    pub depth: i32,
    dark: Option<AVFrame>,
    bright: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MaskedClampFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("base", MEDIA_VIDEO),
                FilterPad::new("dark", MEDIA_VIDEO),
                FilterPad::new("bright", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            undershoot: 0,
            overshoot: 0,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            depth: 8,
            dark: None,
            bright: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["undershoot", "overshoot", "planes"], |key, val| {
            match key {
                "undershoot" => {
                    s.undershoot = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32;
                }
                "overshoot" => {
                    s.overshoot = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32;
                }
                "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    pub fn set_dark(&mut self, f: AVFrame) {
        self.dark = Some(f);
    }

    pub fn set_bright(&mut self, f: AVFrame) {
        self.bright = Some(f);
    }

    /// `config_input` (base link only upstream).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MASKED_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1] = ceil_rshift(h, vsub);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, hsub);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.depth = d.comp[0].depth;
        self.undershoot = self.undershoot.min((1 << self.depth) - 1);
        self.overshoot = self.overshoot.min((1 << self.depth) - 1);
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// The 1:1 port of `process_frame` + `maskedclamp_slice` (three inputs
    /// paired by index, the framesync `sync=1` behaviour).
    pub fn filter_triple(
        &mut self,
        base: &AVFrame,
        dark: &AVFrame,
        bright: &AVFrame,
    ) -> Result<AVFrame, i32> {
        if base.width != dark.width
            || base.height != dark.height
            || base.width != bright.width
            || base.height != bright.height
        {
            return Err(EINVAL);
        }
        if base.format != dark.format || base.format != bright.format {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(base.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MASKED_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured
            || self.format != base.format
            || self.w != base.width
            || self.h != base.height
        {
            self.setup(base.format, base.width, base.height)?;
        }
        let (mut planes, ls) = copy_planes(base, &d)?;
        let (dark_planes, _) = copy_planes(dark, &d)?;
        let (bright_planes, _) = copy_planes(bright, &d)?;
        for p in 0..self.nb_planes {
            if (1i32 << p) & self.planes == 0 {
                continue;
            }
            let w = self.width[p].max(0) as usize;
            let h = self.height[p].max(0) as usize;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let mut v =
                        i32::from(planes[p][i]).max(i32::from(dark_planes[p][i]) - self.undershoot);
                    v = v.min(i32::from(bright_planes[p][i]) + self.overshoot);
                    planes[p][i] = v as u8;
                }
            }
        }
        Ok(make_video_output(
            base,
            base.width,
            base.height,
            planes,
            &ls,
        ))
    }
}

impl FilterInstance for MaskedClampFilter {
    fn name(&self) -> &str {
        "maskedclamp"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format >= 0 && link.w > 0 && link.h > 0 {
            self.setup(link.format, link.w, link.h)?;
        }
        Ok(())
    }

    /// Single-input trait entry: uses the `dark`/`bright` frames stored by
    /// [`Self::set_dark`]/[`Self::set_bright`] (like `maskedmerge`).
    fn filter_frame(&mut self, _link: &Link, base: AVFrame) -> Result<AVFrame, i32> {
        let dark = self.dark.clone().ok_or(EINVAL)?;
        let bright = self.bright.clone().ok_or(EINVAL)?;
        self.filter_triple(&base, &dark, &bright)
    }
}

// ========================================================== maskedmin/max

/// `vf_maskedminmax.c` maskedmin / maskedmax (three inputs: source,
/// filter1, filter2).
pub struct MaskedMinMaxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    /// `maskedmin` (1 for the `maskedmin` filter, 0 for `maskedmax`).
    pub maskedmin: bool,
    pub planewidth: [i32; 4],
    pub planeheight: [i32; 4],
    pub nb_planes: usize,
    pub depth: i32,
    f1: Option<AVFrame>,
    f2: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MaskedMinMaxFilter {
    /// `maskedmin_init()` sets `maskedmin = 1` for the `maskedmin` filter;
    /// the `maskedmax` filter keeps the zero-initialised 0.
    pub fn parse(args: &str, maskedmin: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("filter1", MEDIA_VIDEO),
                FilterPad::new("filter2", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            maskedmin,
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            depth: 8,
            f1: None,
            f2: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["planes"], |key, val| {
            match key {
                "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    pub fn set_f1(&mut self, f: AVFrame) {
        self.f1 = Some(f);
    }

    pub fn set_f2(&mut self, f: AVFrame) {
        self.f2 = Some(f);
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MASKED_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.planeheight[1] = ceil_rshift(h, vsub);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, hsub);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.depth = d.comp[0].depth;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// The 1:1 port of `process_frame` + `maskedminmax_slice`.
    pub fn filter_triple(
        &mut self,
        source: &AVFrame,
        f1: &AVFrame,
        f2: &AVFrame,
    ) -> Result<AVFrame, i32> {
        if source.width != f1.width
            || source.height != f1.height
            || source.width != f2.width
            || source.height != f2.height
        {
            return Err(EINVAL);
        }
        if source.format != f1.format || source.format != f2.format {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(source.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MASKED_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured
            || self.format != source.format
            || self.w != source.width
            || self.h != source.height
        {
            self.setup(source.format, source.width, source.height)?;
        }
        let (mut planes, ls) = copy_planes(source, &d)?;
        let (f1_planes, _) = copy_planes(f1, &d)?;
        let (f2_planes, _) = copy_planes(f2, &d)?;
        for p in 0..self.nb_planes {
            if (1i32 << p) & self.planes == 0 {
                continue;
            }
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let s = i32::from(planes[p][i]);
                    let a = i32::from(f1_planes[p][i]);
                    let b = i32::from(f2_planes[p][i]);
                    let pick = if self.maskedmin {
                        (s - b).abs() < (s - a).abs()
                    } else {
                        (s - b).abs() > (s - a).abs()
                    };
                    planes[p][i] = if pick { b as u8 } else { a as u8 };
                }
            }
        }
        Ok(make_video_output(
            source,
            source.width,
            source.height,
            planes,
            &ls,
        ))
    }
}

impl FilterInstance for MaskedMinMaxFilter {
    fn name(&self) -> &str {
        if self.maskedmin {
            "maskedmin"
        } else {
            "maskedmax"
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format >= 0 && link.w > 0 && link.h > 0 {
            self.setup(link.format, link.w, link.h)?;
        }
        Ok(())
    }

    /// Single-input trait entry: uses the `filter1`/`filter2` frames stored
    /// by [`Self::set_f1`]/[`Self::set_f2`].
    fn filter_frame(&mut self, _link: &Link, source: AVFrame) -> Result<AVFrame, i32> {
        let f1 = self.f1.clone().ok_or(EINVAL)?;
        let f2 = self.f2.clone().ok_or(EINVAL)?;
        self.filter_triple(&source, &f1, &f2)
    }
}

// ================================================================== median

/// 8-bit entries of the `pix_fmts[]` list of `vf_median.c`.
const MEDIAN_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `BINS` for depth 8: `1 << ((8 + 1) / 2)`.
const MEDIAN_BINS8: usize = 16;
/// `SHIFT` for depth 8: `(8 + 1) / 2`.
const MEDIAN_SHIFT8: u32 = 4;
/// `MASK` for depth 8.
const MEDIAN_MASK8: u8 = 15;

/// `hadd()` from vf_median.c.
fn hadd(dst: &mut [u16], src: &[u16]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(*s);
    }
}

/// `hsub()` from vf_median.c.
fn hsub(dst: &mut [u16], src: &[u16]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_sub(*s);
    }
}

/// `hmuladd()` from vf_median.c (`dst[i] += f * src[i]` with int -> uint16).
fn hmuladd(dst: &mut [u16], src: &[u16], f: i32) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(f.wrapping_mul(i32::from(*s)) as u16);
    }
}

/// `PICK_COARSE_BIN(x, y)` for depth 8.
#[inline]
fn pick_coarse_bin(x: usize, y: u8) -> usize {
    MEDIAN_BINS8 * x + usize::from((y >> MEDIAN_SHIFT8) & MEDIAN_MASK8)
}

/// `PICK_FINE_BIN(x, y, z)` for depth 8.
#[inline]
fn pick_fine_bin(x: usize, y: u8, z: usize) -> usize {
    MEDIAN_BINS8 * (x * usize::from((y >> MEDIAN_SHIFT8) & MEDIAN_MASK8) + z)
        + usize::from(y & MEDIAN_MASK8)
}

/// `vf_median.c` median (histogram-based sliding-window median filter).
pub struct MedianFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub radius: i32,
    /// `radiusV` option (0 = follow `radius`).
    pub radius_v: i32,
    pub percentile: f32,
    pub planewidth: [i32; 4],
    pub planeheight: [i32; 4],
    pub depth: i32,
    pub nb_planes: usize,
    pub t: i32,
    cfine: Vec<u16>,
    ccoarse: Vec<u16>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MedianFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            radius: 1,
            radius_v: 0,
            percentile: 0.5,
            planewidth: [0; 4],
            planeheight: [0; 4],
            depth: 8,
            nb_planes: 0,
            t: 0,
            cfine: Vec::new(),
            ccoarse: Vec::new(),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["radius", "planes", "radiusV", "percentile"],
            |key, val| {
                match key {
                    "radius" => s.radius = parse_int_opt(val, 1.0, 127.0)? as i32,
                    "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                    "radiusV" => s.radius_v = parse_int_opt(val, 0.0, 127.0)? as i32,
                    "percentile" => s.percentile = parse_float_opt(val, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `check_params()`: clip the radii per plane (mutating the shared
    /// values) and compute the histogram threshold `t`.
    fn check_params(&mut self) {
        for i in 0..self.nb_planes {
            if self.planes & (1 << i) == 0 {
                continue;
            }
            if self.planewidth[i] < self.radius * 2 + 1 {
                self.radius = (self.planewidth[i] - 1) / 2;
            }
            if self.planeheight[i] < self.radius_v * 2 + 1 {
                self.radius_v = (self.planeheight[i] - 1) / 2;
            }
        }
        self.t = ((2 * self.radius * self.radius_v + self.radius_v + self.radius) as f32
            * 2.0
            * self.percentile) as i32;
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MEDIAN_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        if self.radius_v == 0 {
            self.radius_v = self.radius;
        }
        self.nb_planes = plane_count(&d);
        self.check_params();
        let bins = 1usize << ((self.depth + 1) / 2);
        if w > i32::MAX / (bins * bins) as i32 {
            return Err(EINVAL);
        }
        self.cfine = vec![0u16; bins * bins * w as usize];
        self.ccoarse = vec![0u16; bins * w as usize];
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `filter_plane_8()` from median_template.c, single job
    /// (`jobnr == 0`, full-height slice).
    fn filter_plane8(&mut self, src: &[u8], dst: &mut [u8], width: usize, height: usize) {
        let radius = self.radius.max(0) as usize;
        let radius_v = self.radius_v.max(0) as usize;
        let t = self.t;
        let w = width;
        let h = height;
        let bins = MEDIAN_BINS8;
        let cfine_size = bins * bins * w;
        let ccoarse_size = bins * w;
        self.cfine[..cfine_size].fill(0);
        self.ccoarse[..ccoarse_size].fill(0);

        // Seed the sliding window with the rows above row 0 (clamped).
        for i in 0..w {
            let v = src[i];
            let idx = pick_fine_bin(w, v, i);
            self.cfine[idx] = self.cfine[idx].wrapping_add((radius_v + 1) as u16);
            let idx = pick_coarse_bin(i, v);
            self.ccoarse[idx] = self.ccoarse[idx].wrapping_add((radius_v + 1) as u16);
        }
        for i in 0..radius_v {
            for j in 0..w {
                let v = src[i * w + j];
                let idx = pick_fine_bin(w, v, j);
                self.cfine[idx] = self.cfine[idx].wrapping_add(1);
                let idx = pick_coarse_bin(j, v);
                self.ccoarse[idx] = self.ccoarse[idx].wrapping_add(1);
            }
        }

        for y in 0..h {
            let mut coarse = [0u16; MEDIAN_BINS8];
            let mut fine = [[0u16; MEDIAN_BINS8]; MEDIAN_BINS8];
            let mut luc = [0i32; MEDIAN_BINS8];

            // Subtract row max(0, y - radiusV - 1).
            let r = y.saturating_sub(radius_v + 1);
            for j in 0..w {
                let v = src[r * w + j];
                let idx = pick_fine_bin(w, v, j);
                self.cfine[idx] = self.cfine[idx].wrapping_sub(1);
                let idx = pick_coarse_bin(j, v);
                self.ccoarse[idx] = self.ccoarse[idx].wrapping_sub(1);
            }
            // Add row min(height - 1, y + radiusV).
            let r = (y + radius_v).min(h - 1);
            for j in 0..w {
                let v = src[r * w + j];
                let idx = pick_fine_bin(w, v, j);
                self.cfine[idx] = self.cfine[idx].wrapping_add(1);
                let idx = pick_coarse_bin(j, v);
                self.ccoarse[idx] = self.ccoarse[idx].wrapping_add(1);
            }

            hmuladd(&mut coarse, &self.ccoarse[0..bins], radius as i32);
            for j in 0..radius {
                hadd(&mut coarse, &self.ccoarse[bins * j..bins * j + bins]);
            }
            for k in 0..bins {
                hmuladd(
                    &mut fine[k],
                    &self.cfine[bins * w * k..bins * w * k + bins],
                    (2 * radius + 1) as i32,
                );
            }

            for j in 0..w {
                let mut sum = 0i32;
                let col = (j + radius).min(w - 1);
                hadd(&mut coarse, &self.ccoarse[bins * col..bins * col + bins]);
                let mut k = 0usize;
                while k < bins {
                    sum += i32::from(coarse[k]);
                    if sum > t {
                        sum -= i32::from(coarse[k]);
                        break;
                    }
                    k += 1;
                }
                debug_assert!(k < bins);
                if k >= bins {
                    k = bins - 1;
                }

                if luc[k] <= j as i32 - radius as i32 {
                    fine[k] = [0u16; MEDIAN_BINS8];
                    luc[k] = j as i32 - radius as i32;
                    while (luc[k] as usize) < (j + radius + 1).min(w) {
                        let c = luc[k] as usize;
                        hadd(
                            &mut fine[k],
                            &self.cfine[bins * (w * k + c)..bins * (w * k + c) + bins],
                        );
                        luc[k] += 1;
                    }
                    if (luc[k] as usize) < j + radius + 1 {
                        hmuladd(
                            &mut fine[k],
                            &self.cfine[bins * (w * k + w - 1)..bins * (w * k + w - 1) + bins],
                            (j + radius + 1 - w) as i32,
                        );
                        luc[k] = (j + radius + 1) as i32;
                    }
                } else {
                    while (luc[k] as usize) < j + radius + 1 {
                        let c = luc[k] as usize;
                        let sub_col = c.saturating_sub(2 * radius + 1);
                        hsub(
                            &mut fine[k],
                            &self.cfine[bins * (w * k + sub_col)..bins * (w * k + sub_col) + bins],
                        );
                        let add_col = c.min(w - 1);
                        hadd(
                            &mut fine[k],
                            &self.cfine[bins * (w * k + add_col)..bins * (w * k + add_col) + bins],
                        );
                        luc[k] += 1;
                    }
                }

                let col = j.saturating_sub(radius);
                hsub(&mut coarse, &self.ccoarse[bins * col..bins * col + bins]);

                let mut b = 0usize;
                while b < bins {
                    sum += i32::from(fine[k][b]);
                    if sum > t {
                        dst[y * w + j] = (MEDIAN_BINS8 * k + b) as u8;
                        break;
                    }
                    b += 1;
                }
                debug_assert!(b < bins);
            }
        }
    }
}

impl FilterInstance for MedianFilter {
    fn name(&self) -> &str {
        "median"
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
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, MEDIAN_FORMATS8) {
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
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        for p in 0..self.nb_planes {
            if (1i32 << p) & self.planes == 0 {
                continue;
            }
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            if w == 0 || h == 0 {
                continue;
            }
            let mut dst = vec![0u8; w * h];
            self.filter_plane8(&planes[p], &mut dst, w, h);
            planes[p] = dst;
        }
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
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
    LenscorrectionFilter,
    LimiterFilter,
    MaskedClampFilter,
    MaskedMinMaxFilter,
    MedianFilter
);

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
        "lenscorrection" => Ok(LenscorrectionFilter::parse(args)? as Box<dyn FilterInstance>),
        "limiter" => Ok(LimiterFilter::parse(args)? as Box<dyn FilterInstance>),
        "maskedclamp" => Ok(MaskedClampFilter::parse(args)? as Box<dyn FilterInstance>),
        "maskedmin" => Ok(MaskedMinMaxFilter::parse(args, true)? as Box<dyn FilterInstance>),
        "maskedmax" => Ok(MaskedMinMaxFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "median" => Ok(MedianFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "lenscorrection" => Ok(LenscorrectionFilter::parse(args)? as Box<dyn StreamFilter>),
        "limiter" => Ok(LimiterFilter::parse(args)? as Box<dyn StreamFilter>),
        "maskedclamp" => Ok(MaskedClampFilter::parse(args)? as Box<dyn StreamFilter>),
        "maskedmin" => Ok(MaskedMinMaxFilter::parse(args, true)? as Box<dyn StreamFilter>),
        "maskedmax" => Ok(MaskedMinMaxFilter::parse(args, false)? as Box<dyn StreamFilter>),
        "median" => Ok(MedianFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_link(format: i32, w: i32, h: i32) -> Link {
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = format;
        link.w = w;
        link.h = h;
        link
    }

    #[test]
    fn lenscorrection_option_ranges() {
        assert!(LenscorrectionFilter::parse("k1=1.5").is_err());
        assert!(LenscorrectionFilter::parse("cx=-0.1").is_err());
        // Positional shorthand fills the declaration order (cx first), so a
        // bare constant name is not accepted; the unit name needs `i=`.
        assert!(LenscorrectionFilter::parse("nearest").is_err());
        let f = LenscorrectionFilter::parse("i=nearest").unwrap();
        assert_eq!(f.interpolation, 0);
        let f = LenscorrectionFilter::parse("i=bilinear").unwrap();
        assert_eq!(f.interpolation, 1);
        let f = LenscorrectionFilter::parse("k1=0.5:k2=-0.25:cx=0.3:cy=0.7").unwrap();
        assert_eq!(f.k1, 0.5);
        assert_eq!(f.k2, -0.25);
        assert_eq!(f.cx, 0.3);
        assert!((f.cy - 0.7).abs() < 1e-12);
        let f = LenscorrectionFilter::parse("fc=yellow@0.5").unwrap();
        // av_parse_color truncates the alpha: 255 * 0.5 = 127.5 -> 127.
        assert_eq!(f.fill_rgba, [255, 255, 0, 127]);
        let f = LenscorrectionFilter::parse("fc=black@0").unwrap();
        assert_eq!(f.fill_rgba, [0, 0, 0, 0]);
        assert!(LenscorrectionFilter::parse("i=65").is_err());
        assert!(LenscorrectionFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn lenscorrection_fill_color_yuv_vs_rgb() {
        let mut f = LenscorrectionFilter::parse("").unwrap();
        f.configure(&video_link(AV_PIX_FMT_YUV420P, 64, 48))
            .unwrap();
        // YUV fill of black@0 is the BT.709 limited-range black (16,128,128).
        assert_eq!(&f.fill_color[..3], &[16, 128, 128]);
        assert_eq!(f.fill_color[3], 0);

        let mut f = LenscorrectionFilter::parse("fc=red@0.5").unwrap();
        f.configure(&video_link(AV_PIX_FMT_GBRP, 64, 48)).unwrap();
        // gbrp: R is plane 2, G plane 0, B plane 1; alpha is absent.
        assert_eq!(f.fill_color[2], 255);
        assert_eq!(f.fill_color[0], 0);
        assert_eq!(f.fill_color[1], 0);
        assert_eq!(f.fill_color[3], 127);
    }

    #[test]
    fn limiter_option_defaults_and_auto() {
        let f = LimiterFilter::parse("").unwrap();
        assert_eq!((f.min, f.max, f.planes), (0, 65535, 15));
        let f = LimiterFilter::parse("auto:auto").unwrap();
        assert_eq!((f.min, f.max), (-1, -1));
        let f = LimiterFilter::parse("min=auto:max=100").unwrap();
        assert_eq!((f.min, f.max), (-1, 100));
        assert!(LimiterFilter::parse("min=-2").is_err());
        assert!(LimiterFilter::parse("planes=16").is_err());
    }

    #[test]
    fn limiter_auto_mpeg_resolution() {
        let mut f = LimiterFilter::parse("min=auto:max=auto").unwrap();
        f.color_range = AVCOL_RANGE_MPEG;
        f.configure(&video_link(AV_PIX_FMT_YUV420P, 64, 48))
            .unwrap();
        let mut frame = AVFrame::new();
        frame.width = 64;
        frame.height = 48;
        frame.format = AV_PIX_FMT_YUV420P;
        let d = av_pix_fmt_desc_get(frame.format).unwrap();
        let ls = av_image_fill_linesizes(frame.format, 64).unwrap();
        for p in 0..plane_count(&d) {
            let (_, ph) = plane_dims(&d, 64, 48, p);
            frame.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; ls[p] as usize * ph]));
        }
        let _out = f
            .filter_frame(&video_link(AV_PIX_FMT_YUV420P, 64, 48), frame)
            .unwrap();
        assert_eq!(&f.plane_min[..3], &[16, 16, 16]);
        assert_eq!(&f.plane_max[..3], &[235, 240, 240]);
    }

    #[test]
    fn maskedclamp_option_clipping() {
        let mut f = MaskedClampFilter::parse("undershoot=300:overshoot=400").unwrap();
        // overshoot is outside the AVOption range.
        assert!(MaskedClampFilter::parse("overshoot=70000").is_err());
        f.configure(&video_link(AV_PIX_FMT_YUV420P, 64, 48))
            .unwrap();
        assert_eq!(f.undershoot, 255);
        assert_eq!(f.overshoot, 255);
    }

    #[test]
    fn maskedminmax_defaults() {
        let f = MaskedMinMaxFilter::parse("", true).unwrap();
        assert_eq!(f.planes, 0xF);
        assert!(f.maskedmin);
        let f = MaskedMinMaxFilter::parse("planes=3", false).unwrap();
        assert_eq!(f.planes, 3);
        assert!(!f.maskedmin);
        assert!(MaskedMinMaxFilter::parse("planes=16", true).is_err());
    }

    #[test]
    fn median_radiusv_default_and_clipping() {
        let mut f = MedianFilter::parse("radius=3:planes=1").unwrap();
        f.configure(&video_link(AV_PIX_FMT_GRAY8, 16, 16)).unwrap();
        assert_eq!(f.radius_v, 3);
        // check_params: 16 < 2*3+1 is false, so nothing clipped.
        assert_eq!(f.radius, 3);

        let mut f = MedianFilter::parse("radius=10:planes=1").unwrap();
        f.configure(&video_link(AV_PIX_FMT_GRAY8, 16, 16)).unwrap();
        assert_eq!(f.radius, 7);
        assert_eq!(f.radius_v, 7);

        let mut f = MedianFilter::parse("radius=2:radiusV=0:percentile=1").unwrap();
        f.configure(&video_link(AV_PIX_FMT_GRAY8, 16, 16)).unwrap();
        assert_eq!(f.radius_v, 2);
        // t = (2*2*2 + 2 + 2) * 2 * 1 = 24
        assert_eq!(f.t, 24);
        assert!(MedianFilter::parse("radius=0").is_err());
        assert!(MedianFilter::parse("percentile=1.5").is_err());
    }
}
