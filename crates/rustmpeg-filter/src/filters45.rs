//! Filter batch 45: zoompan, tonemap, sab, signature and datascope (wave-106).
//!
//! Clean-room ports of `libavfilter/vf_zoompan.c`,
//! `libavfilter/vf_tonemap.c` (+ the `libavfilter/colorspace.c` helpers it
//! calls), `libavfilter/vf_sab.c`, `libavfilter/vf_signature.c`
//! (+ `signature.h`) and `libavfilter/vf_datascope.c` (which registers
//! `datascope`, `pixscope` and `oscilloscope`), against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`zoompan`, `tonemap`,
//! `sab`, `signature`, `datascope`, `pixscope`, `oscilloscope`). None needs a
//! GPU, an external library, a neural-network backend or the libavutil FFT,
//! and all are deterministic scalar C once `-cpuflags 0` disables SIMD.
//! `vf_detelecine.c` is a documented reject in `.rustmpeg/JOURNAL.md`
//! ("detelecine 9.1 is not oracle-stable") and was not picked.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `zoompan`:
//!   - `zoom` / `z` (string, default `1`).
//!   - `x` (string, default `0`), `y` (string, default `0`).
//!   - `d` (string, default `90`).
//!   - `s` (image size, default `hd720`).
//!   - `fps` (video rate, default `25`).
//!   - Positional: `zoom x y d s fps`.
//! * `tonemap`:
//!   - `tonemap` (int, default `none`, range 0..6) with the
//!     `none`/`linear`/`gamma`/`clip`/`reinhard`/`hable`/`mobius` constants.
//!   - `param` (double, default NAN, range DBL_MIN..DBL_MAX).
//!   - `desat` (double, default 2, range 0..DBL_MAX).
//!   - `peak` (double, default 0, range 0..DBL_MAX).
//!   - Positional: `tonemap param desat peak`.
//! * `sab`:
//!   - `luma_radius` / `lr` (float, default 1.0, range 0.1..4.0).
//!   - `luma_pre_filter_radius` / `lpfr` (float, default 1.0, range 0.1..2.0).
//!   - `luma_strength` / `ls` (float, default 1.0, range 0.1..100.0).
//!   - `chroma_radius` / `cr` (float, default 0.0, range 0.0..4.0).
//!   - `chroma_pre_filter_radius` / `cpfr` (float, default 0.0, range
//!     0.0..2.0).
//!   - `chroma_strength` / `cs` (float, default 0.0, range 0.0..100.0).
//!   - Positional: the AVOption table order above.
//! * `signature`:
//!   - `detectmode` (int, default `off`, range 0..2) with the
//!     `off`/`full`/`fast` constants.
//!   - `nb_inputs` (int, default 1, range 1..INT_MAX).
//!   - `filename` (string, default "").
//!   - `format` (int, default `binary`, range 0..1) with
//!     `binary`/`xml`.
//!   - `th_d` (int, default 9000, range 1..INT_MAX).
//!   - `th_dc` (int, default 60000, range 1..INT_MAX).
//!   - `th_xh` (int, default 116, range 1..INT_MAX).
//!   - `th_di` (int, default 0, range 0..INT_MAX).
//!   - `th_it` (double, default 0.5, range 0.0..1.0).
//!   - Positional: `detectmode nb_inputs filename format th_d th_dc th_xh
//!     th_di th_it`.
//! * `datascope`:
//!   - `size` / `s` (image size, default `hd720`).
//!   - `x` / `y` (int, default 0, range 0..INT_MAX).
//!   - `mode` (int, default `mono`, range 0..2) with
//!     `mono`/`color`/`color2`.
//!   - `axis` (bool, default 0).
//!   - `opacity` (float, default 0.75, range 0..1).
//!   - `format` (int, default `hex`, range 0..1) with `hex`/`dec`.
//!   - `components` (int, default 15, range 1..15).
//!   - Positional: `size x y mode axis opacity format components`.
//! * `pixscope`:
//!   - `x` / `y` (float, default 0.5, range 0..1).
//!   - `w` / `h` (int, default 7, range 1..80).
//!   - `o` (float, default 0.5, range 0..1).
//!   - `wx` / `wy` (float, default -1, range -1..1).
//!   - Positional: `x y w h o wx wy`.
//! * `oscilloscope`:
//!   - `x` / `y` (float, default 0.5, range 0..1).
//!   - `s` (float, default 0.8, range 0..1).
//!   - `t` (float, default 0.5, range 0..1).
//!   - `o` (float, default 0.8, range 0..1).
//!   - `tx` / `ty` (float, default 0.5 / 0.9, range 0..1).
//!   - `tw` / `th` (float, default 0.8 / 0.3, range 0.1..1).
//!   - `c` (int, default 7, range 0..15).
//!   - `g` / `st` / `sc` (bool, default 1).
//!   - Positional: `x y s t o tx ty tw th c g st sc`.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`ZOOMPAN_FORMATS`, `TONEMAP_FORMATS`, `SAB_FORMATS`, `SIGNATURE_FORMATS`).
//! `datascope`/`pixscope`/`oscilloscope` accept `ff_draw_supported_pixel_formats(0)`
//! (`draw_supported_formats()`), the formats the `drawutils.c` subset here
//! supports.
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): every per-slice loop runs sequentially in the C order.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * `signature` writes its binary/XML payload into memory
//!   (`export_binary()` / `export_xml()`); this crate has no AVIO file sink.
//!   The signature lookup path (`signature_lookup.c`) is implemented as
//!   `lookup_signatures()` over two in-memory streams.
//! * `zoompan` uses `rustmpeg-swscale` for its per-frame bicubic scale
//!   exactly like the C `sws_scale`.
//! * `sab` needs the `sws_getGaussianVec` kernels and the 1:1 GRAY8
//!   convolution swscale runs for its pre-filter; both are ported locally
//!   (`gaussian_vec` / `prefilter_gray8`).
//! * `tonemap` works on `gbrpf32`/`gbrapf32` only; peak detection reads the
//!   frame's HDR side data (`Content light level` / `Mastering display
//!   metadata`), replicated as plain struct fields since this crate's
//!   `AVFrameSideData` carries raw bytes.
//!
//! # Traps preserved
//!
//! * `zoompan` evaluates `d` once per input frame with the *previous*
//!   frame's `x`/`y`/`zoom` in `px`/`py`/`pzoom`, keeps the clipped but
//!   unaligned `x`/`y` for the next frame, and aligns only the sampling
//!   offset to the chroma grid.
//! * `tonemap` writes the original components first, then the desaturated
//!   mix, picks the brightest component as `sig`, and scales all three by
//!   `sig/sig_orig` (the `MIX` macro multiplies `x*(1-a)` without extra
//!   parentheses).
//! * `sab`'s chroma parameters default to the luma values only when they
//!   are below the minimum, and `blur()` mirrors coordinates at the image
//!   border while using the unclamped neighbour for the pre-filter value.
//! * `signature` accumulates 32x32 block sums with integer division by the
//!   block size, subtracts `128 * precfactor * denom` for the average
//!   elements, and sorts the absolute values before ternarizing at the
//!   33.3rd percentile.
//! * `datascope`'s `D = ((chars - dformat) >> 2) + dformat * 2` selects the
//!   printf format, the axis lengths are recomputed from the printed
//!   maximum, and `pixscope` requires at least 640x480.

#![allow(
    clippy::too_many_arguments,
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
    clippy::unnecessary_literal_bound,
    clippy::manual_div_ceil,
    clippy::comparison_chain,
    clippy::if_same_then_else,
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
    clippy::erasing_op,
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::precedence,
    clippy::field_reassign_with_default,
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone,
    clippy::large_stack_arrays,
    clippy::needless_range_loop,
    clippy::manual_swap,
    clippy::manual_midpoint,
    clippy::manual_checked_ops,
    clippy::unnecessary_unwrap,
    clippy::suboptimal_flops,
    clippy::imprecise_flops,
    clippy::if_not_else,
    clippy::single_match_else,
    clippy::excessive_precision,
    clippy::format_push_string,
    clippy::large_enum_variant,
    clippy::collapsible_match,
    clippy::unnecessary_wraps,
    clippy::redundant_else,
    clippy::explicit_counter_loop
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_expr_eval, av_expr_parse, av_frame_copy_props, av_pix_fmt_desc_get, AVRational, AVFrame,
    AVExpr,
    AV_NOPTS_VALUE,
};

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

/// `av_expr_parse_and_eval` with the constants `set_string_number()` adds
/// (`default`, `max`, `min`, `none` = 0, `all` = ~0) plus named unit
/// constants, followed by the `write_number()` double range check.
fn eval_number(
    val: &str,
    min: f64,
    max: f64,
    named: &[(&str, f64)],
    default: f64,
) -> Result<f64, i32> {
    let t = strip_quotes(val);
    let mut names: Vec<&str> = named.iter().map(|(n, _)| *n).collect();
    let mut values: Vec<f64> = named.iter().map(|(_, v)| *v).collect();
    names.extend_from_slice(&["default", "max", "min", "none", "all"]);
    values.extend_from_slice(&[default, max, min, 0.0, -1.0]);
    let mut opaque = ();
    let d = rustmpeg_util::av_expr_parse_and_eval(&t, &names, &values, &[], &[], &[], &[], &mut opaque)?;
    if d < min || d > max {
        return Err(EINVAL);
    }
    Ok(d)
}

/// `llrint()` (round to nearest, ties to even, the default FP rounding mode).
fn llrint(d: f64) -> i64 {
    d.round_ties_even() as i64
}

/// `AV_OPT_TYPE_INT` value parsing.
fn parse_int_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?) as i32)
}

/// `AV_OPT_TYPE_FLOAT` value parsing: the double is range-checked, then
/// stored as float.
fn parse_float_opt(s: &str, min: f64, max: f64, default: f64) -> Result<f32, i32> {
    Ok(eval_number(s, min, max, &[], default)? as f32)
}

/// `AV_OPT_TYPE_BOOL` / named boolean strings (`set_string_bool()`).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    match t.as_str() {
        "true" | "on" | "yes" | "1" => Ok(true),
        "false" | "off" | "no" | "0" => Ok(false),
        _ => Ok(llrint(eval_number(&t, 0.0, 1.0, &[], 0.0)?) != 0),
    }
}

/// `AV_OPT_TYPE_STRING`: the value with surrounding quotes removed.
fn parse_string_opt(s: &str) -> String {
    strip_quotes(s)
}

/// `AV_OPT_TYPE_INT` with a unit: a named constant is looked up first, then
/// the numeric parse applies.
fn parse_int_unit_opt(
    s: &str,
    min: f64,
    max: f64,
    default: f64,
    named: &[(&str, f64)],
) -> Result<i32, i32> {
    let t = strip_quotes(s);
    for (name, v) in named {
        if t == *name {
            return Ok(*v as i32);
        }
    }
    Ok(llrint(eval_number(&t, min, max, named, default)?) as i32)
}

// ------------------------------------------------------------- helpers

/// `AV_CEIL_RSHIFT` for non-negative values.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { (a + (1 << b) - 1) >> b }
}

/// `ff_get_video_buffer` equivalent: per-plane reference-counted buffers
/// with the active linesize.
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

/// C `avpriv_mirror` (libavutil/internal.h).
fn avpriv_mirror(mut x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// A stream filter: one input frame can yield zero, one or many output
/// frames (the C `filter_frame` + `activate` model).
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
    for frame in input {
        out.extend(f.push_frame(link, frame)?);
    }
    out.extend(f.flush(link)?);
    Ok(out)
}

/// `av_parse_video_size` named abbreviations (`libavutil/parseutils.c`).
const VIDEO_SIZE_ABBRS: &[(&str, i32, i32)] = &[
    ("ntsc", 720, 480),
    ("pal", 720, 576),
    ("qntsc", 352, 240),
    ("qpal", 352, 288),
    ("sntsc", 640, 480),
    ("spal", 768, 576),
    ("film", 352, 240),
    ("ntsc-film", 352, 240),
    ("sqcif", 128, 96),
    ("qcif", 176, 144),
    ("cif", 352, 288),
    ("4cif", 704, 576),
    ("16cif", 1408, 1152),
    ("qqvga", 160, 120),
    ("qvga", 320, 240),
    ("vga", 640, 480),
    ("svga", 800, 600),
    ("xga", 1024, 768),
    ("uxga", 1600, 1200),
    ("qxga", 2048, 1536),
    ("sxga", 1280, 1024),
    ("qsxga", 2560, 2048),
    ("hsxga", 5120, 4096),
    ("wvga", 852, 480),
    ("wxga", 1366, 768),
    ("wsxga", 1600, 1024),
    ("wuxga", 1920, 1200),
    ("woxga", 2560, 1600),
    ("wqhd", 2560, 1440),
    ("wqsxga", 3200, 2048),
    ("wquxga", 3840, 2400),
    ("whsxga", 6400, 4096),
    ("whuxga", 7680, 4800),
    ("cga", 320, 200),
    ("ega", 640, 350),
    ("hd480", 852, 480),
    ("hd720", 1280, 720),
    ("hd1080", 1920, 1080),
    ("quadhd", 2560, 1440),
    ("2k", 2048, 1080),
    ("2kdci", 2048, 1080),
    ("2kflat", 1998, 1080),
    ("2kscope", 2048, 858),
    ("4k", 4096, 2160),
    ("4kdci", 4096, 2160),
    ("4kflat", 3996, 2160),
    ("4kscope", 4096, 1716),
    ("nhd", 640, 360),
    ("hqvga", 240, 160),
    ("wqvga", 400, 240),
    ("fwqvga", 432, 240),
    ("hvga", 480, 320),
    ("qhd", 960, 540),
    ("uhd2160", 3840, 2160),
    ("uhd4320", 7680, 4320),
];

/// `av_parse_video_size`: named abbreviation or `W<sep>H` via `strtol`.
fn parse_image_size_opt(s: &str) -> Result<(i32, i32), i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    if let Some(&(_, w, h)) = VIDEO_SIZE_ABBRS.iter().find(|(n, _, _)| *n == text) {
        return Ok((w, h));
    }
    // strtol(str, &p, 10): leading whitespace, optional sign, digits.
    fn strtol_prefix(t: &str) -> (i64, usize) {
        let b = t.as_bytes();
        let mut i = 0usize;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut sign = 1i64;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            if b[i] == b'-' {
                sign = -1;
            }
            i += 1;
        }
        let start = i;
        let mut v: i64 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
            i += 1;
        }
        if i == start { (0, 0) } else { (sign * v, i) }
    }
    let (w, n) = strtol_prefix(text);
    let mut p = n;
    if p < text.len() {
        // one separator character (any) is skipped
        p += 1;
    }
    let (h, n2) = strtol_prefix(&text[p..]);
    let consumed = p + n2;
    if consumed != text.len() {
        return Err(EINVAL);
    }
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    Ok((w as i32, h as i32))
}

/// `av_parse_video_rate()`: `num:den` / `num/den` or a double via `av_d2q`.
fn parse_video_rate(s: &str) -> Result<AVRational, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    for sep in [':', '/'] {
        if let Some((a, b)) = t.split_once(sep) {
            if let (Ok(n), Ok(d)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
                let (num, den, _) = rustmpeg_util::av_reduce(
                    i64::from(n),
                    i64::from(d),
                    i64::from(i32::MAX),
                );
                if num <= 0 || den <= 0 {
                    return Err(EINVAL);
                }
                return Ok(AVRational::new(num, den));
            }
            break;
        }
    }
    let v: f64 = t.parse().map_err(|_| EINVAL)?;
    let q = rustmpeg_util::av_d2q(v, i32::MAX);
    if q.num <= 0 || q.den <= 0 {
        return Err(EINVAL);
    }
    let (num, den, _) = rustmpeg_util::av_reduce(
        i64::from(q.num),
        i64::from(q.den),
        i64::from(i32::MAX),
    );
    Ok(AVRational::new(num, den))
}

// ================================================================ zoompan
//
// Port of `vf_zoompan.c`.

const VAR_IN_W: usize = 0;
const VAR_IW: usize = 1;
const VAR_IN_H: usize = 2;
const VAR_IH: usize = 3;
const VAR_OUT_W: usize = 4;
const VAR_OW: usize = 5;
const VAR_OUT_H: usize = 6;
const VAR_OH: usize = 7;
const VAR_IN: usize = 8;
const VAR_ON: usize = 9;
const VAR_DURATION: usize = 10;
const VAR_PDURATION: usize = 11;
const VAR_IN_TIME: usize = 12;
const VAR_IT: usize = 13;
const VAR_TIME: usize = 14;
const VAR_OUT_TIME: usize = 15;
const VAR_OT: usize = 16;
const VAR_FRAME: usize = 17;
const VAR_ZOOM: usize = 18;
const VAR_PZOOM: usize = 19;
const VAR_X: usize = 20;
const VAR_PX: usize = 21;
const VAR_Y: usize = 22;
const VAR_PY: usize = 23;
const VAR_A: usize = 24;
const VAR_SAR: usize = 25;
const VAR_DAR: usize = 26;
const VAR_HSUB: usize = 27;
const VAR_VSUB: usize = 28;
const VARS_NB: usize = 29;

const ZOOM_VAR_NAMES: [&str; VARS_NB] = [
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "in", "on", "duration",
    "pduration", "in_time", "it", "out_time", "time", "ot", "frame", "zoom", "pzoom", "x", "px",
    "y", "py", "a", "sar", "dar", "hsub", "vsub",
];

/// `zoompan`'s accepted formats.
pub const ZOOMPAN_FORMATS: &[&str] = &[
    "yuv444p",
    "yuv422p",
    "yuv420p",
    "yuv411p",
    "yuv410p",
    "yuv440p",
    "yuva444p",
    "yuva422p",
    "yuva420p",
    "yuvj444p",
    "yuvj440p",
    "yuvj422p",
    "yuvj420p",
    "yuvj411p",
    "gbrp",
    "gbrap",
    "gray",
];

/// `vf_zoompan.c`.
pub struct ZoompanFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    zoom_expr_str: String,
    x_expr_str: String,
    y_expr_str: String,
    duration_expr_str: String,
    /// `s` option (output size).
    pub w: i32,
    pub h: i32,
    /// `fps` option.
    pub framerate: AVRational,
    /// Negotiated output format (`outlink->format`); defaults to the input
    /// format.
    pub out_format: Option<i32>,
    x: f64,
    y: f64,
    prev_zoom: f64,
    prev_nb_frames: i32,
    frame_count: i64,
    nb_frames: i32,
    current_frame: i32,
    finished: bool,
    in_frame: Option<AVFrame>,
    var_values: [f64; VARS_NB],
    zoom_expr: Option<AVExpr>,
    x_expr: Option<AVExpr>,
    y_expr: Option<AVExpr>,
    desc: Option<rustmpeg_util::PixDesc>,
    format: i32,
    /// Input link time base (used by the `in_time` variable).
    time_base: AVRational,
    /// Number of frames consumed from the input link (`frame_count_out`).
    in_count: i64,
    /// Number of frames emitted on the output link (`frame_count_in`).
    out_count: i64,
    configured: bool,
}

impl ZoompanFilter {
    /// Parse `zoompan` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            zoom_expr_str: "1".to_string(),
            x_expr_str: "0".to_string(),
            y_expr_str: "0".to_string(),
            duration_expr_str: "90".to_string(),
            w: 1280,
            h: 720,
            framerate: AVRational::new(25, 1),
            out_format: None,
            x: 0.0,
            y: 0.0,
            prev_zoom: 1.0,
            prev_nb_frames: 0,
            frame_count: 0,
            nb_frames: 0,
            current_frame: 0,
            finished: true,
            in_frame: None,
            var_values: [0.0; VARS_NB],
            zoom_expr: None,
            x_expr: None,
            y_expr: None,
            desc: None,
            format: -1,
            time_base: AVRational::new(0, 1),
            in_count: 0,
            out_count: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["zoom", "x", "y", "d", "s", "fps"],
            |key, val| {
                match key {
                    "zoom" | "z" => s.zoom_expr_str = strip_quotes(&val),
                    "x" => s.x_expr_str = strip_quotes(&val),
                    "y" => s.y_expr_str = strip_quotes(&val),
                    "d" => s.duration_expr_str = strip_quotes(&val),
                    "s" => {
                        let (w, h) = parse_image_size_opt(&val)?;
                        s.w = w;
                        s.h = h;
                    }
                    "fps" => s.framerate = parse_video_rate(&val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Accepted formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        ZOOMPAN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    fn eval_expr(e: &mut Option<AVExpr>, values: &[f64]) -> f64 {
        let mut opaque = ();
        av_expr_eval(e.as_mut().expect("expression parsed"), values, &mut opaque)
    }

    /// `output_single_frame()` for the configured single-slice case.
    fn output_single_frame(&mut self, i: i32) -> Result<AVFrame, i32> {
        let in_frame = self.in_frame.as_ref().expect("in frame");
        let in_w = in_frame.width;
        let in_h = in_frame.height;
        let desc = self.desc.expect("desc");

        let pts = self.frame_count;
        self.var_values[VAR_PX] = self.x;
        self.var_values[VAR_PY] = self.y;
        self.var_values[VAR_PZOOM] = self.prev_zoom;
        self.var_values[VAR_PDURATION] = f64::from(self.prev_nb_frames);
        self.var_values[VAR_IN_TIME] = if in_frame.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            in_frame.pts as f64 * self.time_base.q2d()
        };
        self.var_values[VAR_IT] = self.var_values[VAR_IN_TIME];
        self.var_values[VAR_OUT_TIME] =
            pts as f64 * AVRational::new(self.framerate.den, self.framerate.num).q2d();
        self.var_values[VAR_TIME] = self.var_values[VAR_OUT_TIME];
        self.var_values[VAR_OT] = self.var_values[VAR_OUT_TIME];
        self.var_values[VAR_FRAME] = f64::from(i);
        self.var_values[VAR_ON] = self.out_count as f64;

        let mut zoom = Self::eval_expr(&mut self.zoom_expr, &self.var_values);
        zoom = zoom.clamp(1.0, 10.0);
        self.var_values[VAR_ZOOM] = zoom;
        let w = (f64::from(in_w) * (1.0 / zoom)) as i32;
        let h = (f64::from(in_h) * (1.0 / zoom)) as i32;

        let dx = Self::eval_expr(&mut self.x_expr, &self.var_values);
        let x_clip = dx.clamp(0.0, f64::from((in_w - w).max(0)));
        self.var_values[VAR_X] = x_clip;
        let mut x = x_clip as i32;
        x &= !((1 << desc.log2_chroma_w) - 1);

        let dy = Self::eval_expr(&mut self.y_expr, &self.var_values);
        let y_clip = dy.clamp(0.0, f64::from((in_h - h).max(0)));
        self.var_values[VAR_Y] = y_clip;
        let mut y = y_clip as i32;
        y &= !((1 << desc.log2_chroma_h) - 1);

        let out_fmt = self.format;

        let mut px = [0i32; 4];
        let mut py = [0i32; 4];
        px[1] = ceil_rshift(x, desc.log2_chroma_w);
        px[2] = px[1];
        px[0] = x;
        px[3] = x;
        py[1] = ceil_rshift(y, desc.log2_chroma_h);
        py[2] = py[1];
        py[0] = y;
        py[3] = y;

        // input pointers: in->data[k] + py[k]*linesize[k] + px[k]
        let mut view = in_frame.clone_ref();
        for k in 0..4 {
            if view.buf[k].is_none() && !(k == 0) {
                continue;
            }
            let off = py[k] as i64 * i64::from(in_frame.linesize[k]) + i64::from(px[k]);
            view.data_offset[k] = (view.data_offset[k] as i64 + off).max(0) as usize;
        }
        view.width = in_w;
        view.height = in_h;

        let sws = rustmpeg_swscale::sws::Sws::init(
            w,
            h,
            in_frame.format,
            self.w,
            self.h,
            out_fmt,
            rustmpeg_swscale::SWS_BICUBIC,
            [0.0, 0.6],
        )
        .map_err(|e| e.0)?;
        let mut out = sws.convert(&view).map_err(|e| e.0)?;
        out.width = self.w;
        out.height = self.h;

        out.pts = pts;
        self.frame_count += 1;
        self.out_count += 1;
        self.current_frame += 1;

        if self.current_frame >= self.nb_frames {
            // *dx / *dy / *zoom are never -1 after evaluation
            self.x = x_clip;
            self.y = y_clip;
            self.prev_zoom = zoom;
            self.prev_nb_frames = self.nb_frames;
            self.nb_frames = 0;
            self.current_frame = 0;
            self.in_frame = None;
            self.finished = true;
        }
        Ok(out)
    }

    /// `activate()` restricted to the push model: consume one frame, then
    /// emit its `d` output frames.
    fn activate(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.finished = false;
        self.in_count += 1;
        let v = &mut self.var_values;
        v[VAR_IN_W] = f64::from(frame.width);
        v[VAR_IW] = f64::from(frame.width);
        v[VAR_IN_H] = f64::from(frame.height);
        v[VAR_IH] = f64::from(frame.height);
        v[VAR_OUT_W] = f64::from(self.w);
        v[VAR_OW] = f64::from(self.w);
        v[VAR_OUT_H] = f64::from(self.h);
        v[VAR_OH] = f64::from(self.h);
        v[VAR_IN] = (self.in_count - 1) as f64;
        v[VAR_ON] = self.out_count as f64;
        v[VAR_PX] = self.x;
        v[VAR_PY] = self.y;
        v[VAR_X] = 0.0;
        v[VAR_Y] = 0.0;
        v[VAR_PZOOM] = self.prev_zoom;
        v[VAR_ZOOM] = 1.0;
        v[VAR_PDURATION] = f64::from(self.prev_nb_frames);
        v[VAR_A] = f64::from(frame.width) / f64::from(frame.height);
        let sar = frame.sample_aspect_ratio;
        v[VAR_SAR] = if sar.num != 0 {
            f64::from(sar.num) / f64::from(sar.den)
        } else {
            1.0
        };
        v[VAR_DAR] = v[VAR_A] * v[VAR_SAR];
        v[VAR_HSUB] = f64::from(1 << self.desc.expect("desc").log2_chroma_w);
        v[VAR_VSUB] = f64::from(1 << self.desc.expect("desc").log2_chroma_h);

        let mut opaque = ();
        let nb_frames = rustmpeg_util::av_expr_parse_and_eval(
            &self.duration_expr_str,
            &ZOOM_VAR_NAMES,
            &self.var_values,
            &[],
            &[],
            &[],
            &[],
            &mut opaque,
        )?;
        self.var_values[VAR_DURATION] = f64::from(nb_frames as i32);
        self.nb_frames = nb_frames as i32;
        self.in_frame = Some(frame);

        let mut out = Vec::new();
        out.push(self.output_single_frame(0)?);
        let mut i = 1;
        while self.in_frame.is_some() {
            out.push(self.output_single_frame(i)?);
            i += 1;
        }
        Ok(out)
    }
}

impl StreamFilter for ZoompanFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.activate(frame)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        self.in_frame = None;
        Ok(Vec::new())
    }
}

const EAGAIN: i32 = -11;

impl FilterInstance for ZoompanFilter {
    fn name(&self) -> &str {
        "zoompan"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        match self.out_format {
            Some(f) => vec![f],
            None => vec![in_fmt],
        }
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, ZOOMPAN_FORMATS) {
            return Err(EINVAL);
        }
        let out_fmt = self.out_format.unwrap_or(link.format);
        self.format = out_fmt;
        self.desc = Some(*av_pix_fmt_desc_get(out_fmt).ok_or(EINVAL)?);
        self.time_base = link.time_base;
        self.zoom_expr = Some(av_expr_parse(
            &self.zoom_expr_str,
            &ZOOM_VAR_NAMES,
            &[],
            &[],
            &[],
            &[],
        )?);
        self.x_expr = Some(av_expr_parse(&self.x_expr_str, &ZOOM_VAR_NAMES, &[], &[], &[], &[])?);
        self.y_expr = Some(av_expr_parse(&self.y_expr_str, &ZOOM_VAR_NAMES, &[], &[], &[], &[])?);
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut v = self.push_frame(link, frame)?;
        if v.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(v.remove(0))
        }
    }
}


// ================================================================ tonemap
//
// Port of `vf_tonemap.c` plus the `colorspace.c` / `csp.c` helpers it uses.

const AVCOL_TRC_UNSPECIFIED: i32 = 2;
const AVCOL_TRC_LINEAR: i32 = 8;
const AVCOL_TRC_SMPTE2084: i32 = 16;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;

const REFERENCE_WHITE: f32 = 100.0;

/// `AV_FRAME_DATA_*` side data type ids used by peak detection.
const AV_FRAME_DATA_MASTERING_DISPLAY_METADATA: i32 = 11;
const AV_FRAME_DATA_CONTENT_LIGHT_LEVEL: i32 = 14;

const TONEMAP_NONE: i32 = 0;
const TONEMAP_LINEAR: i32 = 1;
const TONEMAP_GAMMA: i32 = 2;
const TONEMAP_CLIP: i32 = 3;
const TONEMAP_REINHARD: i32 = 4;
const TONEMAP_HABLE: i32 = 5;
const TONEMAP_MOBIUS: i32 = 6;
const TONEMAP_MAX: i32 = 7;

/// `tonemap`'s accepted formats (native endianness).
pub const TONEMAP_FORMATS: &[&str] = &["gbrpf32le", "gbrapf32le"];

/// `AVLumaCoefficients`.
#[derive(Clone, Copy, Default)]
struct LumaCoefficients {
    cr: AVRational,
    cg: AVRational,
    cb: AVRational,
}

/// `AVR(d)` from `csp.c`.
fn avr(d: f64) -> AVRational {
    AVRational::new((d * 100000.0 + 0.5) as i32, 100000)
}

/// `av_csp_luma_coeffs_from_avcsp()`.
fn luma_coeffs_from_avcsp(csp: i32) -> Option<LumaCoefficients> {
    let c = match csp {
        0 => LumaCoefficients { cr: avr(1.0), cg: avr(1.0), cb: avr(1.0) }, // RGB
        1 => LumaCoefficients { cr: avr(0.2126), cg: avr(0.7152), cb: avr(0.0722) }, // BT709
        4 => LumaCoefficients { cr: avr(0.30), cg: avr(0.59), cb: avr(0.11) }, // FCC
        5 | 6 => LumaCoefficients { cr: avr(0.299), cg: avr(0.587), cb: avr(0.114) }, // BT470BG/SMPTE170M
        7 => LumaCoefficients { cr: avr(0.212), cg: avr(0.701), cb: avr(0.087) }, // SMPTE240M
        8 => LumaCoefficients { cr: avr(0.25), cg: avr(0.5), cb: avr(0.25) }, // YCOCG
        9 | 10 => LumaCoefficients { cr: avr(0.2627), cg: avr(0.6780), cb: avr(0.0593) }, // BT2020
        _ => return None,
    };
    Some(c)
}

/// `hable()`.
fn hable(inp: f32) -> f32 {
    let (a, b, c, d, e, f) = (0.15f32, 0.50f32, 0.10f32, 0.20f32, 0.02f32, 0.30f32);
    (inp * (inp * a + b * c) + d * e) / (inp * (inp * a + b) + d * f) - e / f
}

/// `mobius()`.
fn mobius(inp: f32, j: f32, peak: f64) -> f32 {
    if f64::from(inp) <= f64::from(j) {
        return inp;
    }
    let jd = f64::from(j);
    let a = (-jd * jd * (peak - 1.0) / (jd * jd - 2.0 * jd + peak)) as f32;
    let b = ((jd * jd - 2.0 * jd * peak + peak) / (peak - 1.0f32 as f64).max(1e-6)) as f32;
    (b * b + 2.0f32 * b * j + j * j) / (b - a) * (inp + a) / (inp + b)
}

/// `MIX(x,y,a)`.
fn mix(x: f32, y: f32, a: f32) -> f32 {
    x * (1.0 - a) + y * a
}

/// `tonemap()` - one pixel. `r/g/b` are in/out component values.
#[allow(clippy::too_many_arguments)]
fn tonemap_pixel(
    algorithm: i32,
    param: f64,
    desat: f64,
    coeffs: Option<LumaCoefficients>,
    peak: f64,
    r: f32,
    g: f32,
    b: f32,
) -> (f32, f32, f32) {
    let mut r_out = r;
    let mut g_out = g;
    let mut b_out = b;

    // desaturate to prevent unnatural colors
    if desat > 0.0 {
        let c = coeffs.expect("coefficients");
        let luma = c.cr.q2d() * f64::from(r)
            + c.cg.q2d() * f64::from(g)
            + c.cb.q2d() * f64::from(b);
        let luma = luma as f32;
        let overbright =
            (f64::from(luma) - desat).max(1e-6) / (f64::from(luma)).max(1e-6);
        let overbright = overbright as f32;
        r_out = mix(r, luma, overbright);
        g_out = mix(g, luma, overbright);
        b_out = mix(b, luma, overbright);
    }

    let mut sig = r_out.max(g_out).max(b_out).max(1e-6);
    let sig_orig = sig;

    match algorithm {
        TONEMAP_NONE => {}
        TONEMAP_LINEAR => sig = (f64::from(sig) * param / peak) as f32,
        TONEMAP_GAMMA => {
            sig = if sig > 0.05 {
                ((f64::from(sig) / peak).powf(1.0 / param)) as f32
            } else {
                (f64::from(sig) * (f64::from(0.05f32) / peak).powf(1.0 / param) / f64::from(0.05f32)) as f32
            };
        }
        TONEMAP_CLIP => sig = (f64::from(sig) * param).clamp(0.0, 1.0) as f32,
        TONEMAP_HABLE => sig = hable(sig) / hable(peak as f32),
        TONEMAP_REINHARD => {
            sig = (f64::from(sig) / (f64::from(sig) + param) * (peak + param) / peak) as f32;
        }
        TONEMAP_MOBIUS => sig = mobius(sig, param as f32, peak),
        _ => {}
    }

    let scale = sig / sig_orig;
    (r_out * scale, g_out * scale, b_out * scale)
}

/// `ff_determine_signal_peak()`.
fn determine_signal_peak(frame: &AVFrame) -> f64 {
    let mut peak = 0.0f64;
    if let Some(sd) = frame
        .side_data
        .iter()
        .find(|s| s.type_ == AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)
    {
        let d = sd.data();
        if d.len() >= 4 {
            let maxcll = u32::from_ne_bytes([d[0], d[1], d[2], d[3]]);
            // unsigned int / float -> float division, then widened to double
            peak = f64::from(maxcll as f32 / REFERENCE_WHITE);
        }
    }
    if peak == 0.0 {
        if let Some(sd) = frame
            .side_data
            .iter()
            .find(|s| s.type_ == AV_FRAME_DATA_MASTERING_DISPLAY_METADATA)
        {
            let d = sd.data();
            // AVMasteringDisplayMetadata: 6 AVRationals for the primaries,
            // white_point, min_luminance, max_luminance, has_primaries,
            // has_luminance.
            if d.len() >= 80 {
                let max_lum = AVRational::new(
                    i32::from_ne_bytes([d[64], d[65], d[66], d[67]]),
                    i32::from_ne_bytes([d[68], d[69], d[70], d[71]]),
                );
                let has_luminance = i32::from_ne_bytes([d[76], d[77], d[78], d[79]]);
                if has_luminance != 0 {
                    peak = max_lum.q2d() / f64::from(REFERENCE_WHITE);
                }
            }
        }
    }
    if peak == 0.0 {
        peak = if frame.color_trc == AVCOL_TRC_SMPTE2084 {
            100.0
        } else {
            10.0
        };
    }
    peak
}

/// `ff_update_hdr_metadata()`.
fn update_hdr_metadata(frame: &mut AVFrame, peak: f64) {
    for sd in &mut frame.side_data {
        if sd.type_ == AV_FRAME_DATA_CONTENT_LIGHT_LEVEL {
            let buf = sd.buf.make_mut();
            if buf.len() >= 4 {
                let v = (peak * f64::from(REFERENCE_WHITE)) as u32;
                buf[0..4].copy_from_slice(&v.to_ne_bytes());
            }
        } else if sd.type_ == AV_FRAME_DATA_MASTERING_DISPLAY_METADATA {
            let buf = sd.buf.make_mut();
            if buf.len() >= 80 {
                let has_luminance = i32::from_ne_bytes([buf[76], buf[77], buf[78], buf[79]]);
                if has_luminance != 0 {
                    let q = rustmpeg_util::av_d2q(peak * f64::from(REFERENCE_WHITE), 10000);
                    buf[64..68].copy_from_slice(&q.num.to_ne_bytes());
                    buf[68..72].copy_from_slice(&q.den.to_ne_bytes());
                }
            }
        }
    }
}

/// `vf_tonemap.c`.
pub struct TonemapFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    tonemap: i32,
    param: f64,
    desat: f64,
    peak: f64,
    coeffs: Option<LumaCoefficients>,
    /// C `av_log` messages emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl TonemapFilter {
    /// Parse `tonemap` arguments and run `init()`.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            tonemap: TONEMAP_NONE,
            param: f64::NAN,
            desat: 2.0,
            peak: 0.0,
            coeffs: None,
            logs: Vec::new(),
        });
        walk_opts(
            args,
            &["tonemap", "param", "desat", "peak"],
            |key, val| {
                match key {
                    "tonemap" => {
                        s.tonemap = parse_int_unit_opt(
                            &val,
                            f64::from(TONEMAP_NONE),
                            f64::from(TONEMAP_MAX - 1),
                            f64::from(TONEMAP_NONE),
                            &[
                                ("none", f64::from(TONEMAP_NONE)),
                                ("linear", f64::from(TONEMAP_LINEAR)),
                                ("gamma", f64::from(TONEMAP_GAMMA)),
                                ("clip", f64::from(TONEMAP_CLIP)),
                                ("reinhard", f64::from(TONEMAP_REINHARD)),
                                ("hable", f64::from(TONEMAP_HABLE)),
                                ("mobius", f64::from(TONEMAP_MOBIUS)),
                            ],
                        )?;
                    }
                    "param" => s.param = eval_number(&val, f64::MIN_POSITIVE, f64::MAX, &[], f64::NAN)?,
                    "desat" => s.desat = eval_number(&val, 0.0, f64::MAX, &[], 2.0)?,
                    "peak" => s.peak = eval_number(&val, 0.0, f64::MAX, &[], 0.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        match s.tonemap {
            TONEMAP_GAMMA => {
                if s.param.is_nan() {
                    s.param = f64::from(1.8f32);
                }
            }
            TONEMAP_REINHARD => {
                if !s.param.is_nan() {
                    s.param = (1.0 - s.param) / s.param;
                }
            }
            TONEMAP_MOBIUS => {
                if s.param.is_nan() {
                    s.param = f64::from(0.3f32);
                }
            }
            _ => {}
        }
        if s.param.is_nan() {
            s.param = 1.0;
        }
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Accepted formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        TONEMAP_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `filter_frame()` (single slice job).
    pub fn filter(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(EINVAL)?;
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);

        // input and output transfer will be linear
        if frame.color_trc == AVCOL_TRC_UNSPECIFIED {
            self.logs
                .push("Untagged transfer, assuming linear light.".to_string());
            out.color_trc = AVCOL_TRC_LINEAR;
        } else if frame.color_trc != AVCOL_TRC_LINEAR {
            self.logs
                .push("Tonemapping works on linear light only.".to_string());
        }

        let mut peak = self.peak;
        if peak == 0.0 {
            peak = determine_signal_peak(&frame);
        }

        self.coeffs = luma_coeffs_from_avcsp(frame.colorspace);
        if self.desat > 0.0
            && (frame.colorspace == AVCOL_SPC_UNSPECIFIED || self.coeffs.is_none())
        {
            if frame.colorspace == AVCOL_SPC_UNSPECIFIED {
                self.logs.push(
                    "Missing color space information, desaturation is disabled.".to_string(),
                );
            } else if self.coeffs.is_none() {
                self.logs.push(format!(
                    "Unsupported color space '{}', desaturation is disabled.",
                    color_space_name(frame.colorspace)
                ));
            }
            self.desat = 0.0;
        }

        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        let map = [
            desc.comp[0].plane as usize,
            desc.comp[1].plane as usize,
            desc.comp[2].plane as usize,
        ];
        let steps = [
            desc.comp[map[0]].step as usize,
            desc.comp[map[1]].step as usize,
            desc.comp[map[2]].step as usize,
        ];
        for y in 0..h {
            for x in 0..w {
                let read = |frame: &AVFrame, idx: usize| -> f32 {
                    let off = y * frame.linesize[map[idx]].max(0) as usize + x * steps[idx];
                    let p = frame.plane(map[idx]);
                    if off + 4 <= p.len() {
                        f32::from_ne_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]])
                    } else {
                        0.0
                    }
                };
                let r = read(&frame, 0);
                let g = read(&frame, 1);
                let b = read(&frame, 2);
                let (ro, go, bo) = tonemap_pixel(
                    self.tonemap,
                    self.param,
                    self.desat,
                    self.coeffs,
                    peak,
                    r,
                    g,
                    b,
                );
                for (idx, v) in [ro, go, bo].into_iter().enumerate() {
                    let off = y * out.linesize[map[idx]].max(0) as usize + x * steps[idx];
                    let p = out.plane_mut(map[idx]);
                    if off + 4 <= p.len() {
                        p[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                }
            }
        }

        // copy/generate alpha if needed
        let odesc = desc;
        let alpha = odesc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_ALPHA != 0;
        if alpha {
            let step = odesc.comp[3].step as usize;
            let sls = frame.linesize[3].max(0) as usize;
            let dls = out.linesize[3].max(0) as usize;
            let src = frame.plane(3);
            let dst = out.plane_mut(3);
            for row in 0..h {
                let n = w * step;
                dst[row * dls..row * dls + n].copy_from_slice(&src[row * sls..row * sls + n]);
            }
        }

        update_hdr_metadata(&mut out, peak);
        Ok(out)
    }
}

/// `av_color_space_name()` for the logged message.
fn color_space_name(csp: i32) -> &'static str {
    match csp {
        0 => "rgb",
        1 => "bt709",
        4 => "fcc",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "ycgco",
        9 => "bt2020nc",
        10 => "bt2020c",
        _ => "unknown",
    }
}

impl FilterInstance for TonemapFilter {
    fn name(&self) -> &str {
        "tonemap"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, TONEMAP_FORMATS) {
            return Err(EINVAL);
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

// ==================================================================== sab
//
// Port of `vf_sab.c` plus the `sws_getGaussianVec` / custom-filter
// `initFilter` path swscale runs for its pre-filter.

const RADIUS_MIN: f64 = 0.1;
const RADIUS_MAX: f64 = 4.0;
const PRE_FILTER_RADIUS_MIN: f64 = 0.1;
const PRE_FILTER_RADIUS_MAX: f64 = 2.0;
const STRENGTH_MIN: f64 = 0.1;
const STRENGTH_MAX: f64 = 100.0;
const COLOR_DIFF_COEFF_SIZE: usize = 512;
const SWS_MAX_REDUCE_CUTOFF: f64 = 0.002;

/// `sab`'s accepted formats.
pub const SAB_FORMATS: &[&str] = &["yuv420p", "yuv410p", "yuv444p", "yuv422p", "yuv411p"];

/// `SwsVector`.
#[derive(Clone, Debug, Default)]
struct GaussianVec {
    coeff: Vec<f64>,
}

impl GaussianVec {
    fn length(&self) -> usize {
        self.coeff.len()
    }
}

/// `sws_normalizeVec()`.
fn sws_normalize_vec(v: &mut GaussianVec, height: f64) {
    let mut sum = 0.0;
    for c in &v.coeff {
        sum += c;
    }
    let factor = height / sum;
    for c in &mut v.coeff {
        *c *= factor;
    }
}

/// `sws_getGaussianVec()`.
fn gaussian_vec(variance: f64, quality: f64) -> GaussianVec {
    let length = ((variance * quality + 0.5) as i32 | 1).max(1) as usize;
    let middle = (length as f64 - 1.0) * 0.5;
    let mut coeff = vec![0.0; length];
    for (i, c) in coeff.iter_mut().enumerate() {
        let dist = i as f64 - middle;
        *c = (-dist * dist / (2.0 * variance * variance)).exp()
            / (2.0 * variance * std::f64::consts::PI).sqrt();
    }
    let mut v = GaussianVec { coeff };
    sws_normalize_vec(&mut v, 1.0);
    v
}

/// `initFilter()` for the 1:1 case with only a source filter (`sab`'s
/// pre-filter): scalar `filterAlign` (1), identity base filter, Gaussian
/// merge, reduce, border fix and normalization.
fn init_filter_custom(src_w: i32, dst_w: i32, one: i32, src_filter: &[f64]) -> rustmpeg_swscale::filter::Filter {
    use rustmpeg_swscale::filter::{rounded_div, Filter};

    let dst_w = dst_w as usize;
    let src_w = src_w as usize;
    let mut filter_pos = vec![0i32; dst_w + 3];
    let fone: i64 = 1i64 << 54; // srcW == dstW -> av_log2(1) == 0

    // unscaled base filter
    let filter_size = 1usize;
    let filter = vec![fone; dst_w];
    for (i, p) in filter_pos.iter_mut().take(dst_w).enumerate() {
        *p = i as i32;
    }

    // apply src filter
    let fl = src_filter.len();
    let filter2_size = filter_size + fl - 1;
    let mut filter2 = vec![0i64; dst_w * filter2_size];
    for i in 0..dst_w {
        for k in 0..fl {
            for j in 0..filter_size {
                filter2[i * filter2_size + k + j] +=
                    (src_filter[k] * filter[i * filter_size + j] as f64) as i64;
            }
        }
        filter_pos[i] += (filter_size as i32 - 1) / 2 - (filter2_size as i32 - 1) / 2;
    }

    // try to reduce the filter-size (step1 find size and shift left)
    let mut min_filter_size = 0usize;
    for i in (0..dst_w).rev() {
        let mut min = filter2_size;
        let mut cut_off = 0i64;
        // get rid of near zero elements on the left by shifting left
        for _j in 0..filter2_size {
            // upstream bug: always reads the first coefficient of the row
            cut_off += filter2[i * filter2_size].abs();
            if cut_off as f64 > SWS_MAX_REDUCE_CUTOFF * fone as f64 {
                break;
            }
            // preserve monotonicity because the core can't handle the filter
            if i < dst_w - 1 && filter_pos[i] >= filter_pos[i + 1] {
                break;
            }
            for k in 1..filter2_size {
                filter2[i * filter2_size + k - 1] = filter2[i * filter2_size + k];
            }
            filter2[i * filter2_size + filter2_size - 1] = 0;
            filter_pos[i] += 1;
        }

        cut_off = 0;
        // count near zeros on the right
        for j in (1..filter2_size).rev() {
            cut_off += filter2[i * filter2_size + j].abs();
            if cut_off as f64 > SWS_MAX_REDUCE_CUTOFF * fone as f64 {
                break;
            }
            min -= 1;
        }

        if min > min_filter_size {
            min_filter_size = min;
        }
    }

    let filter_size = min_filter_size;

    // copy the reduced filter
    let mut filter = vec![0i64; dst_w * filter_size];
    for i in 0..dst_w {
        for j in 0..filter_size {
            filter[i * filter_size + j] = if j >= filter2_size {
                0
            } else {
                filter2[i * filter2_size + j]
            };
        }
    }

    // fix borders
    for i in 0..dst_w {
        if filter_pos[i] < 0 {
            for j in 1..filter_size {
                let left = (j as i32 + filter_pos[i]).max(0) as usize;
                filter[i * filter_size + left] += filter[i * filter_size + j];
                filter[i * filter_size + j] = 0;
            }
            filter_pos[i] = 0;
        }
        if filter_pos[i] + filter_size as i32 > src_w as i32 {
            let shift = filter_pos[i] + (filter_size as i32 - src_w as i32).min(0);
            let mut acc = 0i64;
            for j in (0..filter_size).rev() {
                if filter_pos[i] + j as i32 >= src_w as i32 {
                    acc += filter[i * filter_size + j];
                    filter[i * filter_size + j] = 0;
                }
            }
            for j in (0..filter_size).rev() {
                if j as i32 - shift < 0 || (j as i32) < shift {
                    filter[i * filter_size + j] = 0;
                } else {
                    filter[i * filter_size + j] =
                        filter[i * filter_size + (j as i32 - shift) as usize];
                }
            }
            filter_pos[i] -= shift;
            let idx = src_w as i32 - 1 - filter_pos[i];
            if idx >= 0 && (idx as usize) < filter_size {
                filter[i * filter_size + idx as usize] += acc;
            }
        }
    }

    let out_filter_size = filter_size.min(src_w);
    let mut coeff = vec![0i16; dst_w * out_filter_size];
    for i in 0..dst_w {
        let mut error = 0i64;
        let mut sum = 0i64;
        for j in 0..filter_size {
            sum += filter[i * filter_size + j];
        }
        sum = (sum + i64::from(one) / 2) / i64::from(one);
        if sum == 0 {
            sum = 1;
        }
        for j in 0..out_filter_size {
            let v = filter[i * filter_size + j] + error;
            let int_v = rounded_div(v, sum);
            coeff[i * out_filter_size + j] = int_v as i16;
            error = v - int_v * sum;
        }
    }
    filter_pos[dst_w] = filter_pos[dst_w - 1];
    filter_pos[dst_w + 1] = filter_pos[dst_w - 1];
    filter_pos[dst_w + 2] = filter_pos[dst_w - 1];
    // the MMX/SSE scaler reads over the end
    for i in 0..out_filter_size {
        let k = (dst_w - 1) * out_filter_size + i;
        let last = coeff[k];
        for m in 1..4 {
            if k + m * out_filter_size < coeff.len() {
                coeff[k + m * out_filter_size] = last;
            }
        }
    }

    Filter {
        pos: filter_pos,
        coeff,
        size: out_filter_size as i32,
    }
}

/// Run the swscale general path on a GRAY8 plane with custom Gaussian
/// horizontal/vertical filters (the `sab` pre-filter).
fn prefilter_gray8(
    src: &[u8],
    src_linesize: usize,
    w: i32,
    h: i32,
    gauss: &[f64],
) -> Result<Vec<u8>, i32> {
    let hf = init_filter_custom(w, w, 1 << 14, gauss);
    let vf = init_filter_custom(h, h, 1 << 12, gauss);
    let sws = rustmpeg_swscale::sws::Sws::init(
        w,
        h,
        AV_PIX_FMT_GRAY8,
        w,
        h,
        AV_PIX_FMT_GRAY8,
        rustmpeg_swscale::SWS_POINT,
        [0.0, 0.6],
    )
    .map_err(|e| e.0)?;
    let mut g = rustmpeg_swscale::general::GeneralCtx::init(&sws).map_err(|e| e.0)?;
    g.h_lum = hf;
    g.v_lum = vf;
    let mut in_frame = AVFrame::new();
    in_frame.width = w;
    in_frame.height = h;
    in_frame.format = AV_PIX_FMT_GRAY8;
    in_frame.linesize[0] = src_linesize as i32;
    in_frame.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(src));
    let mut planes =
        rustmpeg_swscale::sws::PlaneBufs::new(w, h, AV_PIX_FMT_GRAY8).map_err(|e| e.0)?;
    g.run(&in_frame, &mut planes).map_err(|e| e.0)?;
    Ok(planes.data[0].clone())
}

/// One `FilterParam` of the C context.
#[derive(Clone, Default)]
struct SabParam {
    radius: f32,
    pre_filter_radius: f32,
    strength: f32,
    quality: f32,
    pre_gauss: Vec<f64>,
    dist_width: i32,
    dist_linesize: i32,
    dist_coeff: Vec<i32>,
    color_diff_coeff: Vec<i32>,
}

impl SabParam {
    /// `open_filter_param()` (the sws context is rebuilt per frame).
    fn open(&mut self) -> Result<(), i32> {
        let vec = gaussian_vec(f64::from(self.pre_filter_radius), f64::from(self.quality));
        self.pre_gauss.clone_from(&vec.coeff);

        let vec = gaussian_vec(f64::from(self.strength), 5.0);
        self.color_diff_coeff = vec![0; COLOR_DIFF_COEFF_SIZE];
        for (i, c) in self.color_diff_coeff.iter_mut().enumerate() {
            let index = i as i32 - (COLOR_DIFF_COEFF_SIZE as i32) / 2 + (vec.length() as i32) / 2;
            let d = if index < 0 || index >= vec.length() as i32 {
                0.0
            } else {
                vec.coeff[index as usize]
            };
            *c = (d / vec.coeff[vec.length() / 2] * f64::from(1 << 12) + 0.5) as i32;
        }

        let vec = gaussian_vec(f64::from(self.radius), f64::from(self.quality));
        self.dist_width = vec.length() as i32;
        self.dist_linesize = ((vec.length() as i32) + 7) & !7;
        self.dist_coeff = vec![0; self.dist_width as usize * self.dist_linesize as usize];
        for y in 0..vec.length() {
            for x in 0..vec.length() {
                let d = vec.coeff[x] * vec.coeff[y];
                self.dist_coeff[x + y * self.dist_linesize as usize] =
                    (d * f64::from(1 << 10) + 0.5) as i32;
            }
        }
        Ok(())
    }

    /// `blur()`.
    fn blur(
        &self,
        dst: &mut [u8],
        dst_linesize: usize,
        src: &[u8],
        src_linesize: usize,
        w: i32,
        h: i32,
        pre: &[u8],
        pre_linesize: usize,
    ) {
        let radius = self.dist_width / 2;
        for y in 0..h {
            for x in 0..w {
                let mut sum: i32 = 0;
                let mut div: i32 = 0;
                let pre_val = i32::from(pre[(x + y * pre_linesize as i32) as usize]);
                let interior = x >= radius && x < w - radius;
                for dy in 0..=radius * 2 {
                    let iy = avpriv_mirror(y + dy - radius, h - 1);
                    for dx in 0..=radius * 2 {
                        let mut ix = x + dx - radius;
                        if !interior {
                            ix = avpriv_mirror(ix, w - 1);
                        }
                        let factor = self.color_diff_coeff[(COLOR_DIFF_COEFF_SIZE as i32 / 2
                            + pre_val
                            - i32::from(pre[(ix + iy * pre_linesize as i32) as usize]))
                            as usize]
                            * self.dist_coeff[(dx + dy * self.dist_linesize) as usize];
                        sum += i32::from(src[(ix + iy * src_linesize as i32) as usize]) * factor;
                        div += factor;
                    }
                }
                dst[(x + y * dst_linesize as i32) as usize] = ((sum + div / 2) / div) as u8;
            }
        }
    }
}

/// `vf_sab.c`.
pub struct SabFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    luma: SabParam,
    chroma: SabParam,
    hsub: i32,
    vsub: i32,
    format: i32,
}

impl SabFilter {
    /// Parse `sab` arguments and run `init()`.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma: SabParam {
                radius: 1.0,
                pre_filter_radius: 1.0,
                strength: 1.0,
                ..Default::default()
            },
            chroma: SabParam {
                radius: (RADIUS_MIN - 1.0) as f32,
                pre_filter_radius: (PRE_FILTER_RADIUS_MIN - 1.0) as f32,
                strength: (STRENGTH_MIN - 1.0) as f32,
                ..Default::default()
            },
            hsub: 0,
            vsub: 0,
            format: -1,
        });
        walk_opts(
            args,
            &[
                "luma_radius",
                "luma_pre_filter_radius",
                "luma_strength",
                "chroma_radius",
                "chroma_pre_filter_radius",
                "chroma_strength",
            ],
            |key, val| {
                match key {
                    "luma_radius" | "lr" => {
                        s.luma.radius = parse_float_opt(&val, RADIUS_MIN, RADIUS_MAX, 1.0)?
                    }
                    "luma_pre_filter_radius" | "lpfr" => s.luma.pre_filter_radius =
                        parse_float_opt(&val, PRE_FILTER_RADIUS_MIN, PRE_FILTER_RADIUS_MAX, 1.0)?,
                    "luma_strength" | "ls" => {
                        s.luma.strength = parse_float_opt(&val, STRENGTH_MIN, STRENGTH_MAX, 1.0)?
                    }
                    "chroma_radius" | "cr" => s.chroma.radius =
                        parse_float_opt(&val, RADIUS_MIN - 1.0, RADIUS_MAX, RADIUS_MIN - 1.0)?,
                    "chroma_pre_filter_radius" | "cpfr" => s.chroma.pre_filter_radius =
                        parse_float_opt(
                            &val,
                            PRE_FILTER_RADIUS_MIN - 1.0,
                            PRE_FILTER_RADIUS_MAX,
                            PRE_FILTER_RADIUS_MIN - 1.0,
                        )?,
                    "chroma_strength" | "cs" => s.chroma.strength = parse_float_opt(
                        &val,
                        STRENGTH_MIN - 1.0,
                        STRENGTH_MAX,
                        STRENGTH_MIN - 1.0,
                    )?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        if f64::from(s.chroma.radius) < RADIUS_MIN {
            s.chroma.radius = s.luma.radius;
        }
        if f64::from(s.chroma.pre_filter_radius) < PRE_FILTER_RADIUS_MIN {
            s.chroma.pre_filter_radius = s.luma.pre_filter_radius;
        }
        if f64::from(s.chroma.strength) < STRENGTH_MIN {
            s.chroma.strength = s.luma.strength;
        }
        s.luma.quality = 3.0;
        s.chroma.quality = 3.0;
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Accepted formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        SAB_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    fn filter(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        let w = frame.width;
        let h = frame.height;
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(EINVAL)?;
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        let fmt = frame.format;

        // config_props(): (re)open both filter params for this size.
        self.luma.open()?;
        self.chroma.open()?;

        let mut out = alloc_video_frame(fmt, w, h)?;
        av_frame_copy_props(&mut out, &frame);

        // luma
        {
            let src = frame.plane(0);
            let src_ls = frame.linesize[0].max(0) as usize;
            let pre = prefilter_gray8(src, src_ls, w, h, &self.luma.pre_gauss)?;
            let dst_ls = out.linesize[0].max(0) as usize;
            let dst = out.plane_mut(0);
            self.luma.blur(dst, dst_ls, src, src_ls, w, h, &pre, w as usize);
        }
        if frame.plane_exists(2) {
            let cw = ceil_rshift(w, self.hsub);
            let ch = ceil_rshift(h, self.vsub);
            for p in 1..3 {
                let src = frame.plane(p);
                let src_ls = frame.linesize[p].max(0) as usize;
                let pre = prefilter_gray8(src, src_ls, cw, ch, &self.chroma.pre_gauss)?;
                let dst_ls = out.linesize[p].max(0) as usize;
                let dst = out.plane_mut(p);
                self.chroma
                    .blur(dst, dst_ls, src, src_ls, cw, ch, &pre, cw as usize);
            }
        }
        Ok(out)
    }
}

impl FilterInstance for SabFilter {
    fn name(&self) -> &str {
        "sab"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, SAB_FORMATS) {
            return Err(EINVAL);
        }
        self.format = link.format;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}


// ================================================================ signature
//
// Port of `vf_signature.c` + `signature.h` (+ the lookup half of
// `signature_lookup.c`).

const ELEMENT_COUNT: usize = 10;
const SIGELEM_SIZE: usize = 380;
const DIFFELEM_SIZE: usize = 348;
const COARSE_SIZE: usize = 90;
const BLOCK_LCM: i64 = 476985600;

#[allow(dead_code)]
const MODE_OFF: i32 = 0;
#[allow(dead_code)]
const MODE_FULL: i32 = 1;
#[allow(dead_code)]
const MODE_FAST: i32 = 2;

const FORMAT_BINARY: i32 = 0;
const FORMAT_XML: i32 = 1;

const POT3: [i32; 5] = [81, 27, 9, 3, 1];
const WORDVEC: [usize; 25] = [
    44, 57, 70, 100, 101, 102, 103, 111, 175, 210, 217, 219, 233, 237, 269, 270, 273, 274, 275,
    285, 295, 296, 334, 337, 354,
];
const S2USW: [usize; 25] = [
    5, 10, 11, 15, 20, 21, 12, 22, 6, 0, 1, 2, 7, 13, 14, 8, 9, 3, 23, 16, 17, 24, 4, 18, 19,
];

#[derive(Clone, Copy, Default)]
struct Point {
    x: u8,
    y: u8,
}

#[derive(Clone, Copy, Default)]
struct Block {
    up: Point,
    to: Point,
}

struct ElemCat {
    av_elem: bool,
    left_count: i32,
    block_count: i32,
    elem_count: i32,
    blocks: &'static [Block],
}

/// `FineSignature`.
#[derive(Clone)]
pub struct FineSignature {
    pub pts: u64,
    pub index: u32,
    pub confidence: u8,
    pub words: [u8; 5],
    pub framesig: [u8; SIGELEM_SIZE / 5],
}

impl Default for FineSignature {
    fn default() -> Self {
        Self {
            pts: 0,
            index: 0,
            confidence: 0,
            words: [0; 5],
            framesig: [0; SIGELEM_SIZE / 5],
        }
    }
}

/// `CoarseSignature` (linked list replaced by indices).
#[derive(Clone, Default)]
pub struct CoarseSignature {
    pub data: [[u8; 31]; 5],
    pub first: usize,
    pub last: usize,
}

/// `StreamContext` for one input.
#[derive(Default)]
pub struct StreamContext {
    pub time_base: AVRational,
    pub w: i32,
    pub h: i32,
    pub divide: bool,
    pub finesiglist: Vec<FineSignature>,
    pub coarsesiglist: Vec<CoarseSignature>,
    cur1: usize,
    cur2: Option<usize>,
    coarsecount: i32,
    midcoarse: bool,
    lastindex: u32,
    exported: bool,
}

/// `signature`'s accepted formats.
pub const SIGNATURE_FORMATS: &[&str] = &[
    "gray",
    "yuv410p",
    "yuv411p",
    "yuv420p",
    "yuv422p",
    "yuv440p",
    "yuv444p",
    "yuvj411p",
    "yuvj420p",
    "yuvj422p",
    "yuvj444p",
    "yuvj440p",
    "nv12",
    "nv21",
];

fn get_block_size(b: Block) -> i32 {
    (i32::from(b.to.y) - i32::from(b.up.y) + 1) * (i32::from(b.to.x) - i32::from(b.up.x) + 1)
}

fn get_block_sum(intpic: &[[u64; 32]; 32], b: Block) -> u64 {
    let (x0, y0) = (b.up.x as usize, b.up.y as usize);
    let (x1, y1) = (b.to.x as usize, b.to.y as usize);
    if x0 >= 1 && y0 >= 1 {
        intpic[y1][x1]
            .wrapping_add(intpic[y0 - 1][x0 - 1])
            .wrapping_sub(intpic[y1][x0 - 1])
            .wrapping_sub(intpic[y0 - 1][x1])
    } else if x0 >= 1 {
        intpic[y1][x1].wrapping_sub(intpic[y1][x0 - 1])
    } else if y0 >= 1 {
        intpic[y1][x1].wrapping_sub(intpic[y0 - 1][x1])
    } else {
        intpic[y1][x1]
    }
}

fn set_bit(data: &mut [u8; 31], pos: u8) {
    data[usize::from(pos) / 8] |= 1 << (7 - (pos % 8));
}

/// MSB-first bit writer (`libavcodec/put_bits.h`).
struct PutBitContext {
    buf: Vec<u8>,
    bit_pos: usize,
}

impl PutBitContext {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            bit_pos: 0,
        }
    }
    fn put_bits(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            let bit = (value >> i) & 1;
            let byte = self.bit_pos >> 3;
            if byte >= self.buf.len() {
                self.buf.push(0);
            }
            if bit != 0 {
                self.buf[byte] |= 0x80 >> (self.bit_pos & 7);
            }
            self.bit_pos += 1;
        }
    }
    fn put_bits32(&mut self, v: u32) {
        self.put_bits(16, v >> 16);
        self.put_bits(16, v & 0xFFFF);
    }
    fn flush(&mut self) {}
    fn bytes(&self) -> &[u8] {
        &self.buf[..(self.bit_pos + 7) / 8]
    }
}

/// `vf_signature.c` single-input instance.
pub struct SignatureFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub mode: i32,
    pub nb_inputs: i32,
    pub filename: String,
    pub format: i32,
    pub thworddist: i32,
    pub thcomposdist: i32,
    pub thl1: i32,
    pub thdi: i32,
    pub thit: f64,
    /// Per-input signature state.
    pub sc: StreamContext,
    /// `l1distlut` lookup table (`fill_l1distlut`).
    pub l1distlut: Vec<u8>,
    /// Exported binary payload (filled at `flush()` when `filename` is set).
    pub binary_payload: Option<Vec<u8>>,
    /// Exported XML payload (filled at `flush()` when `filename` is set).
    pub xml_payload: Option<String>,
    /// C `av_log` messages emitted so far (without the context prefix).
    pub logs: Vec<String>,
    configured: bool,
}

impl SignatureFilter {
    /// Parse `signature` arguments and run `init()` for one input stream.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("in0", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: MODE_OFF,
            nb_inputs: 1,
            filename: String::new(),
            format: FORMAT_BINARY,
            thworddist: 9000,
            thcomposdist: 60000,
            thl1: 116,
            thdi: 0,
            thit: 0.5,
            sc: StreamContext::default(),
            l1distlut: Vec::new(),
            binary_payload: None,
            xml_payload: None,
            logs: Vec::new(),
            configured: false,
        });
        walk_opts(
            args,
            &[
                "detectmode",
                "nb_inputs",
                "filename",
                "format",
                "th_d",
                "th_dc",
                "th_xh",
                "th_di",
                "th_it",
            ],
            |key, val| {
                match key {
                    "detectmode" => {
                        s.mode = parse_int_unit_opt(
                            &val,
                            0.0,
                            f64::from(MODE_FAST),
                            0.0,
                            &[
                                ("off", 0.0),
                                ("full", 1.0),
                                ("fast", 2.0),
                            ],
                        )?;
                    }
                    "nb_inputs" => {
                        s.nb_inputs = parse_int_opt(&val, 1.0, f64::from(i32::MAX), 1.0)?
                    }
                    "filename" => s.filename = parse_string_opt(&val),
                    "format" => {
                        s.format =
                            parse_int_unit_opt(&val, 0.0, 1.0, 0.0, &[("binary", 0.0), ("xml", 1.0)])?
                    }
                    "th_d" => s.thworddist = parse_int_opt(&val, 1.0, f64::from(i32::MAX), 9000.0)?,
                    "th_dc" => {
                        s.thcomposdist = parse_int_opt(&val, 1.0, f64::from(i32::MAX), 60000.0)?
                    }
                    "th_xh" => s.thl1 = parse_int_opt(&val, 1.0, f64::from(i32::MAX), 116.0)?,
                    "th_di" => s.thdi = parse_int_opt(&val, 0.0, f64::from(i32::MAX), 0.0)?,
                    "th_it" => s.thit = eval_number(&val, 0.0, 1.0, &[], 0.5)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        if s.nb_inputs > 1 && !s.filename.is_empty() && get_frame_filename(&s.filename, 0).is_none()
        {
            self_log_error(
                &mut s.logs,
                "The filename must contain %d or %0nd, if you have more than one input.",
            );
            return Err(EINVAL);
        }
        // init(): first coarse node
        s.sc.coarsesiglist.push(CoarseSignature::default());
        s.sc.cur1 = 0;
        s.sc.cur2 = None;
        s.l1distlut = vec![0u8; 243 * 242 / 2];
        fill_l1distlut(&mut s.l1distlut);
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Accepted formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        SIGNATURE_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`.
    fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let sc = &mut self.sc;
        sc.time_base = link.time_base;
        let w = link.w;
        let h = link.h;
        sc.divide = u64::from(w as u32 / 32)
            .wrapping_mul(u64::from(w as u32 / 32 + 1))
            .wrapping_mul(u64::from(h as u32 / 32 * (h as u32 / 32) + 1))
            > (i64::MAX as u64) / ((BLOCK_LCM as u64) * 255);
        if sc.divide {
            self.logs.push(
                "Input dimension too high for precise calculation, numbers will be rounded."
                    .to_string(),
            );
        }
        sc.w = w;
        sc.h = h;
        Ok(())
    }

    /// `filter_frame()` for one input stream.
    pub fn filter(&mut self, frame: &AVFrame) -> Result<(), i32> {
        let w = frame.width;
        let h = frame.height;
        let p = frame.plane(0);
        let ls = frame.linesize[0].max(0) as usize;

        let mut intpic = [[0u64; 32]; 32];
        let intjlut: Vec<usize> = (0..w.max(0) as usize)
            .map(|i| i * 32 / w.max(1) as usize)
            .collect();
        for i in 0..h.max(0) as usize {
            let inti = i * 32 / h.max(1) as usize;
            for j in 0..w.max(0) as usize {
                let intj = intjlut[j];
                intpic[inti][intj] = intpic[inti][intj]
                    .wrapping_add(u64::from(*p.get(i * ls + j).unwrap_or(&0)));
            }
        }

        let dh1 = h / 32;
        let mut dh2 = 1;
        if h % 32 != 0 {
            dh2 = dh1 + 1;
        }
        let dw1 = w / 32;
        let mut dw2 = 1;
        if w % 32 != 0 {
            dw2 = dw1 + 1;
        }
        let precfactor: u64 = if self.sc.divide { 65536 } else { BLOCK_LCM as u64 };
        let mut denom: u64 = if self.sc.divide {
            dh1 as u64 * dh2 as u64 * dw1 as u64 * dw2 as u64
        } else {
            1
        };
        for i in 0..32usize {
            let mut rowcount: u64 = 0;
            let mut a: u64 = 1;
            if dh2 > 1 {
                let hi = h.wrapping_mul(i as i32 + 1);
                let lo = h.wrapping_mul(i as i32);
                let mut av = if hi % 32 == 0 { hi / 32 - 1 } else { hi / 32 };
                av -= if lo % 32 == 0 { lo / 32 - 1 } else { lo / 32 };
                a = if av == dh1 { dh2 as u64 } else { dh1 as u64 };
            }
            for j in 0..32usize {
                let mut b: u64 = 1;
                if dw2 > 1 {
                    let hi = w.wrapping_mul(j as i32 + 1);
                    let lo = w.wrapping_mul(j as i32);
                    let mut bv = if hi % 32 == 0 { hi / 32 - 1 } else { hi / 32 };
                    bv -= if lo % 32 == 0 { lo / 32 - 1 } else { lo / 32 };
                    b = if bv == dw1 { dw2 as u64 } else { dw1 as u64 };
                }
                rowcount = rowcount.wrapping_add(
                    intpic[i][j].wrapping_mul(a).wrapping_mul(b).wrapping_mul(precfactor) / denom,
                );
                if i > 0 {
                    intpic[i][j] = intpic[i - 1][j].wrapping_add(rowcount);
                } else {
                    intpic[i][j] = rowcount;
                }
            }
        }
        denom = if self.sc.divide {
            1
        } else {
            dh1 as u64 * dh2 as u64 * dw1 as u64 * dw2 as u64
        };

        // initialize fs
        let fs_index = self.sc.finesiglist.len();
        self.sc.finesiglist.push(FineSignature::default());
        if fs_index == 0 {
            self.sc.coarsesiglist[self.sc.cur1].first = 0;
        }
        self.sc.finesiglist[fs_index].pts = frame.pts as u64;
        self.sc.finesiglist[fs_index].index = self.sc.lastindex;
        self.sc.lastindex += 1;

        let mut conflist = [0u64; DIFFELEM_SIZE];
        let mut g = 0usize;
        let mut f = 0usize;
        let mut w_idx = 0usize;
        let mut wordt2b = [0u8; 5];
        for elemcat in ELEMENTS.iter() {
            let elem_count = elemcat.elem_count as usize;
            let mut elemsig = vec![0i64; elem_count];
            let mut sortsig = vec![0u64; elem_count];
            for j in 0..elem_count {
                let mut blocksum: u64 = 0;
                let mut blocksize: i32 = 0;
                let base = j * elemcat.block_count as usize;
                let mut k = 0usize;
                while k < elemcat.left_count as usize {
                    let b = &elemcat.blocks[base + k];
                    blocksum = blocksum.wrapping_add(get_block_sum(&intpic, *b));
                    blocksize += get_block_size(*b);
                    k += 1;
                }
                let mut sum: i64 = (blocksum / blocksize as u64) as i64;
                if elemcat.av_elem {
                    sum = sum.wrapping_sub((128u64.wrapping_mul(precfactor).wrapping_mul(denom)) as i64);
                } else {
                    blocksum = 0;
                    blocksize = 0;
                    while k < elemcat.block_count as usize {
                        let b = &elemcat.blocks[base + k];
                        blocksum = blocksum.wrapping_add(get_block_sum(&intpic, *b));
                        blocksize += get_block_size(*b);
                        k += 1;
                    }
                    sum = sum.wrapping_sub((blocksum / blocksize as u64) as i64);
                    conflist[g] = (sum.wrapping_mul(8)
                        .wrapping_div(precfactor.wrapping_mul(denom) as i64))
                        .unsigned_abs();
                    g += 1;
                }
                elemsig[j] = sum;
                sortsig[j] = sum.unsigned_abs();
            }
            sortsig.sort_unstable();
            let th = sortsig[(elem_count as f64 * 0.333) as usize] as i64;
            for j in 0..elem_count {
                let ternary = if elemsig[j] < -th {
                    0i32
                } else if elemsig[j] <= th {
                    1
                } else {
                    2
                };
                let fs = &mut self.sc.finesiglist[fs_index];
                fs.framesig[f / 5] = fs.framesig[f / 5]
                    .wrapping_add((ternary * POT3[f % 5]) as u8);
                if f == WORDVEC[w_idx] {
                    let sw = S2USW[w_idx] / 5;
                    fs.words[sw] =
                        fs.words[sw].wrapping_add((ternary * POT3[wordt2b[sw] as usize]) as u8);
                    wordt2b[sw] += 1;
                    if w_idx < 24 {
                        w_idx += 1;
                    }
                }
                f += 1;
            }
        }

        // confidence
        conflist.sort_unstable();
        self.sc.finesiglist[fs_index].confidence = conflist[DIFFELEM_SIZE / 2].min(255) as u8;

        // coarsesignature
        if self.sc.coarsecount == 0 && self.sc.cur2.is_some() {
            self.sc.coarsesiglist.push(CoarseSignature {
                first: fs_index,
                ..Default::default()
            });
            self.sc.cur1 = self.sc.coarsesiglist.len() - 1;
        }
        if self.sc.coarsecount == 45 {
            self.sc.midcoarse = true;
            self.sc.coarsesiglist.push(CoarseSignature {
                first: fs_index,
                ..Default::default()
            });
            self.sc.cur2 = Some(self.sc.coarsesiglist.len() - 1);
        }
        let words = self.sc.finesiglist[fs_index].words;
        for i in 0..5 {
            set_bit(&mut self.sc.coarsesiglist[self.sc.cur1].data[i], words[i]);
        }
        self.sc.coarsesiglist[self.sc.cur1].last = fs_index;
        if self.sc.midcoarse {
            let cur2 = self.sc.cur2.expect("cur2");
            for i in 0..5 {
                set_bit(&mut self.sc.coarsesiglist[cur2].data[i], words[i]);
            }
            self.sc.coarsesiglist[cur2].last = fs_index;
        }
        self.sc.coarsecount = (self.sc.coarsecount + 1) % 90;
        Ok(())
    }

    /// EOF: `export()` the signature payloads into memory.
    pub fn finish(&mut self) -> Result<(), i32> {
        if self.sc.exported {
            return Ok(());
        }
        if !self.filename.is_empty() {
            if self.sc.coarsesiglist.last().map_or(0, |c| c.last) == 0
                && self.sc.finesiglist.is_empty()
            {
                return Err(EINVAL); // No frames
            }
            if self.format == FORMAT_XML {
                self.xml_payload = Some(self.export_xml());
            } else {
                self.binary_payload = Some(self.export_binary());
            }
        }
        self.sc.exported = true;
        Ok(())
    }

    /// `binary_export()` rendered into memory.
    pub fn export_binary(&self) -> Vec<u8> {
        let sc = &self.sc;
        let mut buf = PutBitContext::new();
        buf.put_bits32(1); // NumOfSpatial Regions, only 1 supported
        buf.put_bits(1, 1); // SpatialLocationFlag
        buf.put_bits32(0); // PixelX,1 PixelY,1
        buf.put_bits(16, (sc.w - 1) as u32 & 0xFFFF);
        buf.put_bits(16, (sc.h - 1) as u32 & 0xFFFF);
        buf.put_bits32(0); // StartFrameOfSpatialRegion
        buf.put_bits32(sc.lastindex); // NumOfFrames
        buf.put_bits(
            16,
            0xFFFF & (sc.time_base.den as u32).wrapping_div(sc.time_base.num as u32),
        ); // MediaTimeUnit
        buf.put_bits(1, 1); // MediaTimeFlagOfSpatialRegion
        buf.put_bits32(0); // StartMediaTimeOfSpatialRegion
        let end = sc.coarsesiglist.last().map_or(0, |c| c.last);
        buf.put_bits32(0xFFFFFFFF & sc.finesiglist[end].pts as u32);
        buf.put_bits32((sc.lastindex + 44) / 45); // NumOfSegments
        for cs in &sc.coarsesiglist {
            buf.put_bits32(sc.finesiglist[cs.first].index);
            buf.put_bits32(sc.finesiglist[cs.last].index);
            buf.put_bits(1, 1); // MediaTimeFlagOfSegment
            buf.put_bits32(0xFFFFFFFF & sc.finesiglist[cs.first].pts as u32);
            buf.put_bits32(0xFFFFFFFF & sc.finesiglist[cs.last].pts as u32);
            for i in 0..5 {
                for j in 0..30 {
                    buf.put_bits(8, u32::from(cs.data[i][j]));
                }
                buf.put_bits(3, u32::from(cs.data[i][30] >> 5));
            }
        }
        buf.put_bits(1, 0); // CompressionFlag, only 0 supported
        for fs in &sc.finesiglist {
            buf.put_bits(1, 1); // MediaTimeFlagOfFrame
            buf.put_bits32(0xFFFFFFFF & fs.pts as u32);
            buf.put_bits(8, u32::from(fs.confidence));
            for i in 0..5 {
                buf.put_bits(8, u32::from(fs.words[i]));
            }
            for i in 0..SIGELEM_SIZE / 5 {
                buf.put_bits(8, u32::from(fs.framesig[i]));
            }
        }
        buf.flush();
        buf.bytes().to_vec()
    }

    /// `xml_export()` rendered into memory.
    pub fn export_xml(&self) -> String {
        let sc = &self.sc;
        let mut o = String::new();
        o.push_str("<?xml version='1.0' encoding='ASCII' ?>\n");
        o.push_str("<Mpeg7 xmlns=\"urn:mpeg:mpeg7:schema:2001\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:schemaLocation=\"urn:mpeg:mpeg7:schema:2001 schema/Mpeg7-2001.xsd\">\n");
        o.push_str("  <DescriptionUnit xsi:type=\"DescriptorCollectionType\">\n");
        o.push_str("    <Descriptor xsi:type=\"VideoSignatureType\">\n");
        o.push_str("      <VideoSignatureRegion>\n");
        o.push_str("        <VideoSignatureSpatialRegion>\n");
        o.push_str("          <Pixel>0 0 </Pixel>\n");
        o.push_str(&format!("          <Pixel>{} {} </Pixel>\n", sc.w - 1, sc.h - 1));
        o.push_str("        </VideoSignatureSpatialRegion>\n");
        o.push_str("        <StartFrameOfSpatialRegion>0</StartFrameOfSpatialRegion>\n");
        o.push_str(&format!(
            "        <MediaTimeUnit>{}</MediaTimeUnit>\n",
            sc.time_base.den / sc.time_base.num
        ));
        o.push_str("        <MediaTimeOfSpatialRegion>\n");
        o.push_str("          <StartMediaTimeOfSpatialRegion>0</StartMediaTimeOfSpatialRegion>\n");
        let end = sc.coarsesiglist.last().map_or(0, |c| c.last);
        o.push_str(&format!(
            "          <EndMediaTimeOfSpatialRegion>{}</EndMediaTimeOfSpatialRegion>\n",
            sc.finesiglist[end].pts
        ));
        o.push_str("        </MediaTimeOfSpatialRegion>\n");
        for cs in &sc.coarsesiglist {
            o.push_str("        <VSVideoSegment>\n");
            o.push_str(&format!(
                "          <StartFrameOfSegment>{}</StartFrameOfSegment>\n",
                sc.finesiglist[cs.first].index
            ));
            o.push_str(&format!(
                "          <EndFrameOfSegment>{}</EndFrameOfSegment>\n",
                sc.finesiglist[cs.last].index
            ));
            o.push_str("          <MediaTimeOfSegment>\n");
            o.push_str(&format!(
                "            <StartMediaTimeOfSegment>{}</StartMediaTimeOfSegment>\n",
                sc.finesiglist[cs.first].pts
            ));
            o.push_str(&format!(
                "            <EndMediaTimeOfSegment>{}</EndMediaTimeOfSegment>\n",
                sc.finesiglist[cs.last].pts
            ));
            o.push_str("          </MediaTimeOfSegment>\n");
            for i in 0..5 {
                o.push_str("          <BagOfWords>");
                for j in 0..31 {
                    let n = cs.data[i][j];
                    if j < 30 {
                        o.push_str(&format!(
                            "{}  {}  {}  {}  {}  {}  {}  {}  ",
                            (n & 0x80) >> 7,
                            (n & 0x40) >> 6,
                            (n & 0x20) >> 5,
                            (n & 0x10) >> 4,
                            (n & 0x08) >> 3,
                            (n & 0x04) >> 2,
                            (n & 0x02) >> 1,
                            n & 0x01
                        ));
                    } else {
                        o.push_str(&format!(
                            "{}  {}  {} ",
                            (n & 0x80) >> 7,
                            (n & 0x40) >> 6,
                            (n & 0x20) >> 5
                        ));
                    }
                }
                o.push_str("</BagOfWords>\n");
            }
            o.push_str("        </VSVideoSegment>\n");
        }
        for fs in &sc.finesiglist {
            o.push_str("        <VideoFrame>\n");
            o.push_str(&format!(
                "          <MediaTimeOfFrame>{}</MediaTimeOfFrame>\n",
                fs.pts
            ));
            o.push_str(&format!(
                "          <FrameConfidence>{}</FrameConfidence>\n",
                fs.confidence
            ));
            o.push_str("          <Word>");
            for i in 0..5 {
                o.push_str(&format!("{} ", fs.words[i]));
                if i < 4 {
                    o.push(' ');
                }
            }
            o.push_str("</Word>\n");
            o.push_str("          <FrameSignature>");
            for i in 0..SIGELEM_SIZE / 5 {
                if i > 0 {
                    o.push(' ');
                }
                o.push_str(&format!("{} ", fs.framesig[i] as i32 / POT3[0]));
                for j in 1..5 {
                    o.push_str(&format!(
                        " {} ",
                        (fs.framesig[i] as i32 % POT3[j - 1]) / POT3[j]
                    ));
                }
            }
            o.push_str("</FrameSignature>\n");
            o.push_str("        </VideoFrame>\n");
        }
        o.push_str("      </VideoSignatureRegion>\n");
        o.push_str("    </Descriptor>\n");
        o.push_str("  </DescriptionUnit>\n");
        o.push_str("</Mpeg7>\n");
        o
    }
}

/// `av_log(ctx, AV_LOG_ERROR, ...)` into the captured log.
fn self_log_error(logs: &mut Vec<String>, msg: &str) {
    logs.push(msg.to_string());
}

/// `get_frame_filename()`: only the validity check and the substituted name.
fn get_frame_filename(path: &str, number: i64) -> Option<String> {
    let mut out = String::new();
    let b = path.as_bytes();
    let mut i = 0usize;
    let mut percentd_found = false;
    while i < b.len() {
        let c = b[i] as char;
        i += 1;
        if c == '%' {
            let mut nd = 0i64;
            loop {
                while i < b.len() && (b[i] as char).is_ascii_digit() {
                    nd = nd * 10 + i64::from(b[i] - b'0');
                    i += 1;
                }
                if i < b.len() {
                    let cc = b[i] as char;
                    i += 1;
                    if cc.is_ascii_digit() {
                        continue;
                    }
                    match cc {
                        '%' => {
                            out.push('%');
                            break;
                        }
                        'd' => {
                            if percentd_found {
                                return None;
                            }
                            percentd_found = true;
                            out.push_str(&format!("{:0width$}", number, width = nd as usize));
                            break;
                        }
                        _ => return None,
                    }
                } else {
                    return None;
                }
            }
        } else {
            out.push(c);
        }
    }
    if !percentd_found {
        return None;
    }
    Some(out)
}

impl FilterInstance for SignatureFilter {
    fn name(&self) -> &str {
        "signature"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, SIGNATURE_FORMATS) {
            return Err(EINVAL);
        }
        self.config_input(link)?;
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(&frame)?;
        Ok(frame)
    }
}

/// `fill_l1distlut()`.
fn fill_l1distlut(lut: &mut [u8]) {
    let mut count = 0usize;
    for i in 0..242u32 {
        for j in i + 1..243u32 {
            let mut dist = 0u8;
            let mut ti = i;
            let mut tj = j;
            loop {
                dist = dist.wrapping_add(((tj % 3) as i32 - (ti % 3) as i32).unsigned_abs() as u8);
                tj /= 3;
                ti /= 3;
                if ti == 0 && tj == 0 {
                    break;
                }
            }
            lut[count] = dist;
            count += 1;
        }
    }
}
const ELEM_A1_DATA: [Block; 20] = [
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 8, y: 0 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 0, y: 8 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 24, y: 0 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 7, y: 31 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 31, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 23, y: 31 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 31, y: 31 } },
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 31, y: 31 } },
];
const ELEM_A2_DATA: [Block; 12] = [
    Block { up: Point { x: 2, y: 2 }, to: Point { x: 9, y: 9 } },
    Block { up: Point { x: 12, y: 2 }, to: Point { x: 19, y: 9 } },
    Block { up: Point { x: 22, y: 2 }, to: Point { x: 29, y: 9 } },
    Block { up: Point { x: 2, y: 12 }, to: Point { x: 9, y: 19 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 22, y: 12 }, to: Point { x: 29, y: 19 } },
    Block { up: Point { x: 2, y: 22 }, to: Point { x: 9, y: 29 } },
    Block { up: Point { x: 12, y: 22 }, to: Point { x: 19, y: 29 } },
    Block { up: Point { x: 22, y: 22 }, to: Point { x: 29, y: 29 } },
    Block { up: Point { x: 9, y: 9 }, to: Point { x: 22, y: 22 } },
    Block { up: Point { x: 6, y: 6 }, to: Point { x: 25, y: 25 } },
    Block { up: Point { x: 3, y: 3 }, to: Point { x: 28, y: 28 } },
];
const ELEM_D1_DATA: [Block; 232] = [
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 1, y: 3 } },
    Block { up: Point { x: 2, y: 0 }, to: Point { x: 3, y: 3 } },
    Block { up: Point { x: 4, y: 0 }, to: Point { x: 7, y: 1 } },
    Block { up: Point { x: 4, y: 2 }, to: Point { x: 7, y: 3 } },
    Block { up: Point { x: 0, y: 6 }, to: Point { x: 3, y: 7 } },
    Block { up: Point { x: 0, y: 4 }, to: Point { x: 3, y: 5 } },
    Block { up: Point { x: 6, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 5, y: 7 } },
    Block { up: Point { x: 8, y: 0 }, to: Point { x: 9, y: 3 } },
    Block { up: Point { x: 10, y: 0 }, to: Point { x: 11, y: 3 } },
    Block { up: Point { x: 12, y: 0 }, to: Point { x: 15, y: 1 } },
    Block { up: Point { x: 12, y: 2 }, to: Point { x: 15, y: 3 } },
    Block { up: Point { x: 8, y: 6 }, to: Point { x: 11, y: 7 } },
    Block { up: Point { x: 8, y: 4 }, to: Point { x: 11, y: 5 } },
    Block { up: Point { x: 14, y: 4 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 12, y: 4 }, to: Point { x: 13, y: 7 } },
    Block { up: Point { x: 0, y: 8 }, to: Point { x: 1, y: 11 } },
    Block { up: Point { x: 2, y: 8 }, to: Point { x: 3, y: 11 } },
    Block { up: Point { x: 4, y: 8 }, to: Point { x: 7, y: 9 } },
    Block { up: Point { x: 4, y: 10 }, to: Point { x: 7, y: 11 } },
    Block { up: Point { x: 0, y: 14 }, to: Point { x: 3, y: 15 } },
    Block { up: Point { x: 0, y: 12 }, to: Point { x: 3, y: 13 } },
    Block { up: Point { x: 6, y: 12 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 4, y: 12 }, to: Point { x: 5, y: 15 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 9, y: 11 } },
    Block { up: Point { x: 10, y: 8 }, to: Point { x: 11, y: 11 } },
    Block { up: Point { x: 12, y: 8 }, to: Point { x: 15, y: 9 } },
    Block { up: Point { x: 12, y: 10 }, to: Point { x: 15, y: 11 } },
    Block { up: Point { x: 8, y: 14 }, to: Point { x: 11, y: 15 } },
    Block { up: Point { x: 8, y: 12 }, to: Point { x: 11, y: 13 } },
    Block { up: Point { x: 14, y: 12 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 13, y: 15 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 19, y: 1 } },
    Block { up: Point { x: 16, y: 2 }, to: Point { x: 19, y: 3 } },
    Block { up: Point { x: 22, y: 0 }, to: Point { x: 23, y: 3 } },
    Block { up: Point { x: 20, y: 0 }, to: Point { x: 21, y: 3 } },
    Block { up: Point { x: 16, y: 4 }, to: Point { x: 17, y: 7 } },
    Block { up: Point { x: 18, y: 4 }, to: Point { x: 19, y: 7 } },
    Block { up: Point { x: 20, y: 6 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 20, y: 4 }, to: Point { x: 23, y: 5 } },
    Block { up: Point { x: 24, y: 0 }, to: Point { x: 27, y: 1 } },
    Block { up: Point { x: 24, y: 2 }, to: Point { x: 27, y: 3 } },
    Block { up: Point { x: 30, y: 0 }, to: Point { x: 31, y: 3 } },
    Block { up: Point { x: 28, y: 0 }, to: Point { x: 29, y: 3 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 25, y: 7 } },
    Block { up: Point { x: 26, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 28, y: 6 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 28, y: 4 }, to: Point { x: 31, y: 5 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 19, y: 9 } },
    Block { up: Point { x: 16, y: 10 }, to: Point { x: 19, y: 11 } },
    Block { up: Point { x: 22, y: 8 }, to: Point { x: 23, y: 11 } },
    Block { up: Point { x: 20, y: 8 }, to: Point { x: 21, y: 11 } },
    Block { up: Point { x: 16, y: 12 }, to: Point { x: 17, y: 15 } },
    Block { up: Point { x: 18, y: 12 }, to: Point { x: 19, y: 15 } },
    Block { up: Point { x: 20, y: 14 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 20, y: 12 }, to: Point { x: 23, y: 13 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 27, y: 9 } },
    Block { up: Point { x: 24, y: 10 }, to: Point { x: 27, y: 11 } },
    Block { up: Point { x: 30, y: 8 }, to: Point { x: 31, y: 11 } },
    Block { up: Point { x: 28, y: 8 }, to: Point { x: 29, y: 11 } },
    Block { up: Point { x: 24, y: 12 }, to: Point { x: 25, y: 15 } },
    Block { up: Point { x: 26, y: 12 }, to: Point { x: 27, y: 15 } },
    Block { up: Point { x: 28, y: 14 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 28, y: 12 }, to: Point { x: 31, y: 13 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 3, y: 17 } },
    Block { up: Point { x: 0, y: 18 }, to: Point { x: 3, y: 19 } },
    Block { up: Point { x: 6, y: 16 }, to: Point { x: 7, y: 19 } },
    Block { up: Point { x: 4, y: 16 }, to: Point { x: 5, y: 19 } },
    Block { up: Point { x: 0, y: 20 }, to: Point { x: 1, y: 23 } },
    Block { up: Point { x: 2, y: 20 }, to: Point { x: 3, y: 23 } },
    Block { up: Point { x: 4, y: 22 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 4, y: 20 }, to: Point { x: 7, y: 21 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 11, y: 17 } },
    Block { up: Point { x: 8, y: 18 }, to: Point { x: 11, y: 19 } },
    Block { up: Point { x: 14, y: 16 }, to: Point { x: 15, y: 19 } },
    Block { up: Point { x: 12, y: 16 }, to: Point { x: 13, y: 19 } },
    Block { up: Point { x: 8, y: 20 }, to: Point { x: 9, y: 23 } },
    Block { up: Point { x: 10, y: 20 }, to: Point { x: 11, y: 23 } },
    Block { up: Point { x: 12, y: 22 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 12, y: 20 }, to: Point { x: 15, y: 21 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 3, y: 25 } },
    Block { up: Point { x: 0, y: 26 }, to: Point { x: 3, y: 27 } },
    Block { up: Point { x: 6, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 5, y: 27 } },
    Block { up: Point { x: 0, y: 28 }, to: Point { x: 1, y: 31 } },
    Block { up: Point { x: 2, y: 28 }, to: Point { x: 3, y: 31 } },
    Block { up: Point { x: 4, y: 30 }, to: Point { x: 7, y: 31 } },
    Block { up: Point { x: 4, y: 28 }, to: Point { x: 7, y: 29 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 11, y: 25 } },
    Block { up: Point { x: 8, y: 26 }, to: Point { x: 11, y: 27 } },
    Block { up: Point { x: 14, y: 24 }, to: Point { x: 15, y: 27 } },
    Block { up: Point { x: 12, y: 24 }, to: Point { x: 13, y: 27 } },
    Block { up: Point { x: 8, y: 28 }, to: Point { x: 9, y: 31 } },
    Block { up: Point { x: 10, y: 28 }, to: Point { x: 11, y: 31 } },
    Block { up: Point { x: 12, y: 30 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 12, y: 28 }, to: Point { x: 15, y: 29 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 17, y: 19 } },
    Block { up: Point { x: 18, y: 16 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 20, y: 16 }, to: Point { x: 23, y: 17 } },
    Block { up: Point { x: 20, y: 18 }, to: Point { x: 23, y: 19 } },
    Block { up: Point { x: 16, y: 22 }, to: Point { x: 19, y: 23 } },
    Block { up: Point { x: 16, y: 20 }, to: Point { x: 19, y: 21 } },
    Block { up: Point { x: 22, y: 20 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 20, y: 20 }, to: Point { x: 21, y: 23 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 25, y: 19 } },
    Block { up: Point { x: 26, y: 16 }, to: Point { x: 27, y: 19 } },
    Block { up: Point { x: 28, y: 16 }, to: Point { x: 31, y: 17 } },
    Block { up: Point { x: 28, y: 18 }, to: Point { x: 31, y: 19 } },
    Block { up: Point { x: 24, y: 22 }, to: Point { x: 27, y: 23 } },
    Block { up: Point { x: 24, y: 20 }, to: Point { x: 27, y: 21 } },
    Block { up: Point { x: 30, y: 20 }, to: Point { x: 31, y: 23 } },
    Block { up: Point { x: 28, y: 20 }, to: Point { x: 29, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 17, y: 27 } },
    Block { up: Point { x: 18, y: 24 }, to: Point { x: 19, y: 27 } },
    Block { up: Point { x: 20, y: 24 }, to: Point { x: 23, y: 25 } },
    Block { up: Point { x: 20, y: 26 }, to: Point { x: 23, y: 27 } },
    Block { up: Point { x: 16, y: 30 }, to: Point { x: 19, y: 31 } },
    Block { up: Point { x: 16, y: 28 }, to: Point { x: 19, y: 29 } },
    Block { up: Point { x: 22, y: 28 }, to: Point { x: 23, y: 31 } },
    Block { up: Point { x: 20, y: 28 }, to: Point { x: 21, y: 31 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 25, y: 27 } },
    Block { up: Point { x: 26, y: 24 }, to: Point { x: 27, y: 27 } },
    Block { up: Point { x: 28, y: 24 }, to: Point { x: 31, y: 25 } },
    Block { up: Point { x: 28, y: 26 }, to: Point { x: 31, y: 27 } },
    Block { up: Point { x: 24, y: 30 }, to: Point { x: 27, y: 31 } },
    Block { up: Point { x: 24, y: 28 }, to: Point { x: 27, y: 29 } },
    Block { up: Point { x: 30, y: 28 }, to: Point { x: 31, y: 31 } },
    Block { up: Point { x: 28, y: 28 }, to: Point { x: 29, y: 31 } },
    Block { up: Point { x: 2, y: 2 }, to: Point { x: 3, y: 5 } },
    Block { up: Point { x: 4, y: 2 }, to: Point { x: 5, y: 5 } },
    Block { up: Point { x: 6, y: 2 }, to: Point { x: 9, y: 3 } },
    Block { up: Point { x: 6, y: 4 }, to: Point { x: 9, y: 5 } },
    Block { up: Point { x: 2, y: 8 }, to: Point { x: 5, y: 9 } },
    Block { up: Point { x: 2, y: 6 }, to: Point { x: 5, y: 7 } },
    Block { up: Point { x: 8, y: 6 }, to: Point { x: 9, y: 9 } },
    Block { up: Point { x: 6, y: 6 }, to: Point { x: 7, y: 9 } },
    Block { up: Point { x: 12, y: 2 }, to: Point { x: 13, y: 5 } },
    Block { up: Point { x: 14, y: 2 }, to: Point { x: 15, y: 5 } },
    Block { up: Point { x: 16, y: 2 }, to: Point { x: 19, y: 3 } },
    Block { up: Point { x: 16, y: 4 }, to: Point { x: 19, y: 5 } },
    Block { up: Point { x: 12, y: 8 }, to: Point { x: 15, y: 9 } },
    Block { up: Point { x: 12, y: 6 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 18, y: 6 }, to: Point { x: 19, y: 9 } },
    Block { up: Point { x: 16, y: 6 }, to: Point { x: 17, y: 9 } },
    Block { up: Point { x: 22, y: 2 }, to: Point { x: 23, y: 5 } },
    Block { up: Point { x: 24, y: 2 }, to: Point { x: 25, y: 5 } },
    Block { up: Point { x: 26, y: 2 }, to: Point { x: 29, y: 3 } },
    Block { up: Point { x: 26, y: 4 }, to: Point { x: 29, y: 5 } },
    Block { up: Point { x: 22, y: 8 }, to: Point { x: 25, y: 9 } },
    Block { up: Point { x: 22, y: 6 }, to: Point { x: 25, y: 7 } },
    Block { up: Point { x: 28, y: 6 }, to: Point { x: 29, y: 9 } },
    Block { up: Point { x: 26, y: 6 }, to: Point { x: 27, y: 9 } },
    Block { up: Point { x: 2, y: 12 }, to: Point { x: 3, y: 15 } },
    Block { up: Point { x: 4, y: 12 }, to: Point { x: 5, y: 15 } },
    Block { up: Point { x: 6, y: 12 }, to: Point { x: 9, y: 13 } },
    Block { up: Point { x: 6, y: 14 }, to: Point { x: 9, y: 15 } },
    Block { up: Point { x: 2, y: 18 }, to: Point { x: 5, y: 19 } },
    Block { up: Point { x: 2, y: 16 }, to: Point { x: 5, y: 17 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 9, y: 19 } },
    Block { up: Point { x: 6, y: 16 }, to: Point { x: 7, y: 19 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 15, y: 13 } },
    Block { up: Point { x: 12, y: 14 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 12 }, to: Point { x: 19, y: 13 } },
    Block { up: Point { x: 16, y: 14 }, to: Point { x: 19, y: 15 } },
    Block { up: Point { x: 12, y: 18 }, to: Point { x: 15, y: 19 } },
    Block { up: Point { x: 12, y: 16 }, to: Point { x: 15, y: 17 } },
    Block { up: Point { x: 16, y: 18 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 19, y: 17 } },
    Block { up: Point { x: 22, y: 12 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 24, y: 12 }, to: Point { x: 25, y: 15 } },
    Block { up: Point { x: 26, y: 12 }, to: Point { x: 29, y: 13 } },
    Block { up: Point { x: 26, y: 14 }, to: Point { x: 29, y: 15 } },
    Block { up: Point { x: 22, y: 18 }, to: Point { x: 25, y: 19 } },
    Block { up: Point { x: 22, y: 16 }, to: Point { x: 25, y: 17 } },
    Block { up: Point { x: 28, y: 16 }, to: Point { x: 29, y: 19 } },
    Block { up: Point { x: 26, y: 16 }, to: Point { x: 27, y: 19 } },
    Block { up: Point { x: 2, y: 22 }, to: Point { x: 3, y: 25 } },
    Block { up: Point { x: 4, y: 22 }, to: Point { x: 5, y: 25 } },
    Block { up: Point { x: 6, y: 22 }, to: Point { x: 9, y: 23 } },
    Block { up: Point { x: 6, y: 24 }, to: Point { x: 9, y: 25 } },
    Block { up: Point { x: 2, y: 28 }, to: Point { x: 5, y: 29 } },
    Block { up: Point { x: 2, y: 26 }, to: Point { x: 5, y: 27 } },
    Block { up: Point { x: 8, y: 26 }, to: Point { x: 9, y: 29 } },
    Block { up: Point { x: 6, y: 26 }, to: Point { x: 7, y: 29 } },
    Block { up: Point { x: 12, y: 22 }, to: Point { x: 13, y: 25 } },
    Block { up: Point { x: 14, y: 22 }, to: Point { x: 15, y: 25 } },
    Block { up: Point { x: 16, y: 22 }, to: Point { x: 19, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 19, y: 25 } },
    Block { up: Point { x: 12, y: 28 }, to: Point { x: 15, y: 29 } },
    Block { up: Point { x: 12, y: 26 }, to: Point { x: 15, y: 27 } },
    Block { up: Point { x: 18, y: 26 }, to: Point { x: 19, y: 29 } },
    Block { up: Point { x: 16, y: 26 }, to: Point { x: 17, y: 29 } },
    Block { up: Point { x: 22, y: 22 }, to: Point { x: 23, y: 25 } },
    Block { up: Point { x: 24, y: 22 }, to: Point { x: 25, y: 25 } },
    Block { up: Point { x: 26, y: 22 }, to: Point { x: 29, y: 23 } },
    Block { up: Point { x: 26, y: 24 }, to: Point { x: 29, y: 25 } },
    Block { up: Point { x: 22, y: 28 }, to: Point { x: 25, y: 29 } },
    Block { up: Point { x: 22, y: 26 }, to: Point { x: 25, y: 27 } },
    Block { up: Point { x: 28, y: 26 }, to: Point { x: 29, y: 29 } },
    Block { up: Point { x: 26, y: 26 }, to: Point { x: 27, y: 29 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 10, y: 8 } },
    Block { up: Point { x: 7, y: 9 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 11, y: 7 }, to: Point { x: 12, y: 10 } },
    Block { up: Point { x: 13, y: 7 }, to: Point { x: 14, y: 10 } },
    Block { up: Point { x: 7, y: 11 }, to: Point { x: 8, y: 14 } },
    Block { up: Point { x: 9, y: 11 }, to: Point { x: 10, y: 14 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 14, y: 12 } },
    Block { up: Point { x: 11, y: 13 }, to: Point { x: 14, y: 14 } },
    Block { up: Point { x: 17, y: 7 }, to: Point { x: 20, y: 8 } },
    Block { up: Point { x: 17, y: 9 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 21, y: 7 }, to: Point { x: 22, y: 10 } },
    Block { up: Point { x: 23, y: 7 }, to: Point { x: 24, y: 10 } },
    Block { up: Point { x: 17, y: 11 }, to: Point { x: 18, y: 14 } },
    Block { up: Point { x: 19, y: 11 }, to: Point { x: 20, y: 14 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 24, y: 12 } },
    Block { up: Point { x: 21, y: 13 }, to: Point { x: 24, y: 14 } },
    Block { up: Point { x: 7, y: 17 }, to: Point { x: 10, y: 18 } },
    Block { up: Point { x: 7, y: 19 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 11, y: 17 }, to: Point { x: 12, y: 20 } },
    Block { up: Point { x: 13, y: 17 }, to: Point { x: 14, y: 20 } },
    Block { up: Point { x: 7, y: 21 }, to: Point { x: 8, y: 24 } },
    Block { up: Point { x: 9, y: 21 }, to: Point { x: 10, y: 24 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 14, y: 22 } },
    Block { up: Point { x: 11, y: 23 }, to: Point { x: 14, y: 24 } },
    Block { up: Point { x: 17, y: 17 }, to: Point { x: 20, y: 18 } },
    Block { up: Point { x: 17, y: 19 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 21, y: 17 }, to: Point { x: 22, y: 20 } },
    Block { up: Point { x: 23, y: 17 }, to: Point { x: 24, y: 20 } },
    Block { up: Point { x: 17, y: 21 }, to: Point { x: 18, y: 24 } },
    Block { up: Point { x: 19, y: 21 }, to: Point { x: 20, y: 24 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 24, y: 22 } },
    Block { up: Point { x: 21, y: 23 }, to: Point { x: 24, y: 24 } },
];
const ELEM_D2_DATA: [Block; 100] = [
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 3, y: 3 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 4, y: 0 }, to: Point { x: 7, y: 3 } },
    Block { up: Point { x: 0, y: 4 }, to: Point { x: 3, y: 7 } },
    Block { up: Point { x: 8, y: 0 }, to: Point { x: 11, y: 3 } },
    Block { up: Point { x: 12, y: 4 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 12, y: 0 }, to: Point { x: 15, y: 3 } },
    Block { up: Point { x: 8, y: 4 }, to: Point { x: 11, y: 7 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 19, y: 3 } },
    Block { up: Point { x: 20, y: 4 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 20, y: 0 }, to: Point { x: 23, y: 3 } },
    Block { up: Point { x: 16, y: 4 }, to: Point { x: 19, y: 7 } },
    Block { up: Point { x: 24, y: 0 }, to: Point { x: 27, y: 3 } },
    Block { up: Point { x: 28, y: 4 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 28, y: 0 }, to: Point { x: 31, y: 3 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 0, y: 8 }, to: Point { x: 3, y: 11 } },
    Block { up: Point { x: 4, y: 12 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 4, y: 8 }, to: Point { x: 7, y: 11 } },
    Block { up: Point { x: 0, y: 12 }, to: Point { x: 3, y: 15 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 11, y: 11 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 12, y: 8 }, to: Point { x: 15, y: 11 } },
    Block { up: Point { x: 8, y: 12 }, to: Point { x: 11, y: 15 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 19, y: 11 } },
    Block { up: Point { x: 20, y: 12 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 20, y: 8 }, to: Point { x: 23, y: 11 } },
    Block { up: Point { x: 16, y: 12 }, to: Point { x: 19, y: 15 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 27, y: 11 } },
    Block { up: Point { x: 28, y: 12 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 28, y: 8 }, to: Point { x: 31, y: 11 } },
    Block { up: Point { x: 24, y: 12 }, to: Point { x: 27, y: 15 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 3, y: 19 } },
    Block { up: Point { x: 4, y: 20 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 4, y: 16 }, to: Point { x: 7, y: 19 } },
    Block { up: Point { x: 0, y: 20 }, to: Point { x: 3, y: 23 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 11, y: 19 } },
    Block { up: Point { x: 12, y: 20 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 12, y: 16 }, to: Point { x: 15, y: 19 } },
    Block { up: Point { x: 8, y: 20 }, to: Point { x: 11, y: 23 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 20, y: 20 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 20, y: 16 }, to: Point { x: 23, y: 19 } },
    Block { up: Point { x: 16, y: 20 }, to: Point { x: 19, y: 23 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 27, y: 19 } },
    Block { up: Point { x: 28, y: 20 }, to: Point { x: 31, y: 23 } },
    Block { up: Point { x: 28, y: 16 }, to: Point { x: 31, y: 19 } },
    Block { up: Point { x: 24, y: 20 }, to: Point { x: 27, y: 23 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 3, y: 27 } },
    Block { up: Point { x: 4, y: 28 }, to: Point { x: 7, y: 31 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 0, y: 28 }, to: Point { x: 3, y: 31 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 11, y: 27 } },
    Block { up: Point { x: 12, y: 28 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 12, y: 24 }, to: Point { x: 15, y: 27 } },
    Block { up: Point { x: 8, y: 28 }, to: Point { x: 11, y: 31 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 19, y: 27 } },
    Block { up: Point { x: 20, y: 28 }, to: Point { x: 23, y: 31 } },
    Block { up: Point { x: 20, y: 24 }, to: Point { x: 23, y: 27 } },
    Block { up: Point { x: 16, y: 28 }, to: Point { x: 19, y: 31 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 27, y: 27 } },
    Block { up: Point { x: 28, y: 28 }, to: Point { x: 31, y: 31 } },
    Block { up: Point { x: 28, y: 24 }, to: Point { x: 31, y: 27 } },
    Block { up: Point { x: 24, y: 28 }, to: Point { x: 27, y: 31 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 11, y: 11 } },
    Block { up: Point { x: 8, y: 4 }, to: Point { x: 11, y: 7 } },
    Block { up: Point { x: 4, y: 8 }, to: Point { x: 7, y: 11 } },
    Block { up: Point { x: 12, y: 4 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 19, y: 11 } },
    Block { up: Point { x: 16, y: 4 }, to: Point { x: 19, y: 7 } },
    Block { up: Point { x: 12, y: 8 }, to: Point { x: 15, y: 11 } },
    Block { up: Point { x: 20, y: 4 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 27, y: 11 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 20, y: 8 }, to: Point { x: 23, y: 11 } },
    Block { up: Point { x: 4, y: 12 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 11, y: 19 } },
    Block { up: Point { x: 8, y: 12 }, to: Point { x: 11, y: 15 } },
    Block { up: Point { x: 4, y: 16 }, to: Point { x: 7, y: 19 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 16, y: 12 }, to: Point { x: 19, y: 15 } },
    Block { up: Point { x: 12, y: 16 }, to: Point { x: 15, y: 19 } },
    Block { up: Point { x: 20, y: 12 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 27, y: 19 } },
    Block { up: Point { x: 24, y: 12 }, to: Point { x: 27, y: 15 } },
    Block { up: Point { x: 20, y: 16 }, to: Point { x: 23, y: 19 } },
    Block { up: Point { x: 4, y: 20 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 11, y: 27 } },
    Block { up: Point { x: 8, y: 20 }, to: Point { x: 11, y: 23 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 12, y: 20 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 19, y: 27 } },
    Block { up: Point { x: 16, y: 20 }, to: Point { x: 19, y: 23 } },
    Block { up: Point { x: 12, y: 24 }, to: Point { x: 15, y: 27 } },
    Block { up: Point { x: 20, y: 20 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 27, y: 27 } },
    Block { up: Point { x: 24, y: 20 }, to: Point { x: 27, y: 23 } },
    Block { up: Point { x: 20, y: 24 }, to: Point { x: 23, y: 27 } },
];
const ELEM_D3_DATA: [Block; 72] = [
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 30 } },
];
const ELEM_D4_DATA: [Block; 60] = [
    Block { up: Point { x: 7, y: 13 }, to: Point { x: 12, y: 18 } },
    Block { up: Point { x: 19, y: 13 }, to: Point { x: 24, y: 18 } },
    Block { up: Point { x: 13, y: 7 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 18, y: 24 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 19, y: 7 }, to: Point { x: 24, y: 12 } },
    Block { up: Point { x: 7, y: 19 }, to: Point { x: 12, y: 24 } },
    Block { up: Point { x: 13, y: 7 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 19, y: 13 }, to: Point { x: 24, y: 18 } },
    Block { up: Point { x: 19, y: 13 }, to: Point { x: 24, y: 18 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 18, y: 24 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 18, y: 24 } },
    Block { up: Point { x: 7, y: 13 }, to: Point { x: 12, y: 18 } },
    Block { up: Point { x: 7, y: 13 }, to: Point { x: 12, y: 18 } },
    Block { up: Point { x: 13, y: 7 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 19, y: 7 }, to: Point { x: 24, y: 12 } },
    Block { up: Point { x: 19, y: 7 }, to: Point { x: 24, y: 12 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 7, y: 19 }, to: Point { x: 12, y: 24 } },
    Block { up: Point { x: 7, y: 19 }, to: Point { x: 12, y: 24 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 13, y: 13 }, to: Point { x: 18, y: 18 } },
    Block { up: Point { x: 13, y: 1 }, to: Point { x: 18, y: 6 } },
    Block { up: Point { x: 13, y: 13 }, to: Point { x: 18, y: 18 } },
    Block { up: Point { x: 25, y: 13 }, to: Point { x: 30, y: 18 } },
    Block { up: Point { x: 13, y: 13 }, to: Point { x: 18, y: 18 } },
    Block { up: Point { x: 13, y: 25 }, to: Point { x: 18, y: 30 } },
    Block { up: Point { x: 13, y: 13 }, to: Point { x: 18, y: 18 } },
    Block { up: Point { x: 1, y: 13 }, to: Point { x: 6, y: 18 } },
    Block { up: Point { x: 13, y: 1 }, to: Point { x: 18, y: 6 } },
    Block { up: Point { x: 13, y: 25 }, to: Point { x: 18, y: 30 } },
    Block { up: Point { x: 1, y: 13 }, to: Point { x: 6, y: 18 } },
    Block { up: Point { x: 25, y: 13 }, to: Point { x: 30, y: 18 } },
    Block { up: Point { x: 7, y: 1 }, to: Point { x: 12, y: 6 } },
    Block { up: Point { x: 19, y: 1 }, to: Point { x: 24, y: 6 } },
    Block { up: Point { x: 7, y: 25 }, to: Point { x: 12, y: 30 } },
    Block { up: Point { x: 19, y: 25 }, to: Point { x: 24, y: 30 } },
    Block { up: Point { x: 1, y: 7 }, to: Point { x: 6, y: 12 } },
    Block { up: Point { x: 1, y: 19 }, to: Point { x: 6, y: 24 } },
    Block { up: Point { x: 25, y: 7 }, to: Point { x: 30, y: 12 } },
    Block { up: Point { x: 25, y: 19 }, to: Point { x: 30, y: 24 } },
    Block { up: Point { x: 7, y: 1 }, to: Point { x: 12, y: 6 } },
    Block { up: Point { x: 1, y: 7 }, to: Point { x: 6, y: 12 } },
    Block { up: Point { x: 19, y: 1 }, to: Point { x: 24, y: 6 } },
    Block { up: Point { x: 25, y: 7 }, to: Point { x: 30, y: 12 } },
    Block { up: Point { x: 25, y: 19 }, to: Point { x: 30, y: 24 } },
    Block { up: Point { x: 19, y: 25 }, to: Point { x: 24, y: 30 } },
    Block { up: Point { x: 1, y: 19 }, to: Point { x: 6, y: 24 } },
    Block { up: Point { x: 7, y: 25 }, to: Point { x: 12, y: 30 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 6, y: 6 } },
    Block { up: Point { x: 25, y: 1 }, to: Point { x: 30, y: 6 } },
    Block { up: Point { x: 25, y: 1 }, to: Point { x: 30, y: 6 } },
    Block { up: Point { x: 25, y: 25 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 25, y: 25 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 1, y: 25 }, to: Point { x: 6, y: 30 } },
    Block { up: Point { x: 1, y: 25 }, to: Point { x: 6, y: 30 } },
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 6, y: 6 } },
];
const ELEM_D5_DATA: [Block; 310] = [
    Block { up: Point { x: 1, y: 1 }, to: Point { x: 10, y: 3 } },
    Block { up: Point { x: 1, y: 4 }, to: Point { x: 3, y: 7 } },
    Block { up: Point { x: 8, y: 4 }, to: Point { x: 10, y: 7 } },
    Block { up: Point { x: 1, y: 8 }, to: Point { x: 10, y: 10 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 11, y: 1 }, to: Point { x: 20, y: 3 } },
    Block { up: Point { x: 11, y: 4 }, to: Point { x: 13, y: 7 } },
    Block { up: Point { x: 18, y: 4 }, to: Point { x: 20, y: 7 } },
    Block { up: Point { x: 11, y: 8 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 14, y: 4 }, to: Point { x: 17, y: 7 } },
    Block { up: Point { x: 21, y: 1 }, to: Point { x: 30, y: 3 } },
    Block { up: Point { x: 21, y: 4 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 28, y: 4 }, to: Point { x: 30, y: 7 } },
    Block { up: Point { x: 21, y: 8 }, to: Point { x: 30, y: 10 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 1, y: 11 }, to: Point { x: 10, y: 13 } },
    Block { up: Point { x: 1, y: 14 }, to: Point { x: 3, y: 17 } },
    Block { up: Point { x: 8, y: 14 }, to: Point { x: 10, y: 17 } },
    Block { up: Point { x: 1, y: 18 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 4, y: 14 }, to: Point { x: 7, y: 17 } },
    Block { up: Point { x: 11, y: 11 }, to: Point { x: 20, y: 13 } },
    Block { up: Point { x: 11, y: 14 }, to: Point { x: 13, y: 17 } },
    Block { up: Point { x: 18, y: 14 }, to: Point { x: 20, y: 17 } },
    Block { up: Point { x: 11, y: 18 }, to: Point { x: 20, y: 20 } },
    Block { up: Point { x: 14, y: 14 }, to: Point { x: 17, y: 17 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 30, y: 13 } },
    Block { up: Point { x: 21, y: 14 }, to: Point { x: 23, y: 17 } },
    Block { up: Point { x: 28, y: 14 }, to: Point { x: 30, y: 17 } },
    Block { up: Point { x: 21, y: 18 }, to: Point { x: 30, y: 20 } },
    Block { up: Point { x: 24, y: 14 }, to: Point { x: 27, y: 17 } },
    Block { up: Point { x: 1, y: 21 }, to: Point { x: 10, y: 23 } },
    Block { up: Point { x: 1, y: 24 }, to: Point { x: 3, y: 27 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 10, y: 27 } },
    Block { up: Point { x: 1, y: 28 }, to: Point { x: 10, y: 30 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 23 } },
    Block { up: Point { x: 11, y: 24 }, to: Point { x: 13, y: 27 } },
    Block { up: Point { x: 18, y: 24 }, to: Point { x: 20, y: 27 } },
    Block { up: Point { x: 11, y: 28 }, to: Point { x: 20, y: 30 } },
    Block { up: Point { x: 14, y: 24 }, to: Point { x: 17, y: 27 } },
    Block { up: Point { x: 21, y: 21 }, to: Point { x: 30, y: 23 } },
    Block { up: Point { x: 21, y: 24 }, to: Point { x: 23, y: 27 } },
    Block { up: Point { x: 28, y: 24 }, to: Point { x: 30, y: 27 } },
    Block { up: Point { x: 21, y: 28 }, to: Point { x: 30, y: 30 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 27, y: 27 } },
    Block { up: Point { x: 6, y: 6 }, to: Point { x: 15, y: 8 } },
    Block { up: Point { x: 6, y: 9 }, to: Point { x: 8, y: 12 } },
    Block { up: Point { x: 13, y: 9 }, to: Point { x: 15, y: 12 } },
    Block { up: Point { x: 6, y: 13 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 9, y: 9 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 16, y: 6 }, to: Point { x: 25, y: 8 } },
    Block { up: Point { x: 16, y: 9 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 23, y: 9 }, to: Point { x: 25, y: 12 } },
    Block { up: Point { x: 16, y: 13 }, to: Point { x: 25, y: 15 } },
    Block { up: Point { x: 19, y: 9 }, to: Point { x: 22, y: 12 } },
    Block { up: Point { x: 6, y: 16 }, to: Point { x: 15, y: 18 } },
    Block { up: Point { x: 6, y: 19 }, to: Point { x: 8, y: 22 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 15, y: 22 } },
    Block { up: Point { x: 6, y: 23 }, to: Point { x: 15, y: 25 } },
    Block { up: Point { x: 9, y: 19 }, to: Point { x: 12, y: 22 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 25, y: 18 } },
    Block { up: Point { x: 16, y: 19 }, to: Point { x: 18, y: 22 } },
    Block { up: Point { x: 23, y: 19 }, to: Point { x: 25, y: 22 } },
    Block { up: Point { x: 16, y: 23 }, to: Point { x: 25, y: 25 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 22, y: 22 } },
    Block { up: Point { x: 6, y: 1 }, to: Point { x: 15, y: 3 } },
    Block { up: Point { x: 6, y: 4 }, to: Point { x: 8, y: 7 } },
    Block { up: Point { x: 13, y: 4 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 6, y: 8 }, to: Point { x: 15, y: 10 } },
    Block { up: Point { x: 9, y: 4 }, to: Point { x: 12, y: 7 } },
    Block { up: Point { x: 16, y: 1 }, to: Point { x: 25, y: 3 } },
    Block { up: Point { x: 16, y: 4 }, to: Point { x: 18, y: 7 } },
    Block { up: Point { x: 23, y: 4 }, to: Point { x: 25, y: 7 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 25, y: 10 } },
    Block { up: Point { x: 19, y: 4 }, to: Point { x: 22, y: 7 } },
    Block { up: Point { x: 1, y: 6 }, to: Point { x: 10, y: 8 } },
    Block { up: Point { x: 1, y: 9 }, to: Point { x: 3, y: 12 } },
    Block { up: Point { x: 8, y: 9 }, to: Point { x: 10, y: 12 } },
    Block { up: Point { x: 1, y: 13 }, to: Point { x: 10, y: 15 } },
    Block { up: Point { x: 4, y: 9 }, to: Point { x: 7, y: 12 } },
    Block { up: Point { x: 11, y: 6 }, to: Point { x: 20, y: 8 } },
    Block { up: Point { x: 11, y: 9 }, to: Point { x: 13, y: 12 } },
    Block { up: Point { x: 18, y: 9 }, to: Point { x: 20, y: 12 } },
    Block { up: Point { x: 11, y: 13 }, to: Point { x: 20, y: 15 } },
    Block { up: Point { x: 14, y: 9 }, to: Point { x: 17, y: 12 } },
    Block { up: Point { x: 21, y: 6 }, to: Point { x: 30, y: 8 } },
    Block { up: Point { x: 21, y: 9 }, to: Point { x: 23, y: 12 } },
    Block { up: Point { x: 28, y: 9 }, to: Point { x: 30, y: 12 } },
    Block { up: Point { x: 21, y: 13 }, to: Point { x: 30, y: 15 } },
    Block { up: Point { x: 24, y: 9 }, to: Point { x: 27, y: 12 } },
    Block { up: Point { x: 6, y: 11 }, to: Point { x: 15, y: 13 } },
    Block { up: Point { x: 6, y: 14 }, to: Point { x: 8, y: 17 } },
    Block { up: Point { x: 13, y: 14 }, to: Point { x: 15, y: 17 } },
    Block { up: Point { x: 6, y: 18 }, to: Point { x: 15, y: 20 } },
    Block { up: Point { x: 9, y: 14 }, to: Point { x: 12, y: 17 } },
    Block { up: Point { x: 16, y: 11 }, to: Point { x: 25, y: 13 } },
    Block { up: Point { x: 16, y: 14 }, to: Point { x: 18, y: 17 } },
    Block { up: Point { x: 23, y: 14 }, to: Point { x: 25, y: 17 } },
    Block { up: Point { x: 16, y: 18 }, to: Point { x: 25, y: 20 } },
    Block { up: Point { x: 19, y: 14 }, to: Point { x: 22, y: 17 } },
    Block { up: Point { x: 1, y: 16 }, to: Point { x: 10, y: 18 } },
    Block { up: Point { x: 1, y: 19 }, to: Point { x: 3, y: 22 } },
    Block { up: Point { x: 8, y: 19 }, to: Point { x: 10, y: 22 } },
    Block { up: Point { x: 1, y: 23 }, to: Point { x: 10, y: 25 } },
    Block { up: Point { x: 4, y: 19 }, to: Point { x: 7, y: 22 } },
    Block { up: Point { x: 11, y: 16 }, to: Point { x: 20, y: 18 } },
    Block { up: Point { x: 11, y: 19 }, to: Point { x: 13, y: 22 } },
    Block { up: Point { x: 18, y: 19 }, to: Point { x: 20, y: 22 } },
    Block { up: Point { x: 11, y: 23 }, to: Point { x: 20, y: 25 } },
    Block { up: Point { x: 14, y: 19 }, to: Point { x: 17, y: 22 } },
    Block { up: Point { x: 21, y: 16 }, to: Point { x: 30, y: 18 } },
    Block { up: Point { x: 21, y: 19 }, to: Point { x: 23, y: 22 } },
    Block { up: Point { x: 28, y: 19 }, to: Point { x: 30, y: 22 } },
    Block { up: Point { x: 21, y: 23 }, to: Point { x: 30, y: 25 } },
    Block { up: Point { x: 24, y: 19 }, to: Point { x: 27, y: 22 } },
    Block { up: Point { x: 6, y: 21 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 6, y: 24 }, to: Point { x: 8, y: 27 } },
    Block { up: Point { x: 13, y: 24 }, to: Point { x: 15, y: 27 } },
    Block { up: Point { x: 6, y: 28 }, to: Point { x: 15, y: 30 } },
    Block { up: Point { x: 9, y: 24 }, to: Point { x: 12, y: 27 } },
    Block { up: Point { x: 16, y: 21 }, to: Point { x: 25, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 18, y: 27 } },
    Block { up: Point { x: 23, y: 24 }, to: Point { x: 25, y: 27 } },
    Block { up: Point { x: 16, y: 28 }, to: Point { x: 25, y: 30 } },
    Block { up: Point { x: 19, y: 24 }, to: Point { x: 22, y: 27 } },
    Block { up: Point { x: 2, y: 2 }, to: Point { x: 14, y: 6 } },
    Block { up: Point { x: 2, y: 7 }, to: Point { x: 6, y: 9 } },
    Block { up: Point { x: 10, y: 7 }, to: Point { x: 14, y: 9 } },
    Block { up: Point { x: 2, y: 10 }, to: Point { x: 14, y: 14 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 9, y: 9 } },
    Block { up: Point { x: 7, y: 2 }, to: Point { x: 19, y: 6 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 11, y: 9 } },
    Block { up: Point { x: 15, y: 7 }, to: Point { x: 19, y: 9 } },
    Block { up: Point { x: 7, y: 10 }, to: Point { x: 19, y: 14 } },
    Block { up: Point { x: 12, y: 7 }, to: Point { x: 14, y: 9 } },
    Block { up: Point { x: 12, y: 2 }, to: Point { x: 24, y: 6 } },
    Block { up: Point { x: 12, y: 7 }, to: Point { x: 16, y: 9 } },
    Block { up: Point { x: 20, y: 7 }, to: Point { x: 24, y: 9 } },
    Block { up: Point { x: 12, y: 10 }, to: Point { x: 24, y: 14 } },
    Block { up: Point { x: 17, y: 7 }, to: Point { x: 19, y: 9 } },
    Block { up: Point { x: 17, y: 2 }, to: Point { x: 29, y: 6 } },
    Block { up: Point { x: 17, y: 7 }, to: Point { x: 21, y: 9 } },
    Block { up: Point { x: 25, y: 7 }, to: Point { x: 29, y: 9 } },
    Block { up: Point { x: 17, y: 10 }, to: Point { x: 29, y: 14 } },
    Block { up: Point { x: 22, y: 7 }, to: Point { x: 24, y: 9 } },
    Block { up: Point { x: 2, y: 7 }, to: Point { x: 14, y: 11 } },
    Block { up: Point { x: 2, y: 12 }, to: Point { x: 6, y: 14 } },
    Block { up: Point { x: 10, y: 12 }, to: Point { x: 14, y: 14 } },
    Block { up: Point { x: 2, y: 15 }, to: Point { x: 14, y: 19 } },
    Block { up: Point { x: 7, y: 12 }, to: Point { x: 9, y: 14 } },
    Block { up: Point { x: 7, y: 7 }, to: Point { x: 19, y: 11 } },
    Block { up: Point { x: 7, y: 12 }, to: Point { x: 11, y: 14 } },
    Block { up: Point { x: 15, y: 12 }, to: Point { x: 19, y: 14 } },
    Block { up: Point { x: 7, y: 15 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 14, y: 14 } },
    Block { up: Point { x: 12, y: 7 }, to: Point { x: 24, y: 11 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 16, y: 14 } },
    Block { up: Point { x: 20, y: 12 }, to: Point { x: 24, y: 14 } },
    Block { up: Point { x: 12, y: 15 }, to: Point { x: 24, y: 19 } },
    Block { up: Point { x: 17, y: 12 }, to: Point { x: 19, y: 14 } },
    Block { up: Point { x: 17, y: 7 }, to: Point { x: 29, y: 11 } },
    Block { up: Point { x: 17, y: 12 }, to: Point { x: 21, y: 14 } },
    Block { up: Point { x: 25, y: 12 }, to: Point { x: 29, y: 14 } },
    Block { up: Point { x: 17, y: 15 }, to: Point { x: 29, y: 19 } },
    Block { up: Point { x: 22, y: 12 }, to: Point { x: 24, y: 14 } },
    Block { up: Point { x: 2, y: 12 }, to: Point { x: 14, y: 16 } },
    Block { up: Point { x: 2, y: 17 }, to: Point { x: 6, y: 19 } },
    Block { up: Point { x: 10, y: 17 }, to: Point { x: 14, y: 19 } },
    Block { up: Point { x: 2, y: 20 }, to: Point { x: 14, y: 24 } },
    Block { up: Point { x: 7, y: 17 }, to: Point { x: 9, y: 19 } },
    Block { up: Point { x: 7, y: 12 }, to: Point { x: 19, y: 16 } },
    Block { up: Point { x: 7, y: 17 }, to: Point { x: 11, y: 19 } },
    Block { up: Point { x: 15, y: 17 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 7, y: 20 }, to: Point { x: 19, y: 24 } },
    Block { up: Point { x: 12, y: 17 }, to: Point { x: 14, y: 19 } },
    Block { up: Point { x: 12, y: 12 }, to: Point { x: 24, y: 16 } },
    Block { up: Point { x: 12, y: 17 }, to: Point { x: 16, y: 19 } },
    Block { up: Point { x: 20, y: 17 }, to: Point { x: 24, y: 19 } },
    Block { up: Point { x: 12, y: 20 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 17, y: 17 }, to: Point { x: 19, y: 19 } },
    Block { up: Point { x: 17, y: 12 }, to: Point { x: 29, y: 16 } },
    Block { up: Point { x: 17, y: 17 }, to: Point { x: 21, y: 19 } },
    Block { up: Point { x: 25, y: 17 }, to: Point { x: 29, y: 19 } },
    Block { up: Point { x: 17, y: 20 }, to: Point { x: 29, y: 24 } },
    Block { up: Point { x: 22, y: 17 }, to: Point { x: 24, y: 19 } },
    Block { up: Point { x: 2, y: 17 }, to: Point { x: 14, y: 21 } },
    Block { up: Point { x: 2, y: 22 }, to: Point { x: 6, y: 24 } },
    Block { up: Point { x: 10, y: 22 }, to: Point { x: 14, y: 24 } },
    Block { up: Point { x: 2, y: 25 }, to: Point { x: 14, y: 29 } },
    Block { up: Point { x: 7, y: 22 }, to: Point { x: 9, y: 24 } },
    Block { up: Point { x: 7, y: 17 }, to: Point { x: 19, y: 21 } },
    Block { up: Point { x: 7, y: 22 }, to: Point { x: 11, y: 24 } },
    Block { up: Point { x: 15, y: 22 }, to: Point { x: 19, y: 24 } },
    Block { up: Point { x: 7, y: 25 }, to: Point { x: 19, y: 29 } },
    Block { up: Point { x: 12, y: 22 }, to: Point { x: 14, y: 24 } },
    Block { up: Point { x: 12, y: 17 }, to: Point { x: 24, y: 21 } },
    Block { up: Point { x: 12, y: 22 }, to: Point { x: 16, y: 24 } },
    Block { up: Point { x: 20, y: 22 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 12, y: 25 }, to: Point { x: 24, y: 29 } },
    Block { up: Point { x: 17, y: 22 }, to: Point { x: 19, y: 24 } },
    Block { up: Point { x: 17, y: 17 }, to: Point { x: 29, y: 21 } },
    Block { up: Point { x: 17, y: 22 }, to: Point { x: 21, y: 24 } },
    Block { up: Point { x: 25, y: 22 }, to: Point { x: 29, y: 24 } },
    Block { up: Point { x: 17, y: 25 }, to: Point { x: 29, y: 29 } },
    Block { up: Point { x: 22, y: 22 }, to: Point { x: 24, y: 24 } },
    Block { up: Point { x: 8, y: 3 }, to: Point { x: 13, y: 4 } },
    Block { up: Point { x: 8, y: 5 }, to: Point { x: 9, y: 6 } },
    Block { up: Point { x: 12, y: 5 }, to: Point { x: 13, y: 6 } },
    Block { up: Point { x: 8, y: 7 }, to: Point { x: 13, y: 8 } },
    Block { up: Point { x: 10, y: 5 }, to: Point { x: 11, y: 6 } },
    Block { up: Point { x: 13, y: 3 }, to: Point { x: 18, y: 4 } },
    Block { up: Point { x: 13, y: 5 }, to: Point { x: 14, y: 6 } },
    Block { up: Point { x: 17, y: 5 }, to: Point { x: 18, y: 6 } },
    Block { up: Point { x: 13, y: 7 }, to: Point { x: 18, y: 8 } },
    Block { up: Point { x: 15, y: 5 }, to: Point { x: 16, y: 6 } },
    Block { up: Point { x: 18, y: 3 }, to: Point { x: 23, y: 4 } },
    Block { up: Point { x: 18, y: 5 }, to: Point { x: 19, y: 6 } },
    Block { up: Point { x: 22, y: 5 }, to: Point { x: 23, y: 6 } },
    Block { up: Point { x: 18, y: 7 }, to: Point { x: 23, y: 8 } },
    Block { up: Point { x: 20, y: 5 }, to: Point { x: 21, y: 6 } },
    Block { up: Point { x: 3, y: 8 }, to: Point { x: 8, y: 9 } },
    Block { up: Point { x: 3, y: 10 }, to: Point { x: 4, y: 11 } },
    Block { up: Point { x: 7, y: 10 }, to: Point { x: 8, y: 11 } },
    Block { up: Point { x: 3, y: 12 }, to: Point { x: 8, y: 13 } },
    Block { up: Point { x: 5, y: 10 }, to: Point { x: 6, y: 11 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 13, y: 9 } },
    Block { up: Point { x: 8, y: 10 }, to: Point { x: 9, y: 11 } },
    Block { up: Point { x: 12, y: 10 }, to: Point { x: 13, y: 11 } },
    Block { up: Point { x: 8, y: 12 }, to: Point { x: 13, y: 13 } },
    Block { up: Point { x: 10, y: 10 }, to: Point { x: 11, y: 11 } },
    Block { up: Point { x: 13, y: 8 }, to: Point { x: 18, y: 9 } },
    Block { up: Point { x: 13, y: 10 }, to: Point { x: 14, y: 11 } },
    Block { up: Point { x: 17, y: 10 }, to: Point { x: 18, y: 11 } },
    Block { up: Point { x: 13, y: 12 }, to: Point { x: 18, y: 13 } },
    Block { up: Point { x: 15, y: 10 }, to: Point { x: 16, y: 11 } },
    Block { up: Point { x: 18, y: 8 }, to: Point { x: 23, y: 9 } },
    Block { up: Point { x: 18, y: 10 }, to: Point { x: 19, y: 11 } },
    Block { up: Point { x: 22, y: 10 }, to: Point { x: 23, y: 11 } },
    Block { up: Point { x: 18, y: 12 }, to: Point { x: 23, y: 13 } },
    Block { up: Point { x: 20, y: 10 }, to: Point { x: 21, y: 11 } },
    Block { up: Point { x: 23, y: 8 }, to: Point { x: 28, y: 9 } },
    Block { up: Point { x: 23, y: 10 }, to: Point { x: 24, y: 11 } },
    Block { up: Point { x: 27, y: 10 }, to: Point { x: 28, y: 11 } },
    Block { up: Point { x: 23, y: 12 }, to: Point { x: 28, y: 13 } },
    Block { up: Point { x: 25, y: 10 }, to: Point { x: 26, y: 11 } },
    Block { up: Point { x: 3, y: 13 }, to: Point { x: 8, y: 14 } },
    Block { up: Point { x: 3, y: 15 }, to: Point { x: 4, y: 16 } },
    Block { up: Point { x: 7, y: 15 }, to: Point { x: 8, y: 16 } },
    Block { up: Point { x: 3, y: 17 }, to: Point { x: 8, y: 18 } },
    Block { up: Point { x: 5, y: 15 }, to: Point { x: 6, y: 16 } },
    Block { up: Point { x: 8, y: 13 }, to: Point { x: 13, y: 14 } },
    Block { up: Point { x: 8, y: 15 }, to: Point { x: 9, y: 16 } },
    Block { up: Point { x: 12, y: 15 }, to: Point { x: 13, y: 16 } },
    Block { up: Point { x: 8, y: 17 }, to: Point { x: 13, y: 18 } },
    Block { up: Point { x: 10, y: 15 }, to: Point { x: 11, y: 16 } },
    Block { up: Point { x: 13, y: 13 }, to: Point { x: 18, y: 14 } },
    Block { up: Point { x: 13, y: 15 }, to: Point { x: 14, y: 16 } },
    Block { up: Point { x: 17, y: 15 }, to: Point { x: 18, y: 16 } },
    Block { up: Point { x: 13, y: 17 }, to: Point { x: 18, y: 18 } },
    Block { up: Point { x: 15, y: 15 }, to: Point { x: 16, y: 16 } },
    Block { up: Point { x: 18, y: 13 }, to: Point { x: 23, y: 14 } },
    Block { up: Point { x: 18, y: 15 }, to: Point { x: 19, y: 16 } },
    Block { up: Point { x: 22, y: 15 }, to: Point { x: 23, y: 16 } },
    Block { up: Point { x: 18, y: 17 }, to: Point { x: 23, y: 18 } },
    Block { up: Point { x: 20, y: 15 }, to: Point { x: 21, y: 16 } },
    Block { up: Point { x: 23, y: 13 }, to: Point { x: 28, y: 14 } },
    Block { up: Point { x: 23, y: 15 }, to: Point { x: 24, y: 16 } },
    Block { up: Point { x: 27, y: 15 }, to: Point { x: 28, y: 16 } },
    Block { up: Point { x: 23, y: 17 }, to: Point { x: 28, y: 18 } },
    Block { up: Point { x: 25, y: 15 }, to: Point { x: 26, y: 16 } },
    Block { up: Point { x: 3, y: 18 }, to: Point { x: 8, y: 19 } },
    Block { up: Point { x: 3, y: 20 }, to: Point { x: 4, y: 21 } },
    Block { up: Point { x: 7, y: 20 }, to: Point { x: 8, y: 21 } },
    Block { up: Point { x: 3, y: 22 }, to: Point { x: 8, y: 23 } },
    Block { up: Point { x: 5, y: 20 }, to: Point { x: 6, y: 21 } },
    Block { up: Point { x: 8, y: 18 }, to: Point { x: 13, y: 19 } },
    Block { up: Point { x: 8, y: 20 }, to: Point { x: 9, y: 21 } },
    Block { up: Point { x: 12, y: 20 }, to: Point { x: 13, y: 21 } },
    Block { up: Point { x: 8, y: 22 }, to: Point { x: 13, y: 23 } },
    Block { up: Point { x: 10, y: 20 }, to: Point { x: 11, y: 21 } },
    Block { up: Point { x: 13, y: 18 }, to: Point { x: 18, y: 19 } },
    Block { up: Point { x: 13, y: 20 }, to: Point { x: 14, y: 21 } },
    Block { up: Point { x: 17, y: 20 }, to: Point { x: 18, y: 21 } },
    Block { up: Point { x: 13, y: 22 }, to: Point { x: 18, y: 23 } },
    Block { up: Point { x: 15, y: 20 }, to: Point { x: 16, y: 21 } },
    Block { up: Point { x: 18, y: 18 }, to: Point { x: 23, y: 19 } },
    Block { up: Point { x: 18, y: 20 }, to: Point { x: 19, y: 21 } },
    Block { up: Point { x: 22, y: 20 }, to: Point { x: 23, y: 21 } },
    Block { up: Point { x: 18, y: 22 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 20, y: 20 }, to: Point { x: 21, y: 21 } },
    Block { up: Point { x: 23, y: 18 }, to: Point { x: 28, y: 19 } },
    Block { up: Point { x: 23, y: 20 }, to: Point { x: 24, y: 21 } },
    Block { up: Point { x: 27, y: 20 }, to: Point { x: 28, y: 21 } },
    Block { up: Point { x: 23, y: 22 }, to: Point { x: 28, y: 23 } },
    Block { up: Point { x: 25, y: 20 }, to: Point { x: 26, y: 21 } },
    Block { up: Point { x: 8, y: 23 }, to: Point { x: 13, y: 24 } },
    Block { up: Point { x: 8, y: 25 }, to: Point { x: 9, y: 26 } },
    Block { up: Point { x: 12, y: 25 }, to: Point { x: 13, y: 26 } },
    Block { up: Point { x: 8, y: 27 }, to: Point { x: 13, y: 28 } },
    Block { up: Point { x: 10, y: 25 }, to: Point { x: 11, y: 26 } },
    Block { up: Point { x: 13, y: 23 }, to: Point { x: 18, y: 24 } },
    Block { up: Point { x: 13, y: 25 }, to: Point { x: 14, y: 26 } },
    Block { up: Point { x: 17, y: 25 }, to: Point { x: 18, y: 26 } },
    Block { up: Point { x: 13, y: 27 }, to: Point { x: 18, y: 28 } },
    Block { up: Point { x: 15, y: 25 }, to: Point { x: 16, y: 26 } },
    Block { up: Point { x: 18, y: 23 }, to: Point { x: 23, y: 24 } },
    Block { up: Point { x: 18, y: 25 }, to: Point { x: 19, y: 26 } },
    Block { up: Point { x: 22, y: 25 }, to: Point { x: 23, y: 26 } },
    Block { up: Point { x: 18, y: 27 }, to: Point { x: 23, y: 28 } },
    Block { up: Point { x: 20, y: 25 }, to: Point { x: 21, y: 26 } },
];
const ELEM_D6_DATA: [Block; 18] = [
    Block { up: Point { x: 3, y: 5 }, to: Point { x: 12, y: 10 } },
    Block { up: Point { x: 5, y: 3 }, to: Point { x: 10, y: 12 } },
    Block { up: Point { x: 11, y: 5 }, to: Point { x: 20, y: 10 } },
    Block { up: Point { x: 13, y: 3 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 19, y: 5 }, to: Point { x: 28, y: 10 } },
    Block { up: Point { x: 21, y: 3 }, to: Point { x: 26, y: 12 } },
    Block { up: Point { x: 3, y: 13 }, to: Point { x: 12, y: 18 } },
    Block { up: Point { x: 5, y: 11 }, to: Point { x: 10, y: 20 } },
    Block { up: Point { x: 11, y: 13 }, to: Point { x: 20, y: 18 } },
    Block { up: Point { x: 13, y: 11 }, to: Point { x: 18, y: 20 } },
    Block { up: Point { x: 19, y: 13 }, to: Point { x: 28, y: 18 } },
    Block { up: Point { x: 21, y: 11 }, to: Point { x: 26, y: 20 } },
    Block { up: Point { x: 3, y: 21 }, to: Point { x: 12, y: 26 } },
    Block { up: Point { x: 5, y: 19 }, to: Point { x: 10, y: 28 } },
    Block { up: Point { x: 11, y: 21 }, to: Point { x: 20, y: 26 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 18, y: 28 } },
    Block { up: Point { x: 19, y: 21 }, to: Point { x: 28, y: 26 } },
    Block { up: Point { x: 21, y: 19 }, to: Point { x: 26, y: 28 } },
];
const ELEM_D7_DATA: [Block; 150] = [
    Block { up: Point { x: 0, y: 4 }, to: Point { x: 3, y: 7 } },
    Block { up: Point { x: 8, y: 4 }, to: Point { x: 11, y: 7 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 4, y: 0 }, to: Point { x: 7, y: 3 } },
    Block { up: Point { x: 4, y: 8 }, to: Point { x: 7, y: 11 } },
    Block { up: Point { x: 4, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 5, y: 4 }, to: Point { x: 8, y: 7 } },
    Block { up: Point { x: 13, y: 4 }, to: Point { x: 16, y: 7 } },
    Block { up: Point { x: 9, y: 4 }, to: Point { x: 12, y: 7 } },
    Block { up: Point { x: 9, y: 0 }, to: Point { x: 12, y: 3 } },
    Block { up: Point { x: 9, y: 8 }, to: Point { x: 12, y: 11 } },
    Block { up: Point { x: 9, y: 4 }, to: Point { x: 12, y: 7 } },
    Block { up: Point { x: 10, y: 4 }, to: Point { x: 13, y: 7 } },
    Block { up: Point { x: 18, y: 4 }, to: Point { x: 21, y: 7 } },
    Block { up: Point { x: 14, y: 4 }, to: Point { x: 17, y: 7 } },
    Block { up: Point { x: 14, y: 0 }, to: Point { x: 17, y: 3 } },
    Block { up: Point { x: 14, y: 8 }, to: Point { x: 17, y: 11 } },
    Block { up: Point { x: 14, y: 4 }, to: Point { x: 17, y: 7 } },
    Block { up: Point { x: 15, y: 4 }, to: Point { x: 18, y: 7 } },
    Block { up: Point { x: 23, y: 4 }, to: Point { x: 26, y: 7 } },
    Block { up: Point { x: 19, y: 4 }, to: Point { x: 22, y: 7 } },
    Block { up: Point { x: 19, y: 0 }, to: Point { x: 22, y: 3 } },
    Block { up: Point { x: 19, y: 8 }, to: Point { x: 22, y: 11 } },
    Block { up: Point { x: 19, y: 4 }, to: Point { x: 22, y: 7 } },
    Block { up: Point { x: 20, y: 4 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 28, y: 4 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 24, y: 0 }, to: Point { x: 27, y: 3 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 27, y: 11 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 27, y: 7 } },
    Block { up: Point { x: 0, y: 9 }, to: Point { x: 3, y: 12 } },
    Block { up: Point { x: 8, y: 9 }, to: Point { x: 11, y: 12 } },
    Block { up: Point { x: 4, y: 9 }, to: Point { x: 7, y: 12 } },
    Block { up: Point { x: 4, y: 5 }, to: Point { x: 7, y: 8 } },
    Block { up: Point { x: 4, y: 13 }, to: Point { x: 7, y: 16 } },
    Block { up: Point { x: 4, y: 9 }, to: Point { x: 7, y: 12 } },
    Block { up: Point { x: 5, y: 9 }, to: Point { x: 8, y: 12 } },
    Block { up: Point { x: 13, y: 9 }, to: Point { x: 16, y: 12 } },
    Block { up: Point { x: 9, y: 9 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 9, y: 5 }, to: Point { x: 12, y: 8 } },
    Block { up: Point { x: 9, y: 13 }, to: Point { x: 12, y: 16 } },
    Block { up: Point { x: 9, y: 9 }, to: Point { x: 12, y: 12 } },
    Block { up: Point { x: 10, y: 9 }, to: Point { x: 13, y: 12 } },
    Block { up: Point { x: 18, y: 9 }, to: Point { x: 21, y: 12 } },
    Block { up: Point { x: 14, y: 9 }, to: Point { x: 17, y: 12 } },
    Block { up: Point { x: 14, y: 5 }, to: Point { x: 17, y: 8 } },
    Block { up: Point { x: 14, y: 13 }, to: Point { x: 17, y: 16 } },
    Block { up: Point { x: 14, y: 9 }, to: Point { x: 17, y: 12 } },
    Block { up: Point { x: 15, y: 9 }, to: Point { x: 18, y: 12 } },
    Block { up: Point { x: 23, y: 9 }, to: Point { x: 26, y: 12 } },
    Block { up: Point { x: 19, y: 9 }, to: Point { x: 22, y: 12 } },
    Block { up: Point { x: 19, y: 5 }, to: Point { x: 22, y: 8 } },
    Block { up: Point { x: 19, y: 13 }, to: Point { x: 22, y: 16 } },
    Block { up: Point { x: 19, y: 9 }, to: Point { x: 22, y: 12 } },
    Block { up: Point { x: 20, y: 9 }, to: Point { x: 23, y: 12 } },
    Block { up: Point { x: 28, y: 9 }, to: Point { x: 31, y: 12 } },
    Block { up: Point { x: 24, y: 9 }, to: Point { x: 27, y: 12 } },
    Block { up: Point { x: 24, y: 5 }, to: Point { x: 27, y: 8 } },
    Block { up: Point { x: 24, y: 13 }, to: Point { x: 27, y: 16 } },
    Block { up: Point { x: 24, y: 9 }, to: Point { x: 27, y: 12 } },
    Block { up: Point { x: 0, y: 14 }, to: Point { x: 3, y: 17 } },
    Block { up: Point { x: 8, y: 14 }, to: Point { x: 11, y: 17 } },
    Block { up: Point { x: 4, y: 14 }, to: Point { x: 7, y: 17 } },
    Block { up: Point { x: 4, y: 10 }, to: Point { x: 7, y: 13 } },
    Block { up: Point { x: 4, y: 18 }, to: Point { x: 7, y: 21 } },
    Block { up: Point { x: 4, y: 14 }, to: Point { x: 7, y: 17 } },
    Block { up: Point { x: 5, y: 14 }, to: Point { x: 8, y: 17 } },
    Block { up: Point { x: 13, y: 14 }, to: Point { x: 16, y: 17 } },
    Block { up: Point { x: 9, y: 14 }, to: Point { x: 12, y: 17 } },
    Block { up: Point { x: 9, y: 10 }, to: Point { x: 12, y: 13 } },
    Block { up: Point { x: 9, y: 18 }, to: Point { x: 12, y: 21 } },
    Block { up: Point { x: 9, y: 14 }, to: Point { x: 12, y: 17 } },
    Block { up: Point { x: 10, y: 14 }, to: Point { x: 13, y: 17 } },
    Block { up: Point { x: 18, y: 14 }, to: Point { x: 21, y: 17 } },
    Block { up: Point { x: 14, y: 14 }, to: Point { x: 17, y: 17 } },
    Block { up: Point { x: 14, y: 10 }, to: Point { x: 17, y: 13 } },
    Block { up: Point { x: 14, y: 18 }, to: Point { x: 17, y: 21 } },
    Block { up: Point { x: 14, y: 14 }, to: Point { x: 17, y: 17 } },
    Block { up: Point { x: 15, y: 14 }, to: Point { x: 18, y: 17 } },
    Block { up: Point { x: 23, y: 14 }, to: Point { x: 26, y: 17 } },
    Block { up: Point { x: 19, y: 14 }, to: Point { x: 22, y: 17 } },
    Block { up: Point { x: 19, y: 10 }, to: Point { x: 22, y: 13 } },
    Block { up: Point { x: 19, y: 18 }, to: Point { x: 22, y: 21 } },
    Block { up: Point { x: 19, y: 14 }, to: Point { x: 22, y: 17 } },
    Block { up: Point { x: 20, y: 14 }, to: Point { x: 23, y: 17 } },
    Block { up: Point { x: 28, y: 14 }, to: Point { x: 31, y: 17 } },
    Block { up: Point { x: 24, y: 14 }, to: Point { x: 27, y: 17 } },
    Block { up: Point { x: 24, y: 10 }, to: Point { x: 27, y: 13 } },
    Block { up: Point { x: 24, y: 18 }, to: Point { x: 27, y: 21 } },
    Block { up: Point { x: 24, y: 14 }, to: Point { x: 27, y: 17 } },
    Block { up: Point { x: 0, y: 19 }, to: Point { x: 3, y: 22 } },
    Block { up: Point { x: 8, y: 19 }, to: Point { x: 11, y: 22 } },
    Block { up: Point { x: 4, y: 19 }, to: Point { x: 7, y: 22 } },
    Block { up: Point { x: 4, y: 15 }, to: Point { x: 7, y: 18 } },
    Block { up: Point { x: 4, y: 23 }, to: Point { x: 7, y: 26 } },
    Block { up: Point { x: 4, y: 19 }, to: Point { x: 7, y: 22 } },
    Block { up: Point { x: 5, y: 19 }, to: Point { x: 8, y: 22 } },
    Block { up: Point { x: 13, y: 19 }, to: Point { x: 16, y: 22 } },
    Block { up: Point { x: 9, y: 19 }, to: Point { x: 12, y: 22 } },
    Block { up: Point { x: 9, y: 15 }, to: Point { x: 12, y: 18 } },
    Block { up: Point { x: 9, y: 23 }, to: Point { x: 12, y: 26 } },
    Block { up: Point { x: 9, y: 19 }, to: Point { x: 12, y: 22 } },
    Block { up: Point { x: 10, y: 19 }, to: Point { x: 13, y: 22 } },
    Block { up: Point { x: 18, y: 19 }, to: Point { x: 21, y: 22 } },
    Block { up: Point { x: 14, y: 19 }, to: Point { x: 17, y: 22 } },
    Block { up: Point { x: 14, y: 15 }, to: Point { x: 17, y: 18 } },
    Block { up: Point { x: 14, y: 23 }, to: Point { x: 17, y: 26 } },
    Block { up: Point { x: 14, y: 19 }, to: Point { x: 17, y: 22 } },
    Block { up: Point { x: 15, y: 19 }, to: Point { x: 18, y: 22 } },
    Block { up: Point { x: 23, y: 19 }, to: Point { x: 26, y: 22 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 22, y: 22 } },
    Block { up: Point { x: 19, y: 15 }, to: Point { x: 22, y: 18 } },
    Block { up: Point { x: 19, y: 23 }, to: Point { x: 22, y: 26 } },
    Block { up: Point { x: 19, y: 19 }, to: Point { x: 22, y: 22 } },
    Block { up: Point { x: 20, y: 19 }, to: Point { x: 23, y: 22 } },
    Block { up: Point { x: 28, y: 19 }, to: Point { x: 31, y: 22 } },
    Block { up: Point { x: 24, y: 19 }, to: Point { x: 27, y: 22 } },
    Block { up: Point { x: 24, y: 15 }, to: Point { x: 27, y: 18 } },
    Block { up: Point { x: 24, y: 23 }, to: Point { x: 27, y: 26 } },
    Block { up: Point { x: 24, y: 19 }, to: Point { x: 27, y: 22 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 3, y: 27 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 11, y: 27 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 4, y: 20 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 4, y: 28 }, to: Point { x: 7, y: 31 } },
    Block { up: Point { x: 4, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 5, y: 24 }, to: Point { x: 8, y: 27 } },
    Block { up: Point { x: 13, y: 24 }, to: Point { x: 16, y: 27 } },
    Block { up: Point { x: 9, y: 24 }, to: Point { x: 12, y: 27 } },
    Block { up: Point { x: 9, y: 20 }, to: Point { x: 12, y: 23 } },
    Block { up: Point { x: 9, y: 28 }, to: Point { x: 12, y: 31 } },
    Block { up: Point { x: 9, y: 24 }, to: Point { x: 12, y: 27 } },
    Block { up: Point { x: 10, y: 24 }, to: Point { x: 13, y: 27 } },
    Block { up: Point { x: 18, y: 24 }, to: Point { x: 21, y: 27 } },
    Block { up: Point { x: 14, y: 24 }, to: Point { x: 17, y: 27 } },
    Block { up: Point { x: 14, y: 20 }, to: Point { x: 17, y: 23 } },
    Block { up: Point { x: 14, y: 28 }, to: Point { x: 17, y: 31 } },
    Block { up: Point { x: 14, y: 24 }, to: Point { x: 17, y: 27 } },
    Block { up: Point { x: 15, y: 24 }, to: Point { x: 18, y: 27 } },
    Block { up: Point { x: 23, y: 24 }, to: Point { x: 26, y: 27 } },
    Block { up: Point { x: 19, y: 24 }, to: Point { x: 22, y: 27 } },
    Block { up: Point { x: 19, y: 20 }, to: Point { x: 22, y: 23 } },
    Block { up: Point { x: 19, y: 28 }, to: Point { x: 22, y: 31 } },
    Block { up: Point { x: 19, y: 24 }, to: Point { x: 22, y: 27 } },
    Block { up: Point { x: 20, y: 24 }, to: Point { x: 23, y: 27 } },
    Block { up: Point { x: 28, y: 24 }, to: Point { x: 31, y: 27 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 27, y: 27 } },
    Block { up: Point { x: 24, y: 20 }, to: Point { x: 27, y: 23 } },
    Block { up: Point { x: 24, y: 28 }, to: Point { x: 27, y: 31 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 27, y: 27 } },
];
const ELEM_D8_DATA: [Block; 40] = [
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 7, y: 3 } },
    Block { up: Point { x: 0, y: 4 }, to: Point { x: 7, y: 7 } },
    Block { up: Point { x: 8, y: 0 }, to: Point { x: 11, y: 7 } },
    Block { up: Point { x: 12, y: 0 }, to: Point { x: 15, y: 7 } },
    Block { up: Point { x: 0, y: 8 }, to: Point { x: 3, y: 15 } },
    Block { up: Point { x: 4, y: 8 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 8, y: 8 }, to: Point { x: 15, y: 11 } },
    Block { up: Point { x: 8, y: 12 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 19, y: 7 } },
    Block { up: Point { x: 20, y: 0 }, to: Point { x: 23, y: 7 } },
    Block { up: Point { x: 24, y: 0 }, to: Point { x: 31, y: 3 } },
    Block { up: Point { x: 24, y: 4 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 23, y: 11 } },
    Block { up: Point { x: 16, y: 12 }, to: Point { x: 23, y: 15 } },
    Block { up: Point { x: 24, y: 8 }, to: Point { x: 27, y: 15 } },
    Block { up: Point { x: 28, y: 8 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 3, y: 23 } },
    Block { up: Point { x: 4, y: 16 }, to: Point { x: 7, y: 23 } },
    Block { up: Point { x: 8, y: 16 }, to: Point { x: 15, y: 19 } },
    Block { up: Point { x: 8, y: 20 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 7, y: 27 } },
    Block { up: Point { x: 0, y: 28 }, to: Point { x: 7, y: 31 } },
    Block { up: Point { x: 8, y: 24 }, to: Point { x: 11, y: 31 } },
    Block { up: Point { x: 12, y: 24 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 23, y: 19 } },
    Block { up: Point { x: 16, y: 20 }, to: Point { x: 23, y: 23 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 27, y: 23 } },
    Block { up: Point { x: 28, y: 16 }, to: Point { x: 31, y: 23 } },
    Block { up: Point { x: 16, y: 24 }, to: Point { x: 19, y: 31 } },
    Block { up: Point { x: 20, y: 24 }, to: Point { x: 23, y: 31 } },
    Block { up: Point { x: 24, y: 24 }, to: Point { x: 31, y: 27 } },
    Block { up: Point { x: 24, y: 28 }, to: Point { x: 31, y: 31 } },
    Block { up: Point { x: 0, y: 0 }, to: Point { x: 7, y: 15 } },
    Block { up: Point { x: 8, y: 0 }, to: Point { x: 15, y: 15 } },
    Block { up: Point { x: 16, y: 0 }, to: Point { x: 31, y: 7 } },
    Block { up: Point { x: 16, y: 8 }, to: Point { x: 31, y: 15 } },
    Block { up: Point { x: 0, y: 16 }, to: Point { x: 15, y: 23 } },
    Block { up: Point { x: 0, y: 24 }, to: Point { x: 15, y: 31 } },
    Block { up: Point { x: 16, y: 16 }, to: Point { x: 23, y: 31 } },
    Block { up: Point { x: 24, y: 16 }, to: Point { x: 31, y: 31 } },
];


static ELEMENTS: [ElemCat; ELEMENT_COUNT] = [
    ElemCat { av_elem: true,  left_count: 1, block_count: 1, elem_count: 20, blocks: &ELEM_A1_DATA },
    ElemCat { av_elem: true,  left_count: 1, block_count: 1, elem_count: 12, blocks: &ELEM_A2_DATA },
    ElemCat { av_elem: false, left_count: 1, block_count: 2, elem_count: 116, blocks: &ELEM_D1_DATA },
    ElemCat { av_elem: false, left_count: 2, block_count: 4, elem_count: 25, blocks: &ELEM_D2_DATA },
    ElemCat { av_elem: false, left_count: 1, block_count: 2, elem_count: 36, blocks: &ELEM_D3_DATA },
    ElemCat { av_elem: false, left_count: 1, block_count: 2, elem_count: 30, blocks: &ELEM_D4_DATA },
    ElemCat { av_elem: false, left_count: 4, block_count: 5, elem_count: 62, blocks: &ELEM_D5_DATA },
    ElemCat { av_elem: false, left_count: 1, block_count: 2, elem_count: 9, blocks: &ELEM_D6_DATA },
    ElemCat { av_elem: false, left_count: 2, block_count: 3, elem_count: 50, blocks: &ELEM_D7_DATA },
    ElemCat { av_elem: false, left_count: 1, block_count: 2, elem_count: 20, blocks: &ELEM_D8_DATA },
];

// ------------------------------------------------ signature lookup half

const HOUGH_MAX_OFFSET: usize = 90;
const MAX_FRAMERATE: usize = 60;

const DIR_PREV: i32 = 0;
const DIR_NEXT: i32 = 1;
const DIR_PREV_END: i32 = 2;
const DIR_NEXT_END: i32 = 3;

const STATUS_NULL: i32 = 0;
const STATUS_END_REACHED: i32 = 1;
const STATUS_BEGIN_REACHED: i32 = 2;

/// `MatchingInfo` (linked list replaced by `Vec`; `first`/`second` index the
/// fine signature lists of the two streams).
#[derive(Clone, Copy, Default)]
pub struct MatchingInfo {
    pub meandist: f64,
    pub framerateratio: f64,
    pub score: i32,
    pub offset: i32,
    pub matchframes: i32,
    pub whole: i32,
    pub first: usize,
    pub second: usize,
}

/// `intersection_word()`.
fn intersection_word(first: &[u8; 31], second: &[u8; 31]) -> u32 {
    let mut val = 0u32;
    let mut i = 0usize;
    while i < 28 {
        let v = (u32::from(first[i] & second[i]) << 24)
            | (u32::from(first[i + 1] & second[i + 1]) << 16)
            | (u32::from(first[i + 2] & second[i + 2]) << 8)
            | u32::from(first[i + 3] & second[i + 3]);
        val += v.count_ones();
        i += 4;
    }
    let v = (u32::from(first[28] & second[28]) << 16)
        | (u32::from(first[29] & second[29]) << 8)
        | u32::from(first[30] & second[30]);
    val += v.count_ones();
    val
}

/// `union_word()`.
fn union_word(first: &[u8; 31], second: &[u8; 31]) -> u32 {
    let mut val = 0u32;
    let mut i = 0usize;
    while i < 28 {
        let v = (u32::from(first[i] | second[i]) << 24)
            | (u32::from(first[i + 1] | second[i + 1]) << 16)
            | (u32::from(first[i + 2] | second[i + 2]) << 8)
            | u32::from(first[i + 3] | second[i + 3]);
        val += v.count_ones();
        i += 4;
    }
    let v = (u32::from(first[28] | second[28]) << 16)
        | (u32::from(first[29] | second[29]) << 8)
        | u32::from(first[30] | second[30]);
    val += v.count_ones();
    val
}

impl SignatureFilter {
    /// `get_l1dist()`.
    fn get_l1dist(&self, first: &[u8; 76], second: &[u8; 76]) -> u32 {
        let mut dist = 0u32;
        for i in 0..SIGELEM_SIZE / 5 {
            if first[i] != second[i] {
                let f = u32::from(first[i]);
                let s = u32::from(second[i]);
                if f > s {
                    let idx = 243 * 242 / 2 - (243 - s) * (242 - s) / 2 + f - s - 1;
                    dist += u32::from(self.l1distlut[idx as usize]);
                } else {
                    let idx = 243 * 242 / 2 - (243 - f) * (242 - f) / 2 + s - f - 1;
                    dist += u32::from(self.l1distlut[idx as usize]);
                }
            }
        }
        dist
    }
}

/// `get_jaccarddist()`: 1 when the pair is a good candidate.
fn get_jaccarddist(
    first: &CoarseSignature,
    second: &CoarseSignature,
    thworddist: i32,
    thcomposdist: i32,
) -> bool {
    let mut composdist = 0i32;
    let mut cwthcount = 0i32;
    for i in 0..5 {
        let mut jaccarddist = (1 << 16) * intersection_word(&first.data[i], &second.data[i]) as i32;
        if jaccarddist > 0 {
            jaccarddist /= union_word(&first.data[i], &second.data[i]) as i32;
        }
        jaccarddist = (1 << 16) - jaccarddist;
        if jaccarddist >= thworddist {
            cwthcount += 1;
            if cwthcount > 2 {
                return false;
            }
        }
        composdist += jaccarddist;
        if composdist > thcomposdist {
            return false;
        }
    }
    true
}

/// `find_next_coarsecandidate()`.
fn find_next_coarsecandidate(
    first_list: &[CoarseSignature],
    second_list: &[CoarseSignature],
    first: &mut usize,
    second: &mut usize,
    second_start: usize,
    start: bool,
    thworddist: i32,
    thcomposdist: i32,
) -> bool {
    if !start {
        if *second + 1 < second_list.len() {
            *second += 1;
        } else if *first + 1 < first_list.len() {
            *second = second_start;
            *first += 1;
        } else {
            return false;
        }
    }
    loop {
        if get_jaccarddist(
            &first_list[*first],
            &second_list[*second],
            thworddist,
            thcomposdist,
        ) {
            return true;
        }
        if *second + 1 < second_list.len() {
            *second += 1;
        } else if *first + 1 < first_list.len() {
            *second = second_start;
            *first += 1;
        } else {
            return false;
        }
    }
}

/// One hough-space cell.
#[derive(Clone, Copy)]
struct HSpaceElem {
    dist: i32,
    score: usize,
    a: usize,
    b: usize,
}

/// `iterate_frame()` over index-based lists.
fn iterate_frame(
    frr: f64,
    a: &mut usize,
    b: &mut usize,
    fcount: i32,
    bcount: &mut i32,
    dir: i32,
    alen: usize,
    blen: usize,
) -> i32 {
    // between 1 and 2, because frr is between 1 and 2
    let step = (0.5 + f64::from(fcount) * frr) as i32 - (0.5 + f64::from(fcount - 1) * frr) as i32;
    if dir == DIR_NEXT {
        if frr >= 1.0 {
            if *a + 1 < alen {
                *a += 1;
            } else {
                return DIR_NEXT_END;
            }
            if step == 1 {
                if *b + 1 < blen {
                    *b += 1;
                    *bcount += 1;
                } else {
                    return DIR_NEXT_END;
                }
            } else if *b + 2 < blen {
                *b += 2;
                *bcount += 1;
            } else {
                return DIR_NEXT_END;
            }
        } else {
            if *b + 1 < blen {
                *b += 1;
                *bcount += 1;
            } else {
                return DIR_NEXT_END;
            }
            if step == 1 {
                if *a + 1 < alen {
                    *a += 1;
                } else {
                    return DIR_NEXT_END;
                }
            } else if *a + 2 < alen {
                *a += 2;
            } else {
                return DIR_NEXT_END;
            }
        }
        DIR_NEXT
    } else if frr >= 1.0 {
        if *a > 0 {
            *a -= 1;
        } else {
            return DIR_PREV_END;
        }
        if step == 1 {
            if *b > 0 {
                *b -= 1;
                *bcount += 1;
            } else {
                return DIR_PREV_END;
            }
        } else if *b > 1 {
            *b -= 2;
            *bcount += 1;
        } else {
            return DIR_PREV_END;
        }
        DIR_PREV
    } else {
        if *b > 0 {
            *b -= 1;
            *bcount += 1;
        } else {
            return DIR_PREV_END;
        }
        if step == 1 {
            if *a > 0 {
                *a -= 1;
            } else {
                return DIR_PREV_END;
            }
        } else if *a > 1 {
            *a -= 2;
        } else {
            return DIR_PREV_END;
        }
        DIR_PREV
    }
}

impl SignatureFilter {
    /// `get_matching_parameters()`: L1 distances + Hough transform.
    fn get_matching_parameters(
        &self,
        first_start: usize,
        second: &StreamContext,
        second_start: usize,
    ) -> Vec<MatchingInfo> {
        #[derive(Clone)]
        struct Pair {
            size: usize,
            dist: i32,
            a: usize,
            b_pos: Vec<usize>,
            b: Vec<usize>,
        }
        let mut pairs: Vec<Pair> = vec![
            Pair {
                size: 0,
                dist: 99999,
                a: 0,
                b_pos: Vec::new(),
                b: Vec::new(),
            };
            COARSE_SIZE
        ];
        let mut hspace = vec![vec![HSpaceElem { dist: 99999, score: 0, a: 0, b: 0 }; 2 * HOUGH_MAX_OFFSET + 1]; MAX_FRAMERATE];

        let first = &self.sc.finesiglist;
        let second_list = &second.finesiglist;

        // l1 distances
        let mut i = 0usize;
        let mut f = first_start;
        while i < COARSE_SIZE && f + 1 < first.len() {
            pairs[i].size = 0;
            pairs[i].dist = 99999;
            pairs[i].a = f;
            let mut j = 0usize;
            let mut s = second_start;
            while j < COARSE_SIZE && s + 1 < second_list.len() {
                let l1dist = self.get_l1dist(&first[f].framesig, &second_list[s].framesig);
                if l1dist < self.thl1 as u32 {
                    if l1dist < pairs[i].dist as u32 {
                        pairs[i].size = 1;
                        pairs[i].dist = l1dist as i32;
                        pairs[i].b_pos.clear();
                        pairs[i].b.clear();
                        pairs[i].b_pos.push(j);
                        pairs[i].b.push(s);
                    } else if l1dist == pairs[i].dist as u32 {
                        pairs[i].b.push(s);
                        pairs[i].b_pos.push(j);
                        pairs[i].size += 1;
                    }
                }
                j += 1;
                s += 1;
            }
            i += 1;
            f += 1;
        }
        // last incomplete coarsesignature
        if f + 1 >= first.len() {
            for k in i..COARSE_SIZE {
                pairs[k].size = 0;
                pairs[k].dist = 99999;
            }
        }

        // hough transformation
        let mut hmax = 0usize;
        for i in 0..COARSE_SIZE {
            for j in 0..pairs[i].size {
                for k in i + 1..COARSE_SIZE {
                    for l in 0..pairs[k].size {
                        if pairs[i].b[j] != pairs[k].b[l] {
                            // linear regression (size_t division in C)
                            let num = (pairs[k].b_pos[l] as i64 - pairs[i].b_pos[j] as i64) as u64;
                            let m = (num / (k - i) as u64) as f64;
                            let framerate = (m * 30.0 + 0.5) as i32;
                            if framerate > 0 && framerate <= MAX_FRAMERATE as i32 {
                                let offset = pairs[i].b_pos[j] as i32 - (m * i as f64 + 0.5) as i32;
                                if offset > -(HOUGH_MAX_OFFSET as i32)
                                    && offset < HOUGH_MAX_OFFSET as i32
                                {
                                    let hi = framerate as usize - 1;
                                    let oi = (offset + HOUGH_MAX_OFFSET as i32) as usize;
                                    if pairs[i].dist < pairs[k].dist {
                                        if pairs[i].dist < hspace[hi][oi].dist {
                                            hspace[hi][oi].dist = pairs[i].dist;
                                            hspace[hi][oi].a = pairs[i].a;
                                            hspace[hi][oi].b = pairs[i].b[j];
                                        }
                                    } else if pairs[k].dist < hspace[hi][oi].dist {
                                        hspace[hi][oi].dist = pairs[k].dist;
                                        hspace[hi][oi].a = pairs[k].a;
                                        hspace[hi][oi].b = pairs[k].b[l];
                                    }
                                    let score = hspace[hi][oi].score + 1;
                                    if score > hmax {
                                        hmax = score;
                                    }
                                    hspace[hi][oi].score = score;
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut cands = Vec::new();
        if hmax > 0 {
            let hmax = (0.7 * hmax as f64) as usize;
            for i in 0..MAX_FRAMERATE {
                for j in 0..HOUGH_MAX_OFFSET {
                    if hmax < hspace[i][j].score {
                        cands.push(MatchingInfo {
                            framerateratio: (i as f64 + 1.0) / 30.0,
                            score: hspace[i][j].score as i32,
                            offset: j as i32 - 90,
                            first: hspace[i][j].a,
                            second: hspace[i][j].b,
                            meandist: 0.0,
                            matchframes: 0,
                            whole: 0,
                        });
                    }
                }
            }
        }
        cands
    }

    /// `evaluate_parameters()`.
    #[allow(unused_assignments)]
    fn evaluate_parameters(
        &self,
        second: &StreamContext,
        infos: &[MatchingInfo],
        mut bestmatch: MatchingInfo,
        mode: i32,
    ) -> MatchingInfo {
        let mut distsum = 0u32;
        let mut bcount = 1i32;
        let mut dir = DIR_NEXT;
        let mut fcount = 0i32;
        let mut goodfcount = 0i32;
        let mut gooda = 0i32;
        let mut goodb = 0i32;
        let mut minmeandist = bestmatch.meandist;
        let mut tolerancecount = 0i32;
        let mut status = STATUS_NULL;

        let alen = self.sc.finesiglist.len();
        let blen = second.finesiglist.len();
        for info in infos {
            let mut a = info.first;
            let mut b = info.second;
            // C leaves aprev/bprev uninitialized before the first good frame
            // (UB); the port seeds them with the candidate start.
            let mut aprev = a;
            let mut bprev = b;
            loop {
                let dist = self.get_l1dist(
                    &self.sc.finesiglist[a].framesig,
                    &second.finesiglist[b].framesig,
                );
                if dist > self.thl1 as u32 {
                    if self.sc.finesiglist[a].confidence >= 1
                        || second.finesiglist[b].confidence >= 1
                    {
                        // bad frame (because high different information)
                        tolerancecount += 1;
                    }
                    if tolerancecount > 2 {
                        if dir == DIR_NEXT {
                            // turn around
                            a = info.first;
                            b = info.second;
                            dir = DIR_PREV;
                        } else {
                            a = aprev;
                            b = bprev;
                            break;
                        }
                    }
                } else {
                    // good frame
                    distsum += dist;
                    goodfcount += 1;
                    tolerancecount = 0;
                    aprev = a;
                    bprev = b;
                    if self.sc.finesiglist[a].confidence < 1 {
                        gooda += 1;
                    }
                    if second.finesiglist[b].confidence < 1 {
                        goodb += 1;
                    }
                }
                fcount += 1;
                dir = iterate_frame(
                    info.framerateratio,
                    &mut a,
                    &mut b,
                    fcount,
                    &mut bcount,
                    dir,
                    alen,
                    blen,
                );
                if dir == DIR_NEXT_END {
                    status = STATUS_END_REACHED;
                    a = info.first;
                    b = info.second;
                    dir = iterate_frame(
                        info.framerateratio,
                        &mut a,
                        &mut b,
                        fcount,
                        &mut bcount,
                        DIR_PREV,
                        alen,
                        blen,
                    );
                }
                if dir == DIR_PREV_END {
                    status |= STATUS_BEGIN_REACHED;
                    break;
                }
                if self.thdi != 0 && bcount >= self.thdi {
                    break; // enough frames found
                }
            }

            if bcount < self.thdi {
                continue; // matching sequence is too short
            }
            if f64::from(goodfcount) / f64::from(fcount) < self.thit {
                continue;
            }
            if f64::from(goodfcount) * 0.5 <= f64::from(gooda.max(goodb)) {
                continue;
            }

            let meandist = f64::from(distsum) / f64::from(goodfcount);

            if meandist < minmeandist
                || status == (STATUS_END_REACHED | STATUS_BEGIN_REACHED)
                || mode == MODE_FAST
            {
                minmeandist = meandist;
                // bestcandidate in this iteration
                bestmatch.meandist = meandist;
                bestmatch.matchframes = bcount;
                bestmatch.framerateratio = info.framerateratio;
                bestmatch.score = info.score;
                bestmatch.offset = info.offset;
                bestmatch.first = info.first;
                bestmatch.second = info.second;
                bestmatch.whole = 0; // will be set to true later
            }

            // whole sequence is automatically best match
            if status == (STATUS_END_REACHED | STATUS_BEGIN_REACHED) {
                bestmatch.whole = 1;
                break;
            }

            // first matching sequence is enough
            if mode == MODE_FAST {
                break;
            }
        }
        bestmatch
    }

    /// `lookup_signatures()`: compare this stream with `second`.
    pub fn lookup_signatures(&self, second: &StreamContext, mode: i32) -> MatchingInfo {
        let mut bestmatch = MatchingInfo {
            score: 0,
            meandist: 99999.0,
            whole: 0,
            ..Default::default()
        };
        let mut cs = 0usize;
        let mut cs2 = 0usize;
        // stage 1: coarsesignature matching
        if !find_next_coarsecandidate(
            &self.sc.coarsesiglist,
            &second.coarsesiglist,
            &mut cs,
            &mut cs2,
            0,
            true,
            self.thworddist,
            self.thcomposdist,
        ) {
            return bestmatch;
        }
        loop {
            // stage 2: l1-distance and hough-transform
            let infos = self.get_matching_parameters(
                self.sc.coarsesiglist[cs].first,
                second,
                second.coarsesiglist[cs2].first,
            );
            // stage 3: evaluation
            if !infos.is_empty() {
                bestmatch = self.evaluate_parameters(second, &infos, bestmatch, mode);
            }
            let more = find_next_coarsecandidate(
                &self.sc.coarsesiglist,
                &second.coarsesiglist,
                &mut cs,
                &mut cs2,
                0,
                false,
                self.thworddist,
                self.thcomposdist,
            );
            if !more || bestmatch.whole != 0 {
                break;
            }
        }
        bestmatch
    }
}
const CGA_FONT: [u8; 2048] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81, 0x7e,
    0x7e, 0xff, 0xdb, 0xff, 0xc3, 0xe7, 0xff, 0x7e, 0x6c, 0xfe, 0xfe, 0xfe, 0x7c, 0x38, 0x10, 0x00,
    0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x10, 0x00, 0x38, 0x7c, 0x38, 0xfe, 0xfe, 0x7c, 0x38, 0x7c,
    0x10, 0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x7c, 0x00, 0x00, 0x18, 0x3c, 0x3c, 0x18, 0x00, 0x00,
    0xff, 0xff, 0xe7, 0xc3, 0xc3, 0xe7, 0xff, 0xff, 0x00, 0x3c, 0x66, 0x42, 0x42, 0x66, 0x3c, 0x00,
    0xff, 0xc3, 0x99, 0xbd, 0xbd, 0x99, 0xc3, 0xff, 0x0f, 0x07, 0x0f, 0x7d, 0xcc, 0xcc, 0xcc, 0x78,
    0x3c, 0x66, 0x66, 0x66, 0x3c, 0x18, 0x7e, 0x18, 0x3f, 0x33, 0x3f, 0x30, 0x30, 0x70, 0xf0, 0xe0,
    0x7f, 0x63, 0x7f, 0x63, 0x63, 0x67, 0xe6, 0xc0, 0x99, 0x5a, 0x3c, 0xe7, 0xe7, 0x3c, 0x5a, 0x99,
    0x80, 0xe0, 0xf8, 0xfe, 0xf8, 0xe0, 0x80, 0x00, 0x02, 0x0e, 0x3e, 0xfe, 0x3e, 0x0e, 0x02, 0x00,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x66, 0x00,
    0x7f, 0xdb, 0xdb, 0x7b, 0x1b, 0x1b, 0x1b, 0x00, 0x3e, 0x63, 0x38, 0x6c, 0x6c, 0x38, 0xcc, 0x78,
    0x00, 0x00, 0x00, 0x00, 0x7e, 0x7e, 0x7e, 0x00, 0x18, 0x3c, 0x7e, 0x18, 0x7e, 0x3c, 0x18, 0xff,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x00,
    0x00, 0x18, 0x0c, 0xfe, 0x0c, 0x18, 0x00, 0x00, 0x00, 0x30, 0x60, 0xfe, 0x60, 0x30, 0x00, 0x00,
    0x00, 0x00, 0xc0, 0xc0, 0xc0, 0xfe, 0x00, 0x00, 0x00, 0x24, 0x66, 0xff, 0x66, 0x24, 0x00, 0x00,
    0x00, 0x18, 0x3c, 0x7e, 0xff, 0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0x7e, 0x3c, 0x18, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x78, 0x78, 0x30, 0x30, 0x00, 0x30, 0x00,
    0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6c, 0x6c, 0xfe, 0x6c, 0xfe, 0x6c, 0x6c, 0x00,
    0x30, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x30, 0x00, 0x00, 0xc6, 0xcc, 0x18, 0x30, 0x66, 0xc6, 0x00,
    0x38, 0x6c, 0x38, 0x76, 0xdc, 0xcc, 0x76, 0x00, 0x60, 0x60, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x18, 0x30, 0x60, 0x60, 0x60, 0x30, 0x18, 0x00, 0x60, 0x30, 0x18, 0x18, 0x18, 0x30, 0x60, 0x00,
    0x00, 0x66, 0x3c, 0xff, 0x3c, 0x66, 0x00, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x60, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x00, 0x06, 0x0c, 0x18, 0x30, 0x60, 0xc0, 0x80, 0x00,
    0x7c, 0xc6, 0xce, 0xde, 0xf6, 0xe6, 0x7c, 0x00, 0x30, 0x70, 0x30, 0x30, 0x30, 0x30, 0xfc, 0x00,
    0x78, 0xcc, 0x0c, 0x38, 0x60, 0xcc, 0xfc, 0x00, 0x78, 0xcc, 0x0c, 0x38, 0x0c, 0xcc, 0x78, 0x00,
    0x1c, 0x3c, 0x6c, 0xcc, 0xfe, 0x0c, 0x1e, 0x00, 0xfc, 0xc0, 0xf8, 0x0c, 0x0c, 0xcc, 0x78, 0x00,
    0x38, 0x60, 0xc0, 0xf8, 0xcc, 0xcc, 0x78, 0x00, 0xfc, 0xcc, 0x0c, 0x18, 0x30, 0x30, 0x30, 0x00,
    0x78, 0xcc, 0xcc, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x78, 0xcc, 0xcc, 0x7c, 0x0c, 0x18, 0x70, 0x00,
    0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x60,
    0x18, 0x30, 0x60, 0xc0, 0x60, 0x30, 0x18, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0xfc, 0x00, 0x00,
    0x60, 0x30, 0x18, 0x0c, 0x18, 0x30, 0x60, 0x00, 0x78, 0xcc, 0x0c, 0x18, 0x30, 0x00, 0x30, 0x00,
    0x7c, 0xc6, 0xde, 0xde, 0xde, 0xc0, 0x78, 0x00, 0x30, 0x78, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x66, 0x66, 0xfc, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xc0, 0x66, 0x3c, 0x00,
    0xf8, 0x6c, 0x66, 0x66, 0x66, 0x6c, 0xf8, 0x00, 0xfe, 0x62, 0x68, 0x78, 0x68, 0x62, 0xfe, 0x00,
    0xfe, 0x62, 0x68, 0x78, 0x68, 0x60, 0xf0, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xce, 0x66, 0x3e, 0x00,
    0xcc, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0xcc, 0x00, 0x78, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x1e, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0x00, 0xe6, 0x66, 0x6c, 0x78, 0x6c, 0x66, 0xe6, 0x00,
    0xf0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xfe, 0x00, 0xc6, 0xee, 0xfe, 0xfe, 0xd6, 0xc6, 0xc6, 0x00,
    0xc6, 0xe6, 0xf6, 0xde, 0xce, 0xc6, 0xc6, 0x00, 0x38, 0x6c, 0xc6, 0xc6, 0xc6, 0x6c, 0x38, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x60, 0x60, 0xf0, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xdc, 0x78, 0x1c, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x6c, 0x66, 0xe6, 0x00, 0x78, 0xcc, 0xe0, 0x70, 0x1c, 0xcc, 0x78, 0x00,
    0xfc, 0xb4, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xfc, 0x00,
    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0xc6, 0xc6, 0xc6, 0xd6, 0xfe, 0xee, 0xc6, 0x00,
    0xc6, 0xc6, 0x6c, 0x38, 0x38, 0x6c, 0xc6, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x30, 0x78, 0x00,
    0xfe, 0xc6, 0x8c, 0x18, 0x32, 0x66, 0xfe, 0x00, 0x78, 0x60, 0x60, 0x60, 0x60, 0x60, 0x78, 0x00,
    0xc0, 0x60, 0x30, 0x18, 0x0c, 0x06, 0x02, 0x00, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x78, 0x00,
    0x10, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x30, 0x30, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x76, 0x00,
    0xe0, 0x60, 0x60, 0x7c, 0x66, 0x66, 0xdc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x00,
    0x1c, 0x0c, 0x0c, 0x7c, 0xcc, 0xcc, 0x76, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0x38, 0x6c, 0x60, 0xf0, 0x60, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0xe0, 0x60, 0x6c, 0x76, 0x66, 0x66, 0xe6, 0x00, 0x30, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x0c, 0x00, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0xe0, 0x60, 0x66, 0x6c, 0x78, 0x6c, 0xe6, 0x00,
    0x70, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0x00, 0x00, 0xcc, 0xfe, 0xfe, 0xd6, 0xc6, 0x00,
    0x00, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0xcc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0xdc, 0x66, 0x66, 0x7c, 0x60, 0xf0, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0x1e,
    0x00, 0x00, 0xdc, 0x76, 0x66, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x00,
    0x10, 0x30, 0x7c, 0x30, 0x30, 0x34, 0x18, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x76, 0x00,
    0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0x00, 0x00, 0xc6, 0xd6, 0xfe, 0xfe, 0x6c, 0x00,
    0x00, 0x00, 0xc6, 0x6c, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0x00, 0x00, 0xfc, 0x98, 0x30, 0x64, 0xfc, 0x00, 0x1c, 0x30, 0x30, 0xe0, 0x30, 0x30, 0x1c, 0x00,
    0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00, 0xe0, 0x30, 0x30, 0x1c, 0x30, 0x30, 0xe0, 0x00,
    0x76, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x38, 0x6c, 0xc6, 0xc6, 0xfe, 0x00,
    0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x18, 0x0c, 0x78, 0x00, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x1c, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0x7e, 0xc3, 0x3c, 0x06, 0x3e, 0x66, 0x3f, 0x00,
    0xcc, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0xe0, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00,
    0x30, 0x30, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x00, 0x00, 0x78, 0xc0, 0xc0, 0x78, 0x0c, 0x38,
    0x7e, 0xc3, 0x3c, 0x66, 0x7e, 0x60, 0x3c, 0x00, 0xcc, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0xe0, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0xcc, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x7c, 0xc6, 0x38, 0x18, 0x18, 0x18, 0x3c, 0x00, 0xe0, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0xc6, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0xc6, 0x00, 0x30, 0x30, 0x00, 0x78, 0xcc, 0xfc, 0xcc, 0x00,
    0x1c, 0x00, 0xfc, 0x60, 0x78, 0x60, 0xfc, 0x00, 0x00, 0x00, 0x7f, 0x0c, 0x7f, 0xcc, 0x7f, 0x00,
    0x3e, 0x6c, 0xcc, 0xfe, 0xcc, 0xcc, 0xce, 0x00, 0x78, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0xe0, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x78, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00, 0x00, 0xe0, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xcc, 0x00, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8, 0xc3, 0x18, 0x3c, 0x66, 0x66, 0x3c, 0x18, 0x00,
    0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x00, 0x18, 0x18, 0x7e, 0xc0, 0xc0, 0x7e, 0x18, 0x18,
    0x38, 0x6c, 0x64, 0xf0, 0x60, 0xe6, 0xfc, 0x00, 0xcc, 0xcc, 0x78, 0xfc, 0x30, 0xfc, 0x30, 0x30,
    0xf8, 0xcc, 0xcc, 0xfa, 0xc6, 0xcf, 0xc6, 0xc7, 0x0e, 0x1b, 0x18, 0x3c, 0x18, 0x18, 0xd8, 0x70,
    0x1c, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x38, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x00, 0x1c, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0x1c, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xf8, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0x00, 0xfc, 0x00, 0xcc, 0xec, 0xfc, 0xdc, 0xcc, 0x00,
    0x3c, 0x6c, 0x6c, 0x3e, 0x00, 0x7e, 0x00, 0x00, 0x38, 0x6c, 0x6c, 0x38, 0x00, 0x7c, 0x00, 0x00,
    0x30, 0x00, 0x30, 0x60, 0xc0, 0xcc, 0x78, 0x00, 0x00, 0x00, 0x00, 0xfc, 0xc0, 0xc0, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xfc, 0x0c, 0x0c, 0x00, 0x00, 0xc3, 0xc6, 0xcc, 0xde, 0x33, 0x66, 0xcc, 0x0f,
    0xc3, 0xc6, 0xcc, 0xdb, 0x37, 0x6f, 0xcf, 0x03, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x00,
    0x00, 0x33, 0x66, 0xcc, 0x66, 0x33, 0x00, 0x00, 0x00, 0xcc, 0x66, 0x33, 0x66, 0xcc, 0x00, 0x00,
    0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa,
    0xdb, 0x77, 0xdb, 0xee, 0xdb, 0x77, 0xdb, 0xee, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18,
    0x36, 0x36, 0x36, 0x36, 0xf6, 0x36, 0x36, 0x36, 0x00, 0x00, 0x00, 0x00, 0xfe, 0x36, 0x36, 0x36,
    0x00, 0x00, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x36, 0x36, 0xf6, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x00, 0x00, 0xfe, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf6, 0x06, 0xfe, 0x00, 0x00, 0x00, 0x36, 0x36, 0x36, 0x36, 0xfe, 0x00, 0x00, 0x00,
    0x18, 0x18, 0xf8, 0x18, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18, 0x36, 0x36, 0x36, 0x36, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x30, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf7, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xf7, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x37, 0x36, 0x36, 0x36, 0x00, 0x00, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0xf7, 0x00, 0xf7, 0x36, 0x36, 0x36, 0x18, 0x18, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0x36, 0x36, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xff, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x3f, 0x00, 0x00, 0x00,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0x3f, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0xff, 0x36, 0x36, 0x36,
    0x18, 0x18, 0xff, 0x18, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x18, 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0,
    0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x76, 0xdc, 0xc8, 0xdc, 0x76, 0x00, 0x00, 0x78, 0xcc, 0xf8, 0xcc, 0xf8, 0xc0, 0xc0,
    0x00, 0xfc, 0xcc, 0xc0, 0xc0, 0xc0, 0xc0, 0x00, 0x00, 0xfe, 0x6c, 0x6c, 0x6c, 0x6c, 0x6c, 0x00,
    0xfc, 0xcc, 0x60, 0x30, 0x60, 0xcc, 0xfc, 0x00, 0x00, 0x00, 0x7e, 0xd8, 0xd8, 0xd8, 0x70, 0x00,
    0x00, 0x66, 0x66, 0x66, 0x66, 0x7c, 0x60, 0xc0, 0x00, 0x76, 0xdc, 0x18, 0x18, 0x18, 0x18, 0x00,
    0xfc, 0x30, 0x78, 0xcc, 0xcc, 0x78, 0x30, 0xfc, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0x6c, 0x38, 0x00,
    0x38, 0x6c, 0xc6, 0xc6, 0x6c, 0x6c, 0xee, 0x00, 0x1c, 0x30, 0x18, 0x7c, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0x7e, 0xdb, 0xdb, 0x7e, 0x00, 0x00, 0x06, 0x0c, 0x7e, 0xdb, 0xdb, 0x7e, 0x60, 0xc0,
    0x38, 0x60, 0xc0, 0xf8, 0xc0, 0x60, 0x38, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x00,
    0x00, 0xfc, 0x00, 0xfc, 0x00, 0xfc, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0xfc, 0x00,
    0x60, 0x30, 0x18, 0x30, 0x60, 0x00, 0xfc, 0x00, 0x18, 0x30, 0x60, 0x30, 0x18, 0x00, 0xfc, 0x00,
    0x0e, 0x1b, 0x1b, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xd8, 0xd8, 0x70,
    0x30, 0x30, 0x00, 0xfc, 0x00, 0x30, 0x30, 0x00, 0x00, 0x76, 0xdc, 0x00, 0x76, 0xdc, 0x00, 0x00,
    0x38, 0x6c, 0x6c, 0x38, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x0f, 0x0c, 0x0c, 0x0c, 0xec, 0x6c, 0x3c, 0x1c,
    0x78, 0x6c, 0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x70, 0x18, 0x30, 0x60, 0x78, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3c, 0x3c, 0x3c, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];


// =============================================================== datascope
//
// Port of `vf_datascope.c` (datascope, pixscope, oscilloscope) plus the
// `drawutils.c` subset they use.

// AV_PIX_FMT_* values missing from the util's exported subset.
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_YUVJ440P: i32 = 32;
const AV_PIX_FMT_YUVJ411P: i32 = 138;

const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;
const AVCOL_SPC_RGB: i32 = 0;
const AVCOL_SPC_SMPTE170M: i32 = 6;
const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
const FF_DRAW_PROCESS_ALPHA: u32 = 1;

#[derive(Clone, Copy, Default)]
struct DrawColorComp {
    u8v: [u8; 4],
    u16v: [u16; 4],
}

#[derive(Clone, Copy, Default)]
struct DrawColor {
    rgba: [u8; 4],
    comp: [DrawColorComp; 4],
}

#[derive(Clone)]
struct DrawContext {
    desc: rustmpeg_util::PixDesc,
    nb_planes: u32,
    range: i32,
    #[allow(dead_code)]
    csp: i32,
    alpha: i32,
    flags: u32,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    rgb2yuv: [[f64; 3]; 3],
}

/// `ff_matrix_mul_3x3_vec()`.
fn matrix_mul_3x3_vec(vec: &[f64; 3], mat: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut dst = [0.0; 3];
    for m in 0..3 {
        dst[m] = vec[0] * mat[m][0] + vec[1] * mat[m][1] + vec[2] * mat[m][2];
    }
    dst
}

/// `ff_fill_rgb2yuv_table()`.
fn fill_rgb2yuv_table(cr: f64, cg: f64, cb: f64) -> [[f64; 3]; 3] {
    let mut rgb2yuv = [[0.0; 3]; 3];
    rgb2yuv[0][0] = cr;
    rgb2yuv[0][1] = cg;
    rgb2yuv[0][2] = cb;
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    rgb2yuv[1][0] = bscale * cr;
    rgb2yuv[1][1] = bscale * cg;
    rgb2yuv[1][2] = 0.5;
    rgb2yuv[2][0] = 0.5;
    rgb2yuv[2][1] = rscale * cg;
    rgb2yuv[2][2] = rscale * cb;
    rgb2yuv
}

/// `fill_map()`.
fn fill_map(desc: &rustmpeg_util::PixDesc, map: &mut [u8; 4]) -> Result<(), i32> {
    use rustmpeg_util::{AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_BITSTREAM,
        AV_PIX_FMT_FLAG_HWACCEL, AV_PIX_FMT_FLAG_PLANAR};
    if desc.flags
        & (AV_PIX_FMT_FLAG_BITSTREAM
            | AV_PIX_FMT_FLAG_HWACCEL
            | AV_PIX_FMT_FLAG_BAYER
            | AV_PIX_FMT_FLAG_XYZ
            | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return Err(EINVAL);
    }
    if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        let planes = rustmpeg_util::imgutils::av_pix_fmt_count_planes(desc.fmt).map_err(|_| EINVAL)?;
        if desc.nb_components != planes {
            return Err(EINVAL);
        }
        map[0] = desc.comp[0].plane as u8;
        map[1] = desc.comp[1].plane as u8;
        map[2] = desc.comp[2].plane as u8;
        map[3] = if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            desc.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = false;
        let mut depthb = 0u32;
        for i in 0..desc.nb_components.max(0) as usize {
            let db = ((desc.comp[i].depth + 7) / 8) as u32;
            let pos = desc.comp[i].offset as u32 / db;
            if depthb != 0 && depthb != db {
                return Err(-38); // ENOSYS
            }
            if desc.comp[i].offset as u32 % db != 0 {
                return Err(-38);
            }
            had0 |= pos == 0;
            map[i] = pos as u8;
            depthb = db;
        }
        if desc.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    Ok(())
}

/// `ff_fill_rgba_map()`.
fn fill_rgba_map(desc: &rustmpeg_util::PixDesc) -> Result<[u8; 4], i32> {
    if desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    fill_map(desc, &mut map)?;
    Ok(map)
}

/// `ff_draw_init2()` with unspecified colours/range/alpha (the link fields
/// this crate's `Link` does not carry).
fn draw_init(format: i32, flags: u32) -> Result<DrawContext, i32> {
    let desc = *av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
    let is_rgb = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
    let csp = if is_rgb {
        AVCOL_SPC_RGB
    } else {
        AVCOL_SPC_SMPTE170M
    };
    let luma = if is_rgb {
        None
    } else {
        luma_coeffs_from_avcsp(csp)
    };
    if !is_rgb && luma.is_none() {
        return Err(EINVAL);
    }
    let range = if format == AV_PIX_FMT_YUVJ420P
        || format == AV_PIX_FMT_YUVJ422P
        || format == AV_PIX_FMT_YUVJ444P
        || format == AV_PIX_FMT_YUVJ411P
        || format == AV_PIX_FMT_YUVJ440P
        || csp == AVCOL_SPC_RGB
    {
        AVCOL_RANGE_JPEG
    } else {
        AVCOL_RANGE_MPEG
    };
    let mut pixelstep = [0i32; 4];
    let mut nb_planes = 0u32;
    let mut depthb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        let c = &desc.comp[i];
        if c.depth < 8 || c.depth > 16 {
            return Err(-38);
        }
        if c.plane >= 4 {
            return Err(-38);
        }
        if c.shift != 0 && (c.shift + c.depth) & 0x7 != 0 {
            return Err(-38);
        }
        let db = (c.depth + 7) / 8;
        if depthb != 0 && depthb != db {
            return Err(-38);
        }
        depthb = db;
        if db * (c.offset + 1) > 16 {
            return Err(-38);
        }
        if c.offset % db != 0 {
            return Err(-38);
        }
        if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
            return Err(-38);
        }
        pixelstep[c.plane as usize] = c.step;
        if pixelstep[c.plane as usize] >= 8 {
            return Err(-38);
        }
        nb_planes = nb_planes.max(c.plane as u32 + 1);
    }
    let rgb2yuv = match luma {
        Some(l) => fill_rgb2yuv_table(l.cr.q2d(), l.cg.q2d(), l.cb.q2d()),
        None => [[0.0; 3]; 3],
    };
    let mut hsub = [0i32; 4];
    let mut vsub = [0i32; 4];
    hsub[1] = desc.log2_chroma_w;
    hsub[2] = desc.log2_chroma_w;
    vsub[1] = desc.log2_chroma_h;
    vsub[2] = desc.log2_chroma_h;
    Ok(DrawContext {
        desc,
        nb_planes,
        range,
        csp,
        alpha: AVALPHA_MODE_UNSPECIFIED,
        flags,
        pixelstep,
        hsub,
        vsub,
        rgb2yuv,
    })
}

/// `ff_draw_supported_pixel_formats(0)` as pix fmt ids.
fn draw_supported_formats() -> Vec<i32> {
    let mut out = Vec::new();
    let mut i = 0;
    while av_pix_fmt_desc_get(i).is_some() {
        if draw_init(i, 0).is_ok() {
            out.push(i);
        }
        i += 1;
    }
    out
}

/// `ff_draw_color()`.
fn draw_color(draw: &DrawContext, color: &mut DrawColor, rgba: [u8; 4]) {
    let desc = &draw.desc;
    color.rgba = rgba;
    color.comp = [DrawColorComp::default(); 4];
    let mut rgbad = [0.0f64; 4];
    for i in 0..4 {
        rgbad[i] = f64::from(color.rgba[i]) / 255.0;
    }
    if draw.alpha == 1 {
        // AVALPHA_MODE_PREMULTIPLIED
        for i in 0..3 {
            rgbad[i] *= rgbad[3];
        }
    }
    let mut yuvad = [0.0f64; 4];
    if desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0 {
        yuvad[..3].copy_from_slice(&rgbad[..3]);
    } else {
        let v = [rgbad[0], rgbad[1], rgbad[2]];
        let y = matrix_mul_3x3_vec(&v, &draw.rgb2yuv);
        yuvad[..3].copy_from_slice(&y);
    }
    yuvad[3] = rgbad[3];
    for i in 0..3 {
        let chroma = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB == 0 && i > 0;
        if draw.range == AVCOL_RANGE_MPEG {
            yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
            yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
        } else if chroma {
            yuvad[i] += 0.5;
        }
    }
    if desc.nb_components <= 2 {
        yuvad[1] = yuvad[3];
    }
    for i in 0..desc.nb_components.max(0) as usize {
        let comp = desc.comp[i];
        let val = (yuvad[i] * f64::from((1u32 << (comp.depth + comp.shift)) - 1) + 0.5) as u32;
        let plane = comp.plane as usize;
        if comp.depth > 8 {
            color.comp[plane].u16v[(comp.offset / 2) as usize] = val as u16;
        } else {
            color.comp[plane].u8v[comp.offset as usize] = val as u8;
        }
    }
}

fn pointer_off(draw: &DrawContext, linesize: &[i32; 8], plane: usize, x: i32, y: i32) -> isize {
    (y >> draw.vsub[plane]) as isize * linesize[plane] as isize
        + (x >> draw.hsub[plane]) as isize * draw.pixelstep[plane] as isize
}

fn pget(d: &[u8], i: isize) -> u8 {
    if i < 0 {
        0
    } else {
        d.get(i as usize).copied().unwrap_or(0)
    }
}

fn pset(d: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = d.get_mut(i as usize) {
            *p = v;
        }
    }
}

fn pget16(d: &[u8], i: isize) -> u16 {
    if i < 0 {
        0
    } else {
        let i = i as usize;
        if i + 1 < d.len() {
            u16::from_le_bytes([d[i], d[i + 1]])
        } else {
            0
        }
    }
}

fn pset16(d: &mut [u8], i: isize, v: u16) {
    if i >= 0 {
        let i = i as usize;
        if i + 1 < d.len() {
            d[i..i + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// `ff_fill_rectangle()`.
fn fill_rectangle(
    draw: &DrawContext,
    color: &DrawColor,
    frame: &mut AVFrame,
    dst_x: i32,
    dst_y: i32,
    w: i32,
    h: i32,
) {
    let mut color_tmp = *color;
    for plane in 0..draw.nb_planes as usize {
        let linesize = frame.linesize[plane];
        let p0 = pointer_off(draw, &frame.linesize, plane, dst_x, dst_y);
        let wp = ceil_rshift(w, draw.hsub[plane]);
        let hp = ceil_rshift(h, draw.vsub[plane]);
        if hp == 0 {
            return;
        }
        if draw.desc.comp[0].depth > 8 && cfg!(target_endian = "big") {
            for x in 0..(draw.pixelstep[plane] as usize / 2) {
                color_tmp.comp[plane].u16v[x] = color_tmp.comp[plane].u16v[x].swap_bytes();
            }
        }
        let step = draw.pixelstep[plane];
        let data = frame.plane_mut(plane);
        // first line from colour
        for x in 0..wp {
            for b in 0..step {
                let v = if draw.desc.comp[0].depth > 8 {
                    let u = color_tmp.comp[plane].u16v[b as usize / 2];
                    (u >> (8 * (b as u32 & 1))) as u8
                } else {
                    color_tmp.comp[plane].u8v[b as usize]
                };
                pset(data, p0 + (x * step + b) as isize, v);
            }
        }
        let row = (wp * step) as usize;
        let first: Vec<u8> = (0..row as isize).map(|i| pget(data, p0 + i)).collect();
        for y in 1..hp {
            for (i, v) in first.iter().enumerate() {
                pset(data, p0 + y as isize * linesize as isize + i as isize, *v);
            }
        }
    }
}

/// `clip_interval()`.
fn clip_interval(wmax: i32, x: &mut i32, w: &mut i32, dx: Option<&mut i32>) {
    let mut d = 0;
    if *x < 0 {
        d = -*x;
        *w += *x;
        *x = 0;
    }
    if *x + *w > wmax {
        *w = wmax - *x;
    }
    if let Some(out) = dx {
        *out = d;
    }
}

/// `subsampling_bounds()`.
fn subsampling_bounds(sub: i32, x: &mut i32, w: &mut i32, start: &mut i32, end: &mut i32) {
    let mask = (1 << sub) - 1;
    *start = (-*x) & mask;
    *x += *start;
    *start = (*start).min(*w);
    *w -= *start;
    *end = *w & mask;
    *w >>= sub;
}

/// `blend_line()`.
fn blend_line(
    dst: &mut [u8],
    mut pos: isize,
    src: u32,
    alpha: u32,
    dx: i32,
    w: i32,
    hsub: u32,
    left: i32,
    right: i32,
) {
    let asrc = alpha.wrapping_mul(src);
    let tau = 0x1010101u32.wrapping_sub(alpha);
    if left != 0 {
        let suba = (left as u32).wrapping_mul(alpha) >> hsub;
        let v = u32::from(pget(dst, pos));
        pset(
            dst,
            pos,
            (v.wrapping_mul(0x1010101u32.wrapping_sub(suba)).wrapping_add(src.wrapping_mul(suba))
                >> 24) as u8,
        );
        pos += dx as isize;
    }
    for _ in 0..w {
        let v = u32::from(pget(dst, pos));
        pset(dst, pos, (v.wrapping_mul(tau).wrapping_add(asrc) >> 24) as u8);
        pos += dx as isize;
    }
    if right != 0 {
        let suba = (right as u32).wrapping_mul(alpha) >> hsub;
        let v = u32::from(pget(dst, pos));
        pset(
            dst,
            pos,
            (v.wrapping_mul(0x1010101u32.wrapping_sub(suba)).wrapping_add(src.wrapping_mul(suba))
                >> 24) as u8,
        );
    }
}

/// `blend_line16()`.
fn blend_line16(
    dst: &mut [u8],
    mut pos: isize,
    src: u32,
    alpha: u32,
    dx: i32,
    w: i32,
    hsub: u32,
    left: i32,
    right: i32,
) {
    let asrc = alpha.wrapping_mul(src);
    let tau = 0x10001u32.wrapping_sub(alpha);
    if left != 0 {
        let suba = (left as u32).wrapping_mul(alpha) >> hsub;
        let value = u32::from(pget16(dst, pos));
        pset16(
            dst,
            pos,
            (value
                .wrapping_mul(0x10001u32.wrapping_sub(suba))
                .wrapping_add(src.wrapping_mul(suba))
                >> 16) as u16,
        );
        pos += dx as isize;
    }
    for _ in 0..w {
        let value = u32::from(pget16(dst, pos));
        pset16(dst, pos, (value.wrapping_mul(tau).wrapping_add(asrc) >> 16) as u16);
        pos += dx as isize;
    }
    if right != 0 {
        let suba = (right as u32).wrapping_mul(alpha) >> hsub;
        let value = u32::from(pget16(dst, pos));
        pset16(
            dst,
            pos,
            (value
                .wrapping_mul(0x10001u32.wrapping_sub(suba))
                .wrapping_add(src.wrapping_mul(suba))
                >> 16) as u16,
        );
    }
}

/// `blended_color()`.
fn blended_color(draw: &DrawContext, color: &DrawColor) -> DrawColor {
    let desc = &draw.desc;
    let mut over = *color;
    if desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_ALPHA != 0 && draw.flags & FF_DRAW_PROCESS_ALPHA != 0 {
        let alpha = &desc.comp[desc.nb_components.max(0) as usize - 1];
        let plane = alpha.plane as usize;
        if alpha.depth <= 8 {
            over.comp[plane].u8v[alpha.offset as usize] = 0xFF;
        } else {
            over.comp[plane].u16v[(alpha.offset / 2) as usize] = (1 << alpha.depth) - 1;
        }
    }
    over
}

/// `ff_blend_rectangle()`.
fn blend_rectangle(
    draw: &DrawContext,
    color: &DrawColor,
    frame: &mut AVFrame,
    dst_w: i32,
    dst_h: i32,
    mut x0: i32,
    mut y0: i32,
    mut w: i32,
    mut h: i32,
) {
    let over = blended_color(draw, color);
    clip_interval(dst_w, &mut x0, &mut w, None);
    clip_interval(dst_h, &mut y0, &mut h, None);
    if w <= 0 || h <= 0 || color.rgba[3] == 0 {
        return;
    }
    let alpha: u32 = if draw.desc.comp[0].depth <= 8 {
        0x10203 * u32::from(color.rgba[3]) + 0x2
    } else {
        0x101 * u32::from(color.rgba[3]) + 0x2
    };
    let has_alpha = draw.desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_ALPHA != 0
        && draw.flags & FF_DRAW_PROCESS_ALPHA == 0;
    let nb_comp = draw.desc.nb_components.max(0) as usize - usize::from(has_alpha);
    let mut nb_planes = draw.nb_planes as usize - usize::from(has_alpha);
    if nb_planes == 0 {
        nb_planes = 1;
    }
    for plane in 0..nb_planes {
        let p0 = pointer_off(draw, &frame.linesize, plane, x0, y0);
        let mut w_sub = w;
        let mut h_sub = h;
        let mut x_sub = x0;
        let mut y_sub = y0;
        let mut left = 0;
        let mut right = 0;
        let mut top = 0;
        let mut bottom = 0;
        subsampling_bounds(draw.hsub[plane], &mut x_sub, &mut w_sub, &mut left, &mut right);
        subsampling_bounds(draw.vsub[plane], &mut y_sub, &mut h_sub, &mut top, &mut bottom);
        let linesize = frame.linesize[plane];
        let data = frame.plane_mut(plane);
        for comp in 0..nb_comp {
            let depth = draw.desc.comp[comp].depth;
            let offset = draw.desc.comp[comp].offset;
            let index = offset / ((depth + 7) / 8);
            if draw.desc.comp[comp].plane as usize != plane {
                continue;
            }
            let mut pos = p0 + offset as isize;
            if top != 0 {
                if depth <= 8 {
                    blend_line(data, pos, u32::from(over.comp[plane].u8v[index as usize]), alpha >> 1, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                } else {
                    blend_line16(data, pos, u32::from(over.comp[plane].u16v[index as usize]), alpha >> 1, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                }
                pos += linesize as isize;
            }
            if depth <= 8 {
                for _ in 0..h_sub {
                    blend_line(data, pos, u32::from(over.comp[plane].u8v[index as usize]), alpha, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                    pos += linesize as isize;
                }
            } else {
                for _ in 0..h_sub {
                    blend_line16(data, pos, u32::from(over.comp[plane].u16v[index as usize]), alpha, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                    pos += linesize as isize;
                }
            }
            if bottom != 0 {
                if depth <= 8 {
                    blend_line(data, pos, u32::from(over.comp[plane].u8v[index as usize]), alpha >> 1, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                } else {
                    blend_line16(data, pos, u32::from(over.comp[plane].u16v[index as usize]), alpha >> 1, draw.pixelstep[plane], w_sub, draw.hsub[plane] as u32, left, right);
                }
            }
        }
    }
}

/// `blend_pixel()`.
#[allow(clippy::too_many_arguments)]
fn blend_pixel(
    dst: &mut [u8],
    pos: isize,
    src: u32,
    mut alpha: u32,
    mask: &[u8],
    mask_linesize: usize,
    l2depth: u32,
    w: u32,
    h: u32,
    shift: u32,
    xm0: u32,
) {
    let mut t = 0u32;
    let xmshf = 3 - l2depth;
    let xmmod = 7 >> l2depth;
    let mbits = (1u32 << (1u32 << l2depth)) - 1;
    let mmult = 255 / mbits;
    let mut m = 0usize;
    for _y in 0..h {
        let mut xm = xm0;
        for _x in 0..w {
            let byte = mask.get(m + (xm >> xmshf) as usize).copied().unwrap_or(0);
            t = t.wrapping_add(
                u32::from((byte >> ((!xm & xmmod) << l2depth)) & (mbits as u8)) * mmult,
            );
            xm += 1;
        }
        m += mask_linesize;
    }
    alpha = (t >> shift).wrapping_mul(alpha);
    let v = u32::from(pget(dst, pos));
    pset(
        dst,
        pos,
        (0x1010101u32
            .wrapping_sub(alpha)
            .wrapping_mul(v)
            .wrapping_add(alpha.wrapping_mul(src))
            >> 24) as u8,
    );
}

/// `blend_pixel16()`.
#[allow(clippy::too_many_arguments)]
fn blend_pixel16(
    dst: &mut [u8],
    pos: isize,
    src: u32,
    mut alpha: u32,
    mask: &[u8],
    mask_linesize: usize,
    l2depth: u32,
    w: u32,
    h: u32,
    shift: u32,
    xm0: u32,
) {
    let mut t = 0u32;
    let xmshf = 3 - l2depth;
    let xmmod = 7 >> l2depth;
    let mbits = (1u32 << (1u32 << l2depth)) - 1;
    let mmult = 255 / mbits;
    let mut m = 0usize;
    for _y in 0..h {
        let mut xm = xm0;
        for _x in 0..w {
            let byte = mask.get(m + (xm >> xmshf) as usize).copied().unwrap_or(0);
            t = t.wrapping_add(
                u32::from((byte >> ((!xm & xmmod) << l2depth)) & (mbits as u8)) * mmult,
            );
            xm += 1;
        }
        m += mask_linesize;
    }
    alpha = (t >> shift).wrapping_mul(alpha);
    let v = u32::from(pget16(dst, pos));
    pset16(
        dst,
        pos,
        (0x10001u32
            .wrapping_sub(alpha)
            .wrapping_mul(v)
            .wrapping_add(alpha.wrapping_mul(src))
            >> 16) as u16,
    );
}

/// `blend_line_hv()`.
#[allow(clippy::too_many_arguments)]
fn blend_line_hv(
    dst: &mut [u8],
    start: isize,
    dst_delta: i32,
    src: u32,
    alpha: u32,
    mask: &[u8],
    mask_linesize: usize,
    l2depth: u32,
    w: i32,
    hsub: u32,
    vsub: u32,
    mut xm: i32,
    left: i32,
    right: i32,
    hband: u32,
) {
    let mut pos = start;
    if left != 0 {
        blend_pixel(dst, pos, src, alpha, mask, mask_linesize, l2depth, left as u32, hband, hsub + vsub, xm as u32);
        pos += dst_delta as isize;
        xm += left;
    }
    for _ in 0..w {
        blend_pixel(dst, pos, src, alpha, mask, mask_linesize, l2depth, 1 << hsub, hband, hsub + vsub, xm as u32);
        pos += dst_delta as isize;
        xm += 1 << hsub;
    }
    if right != 0 {
        blend_pixel(dst, pos, src, alpha, mask, mask_linesize, l2depth, right as u32, hband, hsub + vsub, xm as u32);
    }
}

/// `blend_line_hv16()`.
#[allow(clippy::too_many_arguments)]
fn blend_line_hv16(
    dst: &mut [u8],
    start: isize,
    dst_delta: i32,
    src: u32,
    alpha: u32,
    mask: &[u8],
    mask_linesize: usize,
    l2depth: u32,
    w: i32,
    hsub: u32,
    vsub: u32,
    mut xm: i32,
    left: i32,
    right: i32,
    hband: u32,
) {
    let mut pos = start;
    if left != 0 {
        blend_pixel16(dst, pos, src, alpha, mask, mask_linesize, l2depth, left as u32, hband, hsub + vsub, xm as u32);
        pos += dst_delta as isize;
        xm += left;
    }
    for _ in 0..w {
        blend_pixel16(dst, pos, src, alpha, mask, mask_linesize, l2depth, 1 << hsub, hband, hsub + vsub, xm as u32);
        pos += dst_delta as isize;
        xm += 1 << hsub;
    }
    if right != 0 {
        blend_pixel16(dst, pos, src, alpha, mask, mask_linesize, l2depth, right as u32, hband, hsub + vsub, xm as u32);
    }
}

/// `ff_blend_mask()`.
#[allow(clippy::too_many_arguments)]
fn blend_mask(
    draw: &DrawContext,
    color: &DrawColor,
    frame: &mut AVFrame,
    dst_w: i32,
    dst_h: i32,
    mask: &[u8],
    mask_linesize: usize,
    mut mask_w: i32,
    mut mask_h: i32,
    l2depth: u32,
    x0: i32,
    y0: i32,
) {
    let over = blended_color(draw, color);
    let mut x0 = x0;
    let mut y0 = y0;
    let mut xm0 = 0;
    let mut ym0 = 0;
    clip_interval(dst_w, &mut x0, &mut mask_w, Some(&mut xm0));
    clip_interval(dst_h, &mut y0, &mut mask_h, Some(&mut ym0));
    let mask = &mask[ym0 as usize * mask_linesize..];
    if mask_w <= 0 || mask_h <= 0 || color.rgba[3] == 0 {
        return;
    }
    let alpha: u32 = if draw.desc.comp[0].depth <= 8 {
        (0x10307 * u32::from(color.rgba[3]) + 0x3) >> 8
    } else {
        (0x101 * u32::from(color.rgba[3]) + 0x2) >> 8
    };
    let has_alpha = draw.desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_ALPHA != 0
        && draw.flags & FF_DRAW_PROCESS_ALPHA == 0;
    let nb_comp = draw.desc.nb_components.max(0) as usize - usize::from(has_alpha);
    let mut nb_planes = draw.nb_planes as usize - usize::from(has_alpha);
    if nb_planes == 0 {
        nb_planes = 1;
    }
    for plane in 0..nb_planes {
        let p0 = pointer_off(draw, &frame.linesize, plane, x0, y0);
        let mut w_sub = mask_w;
        let mut h_sub = mask_h;
        let mut x_sub = x0;
        let mut y_sub = y0;
        let mut left = 0;
        let mut right = 0;
        let mut top = 0;
        let mut bottom = 0;
        subsampling_bounds(draw.hsub[plane], &mut x_sub, &mut w_sub, &mut left, &mut right);
        subsampling_bounds(draw.vsub[plane], &mut y_sub, &mut h_sub, &mut top, &mut bottom);
        let linesize = frame.linesize[plane];
        let data = frame.plane_mut(plane);
        for comp in 0..nb_comp {
            let depth = draw.desc.comp[comp].depth;
            let offset = draw.desc.comp[comp].offset;
            let index = offset / ((depth + 7) / 8);
            if draw.desc.comp[comp].plane as usize != plane {
                continue;
            }
            let mut pos = p0 + offset as isize;
            let mut m = 0usize;
            if top != 0 {
                if depth <= 8 {
                    blend_line_hv(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u8v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, top as u32);
                } else {
                    blend_line_hv16(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u16v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, top as u32);
                }
                pos += linesize as isize;
                m += top as usize * mask_linesize;
            }
            if depth <= 8 {
                for _ in 0..h_sub {
                    blend_line_hv(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u8v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, (1 << draw.vsub[plane]) as u32);
                    pos += linesize as isize;
                    m += mask_linesize << draw.vsub[plane];
                }
            } else {
                for _ in 0..h_sub {
                    blend_line_hv16(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u16v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, (1 << draw.vsub[plane]) as u32);
                    pos += linesize as isize;
                    m += mask_linesize << draw.vsub[plane];
                }
            }
            if bottom != 0 {
                if depth <= 8 {
                    blend_line_hv(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u8v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, bottom as u32);
                } else {
                    blend_line_hv16(data, pos, draw.pixelstep[plane], u32::from(over.comp[plane].u16v[index as usize]), alpha, &mask[m..], mask_linesize, l2depth, w_sub, draw.hsub[plane] as u32, draw.vsub[plane] as u32, xm0, left, right, bottom as u32);
                }
            }
        }
    }
}

/// The C ormat[4] printf strings selected by `D`.
fn format_value(d: i32, value: i32) -> String {
    match d {
        0 => format!("{value:02X}\n"),
        1 => format!("{value:04X}\n"),
        2 => format!("{value:03}\n"),
        _ => format!("{value:05}\n"),
    }
}

// ------------------------------------------------------------- datascope

/// `datascope`'s AVOption state.
pub struct DatascopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub ow: i32,
    pub oh: i32,
    pub x: i32,
    pub y: i32,
    pub mode: i32,
    pub dformat: i32,
    pub axis: bool,
    pub opacity: f32,
    pub components: i32,
    nb_planes: i32,
    nb_comps: i32,
    chars: i32,
    draw: Option<DrawContext>,
    yellow: DrawColor,
    white: DrawColor,
    black: DrawColor,
    gray: DrawColor,
    format: i32,
}

impl DatascopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            ow: 1280,
            oh: 720,
            x: 0,
            y: 0,
            mode: 0,
            dformat: 0,
            axis: false,
            opacity: 0.75,
            components: 15,
            nb_planes: 0,
            nb_comps: 0,
            chars: 0,
            draw: None,
            yellow: DrawColor::default(),
            white: DrawColor::default(),
            black: DrawColor::default(),
            gray: DrawColor::default(),
            format: -1,
        });
        walk_opts(
            args,
            &["size", "x", "y", "mode", "axis", "opacity", "format", "components"],
            |key, val| {
                match key {
                    "size" | "s" => {
                        let (w, h) = parse_image_size_opt(&val)?;
                        s.ow = w;
                        s.oh = h;
                    }
                    "x" => s.x = parse_int_opt(&val, 0.0, f64::from(i32::MAX), 0.0)?,
                    "y" => s.y = parse_int_opt(&val, 0.0, f64::from(i32::MAX), 0.0)?,
                    "mode" => {
                        s.mode = parse_int_unit_opt(&val, 0.0, 2.0, 0.0, &[("mono", 0.0), ("color", 1.0), ("color2", 2.0)])?
                    }
                    "axis" => s.axis = parse_bool_opt(&val)?,
                    "opacity" => s.opacity = parse_float_opt(&val, 0.0, 1.0, 0.75)?,
                    "format" => {
                        s.dformat = parse_int_unit_opt(&val, 0.0, 1.0, 0.0, &[("hex", 0.0), ("dec", 1.0)])?
                    }
                    "components" => s.components = parse_int_opt(&val, 1.0, 15.0, 15.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.in_pads[0].formats = draw_supported_formats();
        Ok(s)
    }

    fn config(&mut self, format: i32) -> Result<(), i32> {
        let draw = draw_init(format, 0)?;
        self.nb_planes = rustmpeg_util::imgutils::av_pix_fmt_count_planes(format).map_err(|_| EINVAL)?;
        self.nb_comps = draw.desc.nb_components;
        self.chars = (draw.desc.comp[0].depth + 7) / 8 * 2 + self.dformat;
        let alpha = (self.opacity * 255.0) as u8;
        draw_color(&draw, &mut self.white, [255, 255, 255, 255]);
        draw_color(&draw, &mut self.black, [0, 0, 0, alpha]);
        draw_color(&draw, &mut self.yellow, [255, 255, 0, 255]);
        draw_color(&draw, &mut self.gray, [77, 77, 77, 255]);
        self.draw = Some(draw);
        self.format = format;
        Ok(())
    }

    fn pick_color(&self, color: &mut DrawColor, frame: &AVFrame, x: i32, y: i32, value: &mut [i32; 4]) {
        let draw = self.draw.as_ref().expect("draw");
        let depth8 = draw.desc.comp[0].depth <= 8;
        color.rgba[3] = 255;
        for p in 0..draw.nb_planes as usize {
            let ls = frame.linesize[p].max(0) as usize;
            let data = frame.plane(p);
            if draw.nb_planes == 1 {
                for i in 0..4 {
                    let v = if depth8 {
                        let idx = y as usize * ls
                            + x as usize * draw.pixelstep[0] as usize
                            + i;
                        data.get(idx).copied().unwrap_or(0) as i32
                    } else {
                        let idx = y as usize * ls
                            + x as usize * draw.pixelstep[0] as usize
                            + i * 2;
                        if idx + 1 < data.len() {
                            i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                        } else {
                            0
                        }
                    };
                    value[i] = v;
                    if depth8 {
                        color.comp[0].u8v[i] = v as u8;
                    } else {
                        color.comp[0].u16v[i] = v as u16;
                    }
                }
            } else {
                let idx = ((y >> draw.vsub[p]) as usize) * ls
                    + ((x >> draw.hsub[p]) as usize) * if depth8 { 1 } else { 2 };
                let v = if depth8 {
                    i32::from(data.get(idx).copied().unwrap_or(0))
                } else if idx + 1 < data.len() {
                    i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                } else {
                    0
                };
                value[p] = v;
                if depth8 {
                    color.comp[p].u8v[0] = v as u8;
                } else {
                    color.comp[p].u16v[0] = v as u16;
                }
            }
        }
    }

    fn reverse_color(&self, color: &DrawColor, reverse: &mut DrawColor) {
        let draw = self.draw.as_ref().expect("draw");
        reverse.rgba[3] = 255;
        if draw.desc.comp[0].depth <= 8 {
            for p in 0..draw.nb_planes as usize {
                reverse.comp[p].u8v[0] = if color.comp[p].u8v[0] > 127 { 0 } else { 255 };
                reverse.comp[p].u8v[1] = if color.comp[p].u8v[1] > 127 { 0 } else { 255 };
                reverse.comp[p].u8v[2] = if color.comp[p].u8v[2] > 127 { 0 } else { 255 };
            }
        } else {
            for p in 0..draw.nb_planes as usize {
                let max = (1u32 << draw.desc.comp[p].depth) - 1;
                let mid = (max + 1) / 2;
                for k in 0..3 {
                    reverse.comp[p].u16v[k] = if u32::from(color.comp[p].u16v[k]) > mid {
                        0
                    } else {
                        max as u16
                    };
                }
            }
        }
    }

    fn draw_text(&self, frame: &mut AVFrame, color: &DrawColor, x0: i32, y0: i32, text: &str) {
        let draw = self.draw.as_ref().expect("draw");
        let w = frame.width;
        let h = frame.height;
        let mut x = x0;
        let mut y = y0;
        for ch in text.bytes() {
            if ch == b'\n' {
                x = x0;
                y += 8;
                continue;
            }
            let font = &CGA_FONT[ch as usize * 8..];
            blend_mask(draw, color, frame, w, h, font, 1, 8, 8, 0, x, y);
            x += 8;
        }
    }

    pub fn filter(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        let draw = self.draw.clone().expect("draw");
        let mut out = alloc_video_frame(self.format, self.ow, self.oh)?;
        let p_max = self.nb_planes.max(self.nb_comps) as usize;
        let c = self.chars;
        let d = ((self.chars - self.dformat) >> 2) + self.dformat * 2;
        let mut pp = 0usize;
        for p in 0..p_max {
            if self.components & (1 << p) != 0 {
                pp += 1;
            }
        }
        pp = pp.max(1);

        fill_rectangle(&draw, &self.black, &mut out, 0, 0, self.ow, self.oh);

        let mut xoff = 0;
        let mut yoff = 0;
        if self.axis {
            let y_max = self.oh / (pp as i32 * 12);
            let x_max = self.ow / (c * 10);
            let mut text = format!("{}", self.y + y_max);
            let mut ymaxlen = text.len() as i32;
            ymaxlen *= 10;
            text = format!("{}", self.x + x_max);
            let mut xmaxlen = text.len() as i32;
            xmaxlen *= 10;
            let rows = (self.oh - xmaxlen) / (pp as i32 * 12);
            let cols = (self.ow - ymaxlen) / (c * 10);
            for y in 0..rows {
                let text = format!("{}", self.y + y);
                fill_rectangle(
                    &draw,
                    &self.gray,
                    &mut out,
                    0,
                    xmaxlen + y * pp as i32 * 12 + (pp as i32 + 1) * pp as i32 - 2,
                    ymaxlen,
                    10,
                );
                self.draw_text(&mut out, &self.yellow, 2, xmaxlen + y * pp as i32 * 12 + (pp as i32 + 1) * pp as i32, &text);
            }
            for x in 0..cols {
                let text = format!("{}", self.x + x);
                fill_rectangle(
                    &draw,
                    &self.gray,
                    &mut out,
                    ymaxlen + x * c * 10 + 2 * c - 2,
                    0,
                    10,
                    xmaxlen,
                );
                // vertical text
                let mut yy = 2;
                for ch in text.bytes() {
                    if ch == b'\n' {
                        yy += 8;
                        continue;
                    }
                    let font = &CGA_FONT[ch as usize * 8..];
                    blend_mask(&draw, &self.yellow, &mut out, self.ow, self.oh, font, 1, 8, 8, 0, ymaxlen + x * c * 10 + 2 * c, yy);
                    yy += 8;
                }
            }
            xoff = ymaxlen;
            yoff = xmaxlen;
        }

        let w_cells = (self.ow - xoff) / (c * 10);
        let h_cells = (self.oh - yoff) / (pp as i32 * 12);
        for y in 0..h_cells.min(in_frame.height - self.y) {
            for x in 0..w_cells.min(in_frame.width - self.x) {
                let mut color = DrawColor::default();
                let mut reverse = DrawColor::default();
                let mut value = [0i32; 4];
                self.pick_color(&mut color, &in_frame, x + self.x, y + self.y, &mut value);
                if self.mode == 2 {
                    self.reverse_color(&color, &mut reverse);
                    fill_rectangle(
                        &draw,
                        &color,
                        &mut out,
                        xoff + x * c * 10,
                        yoff + y * pp as i32 * 12,
                        c * 10,
                        pp as i32 * 12,
                    );
                }
                let mut ppp = 0;
                for p in 0..p_max {
                    if self.components & (1 << p) == 0 {
                        continue;
                    }
                    let text = format_value(d, value[p]);
                    let color = if self.mode == 0 {
                        &self.white
                    } else if self.mode == 2 {
                        &reverse
                    } else {
                        &color
                    };
                    self.draw_text(
                        &mut out,
                        color,
                        xoff + x * c * 10 + 2,
                        yoff + y * pp as i32 * 12 + ppp * 10 + 2,
                        &text,
                    );
                    ppp += 1;
                }
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------------- pixscope

pub struct PixscopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub xpos: f32,
    pub ypos: f32,
    pub w: i32,
    pub h: i32,
    pub o: f32,
    pub wx: f32,
    pub wy: f32,
    x: i32,
    y: i32,
    ww: i32,
    wh: i32,
    nb_planes: i32,
    nb_comps: i32,
    is_rgb: bool,
    rgba_map: [u8; 4],
    draw: Option<DrawContext>,
    dark: DrawColor,
    black: DrawColor,
    white: DrawColor,
    green: DrawColor,
    blue: DrawColor,
    red: DrawColor,
    colors: [usize; 4],
    values: Vec<[u16; 4]>,
    format: i32,
}

impl PixscopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            xpos: 0.5,
            ypos: 0.5,
            w: 7,
            h: 7,
            o: 0.5,
            wx: -1.0,
            wy: -1.0,
            x: 0,
            y: 0,
            ww: 0,
            wh: 0,
            nb_planes: 0,
            nb_comps: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            draw: None,
            dark: DrawColor::default(),
            black: DrawColor::default(),
            white: DrawColor::default(),
            green: DrawColor::default(),
            blue: DrawColor::default(),
            red: DrawColor::default(),
            colors: [0; 4],
            values: Vec::new(),
            format: -1,
        });
        walk_opts(
            args,
            &["x", "y", "w", "h", "o", "wx", "wy"],
            |key, val| {
                match key {
                    "x" => s.xpos = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "y" => s.ypos = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "w" => s.w = parse_int_opt(&val, 1.0, 80.0, 7.0)?,
                    "h" => s.h = parse_int_opt(&val, 1.0, 80.0, 7.0)?,
                    "o" => s.o = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "wx" => s.wx = parse_float_opt(&val, -1.0, 1.0, -1.0)?,
                    "wy" => s.wy = parse_float_opt(&val, -1.0, 1.0, -1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.in_pads[0].formats = draw_supported_formats();
        Ok(s)
    }

    fn config(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let draw = draw_init(format, 0)?;
        self.nb_planes = rustmpeg_util::imgutils::av_pix_fmt_count_planes(format).map_err(|_| EINVAL)?;
        self.nb_comps = draw.desc.nb_components;
        self.is_rgb = draw.desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
        draw_color(&draw, &mut self.dark, [0, 0, 0, (self.o * 255.0) as u8]);
        draw_color(&draw, &mut self.black, [0, 0, 0, 255]);
        draw_color(&draw, &mut self.white, [255, 255, 255, 255]);
        draw_color(&draw, &mut self.green, [0, 255, 0, 255]);
        draw_color(&draw, &mut self.blue, [0, 0, 255, 255]);
        draw_color(&draw, &mut self.red, [255, 0, 0, 255]);
        if self.is_rgb {
            self.colors = [6, 5, 4, 7]; // red green blue white slots
            self.rgba_map = fill_rgba_map(&draw.desc)?;
        } else {
            self.colors = [7, 6, 8, 7]; // white blue red white slots
            self.rgba_map = [0, 1, 2, 3];
        }
        self.draw = Some(draw);
        if w < 640 || h < 480 {
            return Err(EINVAL);
        }
        self.ww = 300;
        self.wh = 480;
        self.x = (self.xpos * (w - 1) as f32) as i32;
        self.y = (self.ypos * (h - 1) as f32) as i32;
        if self.x + self.w >= w || self.y + self.h >= h {
            self.x = self.x.min(w - self.w);
            self.y = self.y.min(h - self.h);
        }
        self.ww = 300;
        self.values = vec![[0u16; 4]; self.w as usize * self.h as usize];
        self.format = format;
        Ok(())
    }

    fn pick_color(&self, color: &mut DrawColor, frame: &AVFrame, x: i32, y: i32, value: &mut [i32; 4]) {
        let draw = self.draw.as_ref().expect("draw");
        let depth8 = draw.desc.comp[0].depth <= 8;
        color.rgba[3] = 255;
        for p in 0..draw.nb_planes as usize {
            let ls = frame.linesize[p].max(0) as usize;
            let data = frame.plane(p);
            if draw.nb_planes == 1 {
                for i in 0..4 {
                    let v = if depth8 {
                        data.get(y as usize * ls + x as usize * draw.pixelstep[0] as usize + i)
                            .copied()
                            .unwrap_or(0) as i32
                    } else {
                        let idx = y as usize * ls
                            + x as usize * draw.pixelstep[0] as usize
                            + i * 2;
                        if idx + 1 < data.len() {
                            i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                        } else {
                            0
                        }
                    };
                    value[i] = v;
                    if depth8 {
                        color.comp[0].u8v[i] = v as u8;
                    } else {
                        color.comp[0].u16v[i] = v as u16;
                    }
                }
            } else {
                let idx = ((y >> draw.vsub[p]) as usize) * ls
                    + ((x >> draw.hsub[p]) as usize) * if depth8 { 1 } else { 2 };
                let v = if depth8 {
                    i32::from(data.get(idx).copied().unwrap_or(0))
                } else if idx + 1 < data.len() {
                    i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                } else {
                    0
                };
                value[p] = v;
                if depth8 {
                    color.comp[p].u8v[0] = v as u8;
                } else {
                    color.comp[p].u16v[0] = v as u16;
                }
            }
        }
    }

    pub fn filter(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        let draw = self.draw.clone().expect("draw");
        let w_frame = in_frame.width;
        let h_frame = in_frame.height;
        let mut out = alloc_video_frame(self.format, w_frame, h_frame)?;
        // av_frame_copy(out, in)
        for p in 0..4 {
            let ls_in = in_frame.linesize[p];
            if ls_in == 0 && !in_frame.plane_exists(p) {
                continue;
            }
            let src = in_frame.plane(p);
            let ls_out = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            let n = src.len().min(dst.len());
            for r in 0..(n / ls_out.max(1)) {
                let row = r * ls_out;
                dst[row..row + ls_out].copy_from_slice(&src[row..row + ls_out]);
            }
        }

        let mut max = [0i32; 4];
        let mut min = [i32::MAX; 4];
        let mut average = [0f32; 4];
        let mut std = [0f64; 4];
        let mut rms = [0f64; 4];
        let rgba = ['R', 'G', 'B', 'A'];
        let yuva = ['Y', 'U', 'V', 'A'];

        let w = self.ww / self.w;
        let h = self.ww / self.h;

        let mut x_win = if self.wx >= 0.0 {
            ((w_frame - self.ww) as f32 * self.wx) as i32
        } else {
            ((w_frame - self.ww) as f32 * -self.wx) as i32
        };
        let mut y_win = if self.wy >= 0.0 {
            ((h_frame - self.wh) as f32 * self.wy) as i32
        } else {
            ((h_frame - self.wh) as f32 * -self.wy) as i32
        };
        if self.wx < 0.0
            && self.x + self.w >= x_win
            && self.x + self.w <= x_win + self.ww
            && self.y + self.h >= y_win
            && self.y + self.h <= y_win + self.wh
        {
            x_win = ((w_frame - self.ww) as f32 * (1.0 + self.wx)) as i32;
        }
        if self.wy < 0.0
            && self.x + self.w >= x_win
            && self.x + self.w <= x_win + self.ww
            && self.y + self.h >= y_win
            && self.y + self.h <= y_win + self.wh
        {
            y_win = ((h_frame - self.wh) as f32 * (1.0 + self.wy)) as i32;
        }

        blend_rectangle(&draw, &self.dark, &mut out, w_frame, h_frame, x_win, y_win, self.ww, self.wh);

        for y in 0..self.h {
            for x in 0..self.w {
                let mut color = DrawColor::default();
                let mut value = [0i32; 4];
                self.pick_color(&mut color, &in_frame, x + self.x, y + self.y, &mut value);
                fill_rectangle(
                    &draw,
                    &color,
                    &mut out,
                    x * w + (self.ww - 4 - self.w * w) / 2 + x_win,
                    y * h + 2 + y_win,
                    w,
                    h,
                );
                for i in 0..4 {
                    self.values[(x + y * self.w) as usize][i] = value[i] as u16;
                    rms[i] += f64::from(value[i]) * f64::from(value[i]);
                    average[i] += value[i] as f32;
                    min[i] = min[i].min(value[i]);
                    max[i] = max[i].max(value[i]);
                }
            }
        }

        let rects = [
            (&self.black, self.x - 2, self.y - 2, self.w + 4, 1),
            (&self.white, self.x - 1, self.y - 1, self.w + 2, 1),
            (&self.white, self.x - 1, self.y - 1, 1, self.h + 2),
            (&self.black, self.x - 2, self.y - 2, 1, self.h + 4),
            (&self.white, self.x - 1, self.y + 1 + self.h, self.w + 3, 1),
            (&self.black, self.x - 2, self.y + 2 + self.h, self.w + 4, 1),
            (&self.white, self.x + 1 + self.w, self.y - 1, 1, self.h + 2),
            (&self.black, self.x + 2 + self.w, self.y - 2, 1, self.h + 5),
        ];
        for (color, x0, y0, w0, h0) in rects {
            blend_rectangle(&draw, color, &mut out, w_frame, h_frame, x0, y0, w0, h0);
        }

        let n = (self.w * self.h) as f32;
        for i in 0..4 {
            rms[i] /= f64::from(n);
            rms[i] = rms[i].sqrt();
            average[i] /= n;
        }
        for y in 0..self.h {
            for x in 0..self.w {
                for i in 0..4 {
                    let v = f64::from(self.values[(x + y * self.w) as usize][i]) - f64::from(average[i]);
                    std[i] += v * v;
                }
            }
        }
        for i in 0..4 {
            std[i] /= f64::from(n);
            std[i] = std[i].sqrt();
        }

        let mut text = String::from("CH   AVG    MIN    MAX    RMS\n");
        self.draw_text(&mut out, &self.white, x_win + 28, y_win + self.ww + 5, &text);
        for i in 0..self.nb_comps.max(0) as usize {
            let c = self.rgba_map[i] as usize;
            text = format!(
                "{}  {:07.1} {:05} {:05} {:07.1}\n",
                if self.is_rgb { rgba[i] } else { yuva[i] },
                average[c],
                min[c],
                max[c],
                rms[c]
            );
            self.draw_text(&mut out, &self.color_slot(i), x_win + 28, y_win + self.ww + 15 * (i as i32 + 1), &text);
        }
        text = String::from("CH   STD\n");
        self.draw_text(&mut out, &self.white, x_win + 28, y_win + self.ww + 15 * 5, &text);
        for i in 0..self.nb_comps.max(0) as usize {
            let c = self.rgba_map[i] as usize;
            text = format!(
                "{}  {:07.2}\n",
                if self.is_rgb { rgba[i] } else { yuva[i] },
                std[c]
            );
            self.draw_text(&mut out, &self.color_slot(i), x_win + 28, y_win + self.ww + 15 * (i as i32 + 6), &text);
        }
        Ok(out)
    }

    fn color_slot(&self, i: usize) -> DrawColor {
        match self.colors[i] {
            4 => self.red,
            5 => self.green,
            6 => self.blue,
            7 => self.white,
            8 => self.red,
            _ => self.white,
        }
    }

    fn draw_text(&self, frame: &mut AVFrame, color: &DrawColor, x0: i32, y0: i32, text: &str) {
        let draw = self.draw.as_ref().expect("draw");
        let w = frame.width;
        let h = frame.height;
        let mut x = x0;
        let mut y = y0;
        for ch in text.bytes() {
            if ch == b'\n' {
                x = x0;
                y += 8;
                continue;
            }
            let font = &CGA_FONT[ch as usize * 8..];
            blend_mask(draw, color, frame, w, h, font, 1, 8, 8, 0, x, y);
            x += 8;
        }
    }
}

// -------------------------------------------------------- oscilloscope

pub struct OscilloscopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub xpos: f32,
    pub ypos: f32,
    pub size: f32,
    pub tilt: f32,
    pub o: f32,
    pub tx: f32,
    pub ty: f32,
    pub twidth: f32,
    pub theight: f32,
    pub components: i32,
    pub grid: bool,
    pub statistics: bool,
    pub scope: bool,
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
    ox: i32,
    oy: i32,
    height: i32,
    width: i32,
    max: i32,
    nb_planes: i32,
    nb_comps: i32,
    is_rgb: bool,
    rgba_map: [u8; 4],
    draw: Option<DrawContext>,
    dark: DrawColor,
    black: DrawColor,
    white: DrawColor,
    green: DrawColor,
    blue: DrawColor,
    red: DrawColor,
    cyan: DrawColor,
    magenta: DrawColor,
    gray: DrawColor,
    colors: [usize; 4],
    nb_values: usize,
    values: Vec<[u16; 4]>,
    format: i32,
    frame_count: i32,
}

impl OscilloscopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            xpos: 0.5,
            ypos: 0.5,
            size: 0.8,
            tilt: 0.5,
            o: 0.8,
            tx: 0.5,
            ty: 0.9,
            twidth: 0.8,
            theight: 0.3,
            components: 7,
            grid: true,
            statistics: true,
            scope: true,
            x1: 0,
            y1: 0,
            x2: 0,
            y2: 0,
            ox: 0,
            oy: 0,
            height: 0,
            width: 0,
            max: 0,
            nb_planes: 0,
            nb_comps: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            draw: None,
            dark: DrawColor::default(),
            black: DrawColor::default(),
            white: DrawColor::default(),
            green: DrawColor::default(),
            blue: DrawColor::default(),
            red: DrawColor::default(),
            cyan: DrawColor::default(),
            magenta: DrawColor::default(),
            gray: DrawColor::default(),
            colors: [0; 4],
            nb_values: 0,
            values: Vec::new(),
            format: -1,
            frame_count: 0,
        });
        walk_opts(
            args,
            &["x", "y", "s", "t", "o", "tx", "ty", "tw", "th", "c", "g", "st", "sc"],
            |key, val| {
                match key {
                    "x" => s.xpos = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "y" => s.ypos = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "s" => s.size = parse_float_opt(&val, 0.0, 1.0, 0.8)?,
                    "t" => s.tilt = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "o" => s.o = parse_float_opt(&val, 0.0, 1.0, 0.8)?,
                    "tx" => s.tx = parse_float_opt(&val, 0.0, 1.0, 0.5)?,
                    "ty" => s.ty = parse_float_opt(&val, 0.0, 1.0, 0.9)?,
                    "tw" => s.twidth = parse_float_opt(&val, 0.1, 1.0, 0.8)?,
                    "th" => s.theight = parse_float_opt(&val, 0.1, 1.0, 0.3)?,
                    "c" => s.components = parse_int_opt(&val, 0.0, 15.0, 7.0)?,
                    "g" => s.grid = parse_bool_opt(&val)?,
                    "st" => s.statistics = parse_bool_opt(&val)?,
                    "sc" => s.scope = parse_bool_opt(&val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.in_pads[0].formats = draw_supported_formats();
        Ok(s)
    }

    fn config(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let draw = draw_init(format, 0)?;
        self.nb_planes = rustmpeg_util::imgutils::av_pix_fmt_count_planes(format).map_err(|_| EINVAL)?;
        self.nb_comps = draw.desc.nb_components;
        self.is_rgb = draw.desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
        draw_color(&draw, &mut self.black, [0, 0, 0, 255]);
        draw_color(&draw, &mut self.white, [255, 255, 255, 255]);
        draw_color(&draw, &mut self.green, [0, 255, 0, 255]);
        draw_color(&draw, &mut self.blue, [0, 0, 255, 255]);
        draw_color(&draw, &mut self.red, [255, 0, 0, 255]);
        draw_color(&draw, &mut self.cyan, [0, 255, 255, 255]);
        draw_color(&draw, &mut self.magenta, [255, 0, 255, 255]);
        draw_color(&draw, &mut self.gray, [128, 128, 128, 255]);
        if self.is_rgb {
            self.colors = [4, 5, 6, 7];
            self.rgba_map = fill_rgba_map(&draw.desc)?;
        } else {
            self.colors = [7, 9, 10, 7];
            self.rgba_map = [0, 1, 2, 3];
        }
        self.draw = Some(draw);
        self.max = 1 << self.draw.as_ref().unwrap().desc.comp[0].depth;
        let size = ((w as f64).hypot(h as f64) as i32).max(0) as usize;
        self.values = vec![[0u16; 4]; size];
        self.update(w, h);
        self.format = format;
        Ok(())
    }

    fn update(&mut self, w: i32, h: i32) {
        let draw = self.draw.as_mut().expect("draw");
        draw_color(draw, &mut self.dark, [0, 0, 0, (self.o * 255.0) as u8]);
        self.height = (self.theight * h as f32) as i32;
        self.width = (self.twidth * w as f32) as i32;
        let size = (w as f64).hypot(h as f64) as i32;
        let size = (size as f32 * self.size) as i32;
        let tilt = (f64::from(self.tilt) - 0.5) * std::f64::consts::PI;
        let cx = (self.xpos * (w - 1) as f32) as i32;
        let cy = (self.ypos * (h - 1) as f32) as i32;
        self.x1 = (f64::from(cx) - size as f64 / 2.0 * tilt.cos()) as i32;
        self.x2 = (f64::from(cx) + size as f64 / 2.0 * tilt.cos()) as i32;
        self.y1 = (f64::from(cy) - size as f64 / 2.0 * tilt.sin()) as i32;
        self.y2 = (f64::from(cy) + size as f64 / 2.0 * tilt.sin()) as i32;
        self.ox = ((w - self.width) as f32 * self.tx) as i32;
        self.oy = ((h - self.height) as f32 * self.ty) as i32;
    }

    fn color_slot(&self, i: usize) -> DrawColor {
        match self.colors[i] {
            4 => self.red,
            5 => self.green,
            6 => self.blue,
            7 => self.white,
            9 => self.cyan,
            10 => self.magenta,
            _ => self.white,
        }
    }

    fn pick_color(&self, color: &mut DrawColor, frame: &AVFrame, x: i32, y: i32, value: &mut [i32; 4]) {
        let draw = self.draw.as_ref().expect("draw");
        let depth8 = draw.desc.comp[0].depth <= 8;
        color.rgba[3] = 255;
        for p in 0..draw.nb_planes as usize {
            let ls = frame.linesize[p].max(0) as usize;
            let data = frame.plane(p);
            if draw.nb_planes == 1 {
                for i in 0..4 {
                    let v = if depth8 {
                        data.get(y as usize * ls + x as usize * draw.pixelstep[0] as usize + i)
                            .copied()
                            .unwrap_or(0) as i32
                    } else {
                        let idx = y as usize * ls + x as usize * draw.pixelstep[0] as usize + i * 2;
                        if idx + 1 < data.len() {
                            i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                        } else {
                            0
                        }
                    };
                    value[i] = v;
                    if depth8 {
                        color.comp[0].u8v[i] = v as u8;
                    } else {
                        color.comp[0].u16v[i] = v as u16;
                    }
                }
            } else {
                let idx = ((y >> draw.vsub[p]) as usize) * ls
                    + ((x >> draw.hsub[p]) as usize) * if depth8 { 1 } else { 2 };
                let v = if depth8 {
                    i32::from(data.get(idx).copied().unwrap_or(0))
                } else if idx + 1 < data.len() {
                    i32::from(u16::from_le_bytes([data[idx], data[idx + 1]]))
                } else {
                    0
                };
                value[p] = v;
                if depth8 {
                    color.comp[p].u8v[0] = v as u8;
                } else {
                    color.comp[p].u16v[0] = v as u16;
                }
            }
        }
    }

    fn draw_line(draw: &DrawContext, x0: i32, y0: i32, x1: i32, y1: i32, out: &mut AVFrame, color: &DrawColor) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = (y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = (if dx > dy { dx } else { -dy }) / 2;
        let (mut x0, mut y0) = (x0, y0);
        loop {
            if x0 >= 0 && y0 >= 0 && x0 < out.width && y0 < out.height {
                for p in 0..draw.nb_planes as usize {
                    if draw.desc.comp[p].depth == 8 {
                        if draw.nb_planes == 1 {
                            for i in 0..draw.desc.nb_components.max(0) as usize {
                                let pos = y0 as isize * out.linesize[0] as isize
                                    + x0 as isize * draw.pixelstep[0] as isize
                                    + i as isize;
                                let d = out.plane_mut(0);
                                pset(d, pos, color.comp[0].u8v[i]);
                            }
                        } else {
                            let pos = out.linesize[p] as isize * (y0 >> draw.vsub[p]) as isize
                                + (x0 >> draw.hsub[p]) as isize;
                            let d = out.plane_mut(p);
                            pset(d, pos, color.comp[p].u8v[0]);
                        }
                    } else if draw.nb_planes == 1 {
                        for i in 0..draw.desc.nb_components.max(0) as usize {
                            let pos = y0 as isize * out.linesize[0] as isize
                                + (x0 as isize * draw.pixelstep[0] as isize + i as isize);
                            let d = out.plane_mut(0);
                            pset16(d, pos, color.comp[0].u16v[i]);
                        }
                    } else {
                        let pos = out.linesize[p] as isize * (y0 >> draw.vsub[p]) as isize
                            + (x0 >> draw.hsub[p]) as isize * 2;
                        let d = out.plane_mut(p);
                        pset16(d, pos, color.comp[p].u16v[0]);
                    }
                }
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = err;
            if e2 > -dx {
                err -= dy;
                x0 += sx;
            }
            if e2 < dy {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn filter(&mut self, mut frame: AVFrame) -> Result<AVFrame, i32> {
        self.frame_count += 1;
        let w_frame = frame.width;
        let h_frame = frame.height;
        self.nb_values = 0;
        // draw_scope()
        {
            let (x1, y1, x2, y2) = (self.x1, self.y1, self.x2, self.y2);
            let draw = self.draw.clone().expect("draw");
            let mut x0 = x1;
            let mut y0 = y1;
            let (x1, y1) = (x2, y2);
            let dx = (x1 - x0).abs();
            let sx = if x0 < x1 { 1 } else { -1 };
            let dy = (y1 - y0).abs();
            let sy = if y0 < y1 { 1 } else { -1 };
            let mut err = (if dx > dy { dx } else { -dy }) / 2;
            loop {
                if x0 >= 0 && y0 >= 0 && x0 < w_frame && y0 < h_frame {
                    let mut color = DrawColor::default();
                    let mut value = [0i32; 4];
                    self.pick_color(&mut color, &frame, x0, y0, &mut value);
                    let idx = self.nb_values;
                    self.values[idx] = [value[0] as u16, value[1] as u16, value[2] as u16, value[3] as u16];
                    self.nb_values += 1;
                    if self.scope {
                        if draw.desc.comp[0].depth == 8 {
                            if draw.nb_planes == 1 {
                                for i in 0..self.nb_comps.max(0) as usize {
                                    let pos = frame.linesize[0] as isize * y0 as isize
                                        + x0 as isize * draw.pixelstep[0] as isize
                                        + i as isize;
                                    let d = frame.plane_mut(0);
                                    pset(d, pos, (255 * ((self.nb_values as i32 + self.frame_count & 1) & 1)) as u8);
                                }
                            } else {
                                let pos = frame.linesize[0] as isize * y0 as isize + x0 as isize;
                                let d = frame.plane_mut(0);
                                pset(d, pos, (255 * ((self.nb_values + self.frame_count as usize) & 1)) as u8);
                            }
                        } else if draw.nb_planes == 1 {
                            for i in 0..self.nb_comps.max(0) as usize {
                                let pos = frame.linesize[0] as isize * y0 as isize
                                    + x0 as isize * draw.pixelstep[0] as isize
                                    + i as isize;
                                let d = frame.plane_mut(0);
                                pset16(d, pos, ((self.max - 1) * ((self.nb_values as i32 + self.frame_count) & 1)) as u16);
                            }
                        } else {
                            let pos = frame.linesize[0] as isize * y0 as isize + 2 * x0 as isize;
                            let d = frame.plane_mut(0);
                            pset16(d, pos, ((self.max - 1) * ((self.nb_values as i32 + self.frame_count) & 1)) as u16);
                        }
                    }
                }
                if x0 == x1 && y0 == y1 {
                    break;
                }
                let e2 = err;
                if e2 > -dx {
                    err -= dy;
                    x0 += sx;
                }
                if e2 < dy {
                    err += dx;
                    y0 += sy;
                }
            }
        }

        blend_rectangle(&self.draw.clone().expect("draw"), &self.dark, &mut frame, w_frame, h_frame, self.ox, self.oy, self.width, self.height + 20 * self.statistics as i32);

        let draw = self.draw.clone().expect("draw");
        if self.grid && h_frame >= 10 {
            fill_rectangle(&draw, &self.gray, &mut frame, self.ox, self.oy, self.width - 1, 1);
            for i in 1..5 {
                fill_rectangle(&draw, &self.gray, &mut frame, self.ox, self.oy + i * (self.height - 1) / 4, self.width, 1);
            }
            for i in 0..10 {
                fill_rectangle(&draw, &self.gray, &mut frame, self.ox + i * (self.width - 1) / 10, self.oy, 1, self.height);
            }
            fill_rectangle(&draw, &self.gray, &mut frame, self.ox + self.width - 1, self.oy, 1, self.height);
        }

        // draw_trace
        for i in 1..self.nb_values {
            for c in 0..self.nb_comps.max(0) as usize {
                if (1 << c) & self.components != 0 {
                    let x = i as i32 * self.width / self.nb_values as i32;
                    let px = (i - 1) as i32 * self.width / self.nb_values as i32;
                    let py = self.height - (self.values[i - 1][self.rgba_map[c] as usize] as i32) * self.height / 256;
                    let y = self.height - (self.values[i][self.rgba_map[c] as usize] as i32) * self.height / 256;
                    let color = self.color_slot(c);
                    Self::draw_line(&draw, self.ox + x, self.oy + y, self.ox + px, self.oy + py, &mut frame, &color);
                }
            }
        }

        let mut max = [0i32; 4];
        let mut min = [i32::MAX; 4];
        let mut average = [0f32; 4];
        for i in 0..self.nb_values {
            for c in 0..self.nb_comps.max(0) as usize {
                if (1 << c) & self.components != 0 {
                    let v = self.values[i][self.rgba_map[c] as usize] as i32;
                    max[c] = max[c].max(v);
                    min[c] = min[c].min(v);
                    average[c] += v as f32;
                }
            }
        }
        for c in 0..self.nb_comps.max(0) as usize {
            average[c] /= self.nb_values as f32;
        }
        if self.statistics && self.height > 10 && self.width > 280 * self.components.count_ones() as i32 {
            let rgba = ['R', 'G', 'B', 'A'];
            let yuva = ['Y', 'U', 'V', 'A'];
            let mut i = 0;
            for c in 0..self.nb_comps.max(0) as usize {
                if (1 << c) & self.components != 0 {
                    let text = format!(
                        "{} avg:{:.1} min:{} max:{}\n",
                        if self.is_rgb { rgba[c] } else { yuva[c] },
                        average[c], min[c], max[c]
                    );
                    self.draw_text(&mut frame, &self.white, self.ox + 2 + 280 * i, self.oy + self.height + 4, &text);
                    i += 1;
                }
            }
        }
        Ok(frame)
    }

    fn draw_text(&self, frame: &mut AVFrame, color: &DrawColor, x0: i32, y0: i32, text: &str) {
        let draw = self.draw.as_ref().expect("draw");
        let w = frame.width;
        let h = frame.height;
        let mut x = x0;
        let mut y = y0;
        for ch in text.bytes() {
            if ch == b'\n' {
                x = x0;
                y += 8;
                continue;
            }
            let font = &CGA_FONT[ch as usize * 8..];
            blend_mask(draw, color, frame, w, h, font, 1, 8, 8, 0, x, y);
            x += 8;
        }
    }
}

impl FilterInstance for DatascopeFilter {
    fn name(&self) -> &str {
        "datascope"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link.format)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

impl FilterInstance for PixscopeFilter {
    fn name(&self) -> &str {
        "pixscope"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

impl FilterInstance for OscilloscopeFilter {
    fn name(&self) -> &str {
        "oscilloscope"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}