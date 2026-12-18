//! Filter batch 46: fieldmatch, colorspace, lut3d, waveform and xfade
//! (wave-115).
//!
//! Clean-room ports of `libavfilter/vf_fieldmatch.c`,
//! `libavfilter/vf_colorspace.c` (+ `libavfilter/colorspace.c`,
//! `libavfilter/colorspacedsp*.c` and the `libavutil/csp.c` helpers they
//! call), `libavfilter/vf_lut3d.c` (+ `libavfilter/lut3d.h`),
//! `libavfilter/vf_waveform.c` (+ `libavutil/xga_font_data.c`) and
//! `libavfilter/vf_xfade.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`fieldmatch`,
//! `colorspace`, `lut3d`, `waveform`, `xfade`). None needs a GPU, an external
//! library, a neural-network backend or the libavutil FFT, and all are
//! deterministic scalar C once `-cpuflags 0` disables SIMD.
//! `vf_detelecine.c` is a documented reject in `.rustmpeg/JOURNAL.md`
//! ("detelecine 9.1 is not oracle-stable") and was not picked.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `fieldmatch`:
//!   - `order` (int, default `auto` -1, range -1..1): `auto`/`bff`/`tff`.
//!   - `mode` (int, default `pc_n` 1, range 0..5): `pc`/`pc_n`/`pc_u`/
//!     `pc_n_ub`/`pcn`/`pcn_ub`.
//!   - `ppsrc` (bool, default 0).
//!   - `field` (int, default `auto` -1, range -1..1): `auto`/`bottom`/`top`.
//!   - `mchroma` (bool, default 1).
//!   - `y0` / `y1` (int, default 0, range 0..INT_MAX).
//!   - `scthresh` (double, default 12, range 0..100).
//!   - `combmatch` (int, default `sc` 1, range 0..2): `none`/`sc`/`full`.
//!   - `combdbg` (int, default `none` 0, range 0..2): `none`/`pcn`/`pcnub`.
//!   - `cthresh` (int, default 9, range -1..255).
//!   - `chroma` (bool, default 0).
//!   - `blockx` / `blocky` (int, default 16, range 4..512).
//!   - `combpel` (int, default 80, range 0..INT_MAX).
//!   - Positional: the table order above.
//! * `colorspace`:
//!   - `all` (int, default `unspecified`, range 0..8, unit `all`):
//!     `bt470m`/`bt470bg`/`bt601-6-525`/`bt601-6-625`/`bt709`/`smpte170m`/
//!     `smpte240m`/`bt2020`.
//!   - `space` (int, default unspecified 2, range 0..17): `bt709`/`fcc`/
//!     `bt470bg`/`smpte170m`/`smpte240m`/`ycgco`/`gbr`/`bt2020nc`/`bt2020ncl`.
//!   - `range` (int, default unspecified 0, range 0..2): `tv`/`mpeg`/`pc`/
//!     `jpeg`.
//!   - `primaries` (int, default unspecified 2, range 0..256): `bt709`/
//!     `bt470m`/`bt470bg`/`smpte170m`/`smpte240m`/`smpte428`/`film`/
//!     `smpte431`/`smpte432`/`bt2020`/`jedec-p22`/`ebu3213`/`vgamut`.
//!   - `trc` (int, default unspecified 2, range 0..256): `bt709`/`bt470m`/
//!     `gamma22`/`bt470bg`/`gamma28`/`smpte170m`/`smpte240m`/`linear`/
//!     `srgb`/`iec61966-2-1`/`xvycc`/`iec61966-2-4`/`bt2020-10`/
//!     `bt2020-12`/`vlog`.
//!   - `format` (int, default none -1, range -1..161): the nine
//!     yuv420p/422p/444p 8/10/12 names.
//!   - `fast` (bool, default 0).
//!   - `dither` (int, default `none`, range 0..1): `none`/`fsb`.
//!   - `wpadapt` (int, default `bradford`, range 0..2): `bradford`/
//!     `vonkries`/`identity`.
//!   - `clipgamut` (int, default `none`, range 0..1): `none`/`rgb`.
//!   - `iall`, `ispace`, `irange`, `iprimaries`, `itrc`: the input-side
//!     overrides with the same units.
//!   - Positional: the table order above.
//! * `lut3d`:
//!   - `file` (string, default NULL).
//!   - `clut` (int, default `all` 1, range 0..1): `first`/`all` (shared
//!     table; `lut3d` itself ignores it).
//!   - `interp` (int, default `tetrahedral` 2, range 0..4): `nearest`/
//!     `trilinear`/`tetrahedral`/`pyramid`/`prism`.
//!   - Positional: `file clut interp`.
//! * `waveform`:
//!   - `mode` / `m` (int, default `column` 1, range 0..1): `row`/`column`.
//!   - `intensity` / `i` (float, default 0.04, range 0..1).
//!   - `mirror` / `r` (bool, default 1).
//!   - `display` / `d` (int, default `stack` 1, range 0..2): `overlay`/
//!     `stack`/`parade`.
//!   - `components` / `c` (int, default 1, range 1..15).
//!   - `envelope` / `e` (int, default `none` 0, range 0..3): `none`/
//!     `instant`/`peak`/`peak+instant`.
//!   - `filter` / `f` (int, default `lowpass` 0, range 0..7): `lowpass`/
//!     `flat`/`aflat`/`chroma`/`color`/`acolor`/`xflat`/`yflat`.
//!   - `graticule` / `g` (int, default `none` 0, range 0..3): `none`/
//!     `green`/`orange`/`invert`.
//!   - `opacity` / `o` (float, default 0.75, range 0..1).
//!   - `flags` / `fl` (flags, default 1, range 0..3): `numbers`=1,
//!     `dots`=2.
//!   - `scale` / `s` (int, default `digital` 0, range 0..2): `digital`/
//!     `millivolts`/`ire`.
//!   - `bgopacity` / `b` (float, default 0.75, range 0..1).
//!   - `tint0` / `t0`, `tint1` / `t1` (float, default 0, range -1..1).
//!   - `fitmode` / `fm` (int, default `none` 0, range 0..1): `none`/`size`.
//!   - `input` (int, default `first` 1, range 0..1): `all`/`first`.
//!   - Positional: the table order above.
//! * `xfade`:
//!   - `transition` (int, default `fade` 0, range -1..57): `custom` plus
//!     all 58 named transitions in enum order (`fade`, `wipeleft`, ...,
//!     `revealdown`).
//!   - `duration` (duration, default 1s, range 0..60s).
//!   - `offset` (duration, default 0, full int64 range).
//!   - `expr` (string, default NULL) for the `custom` transition.
//!   - Positional: `transition duration offset expr`.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`FIELD_MATCH_FORMATS`, `FIELD_MATCH_UNPROC_FORMATS`, `COLORSPACE_FORMATS`,
//! `LUT3D_IN_FORMATS`, `WAVEFORM_*_IN_FORMATS`, `XFADE_FORMATS`).
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): every per-slice loop runs sequentially in the C order.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * Only the 8-bit processing paths are implemented (the task scope).
//!   Higher-depth formats stay listed in the accepted-format constants but
//!   `configure` returns EINVAL for them; `colorspace`, `waveform`,
//!   `lut3d` and `xfade` share the same 8-bit code with a larger `depth`
//!   parameter upstream.
//! * `lut3d` reads its LUT through an in-memory byte slice (`load_lut()`)
//!   instead of `avpriv_open()`: this crate has no file IO in the filter
//!   layer. All five upstream formats (`.dat`, `.3dl`, `.cube`, `.m3d`,
//!   `.csp` including pre-LUTs) parse from the same bytes. The `haldclut`
//!   and `lut1d` filters registered by the same upstream file are separate
//!   filters and are not part of this port.
//! * `fieldmatch` and `xfade` are multi-input filters. They expose explicit
//!   entry points (`FieldMatchFilter::filter_frame(input, frame)` and
//!   `XfadeFilter::run(frames_a, frames_b)`) that reproduce the C activate()
//!   scheduling; the graph plumbing itself is not modelled.
//! * `waveform`'s `input` option only affects upstream format negotiation
//!   and `fitmode` only the output sample aspect ratio, which this crate's
//!   `Link` does not carry: both are parsed and exposed but not propagated.
//!
//! # Traps preserved
//!
//! * `fieldmatch` matches 3-frame windows: the first output after the second
//!   input frame reuses the first frame as both `prv` and `src`, the EOF
//!   flush keeps `nxt` equal to `src`, and `y & !SS_H`-style C expressions
//!   keep their integer/logical-not spelling.
//! * `colorspace`'s `ff_matrix_mul_3x3(dst, src1, src2)` computes
//!   `src2 x src1` (operand order matters for the floating point sums); the
//!   yuv2rgb/rgb2yuv DSP works on a 15+sign-bit RGB intermediate and the
//!   gamma LUT stores linearized and delinearized halves in one array.
//! * `lut3d`'s `.cube` reader fills `lut[i*size2 + j*size + k]` with `i`
//!   fastest while the `.dat` reader fills `lut[k*size2 + j*size + i]`;
//!   `NEXT()` clamps at `lutsize-1`; the 8-bit packed paths round-trip
//!   through `float` before the `uint8_t` truncation.
//! * `waveform`'s `update()` saturates to 255 once a cell exceeds
//!   `max = 255-intensity`, the mirrored linesizes are negative pointers,
//!   and the graticule text for column mode is horizontal (drawn at
//!   `(2, pos-10)`) while row mode is vertical.
//! * `xfade`'s `mix(a,b,m)` is `a*m + b*(1-m)`, `distance` divides by the
//!   float `max` (not integer), `progress` runs from 1 to 0, and the second
//!   input's timestamps are shifted by `inputs_offset_pts` once the first
//!   input ends.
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
    clippy::int_plus_one,
    clippy::unnecessary_wraps,
    clippy::only_used_in_recursion,
    clippy::trivially_copy_pass_by_ref,
    clippy::needless_continue,
    clippy::uninlined_format_args,
    clippy::needless_late_init,
    dead_code
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use std::any::Any;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{av_frame_copy_props, av_pix_fmt_desc_get, AVFrame, AVRational};

const AVCOL_PRI_UNSPECIFIED: i32 = 2;
const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;
const AVCOL_TRC_UNSPECIFIED: i32 = 2;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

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
    let d = rustmpeg_util::av_expr_parse_and_eval(
        &t, &names, &values, &[], &[], &[], &[], &mut opaque,
    )?;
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

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64, default: f64) -> Result<f64, i32> {
    eval_number(s, min, max, &[], default)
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

// ============================================================== fieldmatch
//
// Port of `vf_fieldmatch.c`.

const AV_FRAME_FLAG_INTERLACED: i32 = 1 << 3;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;

const INPUT_MAIN: usize = 0;
const INPUT_CLEANSRC: usize = 1;

const FM_PARITY_AUTO: i32 = -1;
const FM_PARITY_BOTTOM: i32 = 0;
const FM_PARITY_TOP: i32 = 1;

const MODE_PC: i32 = 0;
const MODE_PC_N: i32 = 1;
const MODE_PC_U: i32 = 2;
const MODE_PC_N_UB: i32 = 3;
const MODE_PCN: i32 = 4;
const MODE_PCN_UB: i32 = 5;

const COMBMATCH_NONE: i32 = 0;
const COMBMATCH_SC: i32 = 1;
const COMBMATCH_FULL: i32 = 2;

const COMBDBG_NONE: i32 = 0;
const COMBDBG_PCN: i32 = 1;
const COMBDBG_PCNUB: i32 = 2;

const MP: usize = 0;
const MC: usize = 1;
const MN: usize = 2;
const MB: usize = 3;
const MU: usize = 4;

/// `fieldmatch`'s accepted formats.
pub const FIELD_MATCH_FORMATS: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p",
];

/// `unproc_pix_fmts[]` of `fieldmatch` (output and clean source when ppsrc).
pub const FIELD_MATCH_UNPROC_FORMATS: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p",
    "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p",
    "yuv420p9", "yuv422p9", "yuv444p9",
    "yuv420p10", "yuv422p10", "yuv444p10", "yuv440p10",
    "yuv444p12", "yuv422p12", "yuv420p12", "yuv440p12",
    "yuv444p14", "yuv422p14", "yuv420p14",
    "yuv420p16", "yuv422p16", "yuv444p16",
];

/// C `printf("%.*f")`-based `av_ts_make_time_string2()`.
fn av_ts_make_time_string(ts: i64, tb: rustmpeg_util::AVRational) -> String {
    if ts == rustmpeg_util::AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = tb.q2d() * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        ((-log) as i32 + 5) as usize
    } else {
        6
    };
    let mut buf = format!("{val:.precision$}");
    let b = buf.as_bytes();
    let mut last = b.len().saturating_sub(1);
    while last > 0 && b[last] == b'0' {
        last -= 1;
    }
    while last > 0 && b[last] != b'f' && (b[last] < b'0' || b[0] > b'9') {
        last -= 1;
    }
    buf.truncate(last + 1);
    buf
}

/// Read a byte at a possibly-negative offset (C reads frame padding; the
/// port returns 0 outside the plane).
fn gat(plane: &[u8], off: isize) -> u8 {
    if off < 0 {
        0
    } else {
        plane.get(off as usize).copied().unwrap_or(0)
    }
}

/// `vf_fieldmatch.c`.
pub struct FieldMatchFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    // options
    /// `order` option (-1 auto, 0 bff, 1 tff).
    pub order: i32,
    /// `ppsrc` option.
    pub ppsrc: bool,
    /// `mode` option.
    pub mode: i32,
    /// `field` option.
    pub field: i32,
    /// `mchroma` option.
    pub mchroma: bool,
    /// `y0` option.
    pub y0: i32,
    /// `y1` option.
    pub y1: i32,
    /// `scthresh` option (double form).
    pub scthresh_flt: f64,
    /// `combmatch` option.
    pub combmatch: i32,
    /// `combdbg` option.
    pub combdbg: i32,
    /// `cthresh` option.
    pub cthresh: i32,
    /// `chroma` option.
    pub chroma: bool,
    /// `blockx` option.
    pub blockx: i32,
    /// `blocky` option.
    pub blocky: i32,
    /// `combpel` option.
    pub combpel: i32,
    // state
    prv: Option<AVFrame>,
    src: Option<AVFrame>,
    nxt: Option<AVFrame>,
    prv2: Option<AVFrame>,
    src2: Option<AVFrame>,
    nxt2: Option<AVFrame>,
    got_frame: [bool; 2],
    hsub: [i32; 2],
    vsub: [i32; 2],
    bpc: i32,
    scthresh: i64,
    lastscdiff: i64,
    lastn: i64,
    map_data: [Vec<u8>; 4],
    map_linesize: [i32; 4],
    cmask_data: [Vec<u8>; 4],
    cmask_linesize: [i32; 4],
    c_array: Vec<i32>,
    tpitchy: i32,
    tpitchuv: i32,
    tbuffer: Vec<u8>,
    /// `outl->frame_count_in`.
    pub frame_count_in: i64,
    w: i32,
    h: i32,
    format: i32,
    configured: bool,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl FieldMatchFilter {
    /// Parse `fieldmatch` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("main", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            order: FM_PARITY_AUTO,
            ppsrc: false,
            mode: MODE_PC_N,
            field: FM_PARITY_AUTO,
            mchroma: true,
            y0: 0,
            y1: 0,
            scthresh_flt: 12.0,
            combmatch: COMBMATCH_SC,
            combdbg: COMBDBG_NONE,
            cthresh: 9,
            chroma: false,
            blockx: 16,
            blocky: 16,
            combpel: 80,
            prv: None,
            src: None,
            nxt: None,
            prv2: None,
            src2: None,
            nxt2: None,
            got_frame: [false; 2],
            hsub: [0; 2],
            vsub: [0; 2],
            bpc: 1,
            scthresh: 0,
            lastscdiff: 0,
            lastn: 0,
            map_data: Default::default(),
            map_linesize: [0; 4],
            cmask_data: Default::default(),
            cmask_linesize: [0; 4],
            c_array: Vec::new(),
            tpitchy: 0,
            tpitchuv: 0,
            tbuffer: Vec::new(),
            frame_count_in: 0,
            w: 0,
            h: 0,
            format: -1,
            configured: false,
            logs: Vec::new(),
        });
        let positional = [
            "order", "mode", "ppsrc", "field", "mchroma", "y0", "y1", "scthresh", "combmatch",
            "combdbg", "cthresh", "chroma", "blockx", "blocky", "combpel",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "order" => {
                    s.order = parse_int_unit_opt(
                        val, -1.0, 1.0, f64::from(FM_PARITY_AUTO),
                        &[("auto", -1.0), ("bff", 0.0), ("tff", 1.0)],
                    )?;
                }
                "mode" => {
                    s.mode = parse_int_unit_opt(
                        val, 0.0, 5.0, f64::from(MODE_PC_N),
                        &[("pc", 0.0), ("pc_n", 1.0), ("pc_u", 2.0),
                          ("pc_n_ub", 3.0), ("pcn", 4.0), ("pcn_ub", 5.0)],
                    )?;
                }
                "ppsrc" => s.ppsrc = parse_bool_opt(val)?,
                "field" => {
                    s.field = parse_int_unit_opt(
                        val, -1.0, 1.0, f64::from(FM_PARITY_AUTO),
                        &[("auto", -1.0), ("bottom", 0.0), ("top", 1.0)],
                    )?;
                }
                "mchroma" => s.mchroma = parse_bool_opt(val)?,
                "y0" => s.y0 = parse_int_opt(val, 0.0, i32::MAX as f64, 0.0)?,
                "y1" => s.y1 = parse_int_opt(val, 0.0, i32::MAX as f64, 0.0)?,
                "scthresh" => s.scthresh_flt = parse_double_opt(val, 0.0, 100.0, 12.0)?,
                "combmatch" => {
                    s.combmatch = parse_int_unit_opt(
                        val, 0.0, 2.0, f64::from(COMBMATCH_SC),
                        &[("none", 0.0), ("sc", 1.0), ("full", 2.0)],
                    )?;
                }
                "combdbg" => {
                    s.combdbg = parse_int_unit_opt(
                        val, 0.0, 2.0, 0.0,
                        &[("none", 0.0), ("pcn", 1.0), ("pcnub", 2.0)],
                    )?;
                }
                "cthresh" => s.cthresh = parse_int_opt(val, -1.0, 255.0, 9.0)?,
                "chroma" => s.chroma = parse_bool_opt(val)?,
                "blockx" => s.blockx = parse_int_opt(val, 4.0, 512.0, 16.0)?,
                "blocky" => s.blocky = parse_int_opt(val, 4.0, 512.0, 16.0)?,
                "combpel" => s.combpel = parse_int_opt(val, 0.0, i32::MAX as f64, 80.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if s.ppsrc {
            s.in_pads.push(FilterPad::new("clean_src", MEDIA_VIDEO));
        }
        let fmts: Vec<i32> = FIELD_MATCH_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        s.in_pads[0].formats.clone_from(&fmts);
        s.out_pads[0].formats.clone_from(&fmts);
        Ok(s)
    }

    /// `fieldmatch_init()`: the option sanity checks.
    pub fn init(&mut self) -> Result<(), i32> {
        if self.blockx & (self.blockx - 1) != 0 || self.blocky & (self.blocky - 1) != 0 {
            self.logs
                .push("blockx and blocky settings must be power of two".to_string());
            return Err(EINVAL);
        }
        if self.combpel > self.blockx * self.blocky {
            self.logs
                .push("Combed pixel should not be larger than blockx x blocky".to_string());
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `config_input()`: allocate the map/cmask/tbuffer scratch.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let w = link.w;
        let h = link.h;
        if h <= self.blocky / 2 || ceil_rshift(h, desc.log2_chroma_h) < 4 {
            self.logs.push(format!("Height {h} is too small"));
            return Err(EINVAL);
        }
        self.scthresh = (w.wrapping_mul(h) as f64 * 255.0 * self.scthresh_flt / 100.0) as i64;
        self.w = w;
        self.h = h;
        self.format = link.format;
        let (map, map_ls) = alloc_image_planes(w, h, link.format, 32)?;
        self.map_data = map;
        self.map_linesize = map_ls;
        let (cmask, cmask_ls) = alloc_image_planes(w, h, link.format, 32)?;
        self.cmask_data = cmask;
        self.cmask_linesize = cmask_ls;
        self.hsub[INPUT_MAIN] = desc.log2_chroma_w;
        self.vsub[INPUT_MAIN] = desc.log2_chroma_h;
        self.hsub[INPUT_CLEANSRC] = desc.log2_chroma_w;
        self.vsub[INPUT_CLEANSRC] = desc.log2_chroma_h;
        self.tpitchy = (w + 15) & !15;
        self.tpitchuv = ((w >> 1) + 15) & !15;
        self.tbuffer = vec![0u8; ((h / 2 + 4) * self.tpitchy) as usize];
        let n = ((w + self.blockx / 2) / self.blockx + 1) as usize
            * ((h + self.blocky / 2) / self.blocky + 1) as usize;
        self.c_array = vec![0i32; n * 4];
        self.bpc = (desc.comp[0].depth + 7) / 8;
        self.configured = true;
        Ok(())
    }

    fn get_width(&self, f: &AVFrame, plane: usize, input: usize) -> i32 {
        if plane != 0 {
            ceil_rshift(f.width, self.hsub[input])
        } else {
            f.width
        }
    }

    fn get_height(&self, f: &AVFrame, plane: usize, input: usize) -> i32 {
        if plane != 0 {
            ceil_rshift(f.height, self.vsub[input])
        } else {
            f.height
        }
    }

    /// `luma_abs_diff()`.
    fn luma_abs_diff(f1: &AVFrame, f2: &AVFrame) -> i64 {
        let p1 = f1.plane(0);
        let p2 = f2.plane(0);
        let ls1 = f1.linesize[0].max(0) as usize;
        let ls2 = f2.linesize[0].max(0) as usize;
        let w = f1.width.max(0) as usize;
        let h = f1.height.max(0) as usize;
        let mut acc = 0i64;
        for y in 0..h {
            for x in 0..w {
                acc += i64::from(gat(p1, (y * ls1 + x) as isize))
                    .abs_diff(i64::from(gat(p2, (y * ls2 + x) as isize))) as i64;
            }
        }
        acc
    }

    /// `fill_buf()`.
    fn fill_buf(data: &mut [u8], linesize: i32, w: i32, h: i32, v: u8) {
        let ls = linesize.max(0) as usize;
        for y in 0..h.max(0) as usize {
            let start = y * ls;
            let end = (start + w.max(0) as usize).min(data.len());
            if start < end {
                data[start..end].fill(v);
            }
        }
    }

    /// `mark_combed_chroma()`.
    fn mark_combed_chroma(&mut self, src: &AVFrame, hsub: i32, vsub: i32) {
        let width = ceil_rshift(src.width, hsub);
        let height = ceil_rshift(src.height, vsub);
        let cmk_linesize = self.cmask_linesize[0] as isize;
        let cmk_linesize_uv = self.cmask_linesize[2] as isize;
        let u = self.cmask_data[1].clone();
        let v = self.cmask_data[2].clone();
        for y in 1..height - 1 {
            let row_off = (y << vsub) - if vsub != 0 { y & 1 } else { 0 };
            let cmkp_row = (row_off as isize * cmk_linesize) as usize;
            let yuv_off = y as isize * cmk_linesize_uv;
            for x in 1..width - 1 {
                let has_ff = |p: &[u8], base: isize, x: isize, lz: isize| -> bool {
                    gat(p, base + x - 1 - lz) == 0xff
                        || gat(p, base + x - lz) == 0xff
                        || gat(p, base + x + 1 - lz) == 0xff
                        || gat(p, base + x - 1) == 0xff
                        || gat(p, base + x + 1) == 0xff
                        || gat(p, base + x - 1 + lz) == 0xff
                        || gat(p, base + x + lz) == 0xff
                        || gat(p, base + x + 1 + lz) == 0xff
                };
                let x = x as isize;
                if (gat(&v, yuv_off + x) == 0xff && has_ff(&v, yuv_off, x, cmk_linesize_uv))
                    || (gat(&u, yuv_off + x) == 0xff && has_ff(&u, yuv_off, x, cmk_linesize_uv))
                {
                    let mut cmkp = (cmkp_row as isize + (x << hsub)) as usize;
                    let n = (1 << vsub) + i32::from(vsub != 0);
                    for _ in 0..n {
                        let ls = cmk_linesize as usize;
                        if hsub == 2 {
                            if cmkp + 4 <= self.cmask_data[0].len() {
                                self.cmask_data[0][cmkp..cmkp + 4].fill(0xff);
                            }
                        } else if hsub == 1 {
                            if cmkp + 2 <= self.cmask_data[0].len() {
                                self.cmask_data[0][cmkp..cmkp + 2].fill(0xff);
                            }
                        } else if cmkp < self.cmask_data[0].len() {
                            self.cmask_data[0][cmkp] = 0xff;
                        }
                        cmkp += ls;
                    }
                }
            }
        }
    }

    /// `calc_combed_score()`.
    fn calc_combed_score(&mut self, src: &AVFrame) -> i32 {
        let cthresh = self.cthresh;
        let cthresh6 = cthresh * 6;
        let mut max_v = 0;
        for plane in 0..(if self.chroma { 3 } else { 1 }) {
            let width = self.get_width(src, plane, INPUT_MAIN);
            let height = self.get_height(src, plane, INPUT_MAIN);
            let cmk_ls = self.cmask_linesize[plane];
            if cthresh < 0 {
                Self::fill_buf(&mut self.cmask_data[plane], cmk_ls, width, height, 0xff);
                continue;
            }
            Self::fill_buf(&mut self.cmask_data[plane], cmk_ls, width, height, 0);
            let srcp = src.plane(plane).to_vec();
            let sls = src.linesize[plane];
            let mut cmkp = self.cmask_data[plane].clone();
            let mut cmk_off = 0isize;
            let mut src_off = 0isize;
            let slsi = sls as isize;
            // [1 -3 4 -3 1] vertical filter
            let filter = |src_off: isize, x: isize, xm2: isize, xm1: isize, xp1: isize, xp2: isize| -> bool {
                let v = 4 * i32::from(gat(&srcp, src_off + x))
                    - 3 * (i32::from(gat(&srcp, src_off + x + xm1 * slsi))
                        + i32::from(gat(&srcp, src_off + x + xp1 * slsi)))
                    + (i32::from(gat(&srcp, src_off + x + xm2 * slsi))
                        + i32::from(gat(&srcp, src_off + x + xp2 * slsi)));
                v.abs() > cthresh6
            };
            // first line
            for x in 0..width as isize {
                let s1 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x + slsi)))
                .abs();
                if s1 > cthresh && filter(src_off, x, 2, 1, 1, 2) {
                    if let Some(p) = cmkp.get_mut((cmk_off + x) as usize) {
                        *p = 0xff;
                    }
                }
            }
            src_off += slsi;
            cmk_off += cmk_ls as isize;
            // second line
            for x in 0..width as isize {
                let s1 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x - slsi)))
                .abs();
                let s2 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x + slsi)))
                .abs();
                if s1 > cthresh && s2 > cthresh && filter(src_off, x, 2, -1, 1, 2) {
                    if let Some(p) = cmkp.get_mut((cmk_off + x) as usize) {
                        *p = 0xff;
                    }
                }
            }
            src_off += slsi;
            cmk_off += cmk_ls as isize;
            // all lines minus first two and last two
            for _y in 2..height - 2 {
                for x in 0..width as isize {
                    let s1 = (i32::from(gat(&srcp, src_off + x))
                        - i32::from(gat(&srcp, src_off + x - slsi)))
                    .abs();
                    let s2 = (i32::from(gat(&srcp, src_off + x))
                        - i32::from(gat(&srcp, src_off + x + slsi)))
                    .abs();
                    if s1 > cthresh && s2 > cthresh && filter(src_off, x, -2, -1, 1, 2) {
                        if let Some(p) = cmkp.get_mut((cmk_off + x) as usize) {
                            *p = 0xff;
                        }
                    }
                }
                src_off += slsi;
                cmk_off += cmk_ls as isize;
            }
            // before-last line
            for x in 0..width as isize {
                let s1 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x - slsi)))
                .abs();
                let s2 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x + slsi)))
                .abs();
                if s1 > cthresh && s2 > cthresh && filter(src_off, x, -2, -1, 1, -2) {
                    if let Some(p) = cmkp.get_mut((cmk_off + x) as usize) {
                        *p = 0xff;
                    }
                }
            }
            src_off += slsi;
            cmk_off += cmk_ls as isize;
            // last line
            for x in 0..width as isize {
                let s1 = (i32::from(gat(&srcp, src_off + x))
                    - i32::from(gat(&srcp, src_off + x - slsi)))
                .abs();
                if s1 > cthresh && filter(src_off, x, -2, -1, -1, -2) {
                    if let Some(p) = cmkp.get_mut((cmk_off + x) as usize) {
                        *p = 0xff;
                    }
                }
            }
            self.cmask_data[plane] = cmkp;
        }

        if self.chroma {
            let hsub = self.hsub[INPUT_MAIN];
            let vsub = self.vsub[INPUT_MAIN];
            match (hsub, vsub) {
                (0, 0) => self.mark_combed_chroma(src, 0, 0),
                (1, 0) => self.mark_combed_chroma(src, 1, 0),
                (1, 1) => self.mark_combed_chroma(src, 1, 1),
                (2, 0) => self.mark_combed_chroma(src, 2, 0),
                _ => self.mark_combed_chroma(src, hsub, vsub),
            }
        }

        {
            let blockx = self.blockx;
            let blocky = self.blocky;
            let xhalf = blockx / 2;
            let yhalf = blocky / 2;
            let cmk_linesize = self.cmask_linesize[0];
            let cmkp = self.cmask_data[0].clone();
            let mut cmk_off = cmk_linesize as isize;
            let width = src.width;
            let height = src.height;
            let xblocks = (width + xhalf) / blockx + 1;
            let xblocks4 = xblocks << 2;
            let yblocks = (height + yhalf) / blocky + 1;
            let arraysize = (xblocks * yblocks) << 2;
            let mut heighta = height / (blocky / 2) * (blocky / 2);
            let widtha = width / (blockx / 2) * (blockx / 2);
            if heighta == height {
                heighta = height - yhalf;
            }
            self.c_array[..arraysize as usize].fill(0);
            let c_array = &mut self.c_array;
            let add = |x: i32, y: i32, v: i32, arr: &mut Vec<i32>| {
                let temp1 = (y / blocky) * xblocks4;
                let temp2 = ((y + yhalf) / blocky) * xblocks4;
                let box1 = (x / blockx) * 4;
                let box2 = ((x + xhalf) / blockx) * 4;
                arr[(temp1 + box1) as usize] += v;
                arr[(temp1 + box2 + 1) as usize] += v;
                arr[(temp2 + box1 + 2) as usize] += v;
                arr[(temp2 + box2 + 3) as usize] += v;
            };

            let mut y = 1;
            while y < yhalf {
                for x in 0..width {
                    if gat(&cmkp, cmk_off + x as isize - cmk_linesize as isize) == 0xff
                        && gat(&cmkp, cmk_off + x as isize) == 0xff
                        && gat(&cmkp, cmk_off + x as isize + cmk_linesize as isize) == 0xff
                    {
                        add(x, y, 1, c_array);
                    }
                }
                cmk_off += cmk_linesize as isize;
                y += 1;
            }

            let mut y = yhalf;
            while y < heighta {
                let mut x = 0;
                while x < widtha {
                    let mut sum = 0;
                    let mut tmp_off = cmk_off + x as isize;
                    for _u in 0..yhalf {
                        for v in 0..xhalf {
                            if gat(&cmkp, tmp_off + v as isize - cmk_linesize as isize) == 0xff
                                && gat(&cmkp, tmp_off + v as isize) == 0xff
                                && gat(&cmkp, tmp_off + v as isize + cmk_linesize as isize) == 0xff
                            {
                                sum += 1;
                            }
                        }
                        tmp_off += cmk_linesize as isize;
                    }
                    if sum != 0 {
                        add(x, y, sum, c_array);
                    }
                    x += xhalf;
                }
                while x < width {
                    let mut sum = 0;
                    let mut tmp_off = cmk_off + x as isize;
                    for _u in 0..yhalf {
                        if gat(&cmkp, tmp_off - cmk_linesize as isize) == 0xff
                            && gat(&cmkp, tmp_off) == 0xff
                            && gat(&cmkp, tmp_off + cmk_linesize as isize) == 0xff
                        {
                            sum += 1;
                        }
                        tmp_off += cmk_linesize as isize;
                    }
                    if sum != 0 {
                        add(x, y, sum, c_array);
                    }
                    x += 1;
                }
                cmk_off += cmk_linesize as isize * yhalf as isize;
                y += yhalf;
            }

            let mut y = heighta;
            while y < height - 1 {
                for x in 0..width {
                    if gat(&cmkp, cmk_off + x as isize - cmk_linesize as isize) == 0xff
                        && gat(&cmkp, cmk_off + x as isize) == 0xff
                        && gat(&cmkp, cmk_off + x as isize + cmk_linesize as isize) == 0xff
                    {
                        add(x, y, 1, c_array);
                    }
                }
                cmk_off += cmk_linesize as isize;
                y += 1;
            }

            for x in 0..arraysize as usize {
                if c_array[x] > max_v {
                    max_v = c_array[x];
                }
            }
        }
        max_v
    }

    /// `build_abs_diff_mask()` with explicit base offsets.
    #[allow(clippy::too_many_arguments)]
    fn build_abs_diff_mask(
        prvp: &[u8], prv_off: isize, prv_ls: i32,
        nxtp: &[u8], nxt_off: isize, nxt_ls: i32,
        tbuffer: &mut [u8], tbuf_ls: i32,
        width: i32, height: i32,
    ) {
        let mut po = prv_off - prv_ls as isize;
        let mut no = nxt_off - nxt_ls as isize;
        let mut to = 0isize;
        for _y in 0..height.max(0) {
            for x in 0..width.max(0) as isize {
                let d = i32::from(gat(prvp, po + x)) - i32::from(gat(nxtp, no + x));
                if let Some(t) = tbuffer.get_mut((to + x) as usize) {
                    *t = d.unsigned_abs() as u8;
                }
            }
            po += prv_ls as isize;
            no += nxt_ls as isize;
            to += tbuf_ls as isize;
        }
    }

    /// `build_diff_map()`.
    #[allow(clippy::too_many_arguments)]
    fn build_diff_map(
        &mut self,
        prvp: &[u8], prv_off: isize, prv_ls: i32,
        nxtp: &[u8], nxt_off: isize, nxt_ls: i32,
        dstp: &mut [u8], dst_off: isize, dst_ls: i32,
        height: i32, width: i32, plane: usize,
    ) {
        let tpitch = if plane != 0 { self.tpitchuv } else { self.tpitchy };
        let mut tbuffer = std::mem::take(&mut self.tbuffer);
        Self::build_abs_diff_mask(
            prvp, prv_off, prv_ls, nxtp, nxt_off, nxt_ls,
            &mut tbuffer, tpitch, width, height >> 1,
        );
        let mut dp = tpitch as isize;
        let mut dst_off = dst_off;
        let mut y = 2;
        while y < height - 2 {
            for x in 1..width - 1 {
                let diff = i32::from(gat(&tbuffer, dp + x as isize));
                if diff > 3 {
                    let mut count = 0;
                    let mut u = x as isize - 1;
                    while u < x as isize + 2 && count < 2 {
                        count += i32::from(gat(&tbuffer, dp + u - tpitch as isize) > 3);
                        count += i32::from(gat(&tbuffer, dp + u) > 3);
                        count += i32::from(gat(&tbuffer, dp + u + tpitch as isize) > 3);
                        u += 1;
                    }
                    if count > 1 {
                        if let Some(d) = dstp.get_mut((dst_off + x as isize) as usize) {
                            *d = 1;
                        }
                        if diff > 19 {
                            let mut upper = 0;
                            let mut lower = 0;
                            let mut count = 0;
                            let mut u = x as isize - 1;
                            while u < x as isize + 2 && count < 6 {
                                if gat(&tbuffer, dp + u - tpitch as isize) > 19 {
                                    count += 1;
                                    upper = 1;
                                }
                                if gat(&tbuffer, dp + u) > 19 {
                                    count += 1;
                                }
                                if gat(&tbuffer, dp + u + tpitch as isize) > 19 {
                                    count += 1;
                                    lower = 1;
                                }
                                u += 1;
                            }
                            if count > 3 {
                                if upper != 0 && lower != 0 {
                                    if let Some(d) =
                                        dstp.get_mut((dst_off + x as isize) as usize)
                                    {
                                        *d |= 1 << 1;
                                    }
                                } else {
                                    let mut upper2 = 0;
                                    let mut lower2 = 0;
                                    for u in (x - 4).max(0)..(x + 5).min(width) {
                                        let u = u as isize;
                                        if y != 2
                                            && gat(&tbuffer, dp + u - 2 * tpitch as isize) > 19
                                        {
                                            upper2 = 1;
                                        }
                                        if gat(&tbuffer, dp + u - tpitch as isize) > 19 {
                                            upper = 1;
                                        }
                                        if gat(&tbuffer, dp + u + tpitch as isize) > 19 {
                                            lower = 1;
                                        }
                                        if y != height - 4
                                            && gat(&tbuffer, dp + u + 2 * tpitch as isize) > 19
                                        {
                                            lower2 = 1;
                                        }
                                    }
                                    if (upper != 0 && (lower != 0 || upper2 != 0))
                                        || (lower != 0 && (upper != 0 || lower2 != 0))
                                    {
                                        if let Some(d) =
                                            dstp.get_mut((dst_off + x as isize) as usize)
                                        {
                                            *d |= 1 << 1;
                                        }
                                    } else if count > 5 {
                                        if let Some(d) =
                                            dstp.get_mut((dst_off + x as isize) as usize)
                                        {
                                            *d |= 1 << 2;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            dp += tpitch as isize;
            dst_off += dst_ls as isize;
            y += 2;
        }
        self.tbuffer = tbuffer;
    }

    fn get_field_base(m: usize, field: i32) -> i32 {
        if m < 3 { 2 - field } else { 1 + field }
    }

    /// `select_frame()` for the main stream.
    fn select_frame(&self, m: usize) -> &AVFrame {
        match m {
            MP | MB => self.prv.as_ref().unwrap(),
            MN | MU => self.nxt.as_ref().unwrap(),
            _ => self.src.as_ref().unwrap(),
        }
    }

    /// `compare_fields()`.
    fn compare_fields(&mut self, match1: usize, match2: usize, field: i32) -> i32 {
        let src = self.src.as_ref().unwrap().clone_ref();
        let (mut accum_pc, mut accum_pm, mut accum_pml) = (0u64, 0u64, 0u64);
        let (mut accum_nc, mut accum_nm, mut accum_nml) = (0u64, 0u64, 0u64);
        for plane in 0..(if self.mchroma { 3 } else { 1 }) {
            let width = self.get_width(&src, plane, INPUT_MAIN);
            let height = self.get_height(&src, plane, INPUT_MAIN);
            let y0a = self.y0 >> if plane != 0 { self.vsub[INPUT_MAIN] } else { 0 };
            let y1a = self.y1 >> if plane != 0 { self.vsub[INPUT_MAIN] } else { 0 };
            let startx = if plane == 0 { 8 } else { 8 >> self.hsub[INPUT_MAIN] };
            let stopx = width - startx;
            let srcp = src.plane(plane).to_vec();
            let sls = src.linesize[plane];
            let sfls = sls << 1;

            let map_ls = self.map_linesize[plane];
            Self::fill_buf(&mut self.map_data[plane], map_ls, width, height, 0);
            let mut mapp = self.map_data[plane].clone();
            let mut map_off = 0isize;

            // match1
            let mut fbase = Self::get_field_base(match1, field);
            let stopy = height - 1 - fbase;
            let mut srcf = (fbase + 1) as isize * sls as isize;
            let mut srcpf = srcf - sfls as isize;
            let mut srcnf = srcf + sfls as isize;
            map_off += fbase as isize * map_ls as isize;
            let prev = self.select_frame(match1).clone_ref();
            let pls = prev.linesize[plane];
            let pfls = pls << 1;
            let mut prvpf = fbase as isize * pls as isize;
            let mut prvnf = prvpf + pfls as isize;

            // match2
            fbase = Self::get_field_base(match2, field);
            let next = self.select_frame(match2).clone_ref();
            let nls = next.linesize[plane];
            let nfls = nls << 1;
            let mut nxtpf = fbase as isize * nls as isize;
            let mut nxtnf = nxtpf + nfls as isize;

            let map_ls = map_ls << 1;
            let p_plane = prev.plane(plane).to_vec();
            let n_plane = next.plane(plane).to_vec();
            if (match1 >= 3 && field == 1) || (match1 < 3 && field != 1) {
                self.build_diff_map(
                    &p_plane, prvpf, pfls, &n_plane, nxtpf, nfls,
                    &mut mapp, map_off, map_ls, height, width, plane,
                );
            } else {
                self.build_diff_map(
                    &p_plane, prvnf, pfls, &n_plane, nxtnf, nfls,
                    &mut mapp, map_off + map_ls as isize, map_ls, height, width, plane,
                );
            }

            let mut y = 2;
            while y < stopy {
                if y0a == y1a || y < y0a || y > y1a {
                    for x in startx..stopx {
                        let x = x as isize;
                        let m0 = gat(&mapp, map_off + x);
                        let m1 = gat(&mapp, map_off + x + map_ls as isize);
                        if m0 > 0 || m1 > 0 {
                            let temp1 = i32::from(gat(&srcp, srcpf + x))
                                + (i32::from(gat(&srcp, srcf + x)) << 2)
                                + i32::from(gat(&srcp, srcnf + x));
                            let mut temp2 = (3 * (i32::from(gat(&p_plane, prvpf + x))
                                + i32::from(gat(&p_plane, prvnf + x)))
                                - temp1)
                                .abs();
                            if temp2 > 23 && ((m0 & 1) != 0 || (m1 & 1) != 0) {
                                accum_pc += temp2 as u64;
                            }
                            if temp2 > 42 {
                                if (m0 & 2) != 0 || (m1 & 2) != 0 {
                                    accum_pm += temp2 as u64;
                                }
                                if (m0 & 4) != 0 || (m1 & 4) != 0 {
                                    accum_pml += temp2 as u64;
                                }
                            }
                            temp2 = (3 * (i32::from(gat(&n_plane, nxtpf + x))
                                + i32::from(gat(&n_plane, nxtnf + x)))
                                - temp1)
                                .abs();
                            if temp2 > 23 && ((m0 & 1) != 0 || (m1 & 1) != 0) {
                                accum_nc += temp2 as u64;
                            }
                            if temp2 > 42 {
                                if (m0 & 2) != 0 || (m1 & 2) != 0 {
                                    accum_nm += temp2 as u64;
                                }
                                if (m0 & 4) != 0 || (m1 & 4) != 0 {
                                    accum_nml += temp2 as u64;
                                }
                            }
                        }
                    }
                }
                prvpf += pfls as isize;
                prvnf += pfls as isize;
                srcpf += sfls as isize;
                srcf += sfls as isize;
                srcnf += sfls as isize;
                nxtpf += nfls as isize;
                nxtnf += nfls as isize;
                map_off += map_ls as isize;
                y += 2;
            }
            self.map_data[plane] = mapp;
        }

        if accum_pm < 500 && accum_nm < 500 && (accum_pml >= 500 || accum_nml >= 500)
            && accum_pml.max(accum_nml) > 3 * accum_pml.min(accum_nml)
        {
            accum_pm = accum_pml;
            accum_nm = accum_nml;
        }

        let norm1 = (accum_pc as f32 / 6.0 + 0.5) as i32;
        let norm2 = (accum_nc as f32 / 6.0 + 0.5) as i32;
        let mtn1 = (accum_pm as f32 / 6.0 + 0.5) as i32;
        let mtn2 = (accum_nm as f32 / 6.0 + 0.5) as i32;
        let c1 = norm1.max(norm2) as f32 / norm1.min(norm2).max(1) as f32;
        let c2 = mtn1.max(mtn2) as f32 / mtn1.min(mtn2).max(1) as f32;
        let mr = mtn1.max(mtn2) as f32 / norm1.max(norm2).max(1) as f32;
        if ((mtn1 >= 500 || mtn2 >= 500) && (mtn1 * 2 < mtn2 || mtn2 * 2 < mtn1))
            || ((mtn1 >= 1000 || mtn2 >= 1000) && (mtn1 * 3 < mtn2 * 2 || mtn2 * 3 < mtn1 * 2))
            || ((mtn1 >= 2000 || mtn2 >= 2000) && (mtn1 * 5 < mtn2 * 4 || mtn2 * 5 < mtn1 * 4))
            || ((mtn1 >= 4000 || mtn2 >= 4000) && c2 > c1)
        {
            if mtn1 > mtn2 { match2 as i32 } else { match1 as i32 }
        } else if mr > 0.005 && mtn1.max(mtn2) > 150 && (mtn1 * 2 < mtn2 || mtn2 * 2 < mtn1) {
            if mtn1 > mtn2 { match2 as i32 } else { match1 as i32 }
        } else if norm1 > norm2 {
            match2 as i32
        } else {
            match1 as i32
        }
    }

    /// `copy_fields()`.
    fn copy_fields(&self, dst: &mut AVFrame, src: &AVFrame, field: i32, input: usize) {
        for plane in 0..4 {
            if !src.plane_exists(plane) || src.linesize[plane] == 0 {
                break;
            }
            let plane_h = self.get_height(src, plane, input);
            let nb_copy_fields = (plane_h >> 1) + if field != 0 { 0 } else { plane_h & 1 };
            let w = self.get_width(src, plane, input) * self.bpc;
            let sls = src.linesize[plane];
            let dls = dst.linesize[plane];
            let sp = src.plane(plane).to_vec();
            let dp = dst.plane_mut(plane);
            for row in 0..nb_copy_fields.max(0) {
                let so = (field + 2 * row) as isize * sls as isize;
                let dof = (field + 2 * row) as isize * dls as isize;
                for x in 0..w.max(0) as isize {
                    if let Some(d) = dp.get_mut((dof + x) as usize) {
                        *d = gat(&sp, so + x);
                    }
                }
            }
        }
    }

    /// `create_weave_frame()`.
    fn create_weave_frame(
        &mut self,
        m: usize,
        field: i32,
        input: usize,
    ) -> Result<AVFrame, i32> {
        if m == MC {
            let src = if input == INPUT_CLEANSRC { self.src2.as_ref() } else { self.src.as_ref() };
            return Ok(src.unwrap().clone_ref());
        }
        let (w, h, fmt) = (self.w, self.h, self.format);
        let mut dst = alloc_video_frame(fmt, w, h)?;
        let src = if input == INPUT_CLEANSRC {
            self.src2.as_ref().unwrap().clone_ref()
        } else {
            self.src.as_ref().unwrap().clone_ref()
        };
        av_frame_copy_props(&mut dst, &src);
        match m {
            MP => {
                self.copy_fields(&mut dst, &src, 1 - field, input);
                let prv = if input == INPUT_CLEANSRC { self.prv2.clone().unwrap() } else { self.prv.clone().unwrap() };
                self.copy_fields(&mut dst, &prv, field, input);
            }
            MN => {
                self.copy_fields(&mut dst, &src, 1 - field, input);
                let nxt = if input == INPUT_CLEANSRC { self.nxt2.clone().unwrap() } else { self.nxt.clone().unwrap() };
                self.copy_fields(&mut dst, &nxt, field, input);
            }
            MB => {
                self.copy_fields(&mut dst, &src, field, input);
                let prv = if input == INPUT_CLEANSRC { self.prv2.clone().unwrap() } else { self.prv.clone().unwrap() };
                self.copy_fields(&mut dst, &prv, 1 - field, input);
            }
            MU => {
                self.copy_fields(&mut dst, &src, field, input);
                let nxt = if input == INPUT_CLEANSRC { self.nxt2.clone().unwrap() } else { self.nxt.clone().unwrap() };
                self.copy_fields(&mut dst, &nxt, 1 - field, input);
            }
            _ => {}
        }
        Ok(dst)
    }

    /// `checkmm()`.
    fn checkmm(
        &mut self,
        combs: &mut [i32; 5],
        m1: usize,
        m2: usize,
        gen_frames: &mut [Option<AVFrame>; 5],
        field: i32,
    ) -> Result<usize, i32> {
        for mid in [m1, m2] {
            if combs[mid] < 0 {
                if gen_frames[mid].is_none() {
                    gen_frames[mid] = Some(self.create_weave_frame(mid, field, INPUT_MAIN)?);
                }
                let f = gen_frames[mid].as_ref().unwrap().clone_ref();
                combs[mid] = self.calc_combed_score(&f);
            }
        }
        if (combs[m2] * 3 < combs[m1]
            || (combs[m2] * 2 < combs[m1] && combs[m1] > self.combpel))
            && (combs[m2] - combs[m1]).abs() >= 30
            && combs[m2] < self.combpel
        {
            Ok(m2)
        } else {
            Ok(m1)
        }
    }

    /// One `filter_frame()` call: `frame` is `None` at EOF.
    pub fn filter_frame(&mut self, input: usize, in_frame: Option<AVFrame>) -> Result<Option<AVFrame>, i32> {
        {
            let (prv, src, nxt) = if input == INPUT_MAIN {
                (&mut self.prv, &mut self.src, &mut self.nxt)
            } else {
                (&mut self.prv2, &mut self.src2, &mut self.nxt2)
            };
            if !Self::slide(prv, src, nxt, in_frame) {
                return Ok(None);
            }
        }
        self.got_frame[input] = true;
        if !self.got_frame[INPUT_MAIN] || (self.ppsrc && !self.got_frame[INPUT_CLEANSRC]) {
            return Ok(None);
        }
        self.got_frame[INPUT_MAIN] = false;
        self.got_frame[INPUT_CLEANSRC] = false;

        let src = self.src.as_ref().unwrap().clone_ref();
        let order = if self.order != FM_PARITY_AUTO {
            self.order
        } else if src.flags & AV_FRAME_FLAG_INTERLACED != 0 {
            i32::from(src.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0)
        } else {
            1
        };
        let field = if self.field != FM_PARITY_AUTO { self.field } else { order };
        let fxo0m = [MP, MC, MN, MB, MU];
        let fxo1m = [MN, MC, MP, MU, MB];
        let fxo: &[usize; 5] = if field ^ order != 0 { &fxo1m } else { &fxo0m };

        let mut combs = [-1i32; 5];
        let mut gen_frames: [Option<AVFrame>; 5] = Default::default();

        if self.combdbg != 0 {
            for i in 0..5 {
                if i > MN && self.combdbg == COMBDBG_PCN {
                    break;
                }
                gen_frames[i] = Some(self.create_weave_frame(i, field, INPUT_MAIN)?);
                let f = gen_frames[i].as_ref().unwrap().clone_ref();
                combs[i] = self.calc_combed_score(&f);
            }
            self.logs.push(format!(
                "COMBS: {:3} {:3} {:3} {:3} {:3}",
                combs[0], combs[1], combs[2], combs[3], combs[4]
            ));
        } else {
            gen_frames[MC] = Some(src.clone_ref());
        }

        let mut m = self.compare_fields(fxo[MC], fxo[MP], field) as usize;
        if self.mode == MODE_PCN || self.mode == MODE_PCN_UB {
            m = self.compare_fields(m, fxo[MN], field) as usize;
        }

        let mut sc = false;
        if self.combmatch == COMBMATCH_SC {
            if self.lastn == self.frame_count_in - 1 {
                if self.lastscdiff > self.scthresh {
                    sc = true;
                }
            } else if Self::luma_abs_diff(self.prv.as_ref().unwrap(), &src) > self.scthresh {
                sc = true;
            }
            if !sc {
                self.lastn = self.frame_count_in;
                self.lastscdiff = Self::luma_abs_diff(&src, self.nxt.as_ref().unwrap());
                sc = self.lastscdiff > self.scthresh;
            }
        }

        if self.combmatch == COMBMATCH_FULL || (self.combmatch == COMBMATCH_SC && sc) {
            match self.mode {
                MODE_PC => {
                    let m2 = if m == fxo[MP] { fxo[MC] } else { fxo[MP] };
                    m = self.checkmm(&mut combs, m, m2, &mut gen_frames, field)?;
                }
                MODE_PC_N => {
                    m = self.checkmm(&mut combs, m, fxo[MN], &mut gen_frames, field)?;
                }
                MODE_PC_U => {
                    m = self.checkmm(&mut combs, m, fxo[MU], &mut gen_frames, field)?;
                }
                MODE_PC_N_UB => {
                    m = self.checkmm(&mut combs, m, fxo[MN], &mut gen_frames, field)?;
                    m = self.checkmm(&mut combs, m, fxo[MU], &mut gen_frames, field)?;
                    m = self.checkmm(&mut combs, m, fxo[MB], &mut gen_frames, field)?;
                }
                MODE_PCN => {
                    let m2 = if m == fxo[MP] { fxo[MC] } else { fxo[MP] };
                    m = self.checkmm(&mut combs, m, m2, &mut gen_frames, field)?;
                }
                MODE_PCN_UB => {
                    m = self.checkmm(&mut combs, m, fxo[MU], &mut gen_frames, field)?;
                    m = self.checkmm(&mut combs, m, fxo[MB], &mut gen_frames, field)?;
                }
                _ => {}
            }
        }

        let interlaced_frame = combs[m] >= self.combpel;
        if interlaced_frame && self.combmatch == COMBMATCH_FULL {
            m = MC;
        }

        let mut dst = if self.ppsrc {
            self.create_weave_frame(m, field, INPUT_CLEANSRC)?
        } else if gen_frames[m].is_none() {
            self.create_weave_frame(m, field, INPUT_MAIN)?
        } else {
            gen_frames[m].take().unwrap()
        };

        if interlaced_frame {
            dst.flags |= AV_FRAME_FLAG_INTERLACED;
            self.logs.push(format!(
                "Frame #{} at {} is still interlaced",
                self.frame_count_in,
                av_ts_make_time_string(src.pts, src.time_base)
            ));
            if field != 0 {
                dst.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
            } else {
                dst.flags &= !AV_FRAME_FLAG_TOP_FIELD_FIRST;
            }
        } else {
            dst.flags &= !AV_FRAME_FLAG_INTERLACED;
        }
        self.frame_count_in += 1;
        Ok(Some(dst))
    }

    /// The `SLIDING_FRAME_WINDOW` macro. Returns false when the window is
    /// still empty (the C `return 0` path).
    fn slide(
        prv: &mut Option<AVFrame>,
        src: &mut Option<AVFrame>,
        nxt: &mut Option<AVFrame>,
        in_frame: Option<AVFrame>,
    ) -> bool {
        prv.take();
        *prv = src.take();
        match in_frame {
            Some(f) => {
                *src = nxt.replace(f);
            }
            None => {
                *src = nxt.clone();
            }
        }
        if prv.is_none() {
            *prv = src.clone();
        }
        prv.is_some()
    }
}

impl FilterInstance for FieldMatchFilter {
    fn name(&self) -> &str {
        "fieldmatch"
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
        if !named_in(&d, FIELD_MATCH_FORMATS) {
            return Err(EINVAL);
        }
        self.config_input(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter_frame(INPUT_MAIN, Some(frame))?.ok_or(EAGAIN)
    }
}

/// `av_image_alloc()`: per-plane allocations with each linesize aligned.
fn alloc_image_planes(
    w: i32,
    h: i32,
    fmt: i32,
    align: i32,
) -> Result<([Vec<u8>; 4], [i32; 4]), i32> {
    let desc = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
    let mut linesizes = [0i32; 4];
    let mut planes: [Vec<u8>; 4] = Default::default();
    let base = rustmpeg_util::imgutils::av_image_fill_linesizes(fmt, w).map_err(|e| e.0)?;
    for p in 0..4 {
        if p >= desc.nb_components.max(0) as usize && p > 0 {
            break;
        }
        let mut ls = base[p];
        if ls <= 0 {
            break;
        }
        ls = (ls + align - 1) & !(align - 1);
        linesizes[p] = ls;
        let ph = if p != 0
            && desc.nb_components >= 3
            && !(desc.nb_components >= 4 && desc.comp[3].plane as usize == p)
        {
            ceil_rshift(h, desc.log2_chroma_h)
        } else {
            h
        };
        planes[p] = vec![0u8; (ls as i64 * ph as i64).max(0) as usize];
    }
    Ok((planes, linesizes))
}


// ============================================================= colorspace
//
// Port of `vf_colorspace.c` + `colorspace.c` + `colorspacedsp_template.c`
// + the `libavutil/csp.c` helpers it calls.

const AVCOL_PRI_BT709: i32 = 1;
const AVCOL_PRI_BT470M: i32 = 4;
const AVCOL_PRI_BT470BG: i32 = 5;
const AVCOL_PRI_SMPTE170M: i32 = 6;
const AVCOL_PRI_SMPTE240M: i32 = 7;
const AVCOL_PRI_FILM: i32 = 8;
const AVCOL_PRI_BT2020: i32 = 9;
const AVCOL_PRI_SMPTE428: i32 = 10;
const AVCOL_PRI_SMPTE431: i32 = 11;
const AVCOL_PRI_SMPTE432: i32 = 12;
const AVCOL_PRI_JEDEC_P22: i32 = 22;
const AVCOL_PRI_EBU3213: i32 = 22;
const AVCOL_PRI_V_GAMUT: i32 = 256;
const AVCOL_PRI_EXT_NB: i32 = 257;

const AVCOL_TRC_BT709: i32 = 1;
const AVCOL_TRC_GAMMA22: i32 = 4;
const AVCOL_TRC_GAMMA28: i32 = 5;
const AVCOL_TRC_SMPTE170M: i32 = 6;
const AVCOL_TRC_SMPTE240M: i32 = 7;
const AVCOL_TRC_LINEAR: i32 = 8;
const AVCOL_TRC_IEC61966_2_4: i32 = 11;
const AVCOL_TRC_IEC61966_2_1: i32 = 13;
const AVCOL_TRC_BT2020_10: i32 = 14;
const AVCOL_TRC_BT2020_12: i32 = 15;
const AVCOL_TRC_V_LOG: i32 = 256;
const AVCOL_TRC_EXT_NB: i32 = 257;

const AVCOL_SPC_RGB: i32 = 0;
const AVCOL_SPC_BT709: i32 = 1;
const AVCOL_SPC_FCC: i32 = 4;
const AVCOL_SPC_BT470BG: i32 = 5;
const AVCOL_SPC_SMPTE170M: i32 = 6;
const AVCOL_SPC_SMPTE240M: i32 = 7;
const AVCOL_SPC_YCGCO: i32 = 8;
const AVCOL_SPC_BT2020_NCL: i32 = 9;
const AVCOL_SPC_BT2020_CL: i32 = 10;
const AVCOL_SPC_NB: i32 = 18;

const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;
const AVCOL_RANGE_NB: i32 = 3;

const CS_UNSPECIFIED: i32 = 0;
const CS_BT470M: i32 = 1;
const CS_BT470BG: i32 = 2;
const CS_BT601_6_525: i32 = 3;
const CS_BT601_6_625: i32 = 4;
const CS_BT709: i32 = 5;
const CS_SMPTE170M: i32 = 6;
const CS_SMPTE240M: i32 = 7;
const CS_BT2020: i32 = 8;
const CS_NB: i32 = 9;

const DITHER_NONE: i32 = 0;
const DITHER_FSB: i32 = 1;

const WP_ADAPT_BRADFORD: i32 = 0;
const WP_ADAPT_VON_KRIES: i32 = 1;
const WP_ADAPT_IDENTITY: i32 = 2;

const CLIP_GAMUT_NONE: i32 = 0;
const CLIP_GAMUT_RGB: i32 = 1;

/// `default_trc[CS_NB + 1]`.
const DEFAULT_TRC: [i32; 10] = [
    AVCOL_TRC_UNSPECIFIED,
    AVCOL_TRC_GAMMA22,
    AVCOL_TRC_GAMMA28,
    AVCOL_TRC_SMPTE170M,
    AVCOL_TRC_SMPTE170M,
    AVCOL_TRC_BT709,
    AVCOL_TRC_SMPTE170M,
    AVCOL_TRC_SMPTE240M,
    AVCOL_TRC_BT2020_10,
    AVCOL_TRC_UNSPECIFIED,
];

/// `default_prm[CS_NB + 1]`.
const DEFAULT_PRM: [i32; 10] = [
    AVCOL_PRI_UNSPECIFIED,
    AVCOL_PRI_BT470M,
    AVCOL_PRI_BT470BG,
    AVCOL_PRI_SMPTE170M,
    AVCOL_PRI_BT470BG,
    AVCOL_PRI_BT709,
    AVCOL_PRI_SMPTE170M,
    AVCOL_PRI_SMPTE240M,
    AVCOL_PRI_BT2020,
    AVCOL_PRI_UNSPECIFIED,
];

/// `default_csp[CS_NB + 1]`.
const DEFAULT_CSP: [i32; 10] = [
    AVCOL_SPC_UNSPECIFIED,
    AVCOL_SPC_SMPTE170M,
    AVCOL_SPC_BT470BG,
    AVCOL_SPC_SMPTE170M,
    AVCOL_SPC_BT470BG,
    AVCOL_SPC_BT709,
    AVCOL_SPC_SMPTE170M,
    AVCOL_SPC_SMPTE240M,
    AVCOL_SPC_BT2020_NCL,
    AVCOL_SPC_UNSPECIFIED,
];

/// `AVRational` pair for whitepoint/primary coordinates.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct CspPoint {
    pub x: AVRational,
    pub y: AVRational,
}

/// `AVColorPrimariesDesc`.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct PrimariesDesc {
    pub wp: CspPoint,
    /// r, g, b.
    pub prim: [CspPoint; 3],
}

/// `AVLumaCoefficients`.
#[derive(Clone, Copy, PartialEq, Default)]
pub struct LumaCoefficients {
    pub cr: AVRational,
    pub cg: AVRational,
    pub cb: AVRational,
}

/// `AVR(d)` of `csp.c`.
fn avr(d: f64) -> AVRational {
    AVRational::new((d * 100000.0 + 0.5) as i32, 100000)
}

fn wp(x: f64, y: f64) -> CspPoint {
    CspPoint { x: avr(x), y: avr(y) }
}

fn pp(x: f64, y: f64) -> CspPoint {
    CspPoint { x: avr(x), y: avr(y) }
}

/// `av_csp_primaries_desc_from_id()`.
pub fn csp_primaries_desc_from_id(prm: i32) -> Option<PrimariesDesc> {
    let d = match prm {
        AVCOL_PRI_BT709 => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.640, 0.330), pp(0.300, 0.600), pp(0.150, 0.060)],
        },
        AVCOL_PRI_BT470M => PrimariesDesc {
            wp: wp(0.3100, 0.3160),
            prim: [pp(0.670, 0.330), pp(0.210, 0.710), pp(0.140, 0.080)],
        },
        AVCOL_PRI_BT470BG => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.640, 0.330), pp(0.290, 0.600), pp(0.150, 0.060)],
        },
        AVCOL_PRI_SMPTE170M => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.630, 0.340), pp(0.310, 0.595), pp(0.155, 0.070)],
        },
        AVCOL_PRI_SMPTE240M => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.630, 0.340), pp(0.310, 0.595), pp(0.155, 0.070)],
        },
        AVCOL_PRI_SMPTE428 => PrimariesDesc {
            wp: CspPoint { x: AVRational::new(1, 3), y: AVRational::new(1, 3) },
            prim: [pp(0.735, 0.265), pp(0.274, 0.718), pp(0.167, 0.009)],
        },
        AVCOL_PRI_SMPTE431 => PrimariesDesc {
            wp: wp(0.3140, 0.3510),
            prim: [pp(0.680, 0.320), pp(0.265, 0.690), pp(0.150, 0.060)],
        },
        AVCOL_PRI_SMPTE432 => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.680, 0.320), pp(0.265, 0.690), pp(0.150, 0.060)],
        },
        AVCOL_PRI_FILM => PrimariesDesc {
            wp: wp(0.3100, 0.3160),
            prim: [pp(0.681, 0.319), pp(0.243, 0.692), pp(0.145, 0.049)],
        },
        AVCOL_PRI_BT2020 => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.708, 0.292), pp(0.170, 0.797), pp(0.131, 0.046)],
        },
        AVCOL_PRI_JEDEC_P22 => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.630, 0.340), pp(0.295, 0.605), pp(0.155, 0.077)],
        },
        AVCOL_PRI_V_GAMUT => PrimariesDesc {
            wp: wp(0.3127, 0.3290),
            prim: [pp(0.730, 0.280), pp(0.165, 0.840), pp(0.100, -0.030)],
        },
        _ => return None,
    };
    Some(d)
}

/// `av_csp_luma_coeffs_from_avcsp()`.
pub fn csp_luma_coeffs_from_avcsp(csp: i32) -> Option<LumaCoefficients> {
    let c = match csp {
        AVCOL_SPC_RGB => LumaCoefficients { cr: avr(1.0), cg: avr(1.0), cb: avr(1.0) },
        AVCOL_SPC_BT709 => LumaCoefficients { cr: avr(0.2126), cg: avr(0.7152), cb: avr(0.0722) },
        AVCOL_SPC_FCC => LumaCoefficients { cr: avr(0.30), cg: avr(0.59), cb: avr(0.11) },
        AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => {
            LumaCoefficients { cr: avr(0.299), cg: avr(0.587), cb: avr(0.114) }
        }
        AVCOL_SPC_SMPTE240M => LumaCoefficients { cr: avr(0.212), cg: avr(0.701), cb: avr(0.087) },
        AVCOL_SPC_YCGCO => LumaCoefficients { cr: avr(0.25), cg: avr(0.5), cb: avr(0.25) },
        AVCOL_SPC_BT2020_NCL | AVCOL_SPC_BT2020_CL => {
            LumaCoefficients { cr: avr(0.2627), cg: avr(0.6780), cb: avr(0.0593) }
        }
        _ => return None,
    };
    Some(c)
}

/// `ff_matrix_invert_3x3()`.
fn matrix_invert_3x3(inp: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let m00 = inp[0][0];
    let m01 = inp[0][1];
    let m02 = inp[0][2];
    let m10 = inp[1][0];
    let m11 = inp[1][1];
    let m12 = inp[1][2];
    let m20 = inp[2][0];
    let m21 = inp[2][1];
    let m22 = inp[2][2];
    let mut out = [[0.0f64; 3]; 3];
    out[0][0] = m11 * m22 - m21 * m12;
    out[0][1] = -(m01 * m22 - m21 * m02);
    out[0][2] = m01 * m12 - m11 * m02;
    out[1][0] = -(m10 * m22 - m20 * m12);
    out[1][1] = m00 * m22 - m20 * m02;
    out[1][2] = -(m00 * m12 - m10 * m02);
    out[2][0] = m10 * m21 - m20 * m11;
    out[2][1] = -(m00 * m21 - m20 * m01);
    out[2][2] = m00 * m11 - m10 * m01;
    let mut det = m00 * out[0][0] + m10 * out[0][1] + m20 * out[0][2];
    det = 1.0 / det;
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] *= det;
        }
    }
    out
}

/// `ff_matrix_mul_3x3()`: `dst = src2 x src1`.
fn matrix_mul_3x3(src1: &[[f64; 3]; 3], src2: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut dst = [[0.0f64; 3]; 3];
    for m in 0..3 {
        for n in 0..3 {
            dst[m][n] = src2[m][0] * src1[0][n] + src2[m][1] * src1[1][n] + src2[m][2] * src1[2][n];
        }
    }
    dst
}

/// `ff_matrix_mul_3x3_vec()`: `dst = vec x mat`.
fn matrix_mul_3x3_vec(vec: &[f64; 3], mat: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut dst = [0.0f64; 3];
    for m in 0..3 {
        dst[m] = vec[0] * mat[m][0] + vec[1] * mat[m][1] + vec[2] * mat[m][2];
    }
    dst
}

/// `ff_fill_rgb2xyz_table()`.
fn fill_rgb2xyz_table(coeffs: &[CspPoint; 3], wpnt: &CspPoint) -> [[f64; 3]; 3] {
    let xr = coeffs[0].x.q2d();
    let yr = coeffs[0].y.q2d();
    let xg = coeffs[1].x.q2d();
    let yg = coeffs[1].y.q2d();
    let xb = coeffs[2].x.q2d();
    let yb = coeffs[2].y.q2d();
    let xw = wpnt.x.q2d();
    let yw = wpnt.y.q2d();
    let mut rgb2xyz = [[0.0f64; 3]; 3];
    rgb2xyz[0][0] = xr / yr;
    rgb2xyz[0][1] = xg / yg;
    rgb2xyz[0][2] = xb / yb;
    rgb2xyz[1][0] = 1.0;
    rgb2xyz[1][1] = 1.0;
    rgb2xyz[1][2] = 1.0;
    rgb2xyz[2][0] = (1.0 - xr - yr) / yr;
    rgb2xyz[2][1] = (1.0 - xg - yg) / yg;
    rgb2xyz[2][2] = (1.0 - xb - yb) / yb;
    let i = matrix_invert_3x3(&rgb2xyz);
    let zw = 1.0 - xw - yw;
    let sr = i[0][0] * xw + i[0][1] * yw + i[0][2] * zw;
    let sg = i[1][0] * xw + i[1][1] * yw + i[1][2] * zw;
    let sb = i[2][0] * xw + i[2][1] * yw + i[2][2] * zw;
    rgb2xyz[0][0] *= sr;
    rgb2xyz[0][1] *= sg;
    rgb2xyz[0][2] *= sb;
    rgb2xyz[1][0] *= sr;
    rgb2xyz[1][1] *= sg;
    rgb2xyz[1][2] *= sb;
    rgb2xyz[2][0] *= sr;
    rgb2xyz[2][1] *= sg;
    rgb2xyz[2][2] *= sb;
    rgb2xyz
}

/// `ff_fill_rgb2yuv_table()`.
fn fill_rgb2yuv_table(coeffs: &LumaCoefficients) -> [[f64; 3]; 3] {
    let cr = coeffs.cr.q2d();
    let cg = coeffs.cg.q2d();
    let cb = coeffs.cb.q2d();
    if cr == 0.25 && cg == 0.5 && cb == 0.25 {
        return [
            [0.25, 0.5, 0.25],
            [-0.25, 0.5, -0.25],
            [0.5, 0.0, -0.5],
        ];
    }
    if cr == 1.0 && cg == 1.0 && cb == 1.0 {
        return [[0.0, 1.0, 0.0], [0.0, -0.5, 0.5], [0.5, -0.5, 0.0]];
    }
    let mut rgb2yuv = [[0.0f64; 3]; 3];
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

/// `struct TransferCharacteristics`.
#[derive(Clone, Copy, PartialEq, Default)]
struct TransferCharacteristics {
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
}

/// `transfer_characteristics[]` (16 entries, the tail is empty).
fn get_transfer_characteristics(trc: i32) -> Option<TransferCharacteristics> {
    const T: [TransferCharacteristics; 16] = [
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // 0
        TransferCharacteristics { alpha: 1.099, beta: 0.018, gamma: 0.45, delta: 4.5 }, // BT709
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // unspecified
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // reserved
        TransferCharacteristics { alpha: 1.0, beta: 0.0, gamma: 1.0 / 2.2, delta: 0.0 }, // GAMMA22
        TransferCharacteristics { alpha: 1.0, beta: 0.0, gamma: 1.0 / 2.8, delta: 0.0 }, // GAMMA28
        TransferCharacteristics { alpha: 1.099, beta: 0.018, gamma: 0.45, delta: 4.5 }, // SMPTE170M
        TransferCharacteristics { alpha: 1.1115, beta: 0.0228, gamma: 0.45, delta: 4.0 }, // SMPTE240M
        TransferCharacteristics { alpha: 1.0, beta: 0.0, gamma: 1.0, delta: 0.0 }, // LINEAR
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // 9
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // 10
        TransferCharacteristics { alpha: 1.099, beta: 0.018, gamma: 0.45, delta: 4.5 }, // IEC61966_2_4
        TransferCharacteristics { alpha: 0.0, beta: 0.0, gamma: 0.0, delta: 0.0 }, // 12
        TransferCharacteristics { alpha: 1.055, beta: 0.0031308, gamma: 1.0 / 2.4, delta: 12.92 }, // srgb
        TransferCharacteristics { alpha: 1.099, beta: 0.018, gamma: 0.45, delta: 4.5 }, // BT2020_10
        TransferCharacteristics { alpha: 1.0993, beta: 0.0181, gamma: 0.45, delta: 4.5 }, // BT2020_12
    ];
    if !(0..16).contains(&trc) {
        return None;
    }
    let c = T[trc as usize];
    if c.alpha == 0.0 { None } else { Some(c) }
}


/// `colorspace`'s accepted input/output formats (`pix_fmts[]`).
pub const COLORSPACE_FORMATS: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p",
    "yuv420p10le", "yuv422p10le", "yuv444p10le",
    "yuv420p12le", "yuv422p12le", "yuv444p12le",
    "yuvj420p", "yuvj422p", "yuvj444p",
];

/// The `format` option's named unit constants.
pub const COLORSPACE_OUT_FORMATS: &[&str] = &[
    "yuv420p", "yuv420p10le", "yuv420p12le",
    "yuv422p", "yuv422p10le", "yuv422p12le",
    "yuv444p", "yuv444p10le", "yuv444p12le",
];

/// `AVERROR_PATCHWELCOME` (`FFERRTAG('P','A','W','E')`).
const AVERROR_PATCHWELCOME: i32 = -0x4557_4150;

/// `vf_colorspace.c`.
pub struct ColorSpaceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    // options
    /// `all` option.
    pub user_all: i32,
    /// `iall` option.
    pub user_iall: i32,
    /// `space` option.
    pub user_csp: i32,
    /// `range` option.
    pub user_rng: i32,
    /// `primaries` option.
    pub user_prm: i32,
    /// `trc` option.
    pub user_trc: i32,
    /// `format` option.
    pub user_format: i32,
    /// `ispace` option.
    pub user_icsp: i32,
    /// `irange` option.
    pub user_irng: i32,
    /// `iprimaries` option.
    pub user_iprm: i32,
    /// `itrc` option.
    pub user_itrc: i32,
    /// `fast` option.
    pub fast_mode: bool,
    /// `dither` option.
    pub dither: i32,
    /// `wpadapt` option.
    pub wp_adapt: i32,
    /// `clipgamut` option.
    pub clip_gamut: i32,
    // state
    in_csp: i32,
    /// Output colorspace (`s->out_csp`).
    pub out_csp: i32,
    in_rng: i32,
    out_rng: i32,
    in_trc: i32,
    out_trc: i32,
    in_prm: i32,
    out_prm: i32,
    rgb: [Vec<i16>; 3],
    rgb_stride: usize,
    rgb_sz: usize,
    dither_scratch: [[Vec<i32>; 2]; 3],
    in_primaries: Option<PrimariesDesc>,
    out_primaries: Option<PrimariesDesc>,
    lrgb2lrgb_passthrough: bool,
    lrgb2lrgb_coeffs: [[[i16; 8]; 3]; 3],
    in_txchr: Option<TransferCharacteristics>,
    out_txchr: Option<TransferCharacteristics>,
    rgb2rgb_passthrough: bool,
    lin_lut: Vec<i16>,
    in_lumacoef: Option<LumaCoefficients>,
    out_lumacoef: Option<LumaCoefficients>,
    yuv2yuv_passthrough: bool,
    yuv2yuv_fastmode: bool,
    yuv2rgb_coeffs: [[[i16; 8]; 3]; 3],
    rgb2yuv_coeffs: [[[i16; 8]; 3]; 3],
    yuv2yuv_coeffs: [[[i16; 8]; 3]; 3],
    yuv_offset: [[i16; 8]; 2],
    yuv2rgb_dbl_coeffs: [[f64; 3]; 3],
    rgb2yuv_dbl_coeffs: [[f64; 3]; 3],
    in_y_rng: i32,
    in_uv_rng: i32,
    out_y_rng: i32,
    out_uv_rng: i32,
    did_warn_range: bool,
    in_w: i32,
    in_h: i32,
    in_format: i32,
    configured: bool,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl ColorSpaceFilter {
    /// Parse `colorspace` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            user_all: CS_UNSPECIFIED,
            user_iall: CS_UNSPECIFIED,
            user_csp: AVCOL_SPC_UNSPECIFIED,
            user_rng: AVCOL_RANGE_UNSPECIFIED,
            user_prm: AVCOL_PRI_UNSPECIFIED,
            user_trc: AVCOL_TRC_UNSPECIFIED,
            user_format: AV_PIX_FMT_NONE,
            user_icsp: AVCOL_SPC_UNSPECIFIED,
            user_irng: AVCOL_RANGE_UNSPECIFIED,
            user_iprm: AVCOL_PRI_UNSPECIFIED,
            user_itrc: AVCOL_TRC_UNSPECIFIED,
            fast_mode: false,
            dither: DITHER_NONE,
            wp_adapt: WP_ADAPT_BRADFORD,
            clip_gamut: CLIP_GAMUT_NONE,
            in_csp: 0,
            out_csp: 0,
            in_rng: 0,
            out_rng: 0,
            in_trc: 0,
            out_trc: 0,
            in_prm: 0,
            out_prm: 0,
            rgb: Default::default(),
            rgb_stride: 0,
            rgb_sz: 0,
            dither_scratch: Default::default(),
            in_primaries: None,
            out_primaries: None,
            lrgb2lrgb_passthrough: false,
            lrgb2lrgb_coeffs: [[[0; 8]; 3]; 3],
            in_txchr: None,
            out_txchr: None,
            rgb2rgb_passthrough: false,
            lin_lut: Vec::new(),
            in_lumacoef: None,
            out_lumacoef: None,
            yuv2yuv_passthrough: false,
            yuv2yuv_fastmode: false,
            yuv2rgb_coeffs: [[[0; 8]; 3]; 3],
            rgb2yuv_coeffs: [[[0; 8]; 3]; 3],
            yuv2yuv_coeffs: [[[0; 8]; 3]; 3],
            yuv_offset: [[0; 8]; 2],
            yuv2rgb_dbl_coeffs: [[0.0; 3]; 3],
            rgb2yuv_dbl_coeffs: [[0.0; 3]; 3],
            in_y_rng: 0,
            in_uv_rng: 0,
            out_y_rng: 0,
            out_uv_rng: 0,
            did_warn_range: false,
            in_w: 0,
            in_h: 0,
            in_format: -1,
            configured: false,
            logs: Vec::new(),
        });
        let positional = [
            "all", "space", "range", "primaries", "trc", "format", "fast", "dither", "wpadapt",
            "clipgamut", "iall", "ispace", "irange", "iprimaries", "itrc",
        ];
        let all_names: &[(&str, f64)] = &[
            ("bt470m", 1.0), ("bt470bg", 2.0), ("bt601-6-525", 3.0), ("bt601-6-625", 4.0),
            ("bt709", 5.0), ("smpte170m", 6.0), ("smpte240m", 7.0), ("bt2020", 8.0),
        ];
        let csp_names: &[(&str, f64)] = &[
            ("bt709", 1.0), ("fcc", 4.0), ("bt470bg", 5.0), ("smpte170m", 6.0),
            ("smpte240m", 7.0), ("ycgco", 8.0), ("gbr", 0.0), ("bt2020nc", 9.0),
            ("bt2020ncl", 9.0),
        ];
        let rng_names: &[(&str, f64)] = &[("tv", 1.0), ("mpeg", 1.0), ("pc", 2.0), ("jpeg", 2.0)];
        let prm_names: &[(&str, f64)] = &[
            ("bt709", 1.0), ("bt470m", 4.0), ("bt470bg", 5.0), ("smpte170m", 6.0),
            ("smpte240m", 7.0), ("smpte428", 10.0), ("film", 8.0), ("smpte431", 11.0),
            ("smpte432", 12.0), ("bt2020", 9.0), ("jedec-p22", 22.0), ("ebu3213", 22.0),
            ("vgamut", 256.0),
        ];
        let trc_names: &[(&str, f64)] = &[
            ("bt709", 1.0), ("bt470m", 4.0), ("gamma22", 4.0), ("bt470bg", 5.0),
            ("gamma28", 5.0), ("smpte170m", 6.0), ("smpte240m", 7.0), ("linear", 8.0),
            ("srgb", 13.0), ("iec61966-2-1", 13.0), ("xvycc", 11.0), ("iec61966-2-4", 11.0),
            ("bt2020-10", 14.0), ("bt2020-12", 15.0), ("vlog", 256.0),
        ];
        let fmt_names: Vec<(&str, f64)> = COLORSPACE_OUT_FORMATS
            .iter()
            .map(|n| (*n, rustmpeg_util::pixfmt::av_pix_fmt_from_name(n).unwrap_or(-1) as f64))
            .collect();
        walk_opts(args, &positional, |key, val| {
            match key {
                "all" => {
                    s.user_all = parse_int_unit_opt(val, 0.0, 8.0, 0.0, all_names)?;
                }
                "space" => {
                    s.user_csp = parse_int_unit_opt(val, 0.0, 17.0, 2.0, csp_names)?;
                }
                "range" => {
                    s.user_rng = parse_int_unit_opt(val, 0.0, 2.0, 0.0, rng_names)?;
                }
                "primaries" => {
                    s.user_prm = parse_int_unit_opt(val, 0.0, 256.0, 2.0, prm_names)?;
                }
                "trc" => {
                    s.user_trc = parse_int_unit_opt(val, 0.0, 256.0, 2.0, trc_names)?;
                }
                "format" => {
                    s.user_format = parse_int_unit_opt(val, -1.0, 161.0, -1.0, &fmt_names)?;
                }
                "fast" => s.fast_mode = parse_bool_opt(val)?,
                "dither" => {
                    s.dither = parse_int_unit_opt(
                        val, 0.0, 1.0, 0.0, &[("none", 0.0), ("fsb", 1.0)],
                    )?;
                }
                "wpadapt" => {
                    s.wp_adapt = parse_int_unit_opt(
                        val, 0.0, 2.0, 0.0,
                        &[("bradford", 0.0), ("vonkries", 1.0), ("identity", 2.0)],
                    )?;
                }
                "clipgamut" => {
                    s.clip_gamut = parse_int_unit_opt(
                        val, 0.0, 1.0, 0.0, &[("none", 0.0), ("rgb", 1.0)],
                    )?;
                }
                "iall" => {
                    s.user_iall = parse_int_unit_opt(val, 0.0, 8.0, 0.0, all_names)?;
                }
                "ispace" => {
                    s.user_icsp = parse_int_unit_opt(val, 0.0, 17.0, 2.0, csp_names)?;
                }
                "irange" => {
                    s.user_irng = parse_int_unit_opt(val, 0.0, 2.0, 0.0, rng_names)?;
                }
                "iprimaries" => {
                    s.user_iprm = parse_int_unit_opt(val, 0.0, 256.0, 2.0, prm_names)?;
                }
                "itrc" => {
                    s.user_itrc = parse_int_unit_opt(val, 0.0, 256.0, 2.0, trc_names)?;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.in_pads[0].formats = COLORSPACE_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        s.out_pads[0].formats = s.in_pads[0].formats.clone();
        Ok(s)
    }

    /// `init()`: resolve the output colorspace and its luma coefficients.
    pub fn init(&mut self) -> Result<(), i32> {
        self.out_csp = if self.user_csp == AVCOL_SPC_UNSPECIFIED {
            DEFAULT_CSP[self.user_all.min(CS_NB) as usize]
        } else {
            self.user_csp
        };
        self.out_lumacoef = csp_luma_coeffs_from_avcsp(self.out_csp);
        if self.out_lumacoef.is_none() {
            let msg = if self.out_csp == AVCOL_SPC_UNSPECIFIED {
                if self.user_all == CS_UNSPECIFIED {
                    "Please specify output colorspace".to_string()
                } else {
                    format!("Unsupported output color property {}", self.user_all)
                }
            } else {
                format!("Unsupported output colorspace {} ({})", self.out_csp, color_space_name(self.out_csp))
            };
            self.logs.push(msg);
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `config_props()`: odd sizes are rejected.
    pub fn config_props(&mut self, link: &Link) -> Result<(), i32> {
        if link.w % 2 != 0 || link.h % 2 != 0 {
            self.logs.push(format!("Invalid odd size ({}x{})", link.w, link.h));
            return Err(AVERROR_PATCHWELCOME);
        }
        self.in_w = link.w;
        self.in_h = link.h;
        self.in_format = link.format;
        Ok(())
    }

    /// `get_range_off()`.
    fn get_range_off(&mut self, rng: i32, depth: i32) -> Result<(i32, i32, i32), i32> {
        let (off, y_rng, uv_rng);
        match rng {
            AVCOL_RANGE_UNSPECIFIED | AVCOL_RANGE_MPEG => {
                if rng == AVCOL_RANGE_UNSPECIFIED && !self.did_warn_range {
                    self.logs
                        .push("Input range not set, assuming tv/mpeg".to_string());
                    self.did_warn_range = true;
                }
                off = 16 << (depth - 8);
                y_rng = 219 << (depth - 8);
                uv_rng = 224 << (depth - 8);
            }
            AVCOL_RANGE_JPEG => {
                off = 0;
                y_rng = (256 << (depth - 8)) - 1;
                uv_rng = y_rng;
            }
            _ => return Err(EINVAL),
        }
        Ok((off, y_rng, uv_rng))
    }

    /// `fill_gamma_table()`.
    fn fill_gamma_table(&mut self) {
        let in_c = self.in_txchr.unwrap();
        let out_c = self.out_txchr.unwrap();
        let in_ialpha = 1.0 / in_c.alpha;
        let in_igamma = 1.0 / in_c.gamma;
        let in_idelta = 1.0 / in_c.delta;
        let clip_gamut = self.clip_gamut == CLIP_GAMUT_RGB;
        let mut lut = vec![0i16; 32768 * 2];
        for n in 0..32768 {
            let v = (n as f64 - 2048.0) / 28672.0;
            // delinearize
            let d = if v <= -out_c.beta {
                -out_c.alpha * (-v).powf(out_c.gamma) + (out_c.alpha - 1.0)
            } else if v < out_c.beta {
                out_c.delta * v
            } else {
                out_c.alpha * v.powf(out_c.gamma) - (out_c.alpha - 1.0)
            };
            let d_rounded = llrint(d * 28672.0) as i32;
            lut[32768 + n] = if clip_gamut {
                d_rounded.clamp(0, 28672) as i16
            } else {
                clip_int16(d_rounded) as i16
            };
            // linearize
            let l = if v <= -in_c.beta * in_c.delta {
                -((1.0 - in_c.alpha - v) * in_ialpha).powf(in_igamma)
            } else if v < in_c.beta * in_c.delta {
                v * in_idelta
            } else {
                ((v + in_c.alpha - 1.0) * in_ialpha).powf(in_igamma)
            };
            let l_rounded = llrint(l * 28672.0) as i32;
            lut[n] = if clip_gamut {
                l_rounded.clamp(0, 28672) as i16
            } else {
                clip_int16(l_rounded) as i16
            };
        }
        self.lin_lut = lut;
    }

    /// `fill_whitepoint_conv_table()`.
    fn fill_whitepoint_conv_table(
        wp_adapt: i32,
        wp_src: &CspPoint,
        wp_dst: &CspPoint,
    ) -> [[f64; 3]; 3] {
        let ma: [[f64; 3]; 3] = if wp_adapt == WP_ADAPT_BRADFORD {
            [
                [0.8951, 0.2664, -0.1614],
                [-0.7502, 1.7135, 0.0367],
                [0.0389, -0.0685, 1.0296],
            ]
        } else {
            [
                [0.40024, 0.70760, -0.08081],
                [-0.22630, 1.16532, 0.04570],
                [0.00000, 0.00000, 0.91822],
            ]
        };
        let xw_src = wp_src.x.q2d();
        let yw_src = wp_src.y.q2d();
        let xw_dst = wp_dst.x.q2d();
        let yw_dst = wp_dst.y.q2d();
        let zw_src = 1.0 - xw_src - yw_src;
        let zw_dst = 1.0 - xw_dst - yw_dst;
        let mai = matrix_invert_3x3(&ma);
        let rs = ma[0][0] * xw_src + ma[0][1] * yw_src + ma[0][2] * zw_src;
        let gs = ma[1][0] * xw_src + ma[1][1] * yw_src + ma[1][2] * zw_src;
        let bs = ma[2][0] * xw_src + ma[2][1] * yw_src + ma[2][2] * zw_src;
        let rd = ma[0][0] * xw_dst + ma[0][1] * yw_dst + ma[0][2] * zw_dst;
        let gd = ma[1][0] * xw_dst + ma[1][1] * yw_dst + ma[1][2] * zw_dst;
        let bd = ma[2][0] * xw_dst + ma[2][1] * yw_dst + ma[2][2] * zw_dst;
        let mut fac = [[0.0f64; 3]; 3];
        fac[0][0] = rd / rs;
        fac[1][1] = gd / gs;
        fac[2][2] = bd / bs;
        let tmp = matrix_mul_3x3(&ma, &fac);
        matrix_mul_3x3(&tmp, &mai)
    }


    /// `create_filtergraph()` (always recomputed; the C cache only skips
    /// identical work).
    fn create_filtergraph(&mut self, in_frame: &AVFrame, out: &AVFrame) -> Result<(), i32> {
        let in_desc = *av_pix_fmt_desc_get(in_frame.format).ok_or(EINVAL)?;
        let out_desc = *av_pix_fmt_desc_get(out.format).ok_or(EINVAL)?;
        if !colorspace_supported_format(&in_desc) {
            self.logs.push(format!(
                "Unsupported input format {} ({}) or bitdepth ({})",
                in_frame.format,
                pix_fmt_name(in_frame.format),
                in_desc.comp[0].depth
            ));
            return Err(EINVAL);
        }
        if !colorspace_supported_format(&out_desc) {
            self.logs.push(format!(
                "Unsupported output format {} ({}) or bitdepth ({})",
                out.format,
                pix_fmt_name(out.format),
                out_desc.comp[0].depth
            ));
            return Err(EINVAL);
        }
        if in_desc.comp[0].depth != 8 || out_desc.comp[0].depth != 8 {
            self.logs.push(
                "colorspace: only the 8-bit paths are implemented in this port".to_string(),
            );
            return Err(EINVAL);
        }

        // primaries
        self.in_prm = in_frame.color_primaries;
        if self.user_iall != CS_UNSPECIFIED {
            self.in_prm = DEFAULT_PRM[(self.user_iall).min(CS_NB) as usize];
        }
        if self.user_iprm != AVCOL_PRI_UNSPECIFIED {
            self.in_prm = self.user_iprm;
        }
        self.in_primaries = csp_primaries_desc_from_id(self.in_prm);
        if self.in_primaries.is_none() {
            self.logs.push(format!(
                "Unsupported input primaries {} ({})",
                self.in_prm,
                color_primaries_name(self.in_prm)
            ));
            return Err(EINVAL);
        }
        self.out_prm = out.color_primaries;
        self.out_primaries = csp_primaries_desc_from_id(self.out_prm);
        if self.out_primaries.is_none() {
            let msg = if self.out_prm == AVCOL_PRI_UNSPECIFIED {
                if self.user_all == CS_UNSPECIFIED {
                    "Please specify output primaries".to_string()
                } else {
                    format!("Unsupported output color property {}", self.user_all)
                }
            } else {
                format!(
                    "Unsupported output primaries {} ({})",
                    self.out_prm,
                    color_primaries_name(self.out_prm)
                )
            };
            self.logs.push(msg);
            return Err(EINVAL);
        }
        self.lrgb2lrgb_passthrough = self.in_primaries == self.out_primaries;
        if !self.lrgb2lrgb_passthrough {
            let ip = self.in_primaries.unwrap();
            let op = self.out_primaries.unwrap();
            let mut rgb2xyz = fill_rgb2xyz_table(&op.prim, &op.wp);
            let xyz2rgb = matrix_invert_3x3(&rgb2xyz);
            rgb2xyz = fill_rgb2xyz_table(&ip.prim, &ip.wp);
            let rgb2rgb = if ip.wp != op.wp && self.wp_adapt != WP_ADAPT_IDENTITY {
                let wpconv = Self::fill_whitepoint_conv_table(self.wp_adapt, &ip.wp, &op.wp);
                let tmp = matrix_mul_3x3(&rgb2xyz, &wpconv);
                matrix_mul_3x3(&tmp, &xyz2rgb)
            } else {
                matrix_mul_3x3(&rgb2xyz, &xyz2rgb)
            };
            for m in 0..3 {
                for n in 0..3 {
                    self.lrgb2lrgb_coeffs[m][n][0] = llrint(16384.0 * rgb2rgb[m][n]) as i16;
                    for o in 1..8 {
                        self.lrgb2lrgb_coeffs[m][n][o] = self.lrgb2lrgb_coeffs[m][n][0];
                    }
                }
            }
        }

        // transfer characteristics
        self.in_trc = in_frame.color_trc;
        if self.user_iall != CS_UNSPECIFIED {
            self.in_trc = DEFAULT_TRC[(self.user_iall).min(CS_NB) as usize];
        }
        if self.user_itrc != AVCOL_TRC_UNSPECIFIED {
            self.in_trc = self.user_itrc;
        }
        self.in_txchr = get_transfer_characteristics(self.in_trc);
        if self.in_txchr.is_none() {
            self.logs.push(format!(
                "Unsupported input transfer characteristics {} ({})",
                self.in_trc,
                color_transfer_name(self.in_trc)
            ));
            return Err(EINVAL);
        }
        self.out_trc = out.color_trc;
        self.out_txchr = get_transfer_characteristics(self.out_trc);
        if self.out_txchr.is_none() {
            let msg = if self.out_trc == AVCOL_TRC_UNSPECIFIED {
                if self.user_all == CS_UNSPECIFIED {
                    "Please specify output transfer characteristics".to_string()
                } else {
                    format!("Unsupported output color property {}", self.user_all)
                }
            } else {
                format!(
                    "Unsupported output transfer characteristics {} ({})",
                    self.out_trc,
                    color_transfer_name(self.out_trc)
                )
            };
            self.logs.push(msg);
            return Err(EINVAL);
        }
        self.rgb2rgb_passthrough = self.fast_mode
            || (self.lrgb2lrgb_passthrough && self.in_txchr == self.out_txchr);
        if !self.rgb2rgb_passthrough {
            self.fill_gamma_table();
        }

        // luma coefficients
        self.in_csp = in_frame.colorspace;
        if self.user_iall != CS_UNSPECIFIED {
            self.in_csp = DEFAULT_CSP[(self.user_iall).min(CS_NB) as usize];
        }
        if self.user_icsp != AVCOL_SPC_UNSPECIFIED {
            self.in_csp = self.user_icsp;
        }
        self.in_rng = in_frame.color_range;
        if self.user_irng != AVCOL_RANGE_UNSPECIFIED {
            self.in_rng = self.user_irng;
        }
        self.in_lumacoef = csp_luma_coeffs_from_avcsp(self.in_csp);
        if self.in_lumacoef.is_none() {
            self.logs.push(format!(
                "Unsupported input colorspace {} ({})",
                self.in_csp,
                color_space_name(self.in_csp)
            ));
            return Err(EINVAL);
        }
        self.out_rng = out.color_range;

        let fmt_identical = in_desc.log2_chroma_h == out_desc.log2_chroma_h
            && in_desc.log2_chroma_w == out_desc.log2_chroma_w;
        self.yuv2yuv_fastmode = self.rgb2rgb_passthrough && fmt_identical;
        self.yuv2yuv_passthrough = self.yuv2yuv_fastmode
            && self.in_rng == self.out_rng
            && self.in_lumacoef == self.out_lumacoef
            && in_desc.comp[0].depth == out_desc.comp[0].depth;
        if self.yuv2yuv_passthrough {
            return Ok(());
        }

        let depth = in_desc.comp[0].depth;
        let (off, y_rng, uv_rng) = self.get_range_off(self.in_rng, depth)?;
        self.in_y_rng = y_rng;
        self.in_uv_rng = uv_rng;
        for n in 0..8 {
            self.yuv_offset[0][n] = off as i16;
        }
        let rgb2yuv = fill_rgb2yuv_table(&self.in_lumacoef.unwrap());
        let yuv2rgb = matrix_invert_3x3(&rgb2yuv);
        self.yuv2rgb_dbl_coeffs = yuv2rgb;
        let bits = 1i64 << (depth - 1);
        for n in 0..3 {
            let mut in_rng = self.in_y_rng;
            for m in 0..3 {
                self.yuv2rgb_coeffs[n][m][0] =
                    llrint(28672.0 * bits as f64 * yuv2rgb[n][m] / f64::from(in_rng)) as i16;
                for o in 1..8 {
                    self.yuv2rgb_coeffs[n][m][o] = self.yuv2rgb_coeffs[n][m][0];
                }
                in_rng = self.in_uv_rng;
            }
        }

        let (off, y_rng, uv_rng) = self.get_range_off(self.out_rng, depth)?;
        self.out_y_rng = y_rng;
        self.out_uv_rng = uv_rng;
        for n in 0..8 {
            self.yuv_offset[1][n] = off as i16;
        }
        let rgb2yuv = fill_rgb2yuv_table(&self.out_lumacoef.unwrap());
        self.rgb2yuv_dbl_coeffs = rgb2yuv;
        let bits = 1i64 << (29 - depth);
        let mut out_rng = self.out_y_rng;
        for n in 0..3 {
            for m in 0..3 {
                self.rgb2yuv_coeffs[n][m][0] =
                    llrint(bits as f64 * f64::from(out_rng) * rgb2yuv[n][m] / 28672.0) as i16;
                for o in 1..8 {
                    self.rgb2yuv_coeffs[n][m][o] = self.rgb2yuv_coeffs[n][m][0];
                }
            }
            out_rng = self.out_uv_rng;
        }

        if self.yuv2yuv_fastmode {
            let idepth = in_desc.comp[0].depth;
            let odepth = out_desc.comp[0].depth;
            let yuv2rgb = self.yuv2rgb_dbl_coeffs;
            let rgb2yuv = self.rgb2yuv_dbl_coeffs;
            let yuv2yuv = matrix_mul_3x3(&yuv2rgb, &rgb2yuv);
            let mut out_rng = self.out_y_rng;
            for m in 0..3 {
                let mut in_rng = self.in_y_rng;
                for n in 0..3 {
                    self.yuv2yuv_coeffs[m][n][0] = llrint(
                        16384.0 * yuv2yuv[m][n] * f64::from(out_rng) * (1i64 << idepth) as f64
                            / (f64::from(in_rng) * (1i64 << odepth) as f64),
                    ) as i16;
                    for o in 1..8 {
                        self.yuv2yuv_coeffs[m][n][o] = self.yuv2yuv_coeffs[m][n][0];
                    }
                    in_rng = self.in_uv_rng;
                }
                out_rng = self.out_uv_rng;
            }
        }
        Ok(())
    }


    /// `filter_frame()`: allocate the output frame, derive its color tags and
    /// run the conversion.
    pub fn filter(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        let out_fmt = if self.user_format != AV_PIX_FMT_NONE {
            self.user_format
        } else {
            in_frame.format
        };
        let out_desc = *av_pix_fmt_desc_get(out_fmt).ok_or(EINVAL)?;
        let mut out = alloc_video_frame(out_fmt, in_frame.width, in_frame.height)?;
        av_frame_copy_props(&mut out, &in_frame);
        out.colorspace = self.out_csp;
        out.color_range = if self.user_rng == AVCOL_RANGE_UNSPECIFIED {
            in_frame.color_range
        } else {
            self.user_rng
        };
        out.color_primaries = if self.user_prm == AVCOL_PRI_UNSPECIFIED {
            DEFAULT_PRM[(self.user_all).min(CS_NB) as usize]
        } else {
            self.user_prm
        };
        if self.user_trc == AVCOL_TRC_UNSPECIFIED {
            out.color_trc = DEFAULT_TRC[(self.user_all).min(CS_NB) as usize];
            if out.color_trc == AVCOL_TRC_BT2020_10 && out_desc.comp[0].depth >= 12 {
                out.color_trc = AVCOL_TRC_BT2020_12;
            }
        } else {
            out.color_trc = self.user_trc;
        }

        let rgb_stride_bytes = ((in_frame.width.max(0) as usize * 2 + 31) & !31) as usize;
        let rgb_stride = rgb_stride_bytes / 2;
        let rgb_sz = rgb_stride_bytes * in_frame.height.max(0) as usize;
        if rgb_sz != self.rgb_sz {
            self.rgb = [vec![0i16; rgb_sz / 2], vec![0i16; rgb_sz / 2], vec![0i16; rgb_sz / 2]];
            let uvw = (in_frame.width.max(0) >> out_desc.log2_chroma_w) as usize;
            let w = in_frame.width.max(0) as usize;
            self.dither_scratch = [
                [vec![0i32; w + 4], vec![0i32; w + 4]],
                [vec![0i32; uvw + 4], vec![0i32; uvw + 4]],
                [vec![0i32; uvw + 4], vec![0i32; uvw + 4]],
            ];
            self.rgb_sz = rgb_sz;
        }
        self.rgb_stride = rgb_stride;

        self.create_filtergraph(&in_frame, &out)?;
        let in_desc = *av_pix_fmt_desc_get(in_frame.format).ok_or(EINVAL)?;
        let ss_w = in_desc.log2_chroma_w as u32;
        let ss_h = in_desc.log2_chroma_h as u32;
        self.convert(&in_frame, &mut out, ss_w, ss_h, out_desc.log2_chroma_w as u32, out_desc.log2_chroma_h as u32);
        Ok(out)
    }

    /// `convert()` for the single-job case.
    fn convert(&mut self, in_frame: &AVFrame, out: &mut AVFrame, ss_w: u32, ss_h: u32, oss_w: u32, oss_h: u32) {
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        let in_stride = [
            in_frame.linesize[0].max(0) as usize,
            in_frame.linesize[1].max(0) as usize,
            in_frame.linesize[2].max(0) as usize,
        ];
        let out_stride = [
            out.linesize[0].max(0) as usize,
            out.linesize[1].max(0) as usize,
            out.linesize[2].max(0) as usize,
        ];
        if self.yuv2yuv_passthrough {
            // av_frame_copy(): planes are copied as-is.
            for p in 0..4 {
                if !in_frame.plane_exists(p) || !out.plane_exists(p) {
                    continue;
                }
                let src = in_frame.plane(p).to_vec();
                let d = out.plane_mut(p);
                let n = d.len().min(src.len());
                d[..n].copy_from_slice(&src[..n]);
            }
            return;
        }
        if self.yuv2yuv_fastmode {
            let coeffs = self.yuv2yuv_coeffs;
            let offsets = self.yuv_offset;
            let src = [in_frame.plane(0), in_frame.plane(1), in_frame.plane(2)];
            {
                let dst = out.plane_mut(0);
                yuv2yuv8_y(dst, out_stride[0], &src, in_stride, w, h, ss_w, ss_h, &coeffs, &offsets);
            }
            {
                let dst = out.plane_mut(1);
                yuv2yuv8_uv(dst, out_stride[1], &src, in_stride, w, h, ss_w, ss_h, &coeffs, &offsets, 1);
            }
            {
                let dst = out.plane_mut(2);
                yuv2yuv8_uv(dst, out_stride[2], &src, in_stride, w, h, ss_w, ss_h, &coeffs, &offsets, 2);
            }
            return;
        }

        // yuv2rgb
        {
            let yuv = [in_frame.plane(0), in_frame.plane(1), in_frame.plane(2)];
            let coeffs = self.yuv2rgb_coeffs;
            let offsets = self.yuv_offset;
            let [r0, r1, r2] = &mut self.rgb;
            yuv2rgb8(
                r0.as_mut_slice(), r1.as_mut_slice(), r2.as_mut_slice(), self.rgb_stride,
                &yuv, in_stride, w as i32, h as i32, ss_w, ss_h, &coeffs, &offsets[0],
            );
        }
        if !self.rgb2rgb_passthrough {
            let (lin, delin) = self.lin_lut.split_at(32768);
            apply_lut(&mut self.rgb, self.rgb_stride, w, h, lin);
            if !self.lrgb2lrgb_passthrough {
                multiply3x3(
                    &mut self.rgb,
                    self.rgb_stride,
                    w,
                    h,
                    &self.lrgb2lrgb_coeffs,
                );
            }
            apply_lut(&mut self.rgb, self.rgb_stride, w, h, delin);
        }
        if self.dither == DITHER_FSB {
            let coeffs = self.rgb2yuv_coeffs;
            let offsets = self.yuv_offset;
            {
                let dst = out.plane_mut(0);
                rgb2yuv_fsb8_y(
                    dst, out_stride[0], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h,
                    &coeffs, &offsets[1], &mut self.dither_scratch[0],
                );
            }
            {
                let dst = out.plane_mut(1);
                rgb2yuv_fsb8_uv(
                    dst, out_stride[1], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h,
                    &coeffs, &offsets[1], &mut self.dither_scratch[1], 1,
                );
            }
            {
                let dst = out.plane_mut(2);
                rgb2yuv_fsb8_uv(
                    dst, out_stride[2], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h,
                    &coeffs, &offsets[1], &mut self.dither_scratch[2], 2,
                );
            }
        } else {
            let coeffs = self.rgb2yuv_coeffs;
            let offsets = self.yuv_offset;
            {
                let dst = out.plane_mut(0);
                rgb2yuv8_y(dst, out_stride[0], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h, &coeffs, &offsets[1]);
            }
            {
                let dst = out.plane_mut(1);
                rgb2yuv8_uv(dst, out_stride[1], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h, &coeffs, &offsets[1], 1);
            }
            {
                let dst = out.plane_mut(2);
                rgb2yuv8_uv(dst, out_stride[2], &self.rgb, self.rgb_stride, w as i32, h as i32, oss_w, oss_h, &coeffs, &offsets[1], 2);
            }
        }
    }
}

impl FilterInstance for ColorSpaceFilter {
    fn name(&self) -> &str {
        "colorspace"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        if self.user_format != AV_PIX_FMT_NONE {
            vec![self.user_format]
        } else {
            vec![in_fmt]
        }
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, COLORSPACE_FORMATS) {
            return Err(EINVAL);
        }
        self.init()?;
        self.config_props(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

// --------------------------------------------------- colorspace DSP (8-bit)

fn clip_int16(x: i32) -> i32 {
    x.clamp(-32768, 32767)
}

fn clip_uint8(x: i32) -> u8 {
    if x & !255 != 0 { if x < 0 { 0 } else { 255 } } else { x as u8 }
}

fn clip_uintp2(x: i32, p: u32) -> i32 {
    if x & !((1i32 << p) - 1) != 0 {
        (!x) >> 31 & ((1i32 << p) - 1)
    } else {
        x
    }
}

fn ceil_shift(v: i32, s: u32) -> i32 {
    if s == 0 { v } else { (v + (1 << s) - 1) >> s }
}

/// `supported_format()` of `vf_colorspace.c`.
fn colorspace_supported_format(d: &rustmpeg_util::PixDesc) -> bool {
    let depth_ok = d.comp[0].depth == 8 || d.comp[0].depth == 10 || d.comp[0].depth == 12;
    let sub_ok = (d.log2_chroma_w == 0 && d.log2_chroma_h == 0)
        || (d.log2_chroma_w == 1 && d.log2_chroma_h == 0)
        || (d.log2_chroma_w == 1 && d.log2_chroma_h == 1);
    d.nb_components == 3
        && d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB == 0
        && depth_ok
        && sub_ok
}

fn pix_fmt_name(fmt: i32) -> String {
    av_pix_fmt_desc_get(fmt).map_or_else(|| "unknown".to_string(), |d| d.name.to_string())
}

fn color_primaries_name(p: i32) -> &'static str {
    match p {
        0 => "reserved",
        1 => "bt709",
        2 => "unspecified",
        3 => "reserved",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "film",
        9 => "bt2020",
        10 => "smpte428",
        11 => "smpte431",
        12 => "smpte432",
        22 => "ebu3213",
        256 => "v-gamut",
        _ => "unknown",
    }
}

#[allow(clippy::match_same_arms)]
fn color_transfer_name(t: i32) -> &'static str {
    match t {
        0 => "reserved",
        1 => "bt709",
        2 => "unspecified",
        3 => "reserved",
        4 => "gamma22",
        5 => "gamma28",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "linear",
        9 => "log",
        10 => "log_sqrt",
        11 => "iec61966-2-4",
        12 => "bt1361e",
        13 => "iec61966-2-1",
        14 => "bt2020-10",
        15 => "bt2020-12",
        16 => "smpte2084",
        17 => "smpte428",
        18 => "arib-std-b67",
        256 => "vlog",
        _ => "unknown",
    }
}

fn color_space_name(c: i32) -> &'static str {
    match c {
        0 => "rgb",
        1 => "bt709",
        2 => "unspecified",
        3 => "reserved",
        4 => "fcc",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        8 => "ycgco",
        9 => "bt2020nc",
        10 => "bt2020c",
        11 => "smpte2085",
        12 => "chroma-derived-nc",
        13 => "chroma-derived-c",
        14 => "ictcp",
        15 => "ipt-c2",
        16 => "ycgco-re",
        17 => "ycgco-ro",
        _ => "unknown",
    }
}


/// `apply_lut()` of `vf_colorspace.c`.
fn apply_lut(rgb: &mut [Vec<i16>; 3], stride: usize, w: usize, h: usize, lut: &[i16]) {
    for plane in rgb.iter_mut() {
        for y in 0..h {
            for x in 0..w {
                let v = i32::from(plane[y * stride + x]);
                plane[y * stride + x] = lut[clip_uintp2(2048 + v, 15) as usize];
            }
        }
    }
}

/// `multiply3x3_c()`.
fn multiply3x3(
    rgb: &mut [Vec<i16>; 3],
    stride: usize,
    w: usize,
    h: usize,
    m: &[[[i16; 8]; 3]; 3],
) {
    for y in 0..h {
        for x in 0..w {
            let v0 = i32::from(rgb[0][y * stride + x]);
            let v1 = i32::from(rgb[1][y * stride + x]);
            let v2 = i32::from(rgb[2][y * stride + x]);
            rgb[0][y * stride + x] = clip_int16(
                (i32::from(m[0][0][0]) * v0
                    + i32::from(m[0][1][0]) * v1
                    + i32::from(m[0][2][0]) * v2
                    + 8192)
                    >> 14,
            ) as i16;
            rgb[1][y * stride + x] = clip_int16(
                (i32::from(m[1][0][0]) * v0
                    + i32::from(m[1][1][0]) * v1
                    + i32::from(m[1][2][0]) * v2
                    + 8192)
                    >> 14,
            ) as i16;
            rgb[2][y * stride + x] = clip_int16(
                (i32::from(m[2][0][0]) * v0
                    + i32::from(m[2][1][0]) * v1
                    + i32::from(m[2][2][0]) * v2
                    + 8192)
                    >> 14,
            ) as i16;
        }
    }
}

/// `yuv2rgb_?p8_c()`.
#[allow(clippy::too_many_arguments)]
fn yuv2rgb8(
    rgb0: &mut [i16],
    rgb1: &mut [i16],
    rgb2: &mut [i16],
    rgb_stride: usize,
    yuv: &[&[u8]; 3],
    yuv_stride: [usize; 3],
    width: i32,
    height: i32,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
) {
    let cy = i32::from(c[0][0][0]);
    let crv = i32::from(c[0][2][0]);
    let cgu = i32::from(c[1][1][0]);
    let cgv = i32::from(c[1][2][0]);
    let cbu = i32::from(c[2][1][0]);
    let sh = 7i32;
    let rnd = 1i32 << (sh - 1);
    let uv_offset = 128i32;
    let w = ceil_shift(width, ss_w) as usize;
    let h = ceil_shift(height, ss_h) as usize;
    let sw = 1usize << ss_w;
    let shh = 1usize << ss_h;
    let off = i32::from(yuv_offset[0]);
    for y in 0..h {
        let yrow = y * shh * yuv_stride[0];
        let urow = y * yuv_stride[1];
        let vrow = y * yuv_stride[2];
        let obase = y * shh * rgb_stride;
        for x in 0..w {
            let xi = x * sw;
            let y00 = i32::from(yuv[0][yrow + xi]) - off;
            let mut y01 = 0;
            let mut y10 = 0;
            let mut y11 = 0;
            if ss_w == 1 {
                y01 = i32::from(yuv[0][yrow + 2 * x + 1]) - off;
                if ss_h == 1 {
                    y10 = i32::from(yuv[0][yrow + yuv_stride[0] + 2 * x]) - off;
                    y11 = i32::from(yuv[0][yrow + yuv_stride[0] + 2 * x + 1]) - off;
                }
            }
            let u = i32::from(yuv[1][urow + x]) - uv_offset;
            let v = i32::from(yuv[2][vrow + x]) - uv_offset;

            rgb0[obase + xi] = clip_int16((y00 * cy + crv * v + rnd) >> sh) as i16;
            rgb1[obase + xi] = clip_int16((y00 * cy + cgu * u + cgv * v + rnd) >> sh) as i16;
            rgb2[obase + xi] = clip_int16((y00 * cy + cbu * u + rnd) >> sh) as i16;
            if ss_w == 1 {
                rgb0[obase + 2 * x + 1] =
                    clip_int16((y01 * cy + crv * v + rnd) >> sh) as i16;
                rgb1[obase + 2 * x + 1] =
                    clip_int16((y01 * cy + cgu * u + cgv * v + rnd) >> sh) as i16;
                rgb2[obase + 2 * x + 1] =
                    clip_int16((y01 * cy + cbu * u + rnd) >> sh) as i16;
                if ss_h == 1 {
                    let ro = obase + rgb_stride;
                    rgb0[ro + 2 * x] = clip_int16((y10 * cy + crv * v + rnd) >> sh) as i16;
                    rgb1[ro + 2 * x] =
                        clip_int16((y10 * cy + cgu * u + cgv * v + rnd) >> sh) as i16;
                    rgb2[ro + 2 * x] = clip_int16((y10 * cy + cbu * u + rnd) >> sh) as i16;
                    rgb0[ro + 2 * x + 1] =
                        clip_int16((y11 * cy + crv * v + rnd) >> sh) as i16;
                    rgb1[ro + 2 * x + 1] =
                        clip_int16((y11 * cy + cgu * u + cgv * v + rnd) >> sh) as i16;
                    rgb2[ro + 2 * x + 1] =
                        clip_int16((y11 * cy + cbu * u + rnd) >> sh) as i16;
                }
            }
        }
    }
}

/// `avg()` macro of the template.
fn cs_avg(a: i32, b: i32, c: i32, d: i32, ss_w: u32, ss_h: u32) -> i32 {
    if ss_w == 0 {
        a
    } else if ss_h == 0 {
        (a + b + 1) >> 1
    } else {
        (a + b + c + d + 2) >> 2
    }
}

/// `rgb2yuv_?p8_c()` luma plane.
#[allow(clippy::too_many_arguments)]
fn rgb2yuv8_y(
    dst: &mut [u8],
    dst_stride: usize,
    rgb: &[Vec<i16>; 3],
    s: usize,
    width: i32,
    height: i32,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
) {
    let sh = 29 - 8;
    let rnd = 1i32 << (sh - 1);
    let cry = i32::from(c[0][0][0]);
    let cgy = i32::from(c[0][1][0]);
    let cby = i32::from(c[0][2][0]);
    let y_off = i32::from(yuv_offset[0]);
    let w = ceil_shift(width, ss_w) as usize;
    let h = ceil_shift(height, ss_h) as usize;
    let sw = 1usize << ss_w;
    let shh = 1usize << ss_h;
    for y in 0..h {
        let rbase = y * shh * s;
        let dbase = y * shh * dst_stride;
        for x in 0..w {
            let xi = x * sw;
            let r00 = i32::from(rgb[0][rbase + xi]);
            let g00 = i32::from(rgb[1][rbase + xi]);
            let b00 = i32::from(rgb[2][rbase + xi]);
            dst[dbase + xi] = clip_uint8(y_off + ((r00 * cry + g00 * cgy + b00 * cby + rnd) >> sh));
            if ss_w == 1 {
                let r01 = i32::from(rgb[0][rbase + 2 * x + 1]);
                let g01 = i32::from(rgb[1][rbase + 2 * x + 1]);
                let b01 = i32::from(rgb[2][rbase + 2 * x + 1]);
                dst[dbase + 2 * x + 1] =
                    clip_uint8(y_off + ((r01 * cry + g01 * cgy + b01 * cby + rnd) >> sh));
                if ss_h == 1 {
                    let rb = rbase + s;
                    let db = dbase + dst_stride;
                    let r10 = i32::from(rgb[0][rb + 2 * x]);
                    let g10 = i32::from(rgb[1][rb + 2 * x]);
                    let b10 = i32::from(rgb[2][rb + 2 * x]);
                    dst[db + 2 * x] =
                        clip_uint8(y_off + ((r10 * cry + g10 * cgy + b10 * cby + rnd) >> sh));
                    let r11 = i32::from(rgb[0][rb + 2 * x + 1]);
                    let g11 = i32::from(rgb[1][rb + 2 * x + 1]);
                    let b11 = i32::from(rgb[2][rb + 2 * x + 1]);
                    dst[db + 2 * x + 1] =
                        clip_uint8(y_off + ((r11 * cry + g11 * cgy + b11 * cby + rnd) >> sh));
                }
            }
        }
    }
}

/// `rgb2yuv_?p8_c()` chroma plane (`which` = 1 for U, 2 for V).
#[allow(clippy::too_many_arguments)]
fn rgb2yuv8_uv(
    dst: &mut [u8],
    dst_stride: usize,
    rgb: &[Vec<i16>; 3],
    s: usize,
    width: i32,
    height: i32,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    _yuv_offset: &[i16; 8],
    which: usize,
) {
    let sh = 29 - 8;
    let rnd = 1i32 << (sh - 1);
    let (cr, cg, cb) = if which == 1 {
        (i32::from(c[1][0][0]), i32::from(c[1][1][0]), i32::from(c[1][2][0]))
    } else {
        (i32::from(c[1][2][0]), i32::from(c[2][1][0]), i32::from(c[2][2][0]))
    };
    let uv_offset = 128i32;
    let w = ceil_shift(width, ss_w) as usize;
    let h = ceil_shift(height, ss_h) as usize;
    let shh = 1usize << ss_h;
    for y in 0..h {
        let rbase = y * shh * s;
        let dbase = y * dst_stride;
        for x in 0..w {
            let r00 = i32::from(rgb[0][rbase + (x << ss_w)]);
            let g00 = i32::from(rgb[1][rbase + (x << ss_w)]);
            let b00 = i32::from(rgb[2][rbase + (x << ss_w)]);
            let mut r01 = r00;
            let mut g01 = g00;
            let mut b01 = b00;
            let mut r10 = r00;
            let mut g10 = g00;
            let mut b10 = b00;
            let mut r11 = r00;
            let mut g11 = g00;
            let mut b11 = b00;
            if ss_w == 1 {
                r01 = i32::from(rgb[0][rbase + 2 * x + 1]);
                g01 = i32::from(rgb[1][rbase + 2 * x + 1]);
                b01 = i32::from(rgb[2][rbase + 2 * x + 1]);
                if ss_h == 1 {
                    r10 = i32::from(rgb[0][rbase + 2 * x + s]);
                    g10 = i32::from(rgb[1][rbase + 2 * x + s]);
                    b10 = i32::from(rgb[2][rbase + 2 * x + s]);
                    r11 = i32::from(rgb[0][rbase + 2 * x + 1 + s]);
                    g11 = i32::from(rgb[1][rbase + 2 * x + 1 + s]);
                    b11 = i32::from(rgb[2][rbase + 2 * x + 1 + s]);
                }
            }
            let ra = cs_avg(r00, r01, r10, r11, ss_w, ss_h);
            let ga = cs_avg(g00, g01, g10, g11, ss_w, ss_h);
            let ba = cs_avg(b00, b01, b10, b11, ss_w, ss_h);
            dst[dbase + x] = clip_uint8(uv_offset + ((ra * cr + ga * cg + ba * cb + rnd) >> sh));
        }
    }
}


/// `yuv2yuv_?p8to8_c()` luma plane.
#[allow(clippy::too_many_arguments)]
fn yuv2yuv8_y(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[&[u8]; 3],
    src_stride: [usize; 3],
    width: usize,
    height: usize,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[[i16; 8]; 2],
) {
    let sh = 14;
    let rnd = 1i32 << (sh - 1);
    let y_off_in = i32::from(yuv_offset[0][0]);
    let y_off_out = i32::from(yuv_offset[1][0]) << sh;
    let uv_off_in = 128i32;
    let cyy = i32::from(c[0][0][0]);
    let cyu = i32::from(c[0][1][0]);
    let cyv = i32::from(c[0][2][0]);
    let w = ceil_shift(width as i32, ss_w) as usize;
    let h = ceil_shift(height as i32, ss_h) as usize;
    let shh = 1usize << ss_h;
    let sw = 1usize << ss_w;
    for y in 0..h {
        let srow = y * shh * src_stride[0];
        let urow = y * src_stride[1];
        let vrow = y * src_stride[2];
        let dbase = y * shh * dst_stride;
        for x in 0..w {
            let xi = x * sw;
            let y00 = i32::from(src[0][srow + xi]) - y_off_in;
            let u = i32::from(src[1][urow + x]) - uv_off_in;
            let v = i32::from(src[2][vrow + x]) - uv_off_in;
            let uv_val = cyu * u + cyv * v + rnd + y_off_out;
            dst[dbase + xi] = clip_uint8((cyy * y00 + uv_val) >> sh);
            if ss_w == 1 {
                let y01 = i32::from(src[0][srow + 2 * x + 1]) - y_off_in;
                dst[dbase + 2 * x + 1] = clip_uint8((cyy * y01 + uv_val) >> sh);
                if ss_h == 1 {
                    let y10 = i32::from(src[0][srow + src_stride[0] + 2 * x]) - y_off_in;
                    dst[dbase + dst_stride + 2 * x] = clip_uint8((cyy * y10 + uv_val) >> sh);
                    let y11 = i32::from(src[0][srow + src_stride[0] + 2 * x + 1]) - y_off_in;
                    dst[dbase + dst_stride + 2 * x + 1] =
                        clip_uint8((cyy * y11 + uv_val) >> sh);
                }
            }
        }
    }
}

/// `yuv2yuv_?p8to8_c()` chroma plane (`which` = 1 for U, 2 for V).
#[allow(clippy::too_many_arguments)]
fn yuv2yuv8_uv(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[&[u8]; 3],
    src_stride: [usize; 3],
    width: usize,
    height: usize,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    _yuv_offset: &[[i16; 8]; 2],
    which: usize,
) {
    let sh = 14;
    let rnd = 1i32 << (sh - 1);
    let uv_off_in = 128i32;
    let uv_off_out = rnd + (128i32 << sh);
    let (cu, cv) = if which == 1 {
        (i32::from(c[1][1][0]), i32::from(c[1][2][0]))
    } else {
        (i32::from(c[2][1][0]), i32::from(c[2][2][0]))
    };
    let w = ceil_shift(width as i32, ss_w) as usize;
    let h = ceil_shift(height as i32, ss_h) as usize;
    for y in 0..h {
        let urow = y * src_stride[1];
        let vrow = y * src_stride[2];
        let dbase = y * dst_stride;
        for x in 0..w {
            let u = i32::from(src[1][urow + x]) - uv_off_in;
            let v = i32::from(src[2][vrow + x]) - uv_off_in;
            dst[dbase + x] = clip_uint8((u * cu + v * cv + uv_off_out) >> sh);
        }
    }
}


/// `rgb2yuv_fsb_?p8_c()` luma plane.
#[allow(clippy::too_many_arguments)]
fn rgb2yuv_fsb8_y(
    dst: &mut [u8],
    dst_stride: usize,
    rgb: &[Vec<i16>; 3],
    s: usize,
    width: i32,
    height: i32,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    yuv_offset: &[i16; 8],
    rnd_scratch: &mut [Vec<i32>; 2],
) {
    // The C pointer `rnd_scratch[k]` is `base[k] + 1`.
    macro_rules! sc {
        ($row:expr, $i:expr) => {
            rnd_scratch[$row][($i as isize + 1) as usize]
        };
    }
    let sh = 29 - 8;
    let rnd = 1i32 << (sh - 1);
    let cry = i32::from(c[0][0][0]);
    let cgy = i32::from(c[0][1][0]);
    let cby = i32::from(c[0][2][0]);
    let y_off = i32::from(yuv_offset[0]);
    let mask = (1i32 << sh) - 1;
    for x in 0..width.max(0) as usize {
        sc!(0, x) = rnd;
        sc!(1, x) = rnd;
    }
    let w = ceil_shift(width, ss_w) as usize;
    let h = ceil_shift(height, ss_h) as usize;
    let shh = 1usize << ss_h;
    for y in 0..h {
        // `y & !SS_H` with the C *logical* not.
        let sel = if ss_h == 1 { 0 } else { y & 1 };
        let other = if ss_h == 1 { 1 } else { (y & 1) ^ 1 };
        let rbase = y * shh * s;
        let dbase = y * shh * dst_stride;
        for x in 0..w {
            let xi = x << ss_w;
            let r00 = i32::from(rgb[0][rbase + xi]);
            let g00 = i32::from(rgb[1][rbase + xi]);
            let b00 = i32::from(rgb[2][rbase + xi]);
            let y00 = r00 * cry + g00 * cgy + b00 * cby + sc!(sel, xi);
            let diff = (y00 & mask) - rnd;
            dst[dbase + xi] = clip_uint8(y_off + (y00 >> sh));
            sc!(sel, xi + 1) += (diff * 7 + 8) >> 4;
            sc!(other, xi as isize - 1) += (diff * 3 + 8) >> 4;
            sc!(other, xi) += (diff * 5 + 8) >> 4;
            sc!(other, xi + 1) += (diff * 1 + 8) >> 4;
            sc!(sel, xi) = rnd;
            if ss_w == 1 {
                let r01 = i32::from(rgb[0][rbase + 2 * x + 1]);
                let g01 = i32::from(rgb[1][rbase + 2 * x + 1]);
                let b01 = i32::from(rgb[2][rbase + 2 * x + 1]);
                let y01 = r01 * cry + g01 * cgy + b01 * cby + sc!(sel, 2 * x + 1);
                let diff = (y01 & mask) - rnd;
                dst[dbase + 2 * x + 1] = clip_uint8(y_off + (y01 >> sh));
                sc!(sel, 2 * x + 2) += (diff * 7 + 8) >> 4;
                sc!(other, 2 * x) += (diff * 3 + 8) >> 4;
                sc!(other, 2 * x + 1) += (diff * 5 + 8) >> 4;
                sc!(other, 2 * x + 2) += (diff * 1 + 8) >> 4;
                sc!(sel, 2 * x + 1) = rnd;
                if ss_h == 1 {
                    let rb = rbase + s;
                    let db = dbase + dst_stride;
                    let r10 = i32::from(rgb[0][rb + 2 * x]);
                    let g10 = i32::from(rgb[1][rb + 2 * x]);
                    let b10 = i32::from(rgb[2][rb + 2 * x]);
                    let y10 = r10 * cry + g10 * cgy + b10 * cby + sc!(1, 2 * x);
                    let diff = (y10 & mask) - rnd;
                    dst[db + 2 * x] = clip_uint8(y_off + (y10 >> sh));
                    sc!(1, 2 * x + 1) += (diff * 7 + 8) >> 4;
                    sc!(0, 2 * (x as isize) - 1) += (diff * 3 + 8) >> 4;
                    sc!(0, 2 * x) += (diff * 5 + 8) >> 4;
                    sc!(0, 2 * x + 1) += (diff * 1 + 8) >> 4;
                    sc!(1, 2 * x) = rnd;

                    let r11 = i32::from(rgb[0][rb + 2 * x + 1]);
                    let g11 = i32::from(rgb[1][rb + 2 * x + 1]);
                    let b11 = i32::from(rgb[2][rb + 2 * x + 1]);
                    let y11 = r11 * cry + g11 * cgy + b11 * cby + sc!(1, 2 * x + 1);
                    let diff = (y11 & mask) - rnd;
                    dst[db + 2 * x + 1] = clip_uint8(y_off + (y11 >> sh));
                    sc!(1, 2 * x + 2) += (diff * 7 + 8) >> 4;
                    sc!(0, 2 * x) += (diff * 3 + 8) >> 4;
                    sc!(0, 2 * x + 1) += (diff * 5 + 8) >> 4;
                    sc!(0, 2 * x + 2) += (diff * 1 + 8) >> 4;
                    sc!(1, 2 * x + 1) = rnd;
                }
            }
        }
    }
}

/// `rgb2yuv_fsb_?p8_c()` chroma plane (`which` = 1 for U, 2 for V).
#[allow(clippy::too_many_arguments)]
fn rgb2yuv_fsb8_uv(
    dst: &mut [u8],
    dst_stride: usize,
    rgb: &[Vec<i16>; 3],
    s: usize,
    width: i32,
    height: i32,
    ss_w: u32,
    ss_h: u32,
    c: &[[[i16; 8]; 3]; 3],
    _yuv_offset: &[i16; 8],
    rnd_scratch: &mut [Vec<i32>; 2],
    which: usize,
) {
    macro_rules! sc {
        ($row:expr, $i:expr) => {
            rnd_scratch[$row][($i as isize + 1) as usize]
        };
    }
    let sh = 29 - 8;
    let rnd = 1i32 << (sh - 1);
    let (cr, cg, cb) = if which == 1 {
        (i32::from(c[1][0][0]), i32::from(c[1][1][0]), i32::from(c[1][2][0]))
    } else {
        (i32::from(c[1][2][0]), i32::from(c[2][1][0]), i32::from(c[2][2][0]))
    };
    let uv_offset = 128i32;
    let mask = (1i32 << sh) - 1;
    let w = ceil_shift(width, ss_w) as usize;
    let h = ceil_shift(height, ss_h) as usize;
    let shh = 1usize << ss_h;
    for x in 0..w {
        sc!(0, x) = rnd;
        sc!(1, x) = rnd;
    }
    for y in 0..h {
        let sel = y & 1;
        let other = (y & 1) ^ 1;
        let rbase = y * shh * s;
        let dbase = y * dst_stride;
        for x in 0..w {
            let xi = x << ss_w;
            let r00 = i32::from(rgb[0][rbase + xi]);
            let g00 = i32::from(rgb[1][rbase + xi]);
            let b00 = i32::from(rgb[2][rbase + xi]);
            let mut r01 = r00;
            let mut g01 = g00;
            let mut b01 = b00;
            let mut r10 = r00;
            let mut g10 = g00;
            let mut b10 = b00;
            let mut r11 = r00;
            let mut g11 = g00;
            let mut b11 = b00;
            if ss_w == 1 {
                r01 = i32::from(rgb[0][rbase + 2 * x + 1]);
                g01 = i32::from(rgb[1][rbase + 2 * x + 1]);
                b01 = i32::from(rgb[2][rbase + 2 * x + 1]);
                if ss_h == 1 {
                    r10 = i32::from(rgb[0][rbase + 2 * x + s]);
                    g10 = i32::from(rgb[1][rbase + 2 * x + s]);
                    b10 = i32::from(rgb[2][rbase + 2 * x + s]);
                    r11 = i32::from(rgb[0][rbase + 2 * x + 1 + s]);
                    g11 = i32::from(rgb[1][rbase + 2 * x + 1 + s]);
                    b11 = i32::from(rgb[2][rbase + 2 * x + 1 + s]);
                }
            }
            let ra = cs_avg(r00, r01, r10, r11, ss_w, ss_h);
            let ga = cs_avg(g00, g01, g10, g11, ss_w, ss_h);
            let ba = cs_avg(b00, b01, b10, b11, ss_w, ss_h);
            let v = ra * cr + ga * cg + ba * cb + sc!(sel, x);
            let diff = (v & mask) - rnd;
            dst[dbase + x] = clip_uint8(uv_offset + (v >> sh));
            sc!(sel, x + 1) += (diff * 7 + 8) >> 4;
            sc!(other, x as isize - 1) += (diff * 3 + 8) >> 4;
            sc!(other, x) += (diff * 5 + 8) >> 4;
            sc!(other, x + 1) += (diff * 1 + 8) >> 4;
            sc!(sel, x) = rnd;
        }
    }
}

// ================================================================== lut3d
//
// Port of `vf_lut3d.c` (the `lut3d` filter) + `lut3d.h`.

/// `MAX_LEVEL` of `lut3d.h`.
const LUT3D_MAX_LEVEL: i32 = 256;
/// `PRELUT_SIZE`.
const PRELUT_SIZE: i32 = 65536;

const INTERPOLATE_NEAREST: i32 = 0;
const INTERPOLATE_TRILINEAR: i32 = 1;
const INTERPOLATE_TETRAHEDRAL: i32 = 2;
const INTERPOLATE_PYRAMID: i32 = 3;
const INTERPOLATE_PRISM: i32 = 4;

/// `lut3d`'s accepted formats (`pix_fmts[]`), in upstream order.
pub const LUT3D_IN_FORMATS: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0",
    "rgb48le", "bgr48le", "rgba64le", "bgra64le",
    "gbrp", "gbrap", "gbrp9le", "gbrp10le", "gbrap10le", "gbrp12le", "gbrap12le",
    "gbrp14le", "gbrp16le", "gbrap16le", "gbrpf32le", "gbrapf32le",
];

/// `struct rgbvec`.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct RgbVec {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

/// `Lut3DPreLut`.
#[derive(Clone, Default)]
struct Prelut {
    size: i32,
    min: [f32; 3],
    max: [f32; 3],
    scale: [f32; 3],
    lut: [Vec<f32>; 3],
}

/// `av_clipf()`: NaN passes through (unlike `f32::clamp`, which panics).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a > amax {
        amax
    } else if a < amin {
        amin
    } else {
        a
    }
}

/// `sanitizef()`: NaN -> 0, +-INF -> +-FLT_MAX.
fn sanitizef(f: f32) -> f32 {
    if f.is_nan() {
        0.0
    } else if f.is_infinite() {
        if f < 0.0 { -f32::MAX } else { f32::MAX }
    } else {
        f
    }
}

/// `lerpf()`.
fn lerpf(v0: f32, v1: f32, f: f32) -> f32 {
    v0 + (v1 - v0) * f
}

/// `lerp()`.
fn lerp(v0: RgbVec, v1: RgbVec, f: f32) -> RgbVec {
    RgbVec {
        r: lerpf(v0.r, v1.r, f),
        g: lerpf(v0.g, v1.g, f),
        b: lerpf(v0.b, v1.b, f),
    }
}

/// `MAX_LINE_SIZE` of the file parsers.
const MAX_LINE_SIZE: usize = 512;

/// A `FILE *` stand-in over an in-memory byte slice with `fgets()` semantics.
struct LineReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> LineReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `fgets(line, sizeof(line), f)`: at most 511 bytes or up to a newline.
    fn gets(&mut self) -> Option<String> {
        if self.pos >= self.data.len() {
            return None;
        }
        let start = self.pos;
        let mut end = start;
        while end < self.data.len() && end - start < MAX_LINE_SIZE - 1 {
            let c = self.data[end];
            end += 1;
            if c == b'\n' {
                break;
            }
        }
        self.pos = end;
        Some(String::from_utf8_lossy(&self.data[start..end]).into_owned())
    }

    /// `fget_next_word()`: the next whitespace-delimited word.
    fn next_word(&mut self) -> Option<String> {
        while self.pos < self.data.len() && (self.data[self.pos] as char).is_ascii_whitespace() {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return None;
        }
        let start = self.pos;
        while self.pos < self.data.len() && !(self.data[self.pos] as char).is_ascii_whitespace() {
            self.pos += 1;
        }
        Some(String::from_utf8_lossy(&self.data[start..self.pos]).into_owned())
    }
}

/// `skip_line()`.
fn skip_line(p: &str) -> bool {
    let t = p.trim_start();
    t.is_empty() || t.starts_with('#')
}

/// C `strtol(s, NULL, 0)`.
fn c_strtol0(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        if b[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let (base, start) = if i + 1 < b.len() && b[i] == b'0' && (b[i + 1] == b'x' || b[i + 1] == b'X') {
        (16, i + 2)
    } else if i < b.len() && b[i] == b'0' {
        (8, i + 1)
    } else {
        (10, i)
    };
    let mut v: i64 = 0;
    let mut j = start;
    while j < b.len() {
        let d = match (b[j] as char).to_digit(base as u32) {
            Some(d) => i64::from(d),
            None => break,
        };
        v = v.wrapping_mul(i64::from(base)).wrapping_add(d);
        j += 1;
    }
    if j == start && base != 8 {
        return 0;
    }
    sign * v
}

/// `av_sscanf(line, "%f %f %f", ...)`: the leading float conversions.
fn sscanf_f32(line: &str) -> Vec<f32> {
    let mut out = Vec::new();
    for tok in line.split_whitespace() {
        let t = tok.trim_end_matches(',');
        match t.parse::<f32>() {
            Ok(v) => out.push(v),
            Err(_) => break,
        }
    }
    out
}

/// `av_sscanf(line, "%d %d %d", ...)`: the leading int conversions.
fn sscanf_i32(line: &str) -> Vec<i32> {
    let mut out = Vec::new();
    for tok in line.split_whitespace() {
        match tok.parse::<i32>() {
            Ok(v) => out.push(v),
            Err(_) => break,
        }
    }
    out
}

/// `vf_lut3d.c` (`lut3d`).
pub struct Lut3dFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    lut: Vec<RgbVec>,
    lutsize: i32,
    lutsize2: i32,
    scale: RgbVec,
    /// `interp` option.
    pub interpolation: i32,
    /// `file` option.
    pub file: Option<String>,
    /// `clut` option (shared AVOption table; unused by `lut3d` itself).
    pub clut: i32,
    rgba_map: [u8; 4],
    step: i32,
    prelut: Prelut,
    format: i32,
    planar: bool,
    depth: i32,
    configured: bool,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl Lut3dFilter {
    /// Parse `lut3d` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            lut: Vec::new(),
            lutsize: 0,
            lutsize2: 0,
            scale: RgbVec { r: 1.0, g: 1.0, b: 1.0 },
            interpolation: INTERPOLATE_TETRAHEDRAL,
            file: None,
            clut: 1,
            rgba_map: [0; 4],
            step: 0,
            prelut: Prelut::default(),
            format: -1,
            planar: false,
            depth: 8,
            configured: false,
            logs: Vec::new(),
        });
        walk_opts(args, &["file", "clut", "interp"], |key, val| {
            match key {
                "file" => s.file = Some(parse_string_opt(val)),
                "clut" => {
                    s.clut = parse_int_unit_opt(
                        val, 0.0, 1.0, 1.0, &[("first", 0.0), ("all", 1.0)],
                    )?;
                }
                "interp" => {
                    s.interpolation = parse_int_unit_opt(
                        val, 0.0, 4.0, 2.0,
                        &[
                            ("nearest", 0.0), ("trilinear", 1.0), ("tetrahedral", 2.0),
                            ("pyramid", 3.0), ("prism", 4.0),
                        ],
                    )?;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.in_pads[0].formats = LUT3D_IN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        Ok(s)
    }

    /// `allocate_3dlut()`.
    fn allocate_3dlut(&mut self, lutsize: i32, prelut: bool) -> Result<(), i32> {
        if !(2..=LUT3D_MAX_LEVEL).contains(&lutsize) {
            self.logs.push("Too large or invalid 3D LUT size".to_string());
            return Err(EINVAL);
        }
        self.lut = vec![RgbVec::default(); (lutsize * lutsize * lutsize) as usize];
        if prelut {
            self.prelut.size = PRELUT_SIZE;
            for i in 0..3 {
                self.prelut.lut[i] = vec![0.0; PRELUT_SIZE as usize];
            }
        } else {
            self.prelut.size = 0;
            for i in 0..3 {
                self.prelut.lut[i] = Vec::new();
            }
        }
        self.lutsize = lutsize;
        self.lutsize2 = lutsize * lutsize;
        Ok(())
    }

    /// `set_identity_matrix()`.
    fn set_identity_matrix(&mut self, size: i32) -> Result<(), i32> {
        self.allocate_3dlut(size, false)?;
        let size2 = size * size;
        let c = 1.0f32 / (size - 1) as f32;
        for k in 0..size {
            for j in 0..size {
                for i in 0..size {
                    let v = &mut self.lut[(k * size2 + j * size + i) as usize];
                    v.r = k as f32 * c;
                    v.g = j as f32 * c;
                    v.b = i as f32 * c;
                }
            }
        }
        Ok(())
    }

    /// `lut3d_init()`: parse the LUT file bytes (extension decides format).
    pub fn load_lut(&mut self, filename: &str, data: &[u8]) -> Result<(), i32> {
        self.scale = RgbVec { r: 1.0, g: 1.0, b: 1.0 };
        if filename.is_empty() {
            return self.set_identity_matrix(32);
        }
        let ext = match filename.rfind('.') {
            Some(i) => filename[i + 1..].to_ascii_lowercase(),
            None => {
                self.logs
                    .push("Unable to guess the format from the extension".to_string());
                return Err(-1094995529); // AVERROR_INVALIDDATA
            }
        };
        let mut f = LineReader::new(data);
        let ret = match ext.as_str() {
            "dat" => self.parse_dat(&mut f),
            "3dl" => self.parse_3dl(&mut f),
            "cube" => self.parse_cube(&mut f),
            "m3d" => self.parse_m3d(&mut f),
            "csp" => self.parse_cinespace(&mut f),
            _ => {
                self.logs.push(format!("Unrecognized '.{ext}' file type"));
                Err(EINVAL)
            }
        };
        ret?;
        if self.lutsize == 0 {
            self.logs.push("3D LUT is empty".to_string());
            return Err(-1094995529);
        }
        Ok(())
    }

    /// `parse_dat()`.
    fn parse_dat(&mut self, f: &mut LineReader) -> Result<(), i32> {
        let mut size = 33;
        let mut line = next_data_line(f)?;
        if line.starts_with("3DLUTSIZE ") {
            size = c_strtol0(&line[10..]) as i32;
            line = next_data_line(f)?;
        }
        self.allocate_3dlut(size, false)?;
        let size2 = self.lutsize2;
        for k in 0..size {
            for j in 0..size {
                for i in 0..size {
                    if k != 0 || j != 0 || i != 0 {
                        line = next_data_line(f)?;
                    }
                    let v = sscanf_f32(&line);
                    if v.len() < 3 {
                        return Err(-1094995529);
                    }
                    let vec = &mut self.lut[(k * size2 + j * size + i) as usize];
                    vec.r = v[0];
                    vec.g = v[1];
                    vec.b = v[2];
                }
            }
        }
        Ok(())
    }

    /// `parse_3dl()`.
    fn parse_3dl(&mut self, f: &mut LineReader) -> Result<(), i32> {
        let size = 17;
        let size2 = 17 * 17;
        let scale = (16 * 16 * 16) as f32;
        self.allocate_3dlut(size, false)?;
        let _ = next_data_line(f)?;
        for k in 0..size {
            for j in 0..size {
                for i in 0..size {
                    let line = next_data_line(f)?;
                    let v = sscanf_i32(&line);
                    if v.len() < 3 {
                        return Err(-1094995529);
                    }
                    let vec = &mut self.lut[(k * size2 + j * size + i) as usize];
                    vec.r = v[0] as f32 / scale;
                    vec.g = v[1] as f32 / scale;
                    vec.b = v[2] as f32 / scale;
                }
            }
        }
        Ok(())
    }

    /// `parse_cube()`.
    fn parse_cube(&mut self, f: &mut LineReader) -> Result<(), i32> {
        let mut min = [0.0f32; 3];
        let mut max = [1.0f32; 3];
        while let Some(first) = f.gets() {
            let mut line = first;
            if line.starts_with("LUT_3D_SIZE") {
                let size = c_strtol0(&line[12..]) as i32;
                self.allocate_3dlut(size, false)?;
                let size2 = self.lutsize2;
                for k in 0..size {
                    for j in 0..size {
                        for i in 0..size {
                            loop {
                                line = next_line(f)?;
                                if line.starts_with("DOMAIN_") {
                                    let vals = if line[7..].starts_with("MIN ") {
                                        Some(0usize)
                                    } else if line[7..].starts_with("MAX ") {
                                        Some(1usize)
                                    } else {
                                        None
                                    };
                                    let which = vals.ok_or(-1094995529)?;
                                    let v = sscanf_f32(&line[11..]);
                                    if v.len() < 3 {
                                        return Err(-1094995529);
                                    }
                                    if which == 0 {
                                        min = [v[0], v[1], v[2]];
                                    } else {
                                        max = [v[0], v[1], v[2]];
                                    }
                                    continue;
                                } else if line.starts_with("TITLE") {
                                    continue;
                                }
                                if skip_line(&line) {
                                    continue;
                                }
                                break;
                            }
                            let v = sscanf_f32(&line);
                            if v.len() < 3 {
                                return Err(-1094995529);
                            }
                            let vec = &mut self.lut[(i * size2 + j * size + k) as usize];
                            vec.r = v[0];
                            vec.g = v[1];
                            vec.b = v[2];
                        }
                    }
                }
                break;
            }
        }
        self.scale.r = av_clipf(1.0 / (max[0] - min[0]), 0.0, 1.0);
        self.scale.g = av_clipf(1.0 / (max[1] - min[1]), 0.0, 1.0);
        self.scale.b = av_clipf(1.0 / (max[2] - min[2]), 0.0, 1.0);
        Ok(())
    }

    /// `parse_m3d()`.
    fn parse_m3d(&mut self, f: &mut LineReader) -> Result<(), i32> {
        let mut inp = -1i32;
        let mut outp = -1i32;
        let mut rgb_map = [0u8, 1, 2];
        while let Some(line) = f.gets() {
            if line.starts_with("in") {
                inp = c_strtol0(&line[2..]) as i32;
            } else if line.starts_with("out") {
                outp = c_strtol0(&line[3..]) as i32;
            } else if line.starts_with("values") {
                let bytes = line.as_bytes();
                let mut idx = 6usize;
                for id in 0..3 {
                    while idx < bytes.len() && (bytes[idx] as char).is_ascii_whitespace() {
                        idx += 1;
                    }
                    if idx < bytes.len() {
                        match bytes[idx] {
                            b'r' => rgb_map[id] = 0,
                            b'g' => rgb_map[id] = 1,
                            b'b' => rgb_map[id] = 2,
                            _ => {}
                        }
                    }
                    while idx < bytes.len() && !(bytes[idx] as char).is_ascii_whitespace() {
                        idx += 1;
                    }
                }
                break;
            }
        }
        if inp == -1 || outp == -1 {
            self.logs.push("in and out must be defined".to_string());
            return Err(-1094995529);
        }
        if inp < 2
            || outp < 2
            || inp > LUT3D_MAX_LEVEL * LUT3D_MAX_LEVEL * LUT3D_MAX_LEVEL
            || outp > LUT3D_MAX_LEVEL * LUT3D_MAX_LEVEL * LUT3D_MAX_LEVEL
        {
            self.logs
                .push(format!("invalid in ({inp}) or out ({outp})"));
            return Err(-1094995529);
        }
        let mut size = 1;
        while size * size * size < inp {
            size += 1;
        }
        self.lutsize = size;
        let size2 = size * size;
        self.allocate_3dlut(size, false)?;
        let scale = 1.0f32 / (outp - 1) as f32;
        for k in 0..size {
            for j in 0..size {
                for i in 0..size {
                    let line = next_line(f)?;
                    let v = sscanf_f32(&line);
                    if v.len() < 3 {
                        return Err(-1094995529);
                    }
                    let vec = &mut self.lut[(k * size2 + j * size + i) as usize];
                    vec.r = v[rgb_map[0] as usize] * scale;
                    vec.g = v[rgb_map[1] as usize] * scale;
                    vec.b = v[rgb_map[2] as usize] * scale;
                }
            }
        }
        Ok(())
    }

    /// `nearest_sample_index()`.
    fn nearest_sample_index(data: &[f32], x: f32, mut low: i32, mut hi: i32) -> i32 {
        if x < data[low as usize] {
            return low;
        }
        if x > data[hi as usize] {
            return hi;
        }
        loop {
            if hi - low == 1 {
                return low;
            }
            let mid = (low + hi) / 2;
            if x < data[mid as usize] {
                hi = mid;
            } else {
                low = mid;
            }
        }
    }

    /// `parse_cinespace()`.
    fn parse_cinespace(&mut self, f: &mut LineReader) -> Result<(), i32> {
        let mut in_min = [0.0f32; 3];
        let mut in_max = [1.0f32; 3];
        let mut out_min = [0.0f32; 3];
        let mut out_max = [1.0f32; 3];
        let mut inside_metadata = false;
        let mut prelut_sizes = [0i32; 3];
        let mut in_prelut: [Vec<f32>; 3] = Default::default();
        let mut out_prelut: [Vec<f32>; 3] = Default::default();

        let mut line = next_data_line(f)?;
        if !line.starts_with("CSPLUTV100") {
            self.logs.push("Not cineSpace LUT format".to_string());
            return Err(EINVAL);
        }
        line = next_data_line(f)?;
        if !line.starts_with("3D") {
            self.logs.push("Not 3D LUT format".to_string());
            return Err(EINVAL);
        }
        loop {
            line = next_data_line(f)?;
            if line.starts_with("BEGIN METADATA") {
                inside_metadata = true;
                continue;
            }
            if line.starts_with("END METADATA") {
                inside_metadata = false;
                continue;
            }
            if inside_metadata {
                continue;
            }
            let size;
            for i in 0..3 {
                let npoints = c_strtol0(&line) as i32;
                if npoints > 2 {
                    if npoints > PRELUT_SIZE {
                        self.logs.push("Prelut size too large.".to_string());
                        return Err(-1094995529);
                    }
                    if !in_prelut[i].is_empty() || !out_prelut[i].is_empty() {
                        self.logs.push("Invalid file has multiple preluts.".to_string());
                        return Err(-1094995529);
                    }
                    in_prelut[i] = vec![0.0; npoints as usize];
                    out_prelut[i] = vec![0.0; npoints as usize];
                    prelut_sizes[i] = npoints;
                    in_min[i] = f32::MAX;
                    in_max[i] = -f32::MAX;
                    out_min[i] = f32::MAX;
                    out_max[i] = -f32::MAX;
                    let mut last = 0.0f32;
                    for j in 0..npoints as usize {
                        let v = next_float(f)?;
                        in_min[i] = in_min[i].min(v);
                        in_max[i] = in_max[i].max(v);
                        in_prelut[i][j] = v;
                        if j > 0 && v < last {
                            self.logs.push("Invalid file, non increasing prelut.".to_string());
                            return Err(-1094995529);
                        }
                        last = v;
                    }
                    for j in 0..npoints as usize {
                        let v = next_float(f)?;
                        out_min[i] = out_min[i].min(v);
                        out_max[i] = out_max[i].max(v);
                        out_prelut[i][j] = v;
                    }
                } else if npoints == 2 {
                    line = next_data_line(f)?;
                    let v = sscanf_f32(&line);
                    if v.len() < 2 {
                        return Err(-1094995529);
                    }
                    in_min[i] = v[0];
                    in_max[i] = v[1];
                    line = next_data_line(f)?;
                    let v = sscanf_f32(&line);
                    if v.len() < 2 {
                        return Err(-1094995529);
                    }
                    out_min[i] = v[0];
                    out_max[i] = v[1];
                } else {
                    self.logs
                        .push("Unsupported number of pre-lut points.".to_string());
                    return Err(-0x4557_4150);
                }
                line = next_data_line(f)?;
            }
            let sz = sscanf_i32(&line);
            if sz.len() < 3 {
                return Err(EINVAL);
            }
            if sz[0] != sz[1] || sz[0] != sz[2] {
                self.logs.push(format!(
                    "Unsupported size combination: {}x{}x{}.",
                    sz[0], sz[1], sz[2]
                ));
                return Err(-0x4557_4150);
            }
            size = sz[0];
            let prelut = prelut_sizes[0] != 0 && prelut_sizes[1] != 0 && prelut_sizes[2] != 0;
            self.allocate_3dlut(size, prelut)?;
            let size2 = self.lutsize2;
            for k in 0..size {
                for j in 0..size {
                    for i in 0..size {
                        line = next_data_line(f)?;
                        let v = sscanf_f32(&line);
                        if v.len() < 3 {
                            return Err(-1094995529);
                        }
                        let vec = &mut self.lut[(i * size2 + j * size + k) as usize];
                        vec.r = v[0] * (out_max[0] - out_min[0]);
                        vec.g = v[1] * (out_max[1] - out_min[1]);
                        vec.b = v[2] * (out_max[2] - out_min[2]);
                    }
                }
            }
            break;
        }

        let prelut = prelut_sizes[0] != 0 && prelut_sizes[1] != 0 && prelut_sizes[2] != 0;
        if prelut {
            for c in 0..3 {
                self.prelut.min[c] = in_min[c];
                self.prelut.max[c] = in_max[c];
                self.prelut.scale[c] =
                    (1.0f32 / (in_max[c] - in_min[c])) * (self.prelut.size - 1) as f32;
                for i in 0..self.prelut.size {
                    let mut mix = i as f32 / (self.prelut.size - 1) as f32;
                    let x = lerpf(in_min[c], in_max[c], mix);
                    let idx = Self::nearest_sample_index(&in_prelut[c], x, 0, prelut_sizes[c] - 1);
                    let a = out_prelut[c][idx as usize];
                    let b = out_prelut[c][idx as usize + 1];
                    mix = x - in_prelut[c][idx as usize];
                    self.prelut.lut[c][i as usize] = sanitizef(lerpf(a, b, mix));
                }
            }
            self.scale = RgbVec { r: 1.0, g: 1.0, b: 1.0 };
        } else {
            self.scale.r = av_clipf(1.0 / (in_max[0] - in_min[0]), 0.0, 1.0);
            self.scale.g = av_clipf(1.0 / (in_max[1] - in_min[1]), 0.0, 1.0);
            self.scale.b = av_clipf(1.0 / (in_max[2] - in_min[2]), 0.0, 1.0);
        }
        Ok(())
    }
}

/// `NEXT_LINE()`: a hard error on EOF.
fn next_line(f: &mut LineReader) -> Result<String, i32> {
    f.gets().ok_or(-1094995529)
}

/// `NEXT_LINE(skip_line(line))`.
fn next_data_line(f: &mut LineReader) -> Result<String, i32> {
    loop {
        let line = next_line(f)?;
        if !skip_line(&line) {
            return Ok(line);
        }
    }
}

/// `NEXT_FLOAT_OR_GOTO`.
fn next_float(f: &mut LineReader) -> Result<f32, i32> {
    let word = f.next_word().ok_or(-1094995529)?;
    word.parse::<f32>().map_err(|_| -1094995529)
}


/// `fill_map()` of `drawutils.c` (the part `ff_fill_rgba_map()` needs).
fn fill_map(desc: &rustmpeg_util::PixDesc, map: &mut [u8; 4]) -> Result<(), i32> {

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


impl Lut3dFilter {
    /// `config_input()`: fill the RGBA map, the pixel step and the depth.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let desc = *av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.depth = desc.comp[0].depth;
        let is16bit = self.depth > 8;
        self.planar = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_PLANAR != 0;
        let isfloat = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_FLOAT != 0;
        self.rgba_map = fill_rgba_map(&desc)?;
        self.step = rustmpeg_util::av_get_padded_bits_per_pixel(link.format)
            >> (3 + i32::from(is16bit));
        self.format = link.format;
        // Port limit: only the 8-bit integer paths are implemented.
        if is16bit || isfloat {
            self.logs
                .push("lut3d: only the 8-bit integer paths are implemented in this port".to_string());
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }

    /// `NEAR()`.
    fn near(x: f32) -> i32 {
        (x + 0.5) as i32
    }

    /// `PREV()`.
    fn prev(x: f32) -> i32 {
        x as i32
    }

    /// `NEXT()`.
    fn next(&self, x: f32) -> i32 {
        (x as i32 + 1).min(self.lutsize - 1)
    }

    /// `interp_nearest()`.
    fn interp_nearest(&self, s: &RgbVec) -> RgbVec {
        self.lut[(Self::near(s.r) * self.lutsize2
            + Self::near(s.g) * self.lutsize
            + Self::near(s.b)) as usize]
    }

    /// `interp_trilinear()`.
    fn interp_trilinear(&self, s: &RgbVec) -> RgbVec {
        let lutsize2 = self.lutsize2;
        let lutsize = self.lutsize;
        let prev = [Self::prev(s.r), Self::prev(s.g), Self::prev(s.b)];
        let next = [self.next(s.r), self.next(s.g), self.next(s.b)];
        let d = RgbVec {
            r: s.r - prev[0] as f32,
            g: s.g - prev[1] as f32,
            b: s.b - prev[2] as f32,
        };
        let idx = |a: i32, b: i32, c: i32| (a * lutsize2 + b * lutsize + c) as usize;
        let c000 = self.lut[idx(prev[0], prev[1], prev[2])];
        let c001 = self.lut[idx(prev[0], prev[1], next[2])];
        let c010 = self.lut[idx(prev[0], next[1], prev[2])];
        let c011 = self.lut[idx(prev[0], next[1], next[2])];
        let c100 = self.lut[idx(next[0], prev[1], prev[2])];
        let c101 = self.lut[idx(next[0], prev[1], next[2])];
        let c110 = self.lut[idx(next[0], next[1], prev[2])];
        let c111 = self.lut[idx(next[0], next[1], next[2])];
        let c00 = lerp(c000, c100, d.r);
        let c10 = lerp(c010, c110, d.r);
        let c01 = lerp(c001, c101, d.r);
        let c11 = lerp(c011, c111, d.r);
        let c0 = lerp(c00, c10, d.g);
        let c1 = lerp(c01, c11, d.g);
        lerp(c0, c1, d.b)
    }

    /// `interp_pyramid()`.
    fn interp_pyramid(&self, s: &RgbVec) -> RgbVec {
        let lutsize2 = self.lutsize2;
        let lutsize = self.lutsize;
        let prev = [Self::prev(s.r), Self::prev(s.g), Self::prev(s.b)];
        let next = [self.next(s.r), self.next(s.g), self.next(s.b)];
        let d = RgbVec {
            r: s.r - prev[0] as f32,
            g: s.g - prev[1] as f32,
            b: s.b - prev[2] as f32,
        };
        let idx = |a: i32, b: i32, c: i32| (a * lutsize2 + b * lutsize + c) as usize;
        let c000 = self.lut[idx(prev[0], prev[1], prev[2])];
        let c111 = self.lut[idx(next[0], next[1], next[2])];
        let mut c = RgbVec::default();
        if d.g > d.r && d.b > d.r {
            let c001 = self.lut[idx(prev[0], prev[1], next[2])];
            let c010 = self.lut[idx(prev[0], next[1], prev[2])];
            let c011 = self.lut[idx(prev[0], next[1], next[2])];
            c.r = c000.r + (c111.r - c011.r) * d.r + (c010.r - c000.r) * d.g
                + (c001.r - c000.r) * d.b
                + (c011.r - c001.r - c010.r + c000.r) * d.g * d.b;
            c.g = c000.g + (c111.g - c011.g) * d.r + (c010.g - c000.g) * d.g
                + (c001.g - c000.g) * d.b
                + (c011.g - c001.g - c010.g + c000.g) * d.g * d.b;
            c.b = c000.b + (c111.b - c011.b) * d.r + (c010.b - c000.b) * d.g
                + (c001.b - c000.b) * d.b
                + (c011.b - c001.b - c010.b + c000.b) * d.g * d.b;
        } else if d.r > d.g && d.b > d.g {
            let c001 = self.lut[idx(prev[0], prev[1], next[2])];
            let c100 = self.lut[idx(next[0], prev[1], prev[2])];
            let c101 = self.lut[idx(next[0], prev[1], next[2])];
            c.r = c000.r + (c100.r - c000.r) * d.r + (c111.r - c101.r) * d.g
                + (c001.r - c000.r) * d.b
                + (c101.r - c001.r - c100.r + c000.r) * d.r * d.b;
            c.g = c000.g + (c100.g - c000.g) * d.r + (c111.g - c101.g) * d.g
                + (c001.g - c000.g) * d.b
                + (c101.g - c001.g - c100.g + c000.g) * d.r * d.b;
            c.b = c000.b + (c100.b - c000.b) * d.r + (c111.b - c101.b) * d.g
                + (c001.b - c000.b) * d.b
                + (c101.b - c001.b - c100.b + c000.b) * d.r * d.b;
        } else {
            let c010 = self.lut[idx(prev[0], next[1], prev[2])];
            let c110 = self.lut[idx(next[0], next[1], prev[2])];
            let c100 = self.lut[idx(next[0], prev[1], prev[2])];
            c.r = c000.r + (c100.r - c000.r) * d.r + (c010.r - c000.r) * d.g
                + (c111.r - c110.r) * d.b
                + (c110.r - c100.r - c010.r + c000.r) * d.r * d.g;
            c.g = c000.g + (c100.g - c000.g) * d.r + (c010.g - c000.g) * d.g
                + (c111.g - c110.g) * d.b
                + (c110.g - c100.g - c010.g + c000.g) * d.r * d.g;
            c.b = c000.b + (c100.b - c000.b) * d.r + (c010.b - c000.b) * d.g
                + (c111.b - c110.b) * d.b
                + (c110.b - c100.b - c010.b + c000.b) * d.r * d.g;
        }
        c
    }

    /// `interp_prism()`.
    fn interp_prism(&self, s: &RgbVec) -> RgbVec {
        let lutsize2 = self.lutsize2;
        let lutsize = self.lutsize;
        let prev = [Self::prev(s.r), Self::prev(s.g), Self::prev(s.b)];
        let next = [self.next(s.r), self.next(s.g), self.next(s.b)];
        let d = RgbVec {
            r: s.r - prev[0] as f32,
            g: s.g - prev[1] as f32,
            b: s.b - prev[2] as f32,
        };
        let idx = |a: i32, b: i32, c: i32| (a * lutsize2 + b * lutsize + c) as usize;
        let c000 = self.lut[idx(prev[0], prev[1], prev[2])];
        let c010 = self.lut[idx(prev[0], next[1], prev[2])];
        let c101 = self.lut[idx(next[0], prev[1], next[2])];
        let c111 = self.lut[idx(next[0], next[1], next[2])];
        let mut c = RgbVec::default();
        if d.b > d.r {
            let c001 = self.lut[idx(prev[0], prev[1], next[2])];
            let c011 = self.lut[idx(prev[0], next[1], next[2])];
            c.r = c000.r + (c001.r - c000.r) * d.b + (c101.r - c001.r) * d.r
                + (c010.r - c000.r) * d.g
                + (c000.r - c010.r - c001.r + c011.r) * d.b * d.g
                + (c001.r - c011.r - c101.r + c111.r) * d.r * d.g;
            c.g = c000.g + (c001.g - c000.g) * d.b + (c101.g - c001.g) * d.r
                + (c010.g - c000.g) * d.g
                + (c000.g - c010.g - c001.g + c011.g) * d.b * d.g
                + (c001.g - c011.g - c101.g + c111.g) * d.r * d.g;
            c.b = c000.b + (c001.b - c000.b) * d.b + (c101.b - c001.b) * d.r
                + (c010.b - c000.b) * d.g
                + (c000.b - c010.b - c001.b + c011.b) * d.b * d.g
                + (c001.b - c011.b - c101.b + c111.b) * d.r * d.g;
        } else {
            let c110 = self.lut[idx(next[0], next[1], prev[2])];
            let c100 = self.lut[idx(next[0], prev[1], prev[2])];
            c.r = c000.r + (c101.r - c100.r) * d.b + (c100.r - c000.r) * d.r
                + (c010.r - c000.r) * d.g
                + (c100.r - c110.r - c101.r + c111.r) * d.b * d.g
                + (c000.r - c010.r - c100.r + c110.r) * d.r * d.g;
            c.g = c000.g + (c101.g - c100.g) * d.b + (c100.g - c000.g) * d.r
                + (c010.g - c000.g) * d.g
                + (c100.g - c110.g - c101.g + c111.g) * d.b * d.g
                + (c000.g - c010.g - c100.g + c110.g) * d.r * d.g;
            c.b = c000.b + (c101.b - c100.b) * d.b + (c100.b - c000.b) * d.r
                + (c010.b - c000.b) * d.g
                + (c100.b - c110.b - c101.b + c111.b) * d.b * d.g
                + (c000.b - c010.b - c100.b + c110.b) * d.r * d.g;
        }
        c
    }

    /// `interp_tetrahedral()`.
    fn interp_tetrahedral(&self, s: &RgbVec) -> RgbVec {
        let lutsize2 = self.lutsize2;
        let lutsize = self.lutsize;
        let prev = [Self::prev(s.r), Self::prev(s.g), Self::prev(s.b)];
        let next = [self.next(s.r), self.next(s.g), self.next(s.b)];
        let d = RgbVec {
            r: s.r - prev[0] as f32,
            g: s.g - prev[1] as f32,
            b: s.b - prev[2] as f32,
        };
        let idx = |a: i32, b: i32, c: i32| (a * lutsize2 + b * lutsize + c) as usize;
        let c000 = self.lut[idx(prev[0], prev[1], prev[2])];
        let c111 = self.lut[idx(next[0], next[1], next[2])];
        let mut c = RgbVec::default();
        if d.r > d.g {
            if d.g > d.b {
                let c100 = self.lut[idx(next[0], prev[1], prev[2])];
                let c110 = self.lut[idx(next[0], next[1], prev[2])];
                c.r = (1.0 - d.r) * c000.r + (d.r - d.g) * c100.r + (d.g - d.b) * c110.r + d.b * c111.r;
                c.g = (1.0 - d.r) * c000.g + (d.r - d.g) * c100.g + (d.g - d.b) * c110.g + d.b * c111.g;
                c.b = (1.0 - d.r) * c000.b + (d.r - d.g) * c100.b + (d.g - d.b) * c110.b + d.b * c111.b;
            } else if d.r > d.b {
                let c100 = self.lut[idx(next[0], prev[1], prev[2])];
                let c101 = self.lut[idx(next[0], prev[1], next[2])];
                c.r = (1.0 - d.r) * c000.r + (d.r - d.b) * c100.r + (d.b - d.g) * c101.r + d.g * c111.r;
                c.g = (1.0 - d.r) * c000.g + (d.r - d.b) * c100.g + (d.b - d.g) * c101.g + d.g * c111.g;
                c.b = (1.0 - d.r) * c000.b + (d.r - d.b) * c100.b + (d.b - d.g) * c101.b + d.g * c111.b;
            } else {
                let c001 = self.lut[idx(prev[0], prev[1], next[2])];
                let c101 = self.lut[idx(next[0], prev[1], next[2])];
                c.r = (1.0 - d.b) * c000.r + (d.b - d.r) * c001.r + (d.r - d.g) * c101.r + d.g * c111.r;
                c.g = (1.0 - d.b) * c000.g + (d.b - d.r) * c001.g + (d.r - d.g) * c101.g + d.g * c111.g;
                c.b = (1.0 - d.b) * c000.b + (d.b - d.r) * c001.b + (d.r - d.g) * c101.b + d.g * c111.b;
            }
        } else if d.b > d.g {
            let c001 = self.lut[idx(prev[0], prev[1], next[2])];
            let c011 = self.lut[idx(prev[0], next[1], next[2])];
            c.r = (1.0 - d.b) * c000.r + (d.b - d.g) * c001.r + (d.g - d.r) * c011.r + d.r * c111.r;
            c.g = (1.0 - d.b) * c000.g + (d.b - d.g) * c001.g + (d.g - d.r) * c011.g + d.r * c111.g;
            c.b = (1.0 - d.b) * c000.b + (d.b - d.g) * c001.b + (d.g - d.r) * c011.b + d.r * c111.b;
        } else if d.b > d.r {
            let c010 = self.lut[idx(prev[0], next[1], prev[2])];
            let c011 = self.lut[idx(prev[0], next[1], next[2])];
            c.r = (1.0 - d.g) * c000.r + (d.g - d.b) * c010.r + (d.b - d.r) * c011.r + d.r * c111.r;
            c.g = (1.0 - d.g) * c000.g + (d.g - d.b) * c010.g + (d.b - d.r) * c011.g + d.r * c111.g;
            c.b = (1.0 - d.g) * c000.b + (d.g - d.b) * c010.b + (d.b - d.r) * c011.b + d.r * c111.b;
        } else {
            let c010 = self.lut[idx(prev[0], next[1], prev[2])];
            let c110 = self.lut[idx(next[0], next[1], prev[2])];
            c.r = (1.0 - d.g) * c000.r + (d.g - d.r) * c010.r + (d.r - d.b) * c110.r + d.b * c111.r;
            c.g = (1.0 - d.g) * c000.g + (d.g - d.r) * c010.g + (d.r - d.b) * c110.g + d.b * c111.g;
            c.b = (1.0 - d.g) * c000.b + (d.g - d.r) * c010.b + (d.r - d.b) * c110.b + d.b * c111.b;
        }
        c
    }

    /// The `interp_##name` dispatch.
    fn interp(&self, mode: i32, s: &RgbVec) -> RgbVec {
        match mode {
            INTERPOLATE_NEAREST => self.interp_nearest(s),
            INTERPOLATE_TRILINEAR => self.interp_trilinear(s),
            INTERPOLATE_TETRAHEDRAL => self.interp_tetrahedral(s),
            INTERPOLATE_PYRAMID => self.interp_pyramid(s),
            INTERPOLATE_PRISM => self.interp_prism(s),
            _ => self.interp_tetrahedral(s),
        }
    }

    /// `prelut_interp_1d_linear()`.
    fn prelut_interp_1d_linear(&self, idx: usize, s: f32) -> f32 {
        let lut_max = self.prelut.size - 1;
        let scaled = (s - self.prelut.min[idx]) * self.prelut.scale[idx];
        let x = av_clipf(scaled, 0.0, lut_max as f32);
        let prev = Self::prev(x);
        let next = (Self::prev(x) + 1).min(lut_max);
        let p = self.prelut.lut[idx][prev as usize];
        let n = self.prelut.lut[idx][next as usize];
        let d = x - prev as f32;
        lerpf(p, n, d)
    }

    /// `apply_prelut()`.
    fn apply_prelut(&self, s: &RgbVec) -> RgbVec {
        if self.prelut.size <= 0 {
            return *s;
        }
        RgbVec {
            r: self.prelut_interp_1d_linear(0, s.r),
            g: self.prelut_interp_1d_linear(1, s.g),
            b: self.prelut_interp_1d_linear(2, s.b),
        }
    }

    /// One pixel through prelut, scaling and interpolation.
    fn map_pixel(&self, r: f32, g: f32, b: f32, lut_max: f32) -> RgbVec {
        let rgb = RgbVec { r, g, b };
        let prelut_rgb = self.apply_prelut(&rgb);
        let scaled = RgbVec {
            r: av_clipf(prelut_rgb.r * self.scale.r * lut_max, 0.0, lut_max),
            g: av_clipf(prelut_rgb.g * self.scale.g * lut_max, 0.0, lut_max),
            b: av_clipf(prelut_rgb.b * self.scale.b * lut_max, 0.0, lut_max),
        };
        self.interp(self.interpolation, &scaled)
    }

    /// `apply_lut()` + `filter_frame()` for the 8-bit paths.
    pub fn filter(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(in_frame.format, in_frame.width, in_frame.height)?;
        av_frame_copy_props(&mut out, &in_frame);
        let lut_max = (self.lutsize - 1) as f32;
        let scale_f = 1.0f32 / 255.0;
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        if self.planar {
            let [rm, gm, bm, _am] = self.rgba_map;
            // gbrp: plane0 = G, plane1 = B, plane2 = R; gbrap adds alpha.
            let map = [gm as usize, bm as usize, rm as usize];
            let has_alpha = in_frame.plane_exists(3) && in_frame.linesize[3] != 0;
            let src_rows = [
                in_frame.plane(map[0]),
                in_frame.plane(map[1]),
                in_frame.plane(map[2]),
            ];
            let sls = [
                in_frame.linesize[map[0]].max(0) as usize,
                in_frame.linesize[map[1]].max(0) as usize,
                in_frame.linesize[map[2]].max(0) as usize,
            ];
            let dls = [
                out.linesize[map[0]].max(0) as usize,
                out.linesize[map[1]].max(0) as usize,
                out.linesize[map[2]].max(0) as usize,
            ];
            for y in 0..h {
                let mut og = vec![0u8; w];
                let mut ob = vec![0u8; w];
                let mut or = vec![0u8; w];
                for x in 0..w {
                    let g = f32::from(src_rows[0].get(y * sls[0] + x).copied().unwrap_or(0));
                    let b = f32::from(src_rows[1].get(y * sls[1] + x).copied().unwrap_or(0));
                    let r = f32::from(src_rows[2].get(y * sls[2] + x).copied().unwrap_or(0));
                    let v = self.map_pixel(r * scale_f, g * scale_f, b * scale_f, lut_max);
                    or[x] = clip_uint8((v.r * 255.0) as i32);
                    og[x] = clip_uint8((v.g * 255.0) as i32);
                    ob[x] = clip_uint8((v.b * 255.0) as i32);
                }
                for (k, (plane, data)) in [(map[0], &og), (map[1], &ob), (map[2], &or)]
                    .into_iter()
                    .enumerate()
                {
                    let d = out.plane_mut(plane);
                    let start = y * dls[k];
                    let n = (start + w).min(d.len());
                    if start < n {
                        d[start..n].copy_from_slice(&data[..n - start]);
                    }
                }
                if has_alpha {
                    let sls = in_frame.linesize[3].max(0) as usize;
                    let dls = out.linesize[3].max(0) as usize;
                    let src = in_frame.plane(3);
                    let d = out.plane_mut(3);
                    let start = y * dls;
                    let n = (start + w).min(d.len());
                    if start < n && y * sls < src.len() {
                        d[start..n].copy_from_slice(&src[y * sls..y * sls + (n - start)]);
                    }
                }
            }
        } else {
            let r = self.rgba_map[0] as usize;
            let g = self.rgba_map[1] as usize;
            let b = self.rgba_map[2] as usize;
            let a = self.rgba_map[3] as usize;
            let step = self.step as usize;
            let sls = in_frame.linesize[0].max(0) as usize;
            let dls = out.linesize[0].max(0) as usize;
            let src_rows = in_frame.plane(0);
            for y in 0..h {
                let d = out.plane_mut(0);
                for x in (0..w * step).step_by(step) {
                    let sr = f32::from(src_rows.get(y * sls + x + r).copied().unwrap_or(0));
                    let sg = f32::from(src_rows.get(y * sls + x + g).copied().unwrap_or(0));
                    let sb = f32::from(src_rows.get(y * sls + x + b).copied().unwrap_or(0));
                    let v = self.map_pixel(sr * scale_f, sg * scale_f, sb * scale_f, lut_max);
                    let o = y * dls + x;
                    d[o + r] = clip_uint8((v.r * 255.0) as i32);
                    d[o + g] = clip_uint8((v.g * 255.0) as i32);
                    d[o + b] = clip_uint8((v.b * 255.0) as i32);
                    if step == 4 {
                        d[o + a] = src_rows[y * sls + x + a];
                    }
                }
            }
        }
        Ok(out)
    }
}

impl FilterInstance for Lut3dFilter {
    fn name(&self) -> &str {
        "lut3d"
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
        if !named_in(&d, LUT3D_IN_FORMATS) {
            return Err(EINVAL);
        }
        if self.lut.is_empty() {
            self.set_identity_matrix(32)?;
        }
        self.config_input(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}



// ================================================================ waveform
//
// Port of `vf_waveform.c`.

const WFM_OVERLAY: i32 = 0;
const WFM_STACK: i32 = 1;
const WFM_PARADE: i32 = 2;

const LOWPASS: i32 = 0;
const FLAT: i32 = 1;
const AFLAT: i32 = 2;
const CHROMA: i32 = 3;
const COLOR: i32 = 4;
const ACOLOR: i32 = 5;
const XFLAT: i32 = 6;
const YFLAT: i32 = 7;

const GRAT_NONE: i32 = 0;
const GRAT_GREEN: i32 = 1;
const GRAT_ORANGE: i32 = 2;
const GRAT_INVERT: i32 = 3;

const DIGITAL: i32 = 0;
const MILLIVOLTS: i32 = 1;
const IRE: i32 = 2;

const FM_NONE: i32 = 0;
const FM_SIZE: i32 = 1;

/// `waveform`'s `input` formats for the lowpass filter.
pub const WAVEFORM_LOWPASS_IN_FORMATS: &[&str] = &[
    "gbrp", "gbrap", "gbrp9le", "gbrp10le", "gbrp12le",
    "yuv422p", "yuv420p", "yuv444p", "yuv440p", "yuv411p", "yuv410p",
    "yuvj440p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p",
    "yuva444p", "yuva422p", "yuva420p",
    "gray", "gray9le", "gray10le", "gray12le",
    "yuv444p9le", "yuv422p9le", "yuv420p9le",
    "yuva444p9le", "yuva422p9le", "yuva420p9le",
    "yuv444p10le", "yuv422p10le", "yuv420p10le",
    "yuva444p10le", "yuva422p10le", "yuva420p10le",
    "yuv444p12le", "yuv422p12le", "yuv420p12le", "yuv440p12le",
    "yuva444p12le", "yuva422p12le",
];

/// `waveform`'s `input` formats for the color filters.
pub const WAVEFORM_COLOR_IN_FORMATS: &[&str] = &[
    "gbrp", "gbrap", "gbrp9le", "gbrp10le", "gbrp12le",
    "yuv422p", "yuv420p", "yuv444p", "yuv440p", "yuv411p",
    "yuvj440p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p",
    "yuva444p", "yuva422p", "yuva420p",
    "yuv444p9le", "yuv422p9le", "yuv420p9le",
    "yuva444p9le", "yuva422p9le", "yuva420p9le",
    "yuv444p10le", "yuv422p10le", "yuv420p10le",
    "yuva444p10le", "yuva422p10le", "yuva420p10le",
    "yuv444p12le", "yuv422p12le", "yuv420p12le", "yuv440p12le",
    "yuva444p12le", "yuva422p12le",
];

/// `waveform`'s `input` formats for the flat filters.
pub const WAVEFORM_FLAT_IN_FORMATS: &[&str] = &[
    "yuv422p", "yuv420p", "yuv444p", "yuv440p", "yuv411p",
    "yuvj440p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p",
    "yuva444p", "yuva422p", "yuva420p",
    "yuv444p9le", "yuv422p9le", "yuv420p9le",
    "yuva444p9le", "yuva422p9le", "yuva420p9le",
    "yuv444p10le", "yuv422p10le", "yuv420p10le",
    "yuva444p10le", "yuva422p10le", "yuva420p10le",
    "yuv444p12le", "yuv422p12le", "yuv420p12le", "yuv440p12le",
    "yuva444p12le", "yuva422p12le",
];

/// `GraticuleLine`.
#[derive(Clone, Copy)]
struct GraticuleLine {
    name: &'static str,
    pos: u16,
}

impl Default for GraticuleLine {
    fn default() -> Self {
        Self { name: "", pos: 0 }
    }
}

/// `GraticuleLines`.
#[derive(Clone, Copy, Default)]
struct GraticuleLines {
    line: [GraticuleLine; 4],
}

const fn gl(n: [(&'static str, i32); 4]) -> GraticuleLines {
    GraticuleLines {
        line: [
            GraticuleLine { name: n[0].0, pos: n[0].1 as u16 },
            GraticuleLine { name: n[1].0, pos: n[1].1 as u16 },
            GraticuleLine { name: n[2].0, pos: n[2].1 as u16 },
            GraticuleLine { name: n[3].0, pos: n[3].1 as u16 },
        ],
    }
}

static AFLAT_DIGITAL8: [GraticuleLines; 3] = [
    gl([("16", 16 + 128), ("16", 16 + 128), ("16", 16 + 128), ("0", 0 + 128)]),
    gl([("128", 128 + 128), ("128", 128 + 128), ("128", 128 + 128), ("128", 128 + 128)]),
    gl([("235", 235 + 128), ("240", 240 + 128), ("240", 240 + 128), ("255", 255 + 128)]),
];

static AFLAT_MILLIVOLTS8: [GraticuleLines; 5] = [
    gl([("0", 16 + 128), ("0", 16 + 128), ("0", 16 + 128), ("0", 0 + 128)]),
    gl([("175", 71 + 128), ("175", 72 + 128), ("175", 72 + 128), ("175", 64 + 128)]),
    gl([("350", 126 + 128), ("350", 128 + 128), ("350", 128 + 128), ("350", 128 + 128)]),
    gl([("525", 180 + 128), ("525", 184 + 128), ("525", 184 + 128), ("525", 192 + 128)]),
    gl([("700", 235 + 128), ("700", 240 + 128), ("700", 240 + 128), ("700", 255 + 128)]),
];

static AFLAT_IRE8: [GraticuleLines; 7] = [
    gl([("-25", -39 + 128), ("-25", -40 + 128), ("-25", -40 + 128), ("-25", -64 + 128)]),
    gl([("0", 16 + 128), ("0", 16 + 128), ("0", 16 + 128), ("0", 0 + 128)]),
    gl([("25", 71 + 128), ("25", 72 + 128), ("25", 72 + 128), ("25", 64 + 128)]),
    gl([("50", 126 + 128), ("50", 128 + 128), ("50", 128 + 128), ("50", 128 + 128)]),
    gl([("75", 180 + 128), ("75", 184 + 128), ("75", 184 + 128), ("75", 192 + 128)]),
    gl([("100", 235 + 128), ("100", 240 + 128), ("100", 240 + 128), ("100", 256 + 128)]),
    gl([("125", 290 + 128), ("125", 296 + 128), ("125", 296 + 128), ("125", 320 + 128)]),
];

static FLAT_DIGITAL8: [GraticuleLines; 3] = [
    gl([("16", 16 + 256), ("16", 16 + 256), ("16", 16 + 256), ("0", 0 + 256)]),
    gl([("128", 128 + 256), ("128", 128 + 256), ("128", 128 + 256), ("128", 128 + 256)]),
    gl([("235", 235 + 256), ("240", 240 + 256), ("240", 240 + 256), ("255", 255 + 256)]),
];

static FLAT_MILLIVOLTS8: [GraticuleLines; 5] = [
    gl([("0", 16 + 256), ("0", 16 + 256), ("0", 16 + 256), ("0", 0 + 256)]),
    gl([("175", 71 + 256), ("175", 72 + 256), ("175", 72 + 256), ("175", 64 + 256)]),
    gl([("350", 126 + 256), ("350", 128 + 256), ("350", 128 + 256), ("350", 128 + 256)]),
    gl([("525", 180 + 256), ("525", 184 + 256), ("525", 184 + 256), ("525", 192 + 256)]),
    gl([("700", 235 + 256), ("700", 240 + 256), ("700", 240 + 256), ("700", 255 + 256)]),
];

static FLAT_IRE8: [GraticuleLines; 7] = [
    gl([("-25", -39 + 256), ("-25", -40 + 256), ("-25", -40 + 256), ("-25", -64 + 256)]),
    gl([("0", 16 + 256), ("0", 16 + 256), ("0", 16 + 256), ("0", 0 + 256)]),
    gl([("25", 71 + 256), ("25", 72 + 256), ("25", 72 + 256), ("25", 64 + 256)]),
    gl([("50", 126 + 256), ("50", 128 + 256), ("50", 128 + 256), ("50", 128 + 256)]),
    gl([("75", 180 + 256), ("75", 184 + 256), ("75", 184 + 256), ("75", 192 + 256)]),
    gl([("100", 235 + 256), ("100", 240 + 256), ("100", 240 + 256), ("100", 256 + 256)]),
    gl([("125", 290 + 256), ("125", 296 + 256), ("125", 296 + 256), ("125", 320 + 256)]),
];

static DIGITAL8: [GraticuleLines; 3] = [
    gl([("16", 16), ("16", 16), ("16", 16), ("0", 0)]),
    gl([("128", 128), ("128", 128), ("128", 128), ("128", 128)]),
    gl([("235", 235), ("240", 240), ("240", 240), ("255", 255)]),
];

static MILLIVOLTS8: [GraticuleLines; 5] = [
    gl([("0", 16), ("0", 16), ("0", 16), ("0", 0)]),
    gl([("175", 71), ("175", 72), ("175", 72), ("175", 64)]),
    gl([("350", 126), ("350", 128), ("350", 128), ("350", 128)]),
    gl([("525", 180), ("525", 184), ("525", 184), ("525", 192)]),
    gl([("700", 235), ("700", 240), ("700", 240), ("700", 255)]),
];

static IRE8: [GraticuleLines; 5] = [
    gl([("0", 16), ("0", 16), ("0", 16), ("0", 0)]),
    gl([("25", 71), ("25", 72), ("25", 72), ("25", 64)]),
    gl([("50", 126), ("50", 128), ("50", 128), ("50", 128)]),
    gl([("75", 180), ("75", 184), ("75", 184), ("75", 192)]),
    gl([("100", 235), ("100", 240), ("100", 240), ("100", 255)]),
];

static CHROMA_DIGITAL8: [GraticuleLines; 5] = [
    gl([("50", 50), ("50", 50), ("50", 50), ("50", 50)]),
    gl([("100", 100), ("100", 100), ("100", 100), ("100", 100)]),
    gl([("150", 150), ("150", 150), ("150", 150), ("150", 150)]),
    gl([("200", 200), ("200", 200), ("200", 200), ("200", 200)]),
    gl([("255", 255), ("255", 255), ("255", 255), ("255", 255)]),
];

/// `vf_waveform.c`.
pub struct WaveformFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    // options
    /// `mode` option.
    pub mode: i32,
    /// `intensity` option.
    pub fintensity: f32,
    /// `mirror` option.
    pub mirror: bool,
    /// `display` option.
    pub display: i32,
    /// `components` option.
    pub pcomp: i32,
    /// `envelope` option.
    pub envelope: i32,
    /// `filter` option.
    pub filter: i32,
    /// `graticule` option.
    pub graticule: i32,
    /// `opacity` option.
    pub opacity: f32,
    /// `flags` option.
    pub flags: i32,
    /// `scale` option.
    pub scale: i32,
    /// `bgopacity` option.
    pub bgopacity: f32,
    /// `tint0` / `tint1` options.
    pub ftint: [f32; 2],
    /// `fitmode` option.
    pub fitmode: i32,
    /// `input` option.
    pub input: i32,
    // state
    acomp: i32,
    dcomp: i32,
    ncomp: i32,
    bg_color: [u8; 4],
    intensity: i32,
    estart: [i32; 4],
    eend: [i32; 4],
    emax: [[Vec<i32>; 4]; 4],
    emin: [[Vec<i32>; 4]; 4],
    bits: i32,
    max: i32,
    size: i32,
    grat_yuva_color: [u8; 4],
    shift_w: [i32; 4],
    shift_h: [i32; 4],
    glines: &'static [GraticuleLines],
    nb_glines: usize,
    rgb: bool,
    tint: [i32; 2],
    desc: Option<rustmpeg_util::PixDesc>,
    odesc: Option<rustmpeg_util::PixDesc>,
    /// Negotiated output format (`None`: first upstream candidate).
    pub out_format: Option<i32>,
    out_w: i32,
    out_h: i32,
    w: i32,
    h: i32,
    format: i32,
    configured: bool,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}
/// `avpriv_cga_font_get()` data (`xga_font_data.c`, 256 glyphs x 8 rows).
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

/// `AV_OPT_TYPE_FLAGS` value parsing (`a+b`, named constants or numbers).
fn parse_flags_opt(s: &str, named: &[(&str, i32)]) -> Result<i32, i32> {
    let t = strip_quotes(s);
    let mut out = 0i32;
    let mut any = false;
    for tok in t.split('+') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((_, v)) = named.iter().find(|(n, _)| *n == tok) {
            out |= *v;
            any = true;
        } else {
            return Err(EINVAL);
        }
    }
    if any {
        Ok(out)
    } else {
        let named64: Vec<(&str, f64)> = named.iter().map(|(n, v)| (*n, f64::from(*v))).collect();
        Ok(llrint(eval_number(&t, 0.0, 3.0, &named64, 1.0)?) as i32)
    }
}

impl WaveformFilter {
    /// Parse `waveform` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 1,
            fintensity: 0.04,
            mirror: true,
            display: WFM_STACK,
            pcomp: 1,
            envelope: 0,
            filter: LOWPASS,
            graticule: GRAT_NONE,
            opacity: 0.75,
            flags: 1,
            scale: DIGITAL,
            bgopacity: 0.75,
            ftint: [0.0, 0.0],
            fitmode: FM_NONE,
            input: 1,
            acomp: 0,
            dcomp: 0,
            ncomp: 0,
            bg_color: [0; 4],
            intensity: 0,
            estart: [0; 4],
            eend: [0; 4],
            emax: Default::default(),
            emin: Default::default(),
            bits: 8,
            max: 256,
            size: 256,
            grat_yuva_color: [0; 4],
            shift_w: [0; 4],
            shift_h: [0; 4],
            glines: &[],
            nb_glines: 0,
            rgb: false,
            tint: [0; 2],
            desc: None,
            odesc: None,
            out_format: None,
            out_w: 0,
            out_h: 0,
            w: 0,
            h: 0,
            format: -1,
            configured: false,
            logs: Vec::new(),
        });
        let positional = [
            "mode", "intensity", "mirror", "display", "components", "envelope", "filter",
            "graticule", "opacity", "flags", "scale", "bgopacity", "tint0", "tint1", "fitmode",
            "input",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "mode" | "m" => {
                    s.mode = parse_int_unit_opt(val, 0.0, 1.0, 1.0, &[("row", 0.0), ("column", 1.0)])?;
                }
                "intensity" | "i" => s.fintensity = parse_float_opt(val, 0.0, 1.0, 0.04)?,
                "mirror" | "r" => s.mirror = parse_bool_opt(val)?,
                "display" | "d" => {
                    s.display = parse_int_unit_opt(
                        val, 0.0, 2.0, 1.0,
                        &[("overlay", 0.0), ("stack", 1.0), ("parade", 2.0)],
                    )?;
                }
                "components" | "c" => s.pcomp = parse_int_opt(val, 1.0, 15.0, 1.0)?,
                "envelope" | "e" => {
                    s.envelope = parse_int_unit_opt(
                        val, 0.0, 3.0, 0.0,
                        &[("none", 0.0), ("instant", 1.0), ("peak", 2.0), ("peak+instant", 3.0)],
                    )?;
                }
                "filter" | "f" => {
                    s.filter = parse_int_unit_opt(
                        val, 0.0, 7.0, 0.0,
                        &[("lowpass", 0.0), ("flat", 1.0), ("aflat", 2.0), ("chroma", 3.0),
                          ("color", 4.0), ("acolor", 5.0), ("xflat", 6.0), ("yflat", 7.0)],
                    )?;
                }
                "graticule" | "g" => {
                    s.graticule = parse_int_unit_opt(
                        val, 0.0, 3.0, 0.0,
                        &[("none", 0.0), ("green", 1.0), ("orange", 2.0), ("invert", 3.0)],
                    )?;
                }
                "opacity" | "o" => s.opacity = parse_float_opt(val, 0.0, 1.0, 0.75)?,
                "flags" | "fl" => {
                    s.flags = parse_flags_opt(val, &[("numbers", 1), ("dots", 2)])?;
                }
                "scale" | "s" => {
                    s.scale = parse_int_unit_opt(
                        val, 0.0, 2.0, 0.0,
                        &[("digital", 0.0), ("millivolts", 1.0), ("ire", 2.0)],
                    )?;
                }
                "bgopacity" | "b" => s.bgopacity = parse_float_opt(val, 0.0, 1.0, 0.75)?,
                "tint0" | "t0" => s.ftint[0] = parse_float_opt(val, -1.0, 1.0, 0.0)?,
                "tint1" | "t1" => s.ftint[1] = parse_float_opt(val, -1.0, 1.0, 0.0)?,
                "fitmode" | "fm" => {
                    s.fitmode = parse_int_unit_opt(
                        val, 0.0, 1.0, 0.0, &[("none", 0.0), ("size", 1.0)],
                    )?;
                }
                "input" => {
                    s.input = parse_int_unit_opt(
                        val, 0.0, 1.0, 1.0, &[("all", 0.0), ("first", 1.0)],
                    )?;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Accepted input formats for the selected filter.
    #[must_use]
    pub fn in_formats(&self) -> Vec<i32> {
        let list: &[&str] = match self.filter {
            LOWPASS => WAVEFORM_LOWPASS_IN_FORMATS,
            CHROMA | XFLAT | YFLAT | AFLAT | FLAT => WAVEFORM_FLAT_IN_FORMATS,
            ACOLOR | COLOR => WAVEFORM_COLOR_IN_FORMATS,
            _ => &[],
        };
        list.iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// The output format the graph negotiates for the given input format.
    fn negotiated_out_format(&self, in_desc: &rustmpeg_util::PixDesc) -> i32 {
        if let Some(f) = self.out_format {
            return f;
        }
        let ncomp = in_desc.nb_components;
        let depth = in_desc.comp[0].depth;
        let rgb = in_desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
        let name = if self.filter == LOWPASS && ncomp == 1 && depth == 8 {
            "gray"
        } else if rgb && depth == 8 && ncomp > 2 {
            "gbrp"
        } else if depth == 8 && ncomp > 2 {
            "yuv444p"
        } else {
            "yuv444p"
        };
        rustmpeg_util::pixfmt::av_pix_fmt_from_name(name).unwrap_or(-1)
    }

    /// `config_input()`.
    pub fn config_input(&mut self, link: &Link) -> Result<(), i32> {
        let desc = *av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        self.desc = Some(desc);
        self.ncomp = desc.nb_components;
        self.bits = desc.comp[0].depth;
        self.max = 1 << self.bits;
        if self.bits > 8 {
            self.logs
                .push("waveform: only the 8-bit paths are implemented in this port".to_string());
            return Err(EINVAL);
        }

        self.shift_w[0] = 0;
        self.shift_w[3] = 0;
        self.shift_h[0] = 0;
        self.shift_h[3] = 0;
        self.shift_w[1] = desc.log2_chroma_w;
        self.shift_w[2] = desc.log2_chroma_w;
        self.shift_h[1] = desc.log2_chroma_h;
        self.shift_h[2] = desc.log2_chroma_h;

        self.size = match self.filter {
            XFLAT | YFLAT | AFLAT => 256 * 2,
            FLAT => 256 * 3,
            _ => 256,
        };

        self.grat_yuva_color[0] = 255;
        self.grat_yuva_color[1] = if self.graticule == GRAT_INVERT { 255 } else { 0 };
        self.grat_yuva_color[2] = if self.graticule == GRAT_ORANGE || self.graticule == GRAT_INVERT {
            255
        } else {
            0
        };
        self.grat_yuva_color[3] = 255;

        self.glines = match self.filter {
            COLOR | ACOLOR | LOWPASS => match self.scale {
                DIGITAL => &DIGITAL8,
                MILLIVOLTS => &MILLIVOLTS8,
                IRE => &IRE8,
                _ => &[],
            },
            CHROMA => match self.scale {
                DIGITAL => &CHROMA_DIGITAL8,
                MILLIVOLTS => &MILLIVOLTS8,
                IRE => &IRE8,
                _ => &[],
            },
            XFLAT | YFLAT | AFLAT => match self.scale {
                DIGITAL => &AFLAT_DIGITAL8,
                MILLIVOLTS => &AFLAT_MILLIVOLTS8,
                IRE => &AFLAT_IRE8,
                _ => &[],
            },
            FLAT => match self.scale {
                DIGITAL => &FLAT_DIGITAL8,
                MILLIVOLTS => &FLAT_MILLIVOLTS8,
                IRE => &FLAT_IRE8,
                _ => &[],
            },
            _ => &[],
        };
        self.nb_glines = self.glines.len();

        self.size <<= self.bits - 8;

        self.rgb = matches!(
            link.format,
            x if x == fmt_pix("gbrp") || x == fmt_pix("gbrap") || x == fmt_pix("gbrp9le")
                || x == fmt_pix("gbrp10le") || x == fmt_pix("gbrp12le")
        );
        self.bg_color = if self.rgb {
            [0, 0, 0, 255]
        } else {
            [0, 127, 127, 255]
        };
        self.out_format = Some(self.negotiated_out_format(&desc));
        self.odesc = av_pix_fmt_desc_get(self.out_format.unwrap()).copied();
        self.w = link.w;
        self.h = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `config_output()`.
    pub fn config_output(&mut self) -> Result<(), i32> {
        let ncomp = self.ncomp;
        let mut comp = 0;
        for i in 0..ncomp {
            if (1 << i) & self.pcomp != 0 {
                comp += 1;
            }
        }
        self.acomp = comp;
        if self.acomp == 0 {
            return Err(EINVAL);
        }
        let odesc = self.odesc.ok_or(EINVAL)?;
        self.dcomp = odesc.nb_components;
        let (out_w, out_h, size);
        if self.mode != 0 {
            out_h = self.size * ((comp * i32::from(self.display == WFM_STACK)).max(1));
            out_w = self.w * ((comp * i32::from(self.display == WFM_PARADE)).max(1));
            size = self.w;
        } else {
            out_w = self.size * ((comp * i32::from(self.display == WFM_STACK)).max(1));
            out_h = self.h * ((comp * i32::from(self.display == WFM_PARADE)).max(1));
            size = self.h;
        }
        // emax/emin scratch
        for p in 0..self.ncomp as usize {
            let plane = self.desc.unwrap().comp[p].plane as usize;
            if (1 << p) & self.pcomp == 0 {
                continue;
            }
            for k in 0..4 {
                self.emax[plane][k] = vec![0i32; size as usize];
                self.emin[plane][k] = vec![0i32; size as usize];
            }
        }
        let mut j = 0;
        for p in 0..self.ncomp as usize {
            let plane = self.desc.unwrap().comp[p].plane as usize;
            if (1 << p) & self.pcomp == 0 {
                continue;
            }
            let offset = j * self.size * i32::from(self.display == WFM_STACK);
            j += 1;
            self.estart[plane] = offset;
            self.eend[plane] = offset + self.size - 1;
            for i in 0..size as usize {
                for k in 0..4 {
                    self.emax[plane][k][i] = self.estart[plane];
                    self.emin[plane][k][i] = self.eend[plane];
                }
            }
        }
        self.out_w = out_w;
        self.out_h = out_h;
        Ok(())
    }
}

/// A mutable plane snapshot used to translate the C pointer arithmetic
/// without aliasing hazards.
struct PlaneBuf {
    data: Vec<u8>,
    ls: isize,
}

impl PlaneBuf {
    fn from_frame(f: &AVFrame, p: usize) -> Self {
        Self { data: f.plane(p).to_vec(), ls: f.linesize[p].max(0) as isize }
    }

    fn get(&self, i: isize) -> u8 {
        if i < 0 { 0 } else { self.data.get(i as usize).copied().unwrap_or(0) }
    }

    fn set(&mut self, i: isize, v: u8) {
        if i >= 0 {
            if let Some(x) = self.data.get_mut(i as usize) {
                *x = v;
            }
        }
    }

    fn update(&mut self, i: isize, max: i32, intensity: i32) {
        if i < 0 {
            return;
        }
        if let Some(x) = self.data.get_mut(i as usize) {
            if i32::from(*x) <= max {
                *x = (i32::from(*x) + intensity) as u8;
            } else {
                *x = 255;
            }
        }
    }

    fn update_cr(&mut self, i: isize, intensity: i32) {
        if i < 0 {
            return;
        }
        if let Some(x) = self.data.get_mut(i as usize) {
            if i32::from(*x) - intensity > 0 {
                *x -= intensity as u8;
            } else {
                *x = 0;
            }
        }
    }

    fn save(&self, f: &mut AVFrame, p: usize) {
        let d = f.plane_mut(p);
        let n = d.len().min(self.data.len());
        d[..n].copy_from_slice(&self.data[..n]);
    }
}

/// Read `frame->data[plane][row*linesize + col]` (0 outside).
fn srcv(f: &AVFrame, plane: usize, row: isize, col: isize) -> u8 {
    if row < 0 || col < 0 {
        return 0;
    }
    let ls = f.linesize[plane].max(0) as isize;
    gat(f.plane(plane), row * ls + col)
}

impl WaveformFilter {
    /// `lowpass()` 8-bit.
    #[allow(clippy::too_many_lines)]
    fn slice_lowpass(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let plane = desc.comp[component].plane as usize;
        let dplane = if self.rgb || self.display == WFM_OVERLAY { plane } else { 0 };
        let shift_w = self.shift_w[component] as u32;
        let shift_h = self.shift_h[component] as u32;
        let src_h = ceil_shift(in_f.height, shift_h);
        let src_w = ceil_shift(in_f.width, shift_w);
        let step = if column { 1i32 << shift_w } else { 1i32 << shift_h };
        let max = 255 - self.intensity;
        let intensity = self.intensity;
        let size = self.size;
        let mut d0 = PlaneBuf::from_frame(out, dplane);
        let dls = d0.ls;
        for y in 0..src_h {
            for x in 0..src_w {
                let p = i32::from(srcv(in_f, plane, (y >> shift_h) as isize, (x >> shift_w) as isize));
                for i in 0..step {
                    if column {
                        let row = offset_y + if mirror { size - 1 - p } else { p };
                        let col = offset_x + x * step + i;
                        d0.update(row as isize * dls + col as isize, max, intensity);
                    } else {
                        let row = offset_y + y * step + i;
                        let col = offset_x + if mirror { size - 1 - p } else { p };
                        d0.update(row as isize * dls + col as isize, max, intensity);
                    }
                }
            }
        }
        // tint the chroma planes from the luma trace
        if self.display != WFM_OVERLAY && !self.rgb && out.plane_exists(1) && out.plane_exists(2) {
            let bg = i32::from(self.bg_color[0]);
            let t0 = self.tint[0] as u8;
            let t1 = self.tint[1] as u8;
            let mut d1 = PlaneBuf::from_frame(out, 1);
            let mut d2 = PlaneBuf::from_frame(out, 2);
            if column {
                for y in 0..self.max {
                    for x in 0..(src_w * step) {
                        let i = offset_y as isize * dls
                            + offset_x as isize
                            + y as isize * dls
                            + x as isize;
                        if i32::from(d0.get(i)) != bg {
                            d1.set(i, t0);
                            d2.set(i, t1);
                        }
                    }
                }
            } else {
                for y in 0..src_h * step {
                    for x in 0..self.max {
                        let i = (offset_y + y) as isize * dls + offset_x as isize + x as isize;
                        if i32::from(d0.get(i)) != bg {
                            d1.set(i, t0);
                            d2.set(i, t1);
                        }
                    }
                }
            }
            d1.save(out, 1);
            d2.save(out, 2);
        }
        d0.save(out, dplane);
    }


}

/// The whole video buffer as one address space (the C `out->data[]` pointers
/// are views into one allocation). Plane `p` starts at `base[p]`.
struct FrameBuf {
    data: Vec<u8>,
    base: [isize; 4],
    ls: [isize; 4],
}

impl FrameBuf {
    fn from_frame(f: &AVFrame) -> Self {
        let mut base = [0isize; 4];
        let mut ls = [0isize; 4];
        for i in 0..4 {
            base[i] = f.data_offset[i] as isize;
            ls[i] = f.linesize[i].max(0) as isize;
        }
        Self { data: f.plane(0).to_vec(), base, ls }
    }

    fn get(&self, i: isize) -> u8 {
        if i < 0 { 0 } else { self.data.get(i as usize).copied().unwrap_or(0) }
    }

    fn set(&mut self, i: isize, v: u8) {
        if i >= 0 {
            if let Some(x) = self.data.get_mut(i as usize) {
                *x = v;
            }
        }
    }

    fn update(&mut self, i: isize, max: i32, intensity: i32) {
        if i < 0 {
            return;
        }
        if let Some(x) = self.data.get_mut(i as usize) {
            if i32::from(*x) <= max {
                *x = (i32::from(*x) + intensity) as u8;
            } else {
                *x = 255;
            }
        }
    }

    fn update_cr(&mut self, i: isize, intensity: i32) {
        if i < 0 {
            return;
        }
        if let Some(x) = self.data.get_mut(i as usize) {
            if i32::from(*x) - intensity > 0 {
                *x -= intensity as u8;
            } else {
                *x = 0;
            }
        }
    }

    fn save(&self, f: &mut AVFrame) {
        let d = f.plane_mut(0);
        let n = d.len().min(self.data.len());
        d[..n].copy_from_slice(&self.data[..n]);
    }
}

impl WaveformFilter {
    /// `flat()` 8-bit.
    fn slice_flat(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let ncomp = self.ncomp as usize;
        let plane = desc.comp[component].plane as usize;
        let p = [plane, (plane + 1) % ncomp, (plane + 2) % ncomp];
        let sw = [self.shift_w[component] as u32, self.shift_w[(component + 1) % ncomp] as u32, self.shift_w[(component + 2) % ncomp] as u32];
        let sh = [self.shift_h[component] as u32, self.shift_h[(component + 1) % ncomp] as u32, self.shift_h[(component + 2) % ncomp] as u32];
        let src_h = in_f.height;
        let src_w = in_f.width;
        let max = 255 - self.intensity;
        let intensity = self.intensity;
        let size = self.size;
        let mut fb = FrameBuf::from_frame(out);
        let b0 = fb.base[p[0]] + offset_y as isize * fb.ls[p[0]] + offset_x as isize;
        let b1 = fb.base[p[1]] + offset_y as isize * fb.ls[p[1]] + offset_x as isize;
        let l0 = fb.ls[p[0]];
        let l1 = fb.ls[p[1]];
        if column {
            for x in 0..src_w {
                for y in 0..src_h {
                    let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)) + 256;
                    let c1 = (i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize)) - 128).abs()
                        + (i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize)) - 128).abs();
                    fb.update(b0 + x as isize + rowidx(mirror, size, c0) * l0, max, intensity);
                    fb.update(b1 + x as isize + rowidx(mirror, size, c0 - c1) * l1, max, intensity);
                    fb.update(b1 + x as isize + rowidx(mirror, size, c0 + c1) * l1, max, intensity);
                }
            }
        } else {
            for y in 0..src_h {
                for x in 0..src_w {
                    let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)) + 256;
                    let c1 = (i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize)) - 128).abs()
                        + (i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize)) - 128).abs();
                    fb.update(b0 + y as isize * l0 + rowidx(mirror, size, c0), max, intensity);
                    fb.update(b1 + y as isize * l1 + rowidx(mirror, size, c0 - c1), max, intensity);
                    fb.update(b1 + y as isize * l1 + rowidx(mirror, size, c0 + c1), max, intensity);
                }
            }
        }
        fb.save(out);
    }

    /// `aflat()` / `xflat()` / `yflat()` 8-bit.
    fn slice_aflat(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let ncomp = self.ncomp as usize;
        let plane = desc.comp[component].plane as usize;
        let p = [plane, (plane + 1) % ncomp, (plane + 2) % ncomp];
        let sw = [self.shift_w[component] as u32, self.shift_w[(component + 1) % ncomp] as u32, self.shift_w[(component + 2) % ncomp] as u32];
        let sh = [self.shift_h[component] as u32, self.shift_h[(component + 1) % ncomp] as u32, self.shift_h[(component + 2) % ncomp] as u32];
        let src_h = in_f.height;
        let src_w = in_f.width;
        let limit = self.max - 1;
        let max = limit - self.intensity;
        let intensity = self.intensity;
        let mid = self.max / 2;
        let size = self.size;
        let yflat = self.filter == YFLAT;
        let mut fb = FrameBuf::from_frame(out);
        let bs = [
            fb.base[p[0]] + offset_y as isize * fb.ls[p[0]] + offset_x as isize,
            fb.base[p[1]] + offset_y as isize * fb.ls[p[1]] + offset_x as isize,
            fb.base[p[2]] + offset_y as isize * fb.ls[p[2]] + offset_x as isize,
        ];
        let ls = [fb.ls[p[0]], fb.ls[p[1]], fb.ls[p[2]]];
        if column {
            for x in 0..src_w {
                for y in 0..src_h {
                    let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)).min(limit) + mid;
                    let c1 = i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize)).min(limit) - mid;
                    let c2 = i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize)).min(limit) - mid;
                    let i0 = bs[0] + x as isize + rowidx(mirror, size, c0) * ls[0];
                    fb.update(i0, max, intensity);
                    let i1 = bs[1] + x as isize + rowidx(mirror, size, c0 + c1) * ls[1];
                    if yflat { fb.update_cr(i1, intensity) } else { fb.update(i1, max, intensity) }
                    let i2 = bs[2] + x as isize + rowidx(mirror, size, c0 + c2) * ls[2];
                    if self.filter == AFLAT { fb.update(i2, max, intensity) } else { fb.update_cr(i2, intensity) }
                }
            }
        } else {
            for y in 0..src_h {
                for x in 0..src_w {
                    let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)).min(limit) + mid;
                    let c1 = i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize)).min(limit) - mid;
                    let c2 = i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize)).min(limit) - mid;
                    let i0 = bs[0] + y as isize * ls[0] + rowidx(mirror, size, c0);
                    fb.update(i0, max, intensity);
                    let i1 = bs[1] + y as isize * ls[1] + rowidx(mirror, size, c0 + c1);
                    if yflat { fb.update_cr(i1, intensity) } else { fb.update(i1, max, intensity) }
                    let i2 = bs[2] + y as isize * ls[2] + rowidx(mirror, size, c0 + c2);
                    if self.filter == AFLAT { fb.update(i2, max, intensity) } else { fb.update_cr(i2, intensity) }
                }
            }
        }
        fb.save(out);
    }

    /// `chroma()` 8-bit.
    fn slice_chroma(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let ncomp = self.ncomp as usize;
        let plane = desc.comp[component].plane as usize;
        let p1 = (plane + 1) % ncomp;
        let p2 = (plane + 2) % ncomp;
        let sw = [self.shift_w[(component + 1) % ncomp] as u32, self.shift_w[(component + 2) % ncomp] as u32];
        let sh = [self.shift_h[(component + 1) % ncomp] as u32, self.shift_h[(component + 2) % ncomp] as u32];
        let src_h = in_f.height;
        let src_w = in_f.width;
        let max = 255 - self.intensity;
        let intensity = self.intensity;
        let size = self.size;
        let mut d0 = PlaneBuf::from_frame(out, plane);
        let dls = d0.ls;
        if column {
            for x in 0..src_w {
                for y in 0..src_h {
                    let sum = (i32::from(srcv(in_f, p1, (y >> sh[0]) as isize, (x >> sw[0]) as isize)) - 128).abs()
                        + (i32::from(srcv(in_f, p2, (y >> sh[1]) as isize, (x >> sw[1]) as isize)) - 127).abs();
                    let base = offset_y as isize * dls + offset_x as isize + x as isize;
                    d0.update(base + rowidx(mirror, size, sum) * dls, max, intensity);
                }
            }
        } else {
            for y in 0..src_h {
                for x in 0..src_w {
                    let sum = (i32::from(srcv(in_f, p1, (y >> sh[0]) as isize, (x >> sw[0]) as isize)) - 128).abs()
                        + (i32::from(srcv(in_f, p2, (y >> sh[1]) as isize, (x >> sw[1]) as isize)) - 127).abs();
                    let base = (offset_y + y) as isize * dls + offset_x as isize;
                    d0.update(base + rowidx(mirror, size, sum), max, intensity);
                }
            }
        }
        d0.save(out, plane);
    }

    /// `color()` 8-bit.
    fn slice_color(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let ncomp = self.ncomp as usize;
        let plane = desc.comp[component].plane as usize;
        let p = [plane, (plane + 1) % ncomp, (plane + 2) % ncomp];
        let sw = [self.shift_w[component] as u32, self.shift_w[(component + 1) % ncomp] as u32, self.shift_w[(component + 2) % ncomp] as u32];
        let sh = [self.shift_h[component] as u32, self.shift_h[(component + 1) % ncomp] as u32, self.shift_h[(component + 2) % ncomp] as u32];
        let src_h = in_f.height;
        let src_w = in_f.width;
        let size = self.size;
        let limit = self.max - 1;
        let mut fb = FrameBuf::from_frame(out);
        let bs = [
            fb.base[p[0]] + offset_y as isize * fb.ls[p[0]] + offset_x as isize,
            fb.base[p[1]] + offset_y as isize * fb.ls[p[1]] + offset_x as isize,
            fb.base[p[2]] + offset_y as isize * fb.ls[p[2]] + offset_x as isize,
        ];
        let ls = [fb.ls[p[0]], fb.ls[p[1]], fb.ls[p[2]]];
        for y in 0..src_h {
            for x in 0..src_w {
                let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)).min(limit);
                let c1 = i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize));
                let c2 = i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize));
                if column {
                    let row = rowidx(mirror, size, c0);
                    fb.set(bs[0] + x as isize + row * ls[0], c0 as u8);
                    fb.set(bs[1] + x as isize + row * ls[1], c1 as u8);
                    fb.set(bs[2] + x as isize + row * ls[2], c2 as u8);
                } else {
                    let col = rowidx(mirror, size, c0);
                    fb.set(bs[0] + y as isize * ls[0] + col, c0 as u8);
                    fb.set(bs[1] + y as isize * ls[1] + col, c1 as u8);
                    fb.set(bs[2] + y as isize * ls[2] + col, c2 as u8);
                }
            }
        }
        fb.save(out);
    }

    /// `acolor()` 8-bit.
    fn slice_acolor(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
        column: bool,
        mirror: bool,
    ) {
        let desc = self.desc.unwrap();
        let ncomp = self.ncomp as usize;
        let plane = desc.comp[component].plane as usize;
        let p = [plane, (plane + 1) % ncomp, (plane + 2) % ncomp];
        let sw = [self.shift_w[component] as u32, self.shift_w[(component + 1) % ncomp] as u32, self.shift_w[(component + 2) % ncomp] as u32];
        let sh = [self.shift_h[component] as u32, self.shift_h[(component + 1) % ncomp] as u32, self.shift_h[(component + 2) % ncomp] as u32];
        let src_h = in_f.height;
        let src_w = in_f.width;
        let size = self.size;
        let limit = self.max - 1;
        let max = 255 - self.intensity;
        let intensity = self.intensity;
        let mut fb = FrameBuf::from_frame(out);
        let bs = [
            fb.base[p[0]] + offset_y as isize * fb.ls[p[0]] + offset_x as isize,
            fb.base[p[1]] + offset_y as isize * fb.ls[p[1]] + offset_x as isize,
            fb.base[p[2]] + offset_y as isize * fb.ls[p[2]] + offset_x as isize,
        ];
        let ls = [fb.ls[p[0]], fb.ls[p[1]], fb.ls[p[2]]];
        for y in 0..src_h {
            for x in 0..src_w {
                let c0 = i32::from(srcv(in_f, p[0], (y >> sh[0]) as isize, (x >> sw[0]) as isize)).min(limit);
                let c1 = i32::from(srcv(in_f, p[1], (y >> sh[1]) as isize, (x >> sw[1]) as isize));
                let c2 = i32::from(srcv(in_f, p[2], (y >> sh[2]) as isize, (x >> sw[2]) as isize));
                if column {
                    let row = rowidx(mirror, size, c0);
                    fb.update(bs[0] + x as isize + row * ls[0], max, intensity);
                    fb.set(bs[1] + x as isize + row * ls[1], c1 as u8);
                    fb.set(bs[2] + x as isize + row * ls[2], c2 as u8);
                } else {
                    let col = rowidx(mirror, size, c0);
                    fb.update(bs[0] + y as isize * ls[0] + col, max, intensity);
                    fb.set(bs[1] + y as isize * ls[1] + col, c1 as u8);
                    fb.set(bs[2] + y as isize * ls[2] + col, c2 as u8);
                }
            }
        }
        fb.save(out);
    }
}
/// The row/column index the C reaches through a mirrored signed linesize.
fn rowidx(mirror: bool, size: i32, v: i32) -> isize {
    if mirror { (size - 1 - v) as isize } else { v as isize }
}

impl WaveformFilter {
    /// `envelope()` 8-bit.
    fn envelope(&mut self, out: &mut AVFrame, plane: usize, component: usize, offset: i32) {
        match self.envelope {
            0 => {}
            1 => self.envelope_instant(out, plane, component, offset),
            _ => self.envelope_peak(out, plane, component, offset),
        }
    }

    /// `envelope_instant()` 8-bit.
    fn envelope_instant(&self, out: &mut AVFrame, plane: usize, component: usize, offset: i32) {
        let mut d = PlaneBuf::from_frame(out, component);
        let bg = i32::from(self.bg_color[component.min(3)]);
        let dst_h = if self.display == WFM_PARADE { out.height / self.acomp } else { out.height };
        let dst_w = if self.display == WFM_PARADE { out.width / self.acomp } else { out.width };
        let start = self.estart[plane];
        let end = self.eend[plane];
        if self.mode != 0 {
            for x in offset..offset + dst_w {
                for y in start..end {
                    let i = y as isize * d.ls + x as isize;
                    if i32::from(d.get(i)) != bg {
                        d.set(i, 255);
                        break;
                    }
                }
                for y in (start..end).rev() {
                    let i = y as isize * d.ls + x as isize;
                    if i32::from(d.get(i)) != bg {
                        d.set(i, 255);
                        break;
                    }
                }
            }
        } else {
            for y in offset..offset + dst_h {
                let row = y as isize * d.ls;
                for x in start..end {
                    if i32::from(d.get(row + x as isize)) != bg {
                        d.set(row + x as isize, 255);
                        break;
                    }
                }
                for x in (start..end).rev() {
                    if i32::from(d.get(row + x as isize)) != bg {
                        d.set(row + x as isize, 255);
                        break;
                    }
                }
            }
        }
        d.save(out, component);
    }

    /// `envelope_peak()` 8-bit.
    fn envelope_peak(&mut self, out: &mut AVFrame, plane: usize, component: usize, offset: i32) {
        let mut d = PlaneBuf::from_frame(out, component);
        let bg = i32::from(self.bg_color[component.min(3)]);
        let dst_h = if self.display == WFM_PARADE { out.height / self.acomp } else { out.height };
        let dst_w = if self.display == WFM_PARADE { out.width / self.acomp } else { out.width };
        let start = self.estart[plane];
        let end = self.eend[plane];
        let mut emax = std::mem::take(&mut self.emax[plane][component]);
        let mut emin = std::mem::take(&mut self.emin[plane][component]);
        if self.mode != 0 {
            for x in offset..offset + dst_w {
                let xi = (x - offset) as usize;
                if xi >= emin.len() {
                    continue;
                }
                let mut y = start;
                while y < end && y < emin[xi] {
                    let i = y as isize * d.ls + x as isize;
                    if i32::from(d.get(i)) != bg {
                        emin[xi] = y;
                        break;
                    }
                    y += 1;
                }
                let mut y = end - 1;
                while y >= start && y >= emax[xi] {
                    let i = y as isize * d.ls + x as isize;
                    if i32::from(d.get(i)) != bg {
                        emax[xi] = y;
                        break;
                    }
                    y -= 1;
                }
            }
        } else {
            for y in offset..offset + dst_h {
                let yi = (y - offset) as usize;
                if yi >= emin.len() {
                    continue;
                }
                let row = y as isize * d.ls;
                let mut x = start;
                while x < end && x < emin[yi] {
                    if i32::from(d.get(row + x as isize)) != bg {
                        emin[yi] = x;
                        break;
                    }
                    x += 1;
                }
                let mut x = end - 1;
                while x >= start && x >= emax[yi] {
                    if i32::from(d.get(row + x as isize)) != bg {
                        emax[yi] = x;
                        break;
                    }
                    x -= 1;
                }
            }
        }
        if self.envelope == 3 {
            self.envelope_instant(out, plane, component, offset);
        }
        if self.mode != 0 {
            for x in offset..offset + dst_w {
                let xi = (x - offset) as usize;
                if xi >= emin.len() {
                    continue;
                }
                let i1 = emin[xi] as isize * d.ls + x as isize;
                d.set(i1, 255);
                let i2 = emax[xi] as isize * d.ls + x as isize;
                d.set(i2, 255);
            }
        } else {
            for y in offset..offset + dst_h {
                let yi = (y - offset) as usize;
                if yi >= emin.len() {
                    continue;
                }
                let row = y as isize * d.ls;
                d.set(row + emin[yi] as isize, 255);
                d.set(row + emax[yi] as isize, 255);
            }
        }
        self.emax[plane][component] = emax;
        self.emin[plane][component] = emin;
        d.save(out, component);
    }
}

/// `blend_vline()` 8-bit.
fn blend_vline(d: &mut PlaneBuf, base: isize, height: i32, o1: f32, o2: f32, v: i32, step: i32) {
    let mut pos = base;
    let mut y = 0;
    while y < height {
        let cur = f32::from(d.get(pos));
        d.set(pos, (v as f32 * o1 + cur * o2) as u8);
        pos += d.ls * step as isize;
        y += step;
    }
}

/// `blend_hline()` 8-bit.
fn blend_hline(d: &mut PlaneBuf, base: isize, width: i32, o1: f32, o2: f32, v: i32, step: i32) {
    let mut x = 0;
    while x < width {
        let pos = base + x as isize;
        let cur = f32::from(d.get(pos));
        d.set(pos, (v as f32 * o1 + cur * o2) as u8);
        x += step;
    }
}

/// `iblend_vline()` 8-bit.
fn iblend_vline(d: &mut PlaneBuf, base: isize, height: i32, o1: f32, o2: f32, v: i32, step: i32) {
    let mut pos = base;
    let mut y = 0;
    while y < height {
        let cur = f32::from(d.get(pos));
        d.set(pos, ((v as f32 - cur) * o1 + cur * o2) as u8);
        pos += d.ls * step as isize;
        y += step;
    }
}

/// `iblend_hline()` 8-bit.
fn iblend_hline(d: &mut PlaneBuf, base: isize, width: i32, o1: f32, o2: f32, v: i32, step: i32) {
    let mut x = 0;
    while x < width {
        let pos = base + x as isize;
        let cur = f32::from(d.get(pos));
        d.set(pos, ((v as f32 - cur) * o1 + cur * o2) as u8);
        x += step;
    }
}

const FONT_MASKS: [u8; 8] = [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01];

/// `draw_htext()` / `idraw_htext()` 8-bit, one plane.
fn draw_htext_plane(d: &mut PlaneBuf, x: i32, y: i32, o1: f32, o2: f32, txt: &str, v: i32, invert: bool) {
    for (i, ch) in txt.bytes().enumerate() {
        let mut pos = y as isize * d.ls + x as isize + i as isize * 8;
        for char_y in 0..8usize {
            for mask in FONT_MASKS {
                if CGA_FONT[ch as usize * 8 + char_y] & mask != 0 {
                    let cur = f32::from(d.get(pos));
                    let nv = if invert {
                        (cur * o2 + (v as f32 - cur) * o1) as u8
                    } else {
                        (cur * o2 + v as f32 * o1) as u8
                    };
                    d.set(pos, nv);
                }
                pos += 1;
            }
            pos += d.ls - 8;
        }
    }
}

/// `draw_vtext()` / `idraw_vtext()` 8-bit, one plane.
fn draw_vtext_plane(d: &mut PlaneBuf, x: i32, y: i32, o1: f32, o2: f32, txt: &str, v: i32, invert: bool) {
    for (i, ch) in txt.bytes().enumerate() {
        for char_y in (0..8i32).rev() {
            let mut pos = (y + i as i32 * 10) as isize * d.ls + x as isize;
            for mask in FONT_MASKS {
                if CGA_FONT[ch as usize * 8 + 8 - 1 - char_y as usize] & mask != 0 {
                    let target = pos + char_y as isize;
                    let cur = f32::from(d.get(target));
                    let nv = if invert {
                        (cur * o2 + (v as f32 - cur) * o1) as u8
                    } else {
                        (cur * o2 + v as f32 * o1) as u8
                    };
                    d.set(target, nv);
                }
                pos += d.ls;
            }
        }
    }
}

impl WaveformFilter {
    /// `graticule_row()` / `graticule_column()` 8-bit (+ invert variants).
    fn graticule(&self, out: &mut AVFrame) {
        if self.graticule <= GRAT_NONE {
            return;
        }
        let invert = self.graticule == GRAT_INVERT;
        let step = (self.flags & 2) + 1;
        let o1 = self.opacity;
        let o2 = 1.0 - o1;
        let column = self.mode != 0;
        let width = if self.display == WFM_PARADE { out.width / self.acomp } else { out.width };
        let height = if self.display == WFM_PARADE { out.height / self.acomp } else { out.height };
        let mut bufs: Vec<PlaneBuf> = (0..self.dcomp.max(0) as usize)
            .map(|p| PlaneBuf::from_frame(out, p))
            .collect();
        let mut offset_x = 0i32;
        let mut offset_y = 0i32;
        let mut k = 0;
        for c in 0..self.ncomp {
            if (1 << c) & self.pcomp == 0 || (self.display == WFM_OVERLAY && k > 0) {
                continue;
            }
            k += 1;
            let cc = if self.rgb { 0 } else { c };
            for (p, b) in bufs.iter_mut().enumerate() {
                let v = i32::from(self.grat_yuva_color[p.min(3)]);
                for l in 0..self.nb_glines {
                    let pos = i32::from(self.glines[l].line[cc as usize].pos);
                    if column {
                        let yy = offset_y + if self.mirror { self.size - 1 - pos } else { pos };
                        if yy >= 0 {
                            let base = yy as isize * b.ls + offset_x as isize;
                            if invert {
                                iblend_hline(b, base, width, o1, o2, v, step);
                            } else {
                                blend_hline(b, base, width, o1, o2, v, step);
                            }
                        }
                    } else {
                        let xx = offset_x + if self.mirror { self.size - 1 - pos } else { pos };
                        if xx >= 0 {
                            let base = offset_y as isize * b.ls + xx as isize;
                            if invert {
                                iblend_vline(b, base, height, o1, o2, v, step);
                            } else {
                                blend_vline(b, base, height, o1, o2, v, step);
                            }
                        }
                    }
                }
            }
            for (p, b) in bufs.iter().enumerate() {
                b.save(out, p);
            }
            if self.flags & 1 != 0 {
                for l in 0..self.nb_glines {
                    let name = self.glines[l].line[cc as usize].name;
                    let pos = i32::from(self.glines[l].line[cc as usize].pos);
                    if column {
                        let mut yy = offset_y + if self.mirror { self.size - 1 - pos } else { pos } - 10;
                        if yy < 0 {
                            yy = 4;
                        }
                        for (p, b) in bufs.iter_mut().enumerate() {
                            draw_htext_plane(
                                b, 2 + offset_x, yy, o1, o2, name,
                                i32::from(self.grat_yuva_color[p.min(3)]), invert,
                            );
                        }
                    } else {
                        let mut xx = offset_x + if self.mirror { self.size - 1 - pos } else { pos } - 10;
                        if xx < 0 {
                            xx = 4;
                        }
                        for (p, b) in bufs.iter_mut().enumerate() {
                            draw_vtext_plane(
                                b, xx, offset_y + 2, o1, o2, name,
                                i32::from(self.grat_yuva_color[p.min(3)]), invert,
                            );
                        }
                    }
                }
            }
            for (p, b) in bufs.iter().enumerate() {
                b.save(out, p);
            }
            for (p, b) in bufs.iter_mut().enumerate() {
                *b = PlaneBuf::from_frame(out, p);
            }
            offset_x += self.size * i32::from(self.display == WFM_STACK);
            offset_y += height * i32::from(self.display == WFM_PARADE);
        }
    }
}

impl WaveformFilter {
    /// The C `s->waveform_slice` dispatch (8-bit).
    fn waveform_slice(
        &self,
        in_f: &AVFrame,
        out: &mut AVFrame,
        component: usize,
        offset_y: i32,
        offset_x: i32,
    ) {
        let column = self.mode != 0;
        let mirror = self.mirror;
        match self.filter {
            LOWPASS => self.slice_lowpass(in_f, out, component, offset_y, offset_x, column, mirror),
            FLAT => self.slice_flat(in_f, out, component, offset_y, offset_x, column, mirror),
            AFLAT | XFLAT | YFLAT => {
                self.slice_aflat(in_f, out, component, offset_y, offset_x, column, mirror)
            }
            CHROMA => self.slice_chroma(in_f, out, component, offset_y, offset_x, column, mirror),
            COLOR => self.slice_color(in_f, out, component, offset_y, offset_x, column, mirror),
            ACOLOR => self.slice_acolor(in_f, out, component, offset_y, offset_x, column, mirror),
            _ => {}
        }
    }

    /// `filter_frame()`.
    pub fn filter(&mut self, in_frame: AVFrame) -> Result<AVFrame, i32> {
        self.intensity = (self.fintensity * (self.max - 1) as f32) as i32;
        self.bg_color[3] = (self.bgopacity * (self.max - 1) as f32) as u8;
        self.tint[0] = (0.5f32 * (self.ftint[0] + 1.0) * (self.size - 1) as f32) as i32;
        self.tint[1] = (0.5f32 * (self.ftint[1] + 1.0) * (self.size - 1) as f32) as i32;
        let out_fmt = self.out_format.ok_or(EINVAL)?;
        let mut out = alloc_video_frame(out_fmt, self.out_w, self.out_h)?;
        let odesc = *av_pix_fmt_desc_get(out_fmt).ok_or(EINVAL)?;
        let dcomp = odesc.nb_components;
        let bg_color = self.bg_color;
        let out_w = out.width.max(0) as usize;
        let out_h = out.height.max(0) as usize;
        for k in 0..dcomp.max(0) as usize {
            let plane = odesc.comp[k].plane as usize;
            if !out.plane_exists(plane) {
                continue;
            }
            let ls = out.linesize[plane].max(0) as usize;
            let d = out.plane_mut(plane);
            for i in 0..out_h {
                for x in 0..out_w.min(ls) {
                    if let Some(p) = d.get_mut(i * ls + x) {
                        *p = bg_color[k.min(3)];
                    }
                }
            }
        }

        let desc = self.desc.ok_or(EINVAL)?;
        let ncomp = self.ncomp;
        let mut i = 0;
        for k in 0..ncomp {
            if (1 << k) & self.pcomp == 0 {
                continue;
            }
            let plane = desc.comp[k as usize].plane as usize;
            let (offset_y, offset_x);
            if self.display == WFM_PARADE {
                if self.mode != 0 {
                    offset_x = i * self.w;
                    offset_y = 0;
                } else {
                    offset_y = i * self.h;
                    offset_x = 0;
                }
                i += 1;
            } else if self.mode != 0 {
                offset_y = i * self.size * i32::from(self.display != 0);
                offset_x = 0;
                i += 1;
            } else {
                offset_y = 0;
                offset_x = i * self.size * i32::from(self.display != 0);
                i += 1;
            }
            self.waveform_slice(&in_frame, &mut out, k as usize, offset_y, offset_x);
            let off = if self.mode != 0 { offset_x } else { offset_y };
            match self.filter {
                LOWPASS => {
                    let comp = if self.rgb || self.display == WFM_OVERLAY { plane } else { 0 };
                    self.envelope(&mut out, plane, comp, off);
                }
                ACOLOR | CHROMA | COLOR => self.envelope(&mut out, plane, plane, off),
                FLAT => {
                    self.envelope(&mut out, plane, plane, off);
                    let c2 = (plane + 1) % ncomp as usize;
                    self.envelope(&mut out, plane, c2, off);
                }
                AFLAT | XFLAT | YFLAT => {
                    for d in 0..3 {
                        let c2 = (plane + d) % ncomp as usize;
                        self.envelope(&mut out, plane, c2, off);
                    }
                }
                _ => {}
            }
        }
        self.graticule(&mut out);
        av_frame_copy_props(&mut out, &in_frame);
        out.color_range = AVCOL_RANGE_JPEG;
        Ok(out)
    }
}

impl FilterInstance for WaveformFilter {
    fn name(&self) -> &str {
        "waveform"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        if self.in_formats().contains(&in_fmt) {
            vec![self.negotiated_out_format(&av_pix_fmt_desc_get(in_fmt).unwrap())]
        } else {
            self.in_formats()
        }
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !self.in_formats().contains(&link.format) {
            let _ = d;
            return Err(EINVAL);
        }
        self.config_input(link)?;
        self.config_output()
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

/// `av_pix_fmt_from_name()` with -1 for an unknown name.
fn fmt_pix(name: &str) -> i32 {
    rustmpeg_util::pixfmt::av_pix_fmt_from_name(name).unwrap_or(-1)
}

// =================================================================== xfade
//
// Port of `vf_xfade.c`.

const XF_CUSTOM: i32 = -1;
const XF_FADE: i32 = 0;
const XF_WIPELEFT: i32 = 1;
const XF_WIPERIGHT: i32 = 2;
const XF_WIPEUP: i32 = 3;
const XF_WIPEDOWN: i32 = 4;
const XF_SLIDELEFT: i32 = 5;
const XF_SLIDERIGHT: i32 = 6;
const XF_SLIDEUP: i32 = 7;
const XF_SLIDEDOWN: i32 = 8;
const XF_CIRCLECROP: i32 = 9;
const XF_RECTCROP: i32 = 10;
const XF_DISTANCE: i32 = 11;
const XF_FADEBLACK: i32 = 12;
const XF_FADEWHITE: i32 = 13;
const XF_RADIAL: i32 = 14;
const XF_SMOOTHLEFT: i32 = 15;
const XF_SMOOTHRIGHT: i32 = 16;
const XF_SMOOTHUP: i32 = 17;
const XF_SMOOTHDOWN: i32 = 18;
const XF_CIRCLEOPEN: i32 = 19;
const XF_CIRCLECLOSE: i32 = 20;
const XF_VERTOPEN: i32 = 21;
const XF_VERTCLOSE: i32 = 22;
const XF_HORZOPEN: i32 = 23;
const XF_HORZCLOSE: i32 = 24;
const XF_DISSOLVE: i32 = 25;
const XF_PIXELIZE: i32 = 26;
const XF_DIAGTL: i32 = 27;
const XF_DIAGTR: i32 = 28;
const XF_DIAGBL: i32 = 29;
const XF_DIAGBR: i32 = 30;
const XF_HLSLICE: i32 = 31;
const XF_HRSLICE: i32 = 32;
const XF_VUSLICE: i32 = 33;
const XF_VDSLICE: i32 = 34;
const XF_HBLUR: i32 = 35;
const XF_FADEGRAYS: i32 = 36;
const XF_WIPETL: i32 = 37;
const XF_WIPETR: i32 = 38;
const XF_WIPEBL: i32 = 39;
const XF_WIPEBR: i32 = 40;
const XF_SQUEEZEH: i32 = 41;
const XF_SQUEEZEV: i32 = 42;
const XF_ZOOMIN: i32 = 43;
const XF_FADEFAST: i32 = 44;
const XF_FADESLOW: i32 = 45;
const XF_HLWIND: i32 = 46;
const XF_HRWIND: i32 = 47;
const XF_VUWIND: i32 = 48;
const XF_VDWIND: i32 = 49;
const XF_COVERLEFT: i32 = 50;
const XF_COVERRIGHT: i32 = 51;
const XF_COVERUP: i32 = 52;
const XF_COVERDOWN: i32 = 53;
const XF_REVEALLEFT: i32 = 54;
const XF_REVEALRIGHT: i32 = 55;
const XF_REVEALUP: i32 = 56;
const XF_REVEALDOWN: i32 = 57;
const XF_NB_TRANSITIONS: i32 = 58;

/// `xfade`'s accepted formats.
pub const XFADE_FORMATS: &[&str] = &[
    "yuva444p", "yuvj444p", "yuv444p", "gbrp", "gbrap", "gray",
    "yuva444p9le", "gbrp9le", "yuv444p10le", "yuva444p10le", "gbrp10le", "gbrap10le",
    "gray10le", "yuv444p12le", "yuva444p12le", "gbrp12le", "gbrap12le", "gray12le",
    "yuv444p14le", "gbrp14le", "yuv444p16le", "yuva444p16le", "gbrp16le", "gbrap16le",
    "gray16le",
];

/// `xfade`'s transition names in enum order (`custom` is -1).
pub const XFADE_TRANSITION_NAMES: &[&str] = &[
    "fade", "wipeleft", "wiperight", "wipeup", "wipedown", "slideleft", "slideright",
    "slideup", "slidedown", "circlecrop", "rectcrop", "distance", "fadeblack", "fadewhite",
    "radial", "smoothleft", "smoothright", "smoothup", "smoothdown", "circleopen",
    "circleclose", "vertopen", "vertclose", "horzopen", "horzclose", "dissolve", "pixelize",
    "diagtl", "diagtr", "diagbl", "diagbr", "hlslice", "hrslice", "vuslice", "vdslice",
    "hblur", "fadegrays", "wipetl", "wipetr", "wipebl", "wipebr", "squeezeh", "squeezev",
    "zoomin", "fadefast", "fadeslow", "hlwind", "hrwind", "vuwind", "vdwind", "coverleft",
    "coverright", "coverup", "coverdown", "revealleft", "revealright", "revealup",
    "revealdown",
];

/// `mix()`.
fn xmix(a: f32, b: f32, m: f32) -> f32 {
    a * m + b * (1.0 - m)
}

/// `fract()`.
fn fract(a: f32) -> f32 {
    a - a.floor()
}

/// `smoothstep()`.
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = av_clipf((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `wrap_once()`.
fn wrap_once(index: i32, size: i32) -> i32 {
    if index < 0 {
        index + size
    } else if index >= size {
        index - size
    } else {
        index
    }
}

/// `frand()`.
fn frand(x: i32, y: i32) -> f32 {
    let r = (x as f32 * 12.9898 + y as f32 * 78.233).sin() * 43758.545;
    r - r.floor()
}

/// `zoom()`.
fn zoom_uv(u: &mut f32, v: &mut f32, amount: f32) {
    *u = 0.5 + ((*u - 0.5) * amount);
    *v = 0.5 + ((*v - 0.5) * amount);
}

/// `vf_xfade.c`.
pub struct XfadeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `transition` option.
    pub transition: i32,
    /// `duration` option in microseconds.
    pub duration: i64,
    /// `offset` option in microseconds.
    pub offset: i64,
    /// `expr` option.
    pub custom_str: Option<String>,
    nb_planes: usize,
    depth: i32,
    is_rgb: bool,
    start_pts: i64,
    inputs_offset_pts: i64,
    duration_pts: i64,
    /// Current PTS of the first input.
    pub pts: i64,
    passthrough: bool,
    status: [i32; 2],
    max_value: i32,
    black: [u16; 4],
    white: [u16; 4],
    w: i32,
    h: i32,
    format: i32,
    time_base: AVRational,
    expr: Option<rustmpeg_util::AVExpr>,
    configured: bool,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl XfadeFilter {
    /// Parse `xfade` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("xfade", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            transition: XF_FADE,
            duration: 1_000_000,
            offset: 0,
            custom_str: None,
            nb_planes: 3,
            depth: 8,
            is_rgb: false,
            start_pts: rustmpeg_util::AV_NOPTS_VALUE,
            inputs_offset_pts: rustmpeg_util::AV_NOPTS_VALUE,
            duration_pts: 0,
            pts: 0,
            passthrough: false,
            status: [0; 2],
            max_value: 255,
            black: [0; 4],
            white: [0; 4],
            w: 0,
            h: 0,
            format: -1,
            time_base: AVRational::new(0, 1),
            expr: None,
            configured: false,
            logs: Vec::new(),
        });
        let positional = ["transition", "duration", "offset", "expr"];
        let mut trans_names: Vec<(&str, f64)> = vec![("custom", -1.0)];
        for (i, n) in XFADE_TRANSITION_NAMES.iter().enumerate() {
            trans_names.push((n, i as f64));
        }
        walk_opts(args, &positional, |key, val| {
            match key {
                "transition" => {
                    s.transition = parse_int_unit_opt(
                        val, -1.0, f64::from(XF_NB_TRANSITIONS - 1), 0.0, &trans_names,
                    )?;
                }
                "duration" => {
                    let mut v = 0i64;
                    let t = strip_quotes(val);
                    if rustmpeg_util::av_parse_time(&mut v, &t, true) < 0 {
                        return Err(EINVAL);
                    }
                    if !(0..=60_000_000).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.duration = v;
                }
                "offset" => {
                    let mut v = 0i64;
                    let t = strip_quotes(val);
                    if rustmpeg_util::av_parse_time(&mut v, &t, true) < 0 {
                        return Err(EINVAL);
                    }
                    s.offset = v;
                }
                "expr" => s.custom_str = Some(parse_string_opt(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let fmts: Vec<i32> = XFADE_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        for pad in &mut s.in_pads {
            pad.formats.clone_from(&fmts);
        }
        s.out_pads[0].formats.clone_from(&fmts);
        Ok(s)
    }

    /// `config_output()`: both inputs must agree in size and time base.
    pub fn config_output(&mut self, main: &Link, xfade: &Link) -> Result<(), i32> {
        if main.w != xfade.w || main.h != xfade.h {
            self.logs.push(format!(
                "First input link main parameters (size {}x{}) do not match the corresponding second input link xfade parameters (size {}x{})",
                main.w, main.h, xfade.w, xfade.h
            ));
            return Err(EINVAL);
        }
        if main.time_base.num != xfade.time_base.num || main.time_base.den != xfade.time_base.den {
            self.logs.push(format!(
                "First input link main timebase ({}/{}) do not match the corresponding second input link xfade timebase ({}/{})",
                main.time_base.num, main.time_base.den, xfade.time_base.num, xfade.time_base.den
            ));
            return Err(EINVAL);
        }
        let desc = *av_pix_fmt_desc_get(main.format).ok_or(EINVAL)?;
        self.w = main.w;
        self.h = main.h;
        self.format = main.format;
        self.time_base = main.time_base;
        self.depth = desc.comp[0].depth;
        self.is_rgb = desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
        self.nb_planes = plane_count(&desc);
        self.max_value = (1 << self.depth) - 1;
        self.black[0] = 0;
        self.black[1] = if self.is_rgb { 0 } else { (self.max_value / 2) as u16 };
        self.black[2] = self.black[1];
        self.black[3] = self.max_value as u16;
        self.white[0] = self.max_value as u16;
        self.white[3] = self.max_value as u16;
        self.white[1] = if self.is_rgb { self.max_value as u16 } else { (self.max_value / 2) as u16 };
        self.white[2] = self.white[1];
        self.start_pts = rustmpeg_util::AV_NOPTS_VALUE;
        self.inputs_offset_pts = rustmpeg_util::AV_NOPTS_VALUE;
        self.duration_pts = rustmpeg_util::av_rescale_q(
            self.duration,
            AVRational::new(1, 1_000_000),
            main.time_base,
        );
        if self.duration_pts == 0 {
            self.duration_pts = 1;
        }
        if self.depth > 8 {
            self.logs
                .push("xfade: only the 8-bit paths are implemented in this port".to_string());
            return Err(EINVAL);
        }
        if self.transition != XF_CUSTOM && !(0..XF_NB_TRANSITIONS).contains(&self.transition) {
            return Err(EINVAL);
        }
        self.parse_custom_expr()?;
        self.configured = true;
        Ok(())
    }
}

/// Number of planes of a pixel format descriptor.
fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for comp in d.comp.iter().take(d.nb_components.max(0) as usize) {
        n = n.max(comp.plane as usize + 1);
    }
    n
}

impl XfadeFilter {
    /// `xfade_slice()` with one job: the whole frame.
    pub fn transition(
        &mut self,
        a: &AVFrame,
        b: &AVFrame,
        out: &mut AVFrame,
        progress: f32,
        slice_start: usize,
        slice_end: usize,
    ) {
        let width = out.width.max(0) as usize;
        let height = out.height.max(0) as usize;
        let wf = width as f32;
        let hf = height as f32;
        let nb_planes = self.nb_planes;
        let max_value = self.max_value;
        macro_rules! each {
            (|$p:ident, $y:ident, $x:ident, $av:ident, $bv:ident| $body:expr) => {{
                for $p in 0..nb_planes {
                    let ls = out.linesize[$p].max(0) as usize;
                    let dst = out.plane_mut($p);
                    for $y in slice_start..slice_end {
                        for $x in 0..width {
                            let $av = srcv(a, $p, $y as isize, $x as isize);
                            let $bv = srcv(b, $p, $y as isize, $x as isize);
                            dst[$y * ls + $x] = $body;
                        }
                    }
                }
            }};
        }
        match self.transition {
            XF_FADE => each!(|_p, _y, _x, av, bv| xmix(av as f32, bv as f32, progress) as u8),
            XF_WIPELEFT => {
                let z = (wf * progress) as i32;
                each!(|_p, _y, x, av, bv| if x as i32 > z { bv } else { av })
            }
            XF_WIPERIGHT => {
                let z = (wf * (1.0 - progress)) as i32;
                each!(|_p, _y, x, av, bv| if x as i32 > z { av } else { bv })
            }
            XF_WIPEUP => {
                let z = (hf * progress) as i32;
                each!(|_p, y, _x, av, bv| if y as i32 > z { bv } else { av })
            }
            XF_WIPEDOWN => {
                let z = (hf * (1.0 - progress)) as i32;
                each!(|_p, y, _x, av, bv| if y as i32 > z { av } else { bv })
            }
            XF_SLIDELEFT => {
                let z = (-progress * wf) as i32;
                each!(|p, y, x, _av, _bv| {
                    let zx = z + x as i32;
                    let zz = zx % width as i32 + if (zx % width as i32) < 0 { width as i32 } else { 0 };
                    if zx >= 0 && zx < width as i32 {
                        srcv(b, p, y as isize, zz as isize)
                    } else {
                        srcv(a, p, y as isize, zz as isize)
                    }
                })
            }
            XF_SLIDERIGHT => {
                let z = (progress * wf) as i32;
                each!(|p, y, x, _av, _bv| {
                    let zx = z + x as i32;
                    let zz = zx % width as i32 + if (zx % width as i32) < 0 { width as i32 } else { 0 };
                    if zx >= 0 && zx < width as i32 {
                        srcv(b, p, y as isize, zz as isize)
                    } else {
                        srcv(a, p, y as isize, zz as isize)
                    }
                })
            }
            XF_SLIDEUP => {
                let z = (-progress * hf) as i32;
                each!(|p, y, x, _av, _bv| {
                    let zy = z + y as i32;
                    let zz = zy % height as i32 + if (zy % height as i32) < 0 { height as i32 } else { 0 };
                    if zy >= 0 && zy < height as i32 {
                        srcv(b, p, zz as isize, x as isize)
                    } else {
                        srcv(a, p, zz as isize, x as isize)
                    }
                })
            }
            XF_SLIDEDOWN => {
                let z = (progress * hf) as i32;
                each!(|p, y, x, _av, _bv| {
                    let zy = z + y as i32;
                    let zz = zy % height as i32 + if (zy % height as i32) < 0 { height as i32 } else { 0 };
                    if zy >= 0 && zy < height as i32 {
                        srcv(b, p, zz as isize, x as isize)
                    } else {
                        srcv(a, p, zz as isize, x as isize)
                    }
                })
            }
            XF_CIRCLECROP => {
                let z = (2.0 * (progress - 0.5).abs()).powf(3.0)
                    * ((width as i32 / 2) as f32).hypot((height as i32 / 2) as f32);
                each!(|p, y, x, _av, _bv| {
                    let dist = ((x as i32 - width as i32 / 2) as f32)
                        .hypot((y as i32 - height as i32 / 2) as f32);
                    let val = if progress < 0.5 {
                        srcv(b, p, y as isize, x as isize)
                    } else {
                        srcv(a, p, y as isize, x as isize)
                    };
                    if z < dist { self.black[p] as u8 } else { val }
                })
            }
            XF_RECTCROP => {
                let zh = ((progress - 0.5).abs() * hf) as i32;
                let zw = ((progress - 0.5).abs() * wf) as i32;
                each!(|p, y, x, _av, _bv| {
                    let dist = (x as i32 - width as i32 / 2).abs() < zw
                        && (y as i32 - height as i32 / 2).abs() < zh;
                    let val = if progress < 0.5 {
                        srcv(b, p, y as isize, x as isize)
                    } else {
                        srcv(a, p, y as isize, x as isize)
                    };
                    if !dist { self.black[p] as u8 } else { val }
                })
            }
            XF_DISTANCE => each!(|p, y, x, av, bv| {
                let mut dist = 0.0f32;
                for q in 0..nb_planes {
                    let aq = f32::from(srcv(a, q, y as isize, x as isize)) / max_value as f32;
                    let bq = f32::from(srcv(b, q, y as isize, x as isize)) / max_value as f32;
                    dist += (aq - bq) * (aq - bq);
                }
                let dist = if dist.sqrt() <= progress { 1.0f32 } else { 0.0 };
                let _ = (av, bv);
                xmix(xmix(av as f32, bv as f32, dist), bv as f32, progress) as u8
            }),
            XF_FADEBLACK | XF_FADEWHITE => {
                let phase = 0.2f32;
                let bgsel = self.transition == XF_FADEBLACK;
                each!(|p, _y, _x, av, bv| {
                    let bg = if bgsel { self.black[p] } else { self.white[p] } as f32;
                    let m0 = smoothstep(1.0 - phase, 1.0, progress);
                    let m1 = smoothstep(phase, 1.0, progress);
                    xmix(xmix(av as f32, bg, m0), xmix(bg, bv as f32, m1), progress) as u8
                })
            }
            XF_RADIAL => each!(|p, y, x, _av, _bv| {
                let smooth = ((x as i32 - width as i32 / 2) as f32)
                    .atan2((y as i32 - height as i32 / 2) as f32)
                    - (progress - 0.5) * (std::f32::consts::PI * 2.5);
                let _ = p;
                xmix(
                    srcv(b, p, y as isize, x as isize) as f32,
                    srcv(a, p, y as isize, x as isize) as f32,
                    smoothstep(0.0, 1.0, smooth),
                ) as u8
            }),
            XF_SMOOTHLEFT => each!(|_p, _y, x, av, bv| {
                let smooth = 1.0 + x as f32 / wf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_SMOOTHRIGHT => each!(|_p, _y, x, av, bv| {
                let smooth = 1.0 + (wf - 1.0 - x as f32) / wf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_SMOOTHUP => each!(|_p, y, _x, av, bv| {
                let smooth = 1.0 + y as f32 / hf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_SMOOTHDOWN => each!(|_p, y, _x, av, bv| {
                let smooth = 1.0 + (hf - 1.0 - y as f32) / hf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_CIRCLEOPEN => {
                let z = ((width as i32 / 2) as f32).hypot((height as i32 / 2) as f32);
                let pp = (progress - 0.5) * 3.0;
                each!(|_p, y, x, av, bv| {
                    let smooth = ((x as i32 - width as i32 / 2) as f32)
                        .hypot((y as i32 - height as i32 / 2) as f32)
                        / z
                        + pp;
                    xmix(av as f32, bv as f32, smoothstep(0.0, 1.0, smooth)) as u8
                })
            }
            XF_CIRCLECLOSE => {
                let z = ((width as i32 / 2) as f32).hypot((height as i32 / 2) as f32);
                let pp = (1.0 - progress - 0.5) * 3.0;
                each!(|_p, y, x, av, bv| {
                    let smooth = ((x as i32 - width as i32 / 2) as f32)
                        .hypot((y as i32 - height as i32 / 2) as f32)
                        / z
                        + pp;
                    xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
                })
            }
            XF_VERTOPEN | XF_VERTCLOSE => {
                let w2 = wf / 2.0;
                let close = self.transition == XF_VERTCLOSE;
                each!(|_p, _y, x, av, bv| {
                    let d = ((x as f32 - w2) / w2).abs();
                    let smooth = if close { 1.0 + d - progress * 2.0 } else { 2.0 - d - progress * 2.0 };
                    xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
                })
            }
            XF_HORZOPEN | XF_HORZCLOSE => {
                let h2 = hf / 2.0;
                let close = self.transition == XF_HORZCLOSE;
                each!(|_p, y, _x, av, bv| {
                    let d = ((y as f32 - h2) / h2).abs();
                    let smooth = if close { 1.0 + d - progress * 2.0 } else { 2.0 - d - progress * 2.0 };
                    xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
                })
            }
            XF_DISSOLVE => each!(|_p, y, x, av, bv| {
                let smooth = frand(x as i32, y as i32) * 2.0 + progress * 2.0 - 1.5;
                if smooth >= 0.5 { av } else { bv }
            }),
            XF_PIXELIZE => {
                let d = progress.min(1.0 - progress);
                let dist = (d * 50.0).ceil() / 50.0;
                let sqx = 2.0 * dist * width.min(height) as f32 / 20.0;
                let sqy = 2.0 * dist * width.min(height) as f32 / 20.0;
                each!(|p, y, x, _av, _bv| {
                    let sx = if dist > 0.0 {
                        (((x as f32 / sqx).floor() + 0.5) * sqx).min((width - 1) as f32) as i32
                    } else {
                        x as i32
                    };
                    let sy = if dist > 0.0 {
                        (((y as f32 / sqy).floor() + 0.5) * sqy).min((height - 1) as f32) as i32
                    } else {
                        y as i32
                    };
                    xmix(
                        srcv(a, p, sy as isize, sx as isize) as f32,
                        srcv(b, p, sy as isize, sx as isize) as f32,
                        progress,
                    ) as u8
                })
            }
            XF_DIAGTL => each!(|_p, y, x, av, bv| {
                let smooth = 1.0 + x as f32 / wf * y as f32 / hf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_DIAGTR => each!(|_p, y, x, av, bv| {
                let smooth = 1.0 + (wf - 1.0 - x as f32) / wf * y as f32 / hf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_DIAGBL => each!(|_p, y, x, av, bv| {
                let smooth = 1.0 + x as f32 / wf * (hf - 1.0 - y as f32) / hf - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_DIAGBR => each!(|_p, y, x, av, bv| {
                let smooth = 1.0 + (wf - 1.0 - x as f32) / wf * (hf - 1.0 - y as f32) / hf
                    - progress * 2.0;
                xmix(bv as f32, av as f32, smoothstep(0.0, 1.0, smooth)) as u8
            }),
            XF_HLSLICE => each!(|_p, _y, x, av, bv| {
                let smooth = smoothstep(-0.5, 0.0, x as f32 / wf - progress * 1.5);
                let ss = if smooth <= fract(10.0 * x as f32 / wf) { 0.0 } else { 1.0 };
                xmix(bv as f32, av as f32, ss) as u8
            }),
            XF_HRSLICE => each!(|_p, _y, x, av, bv| {
                let xx = (wf - 1.0 - x as f32) / wf;
                let smooth = smoothstep(-0.5, 0.0, xx - progress * 1.5);
                let ss = if smooth <= fract(10.0 * xx) { 0.0 } else { 1.0 };
                xmix(bv as f32, av as f32, ss) as u8
            }),
            XF_VUSLICE => each!(|_p, y, _x, av, bv| {
                let smooth = smoothstep(-0.5, 0.0, y as f32 / hf - progress * 1.5);
                let ss = if smooth <= fract(10.0 * y as f32 / hf) { 0.0 } else { 1.0 };
                xmix(bv as f32, av as f32, ss) as u8
            }),
            XF_VDSLICE => each!(|_p, y, _x, av, bv| {
                let yy = (hf - 1.0 - y as f32) / hf;
                let smooth = smoothstep(-0.5, 0.0, yy - progress * 1.5);
                let ss = if smooth <= fract(10.0 * yy) { 0.0 } else { 1.0 };
                xmix(bv as f32, av as f32, ss) as u8
            }),
            XF_HBLUR => self.hblur(a, b, out, progress, slice_start, slice_end),
            XF_FADEGRAYS => self.fadegrays(a, b, out, progress, slice_start, slice_end),
            XF_WIPETL => {
                let zw = (wf * progress) as i32;
                let zh = (hf * progress) as i32;
                each!(|_p, y, x, av, bv| if y as i32 <= zh && x as i32 <= zw { av } else { bv })
            }
            XF_WIPETR => {
                let zw = (wf * (1.0 - progress)) as i32;
                let zh = (hf * progress) as i32;
                each!(|_p, y, x, av, bv| if y as i32 <= zh && x as i32 > zw { av } else { bv })
            }
            XF_WIPEBL => {
                let zw = (wf * progress) as i32;
                let zh = (hf * (1.0 - progress)) as i32;
                each!(|_p, y, x, av, bv| if y as i32 > zh && x as i32 <= zw { av } else { bv })
            }
            XF_WIPEBR => {
                let zh = (hf * (1.0 - progress)) as i32;
                let zw = (wf * (1.0 - progress)) as i32;
                each!(|_p, y, x, av, bv| if y as i32 > zh && x as i32 > zw { av } else { bv })
            }
            XF_SQUEEZEH => each!(|p, y, x, _av, _bv| {
                let z = if progress > 0.0 {
                    0.5 + (y as f32 / hf - 0.5) / progress
                } else {
                    -1.0
                };
                if !(0.0..=1.0).contains(&z) {
                    srcv(b, p, y as isize, x as isize)
                } else {
                    let yy = (z * (hf - 1.0)).round_ties_even() as i32;
                    srcv(a, p, yy as isize, x as isize)
                }
            }),
            XF_SQUEEZEV => each!(|p, y, x, _av, _bv| {
                let z = if progress > 0.0 {
                    0.5 + (x as f32 / wf - 0.5) / progress
                } else {
                    -1.0
                };
                if !(0.0..=1.0).contains(&z) {
                    srcv(b, p, y as isize, x as isize)
                } else {
                    let xx = (z * (wf - 1.0)).round_ties_even() as i32;
                    srcv(a, p, y as isize, xx as isize)
                }
            }),
            XF_ZOOMIN => {
                let zf = smoothstep(0.5, 1.0, progress);
                each!(|p, y, x, _av, _bv| {
                    let mut u = x as f32 / wf;
                    let mut v = y as f32 / hf;
                    zoom_uv(&mut u, &mut v, zf);
                    let iu = (u * (wf - 1.0)).ceil() as i32;
                    let iv = (v * (hf - 1.0)).ceil() as i32;
                    let zv = srcv(a, p, iv as isize, iu as isize) as f32;
                    xmix(
                        zv,
                        srcv(b, p, y as isize, x as isize) as f32,
                        smoothstep(0.0, 0.5, progress),
                    ) as u8
                })
            }
            XF_FADEFAST | XF_FADESLOW => {
                let imax = 1.0f32 / max_value as f32;
                let fast = self.transition == XF_FADEFAST;
                each!(|_p, _y, _x, av, bv| {
                    let d = (i32::from(av) - i32::from(bv)).abs() as f32;
                    let e = if fast { 1.0 + d * imax } else { 2.0 - d * imax };
                    xmix(av as f32, bv as f32, progress.powf(1.0 + e.ln())) as u8
                })
            }
            XF_HLWIND | XF_HRWIND | XF_VUWIND | XF_VDWIND => {
                let horizontal = matches!(self.transition, XF_HLWIND | XF_HRWIND);
                let reverse = matches!(self.transition, XF_HLWIND | XF_VUWIND);
                each!(|_p, y, x, av, bv| {
                    let r = if horizontal { frand(0, y as i32) } else { frand(x as i32, 0) };
                    let mut f = if horizontal {
                        x as f32 / wf
                    } else {
                        y as f32 / hf
                    };
                    if reverse {
                        f = 1.0 - f;
                    }
                    let smooth = f * (1.0 - 0.2) + 0.2 * r - (1.0 - progress) * (1.0 + 0.2);
                    xmix(bv as f32, av as f32, smoothstep(0.0, -0.2, smooth)) as u8
                })
            }
            XF_COVERLEFT | XF_COVERRIGHT | XF_COVERUP | XF_COVERDOWN => {
                let horizontal = matches!(self.transition, XF_COVERLEFT | XF_COVERRIGHT);
                let neg = matches!(self.transition, XF_COVERLEFT | XF_COVERUP);
                let z = if neg { -progress } else { progress }
                    * if horizontal { wf } else { hf };
                each!(|p, y, x, _av, _bv| {
                    if horizontal {
                        let zx = z as i32 + x as i32;
                        let zz = wrap_once(zx, width as i32);
                        if zx >= 0 && zx < width as i32 {
                            srcv(b, p, y as isize, zz as isize)
                        } else {
                            srcv(a, p, y as isize, x as isize)
                        }
                    } else {
                        let zy = z as i32 + y as i32;
                        let zz = wrap_once(zy, height as i32);
                        if zy >= 0 && zy < height as i32 {
                            srcv(b, p, zz as isize, x as isize)
                        } else {
                            srcv(a, p, y as isize, x as isize)
                        }
                    }
                })
            }
            XF_REVEALLEFT | XF_REVEALRIGHT | XF_REVEALUP | XF_REVEALDOWN => {
                let horizontal = matches!(self.transition, XF_REVEALLEFT | XF_REVEALRIGHT);
                let neg = matches!(self.transition, XF_REVEALLEFT | XF_REVEALUP);
                let z = if neg { -progress } else { progress }
                    * if horizontal { wf } else { hf };
                each!(|p, y, x, _av, _bv| {
                    if horizontal {
                        let zx = z as i32 + x as i32;
                        let zz = wrap_once(zx, width as i32);
                        if zx >= 0 && zx < width as i32 {
                            srcv(b, p, y as isize, x as isize)
                        } else {
                            srcv(a, p, y as isize, zz as isize)
                        }
                    } else {
                        let zy = z as i32 + y as i32;
                        let zz = wrap_once(zy, height as i32);
                        if zy >= 0 && zy < height as i32 {
                            srcv(b, p, y as isize, x as isize)
                        } else {
                            srcv(a, p, zz as isize, x as isize)
                        }
                    }
                })
            }
            XF_CUSTOM => self.custom_transition(a, b, out, progress, slice_start, slice_end),
            _ => {}
        }
    }

    /// `hblur` transition.
    fn hblur(
        &self,
        a: &AVFrame,
        b: &AVFrame,
        out: &mut AVFrame,
        progress: f32,
        slice_start: usize,
        slice_end: usize,
    ) {
        let width = out.width.max(0) as usize;
        let prog = if progress <= 0.5 { progress * 2.0 } else { (1.0 - progress) * 2.0 };
        let size = (1.0 + (width / 2) as f32 * prog) as usize;
        
        for p in 0..self.nb_planes {
            let ls = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            for y in slice_start..slice_end {
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;
                let mut cnt = size as f32;
                for x in 0..size {
                    sum0 += f32::from(srcv(a, p, y as isize, x as isize));
                    sum1 += f32::from(srcv(b, p, y as isize, x as isize));
                }
                for x in 0..width {
                    dst[y * ls + x] = xmix(sum0 / cnt, sum1 / cnt, progress) as u8;
                    if x + size < width {
                        sum0 += f32::from(srcv(a, p, y as isize, (x + size) as isize))
                            - f32::from(srcv(a, p, y as isize, x as isize));
                        sum1 += f32::from(srcv(b, p, y as isize, (x + size) as isize))
                            - f32::from(srcv(b, p, y as isize, x as isize));
                    } else {
                        sum0 -= f32::from(srcv(a, p, y as isize, x as isize));
                        sum1 -= f32::from(srcv(b, p, y as isize, x as isize));
                        cnt -= 1.0;
                    }
                }
            }
        }
    }

    /// `fadegrays` transition.
    fn fadegrays(
        &self,
        a: &AVFrame,
        b: &AVFrame,
        out: &mut AVFrame,
        progress: f32,
        slice_start: usize,
        slice_end: usize,
    ) {
        let width = out.width.max(0) as usize;
        let phase = 0.2f32;
        let mid = (self.max_value + 1) / 2;
        for p in 0..self.nb_planes {
            let ls = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            for y in slice_start..slice_end {
                for x in 0..width {
                    let mut bg0 = [0i32; 4];
                    let mut bg1 = [0i32; 4];
                    if self.is_rgb {
                        bg0[0] = 0;
                        bg1[0] = 0;
                        for q in 0..self.nb_planes {
                            let x0 = i32::from(srcv(a, q, y as isize, x as isize));
                            let x1 = i32::from(srcv(b, q, y as isize, x as isize));
                            if q == 3 {
                                bg0[3] = x0;
                                bg1[3] = x1;
                            } else {
                                bg0[0] += x0;
                                bg1[0] += x1;
                            }
                        }
                        bg0[0] /= 3;
                        bg1[0] /= 3;
                        bg0[1] = bg0[0];
                        bg0[2] = bg0[0];
                        bg1[1] = bg1[0];
                        bg1[2] = bg1[0];
                    } else {
                        bg0[0] = i32::from(srcv(a, 0, y as isize, x as isize));
                        bg1[0] = i32::from(srcv(b, 0, y as isize, x as isize));
                        if self.nb_planes == 4 {
                            bg0[3] = i32::from(srcv(a, 3, y as isize, x as isize));
                            bg1[3] = i32::from(srcv(b, 3, y as isize, x as isize));
                        }
                        bg0[1] = mid;
                        bg1[1] = mid;
                        bg0[2] = mid;
                        bg1[2] = mid;
                    }
                    let av = i32::from(srcv(a, p, y as isize, x as isize));
                    let bv = i32::from(srcv(b, p, y as isize, x as isize));
                    dst[y * ls + x] = xmix(
                        xmix(
                            av as f32,
                            bg0[p] as f32,
                            smoothstep(1.0 - phase, 1.0, progress),
                        ),
                        xmix(
                            bg1[p] as f32,
                            bv as f32,
                            smoothstep(phase, 1.0, progress),
                        ),
                        progress,
                    ) as u8;
                }
            }
        }
    }
}

impl XfadeFilter {
    /// `xfade_frame()`.
    fn xfade_frame(&mut self, a: &AVFrame, b: &AVFrame, progress: f32) -> Result<AVFrame, i32> {
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, a);
        self.transition(a, b, &mut out, progress, 0, self.h.max(0) as usize);
        out.pts = self.pts;
        Ok(out)
    }

    /// `xfade_activate()` reduced to a batch driver over both input streams
    /// (the full streams are known in advance).
    pub fn run(
        &mut self,
        frames_a: Vec<AVFrame>,
        frames_b: Vec<AVFrame>,
    ) -> Result<Vec<AVFrame>, i32> {
        let mut a: std::collections::VecDeque<AVFrame> = frames_a.into();
        let mut b: std::collections::VecDeque<AVFrame> = frames_b.into();
        let mut out = Vec::new();
        let mut a_eof = false;
        let eof = -541_478_725; // AVERROR_EOF
        loop {
            if self.status[0] != 0 && self.status[1] == 0 {
                // forward_frame(in_b)
                if let Some(mut f) = b.pop_front() {
                    if self.inputs_offset_pts == rustmpeg_util::AV_NOPTS_VALUE {
                        self.inputs_offset_pts = -f.pts;
                    }
                    f.pts += self.inputs_offset_pts;
                    out.push(f);
                    continue;
                }
                self.status[1] = eof;
                break;
            }
            if let Some(front) = a.front() {
                let pts = front.pts;
                self.pts = pts;
                if self.start_pts == rustmpeg_util::AV_NOPTS_VALUE {
                    self.start_pts = pts
                        + rustmpeg_util::av_rescale_q(
                            self.offset,
                            AVRational::new(1, 1_000_000),
                            self.time_base,
                        );
                }
                if self.start_pts > pts {
                    self.passthrough = true;
                    out.push(a.pop_front().unwrap());
                    continue;
                }
                self.passthrough = false;
                if let Some(fb) = b.pop_front() {
                    let fa = a.pop_front().unwrap();
                    if self.inputs_offset_pts == rustmpeg_util::AV_NOPTS_VALUE {
                        self.inputs_offset_pts = pts - fb.pts;
                    }
                    if pts - self.start_pts > self.duration_pts {
                        self.status[0] = eof;
                        self.passthrough = true;
                    }
                    let progress = av_clipf(
                        1.0 - ((self.pts - self.start_pts) as f32 / self.duration_pts as f32),
                        0.0,
                        1.0,
                    );
                    out.push(self.xfade_frame(&fa, &fb, progress)?);
                    continue;
                }
                if b.is_empty() {
                    // second input ended: report EOF to the output
                    break;
                }
                break;
            }
            if !a_eof {
                a_eof = true;
                self.status[0] = eof;
                self.passthrough = true;
                continue;
            }
            break;
        }
        Ok(out)
    }
}

impl FilterInstance for XfadeFilter {
    fn name(&self) -> &str {
        "xfade"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        let mut v = vec![in_fmt];
        v.extend(XFADE_FORMATS.iter().filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n)));
        v
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, XFADE_FORMATS) {
            return Err(EINVAL);
        }
        self.config_output(link, link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let outs = self.run(vec![frame], Vec::new())?;
        outs.into_iter().next().ok_or(EAGAIN)
    }
}

/// Owned pixel data for the `custom` transition expression functions.
struct CustomOpaque {
    a: Vec<Vec<u8>>,
    b: Vec<Vec<u8>>,
    ls: Vec<usize>,
    w: usize,
    h: usize,
    nb: usize,
}

/// `av_clipd()`.
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `getpix()`.
fn custom_getpix(op: &mut (dyn Any + 'static), x: f64, y: f64, plane: i32, nb: usize) -> f64 {
    let o = op.downcast_mut::<CustomOpaque>().expect("custom opaque");
    let p = (plane as usize).min(o.nb - 1);
    let xi = av_clipd(x, 0.0, (o.w - 1) as f64) as i32;
    let yi = av_clipd(y, 0.0, (o.h - 1) as f64) as i32;
    let data = if nb == 0 { &o.a[p] } else { &o.b[p] };
    f64::from(data[yi as usize * o.ls[p] + xi as usize])
}

fn cust_a0(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 0, 0) }
fn cust_a1(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 1, 0) }
fn cust_a2(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 2, 0) }
fn cust_a3(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 3, 0) }
fn cust_b0(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 0, 1) }
fn cust_b1(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 1, 1) }
fn cust_b2(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 2, 1) }
fn cust_b3(op: &mut (dyn Any + 'static), x: f64, y: f64) -> f64 { custom_getpix(op, x, y, 3, 1) }

/// `var_names[]` of the custom transition.
const XFADE_VAR_NAMES: [&str; 8] = ["X", "Y", "W", "H", "A", "B", "PLANE", "P"];

impl XfadeFilter {
    /// The `custom` transition (`CUSTOM_TRANSITION`).
    fn custom_transition(
        &mut self,
        a: &AVFrame,
        b: &AVFrame,
        out: &mut AVFrame,
        progress: f32,
        slice_start: usize,
        slice_end: usize,
    ) {
        let width = out.width.max(0) as usize;
        let height = out.height.max(0) as usize;
        let nb = self.nb_planes;
        let mut op = CustomOpaque {
            a: (0..nb).map(|p| a.plane(p).to_vec()).collect(),
            b: (0..nb).map(|p| b.plane(p).to_vec()).collect(),
            ls: (0..nb).map(|p| a.linesize[p].max(0) as usize).collect(),
            w: width,
            h: height,
            nb,
        };
        let Some(expr) = self.expr.as_mut() else { return };
        let mut values = [0.0f64; 8];
        values[2] = width as f64;
        values[3] = height as f64;
        values[7] = f64::from(progress);
        for p in 0..nb {
            values[6] = p as f64;
            let ls = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            for y in slice_start..slice_end {
                values[1] = y as f64;
                for x in 0..width {
                    values[0] = x as f64;
                    values[4] = f64::from(srcv(a, p, y as isize, x as isize));
                    values[5] = f64::from(srcv(b, p, y as isize, x as isize));
                    dst[y * ls + x] = rustmpeg_util::av_expr_eval(expr, &values, &mut op) as u8;
                }
            }
        }
    }

    /// Parse the `expr` option for the `custom` transition.
    fn parse_custom_expr(&mut self) -> Result<(), i32> {
        if self.transition != XF_CUSTOM {
            return Ok(());
        }
        let Some(s) = self.custom_str.clone() else { return Err(EINVAL) };
        let func2_names = ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"];
        let funcs2: [rustmpeg_util::ExprFunc2; 8] = [
            cust_a0, cust_a1, cust_a2, cust_a3, cust_b0, cust_b1, cust_b2, cust_b3,
        ];
        let e = rustmpeg_util::av_expr_parse(&s, &XFADE_VAR_NAMES, &[], &[], &func2_names, &funcs2)?;
        self.expr = Some(e);
        Ok(())
    }
}
