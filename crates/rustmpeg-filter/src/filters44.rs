//! Filter batch 44: grayworld, find_rect, cover_rect, paletteuse and
//! latticepal (wave-105).
//!
//! Clean-room ports of `libavfilter/vf_grayworld.c`,
//! `libavfilter/vf_find_rect.c`, `libavfilter/vf_cover_rect.c`,
//! `libavfilter/vf_paletteuse.c` (+ the `palette.c` colour helpers it uses)
//! and `libavfilter/vf_latticepal.c` (+ `libavutil/lfg.c`) against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`grayworld`, `find_rect`,
//! `cover_rect`, `paletteuse`, `latticepal`). None needs a GPU, an external
//! library, a neural-network backend, the libavutil FFT, libswscale or an
//! image file loader, and all are deterministic scalar C once `-cpuflags 0`
//! disables SIMD. `vf_detelecine.c` is a documented reject in
//! `.rustmpeg/JOURNAL.md` ("detelecine 9.1 is not oracle-stable") and was
//! not picked.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `grayworld`: no options.
//! * `find_rect`:
//!   - `object` (string, default NULL).
//!   - `threshold` (float, default 0.5, range 0..1).
//!   - `mipmaps` (int, default 3, range 1..5).
//!   - `xmin` / `ymin` (int, default 0, range 0..INT_MAX).
//!   - `xmax` / `ymax` (int, default INT_MAX, range 0..INT_MAX).
//!   - `discard` (bool, default 0).
//!   - Positional: `object threshold mipmaps xmin ymin xmax ymax discard`.
//! * `cover_rect`:
//!   - `cover` (string, default NULL).
//!   - `mode` (int, default `blur`, range 0..1) with the `cover`/`blur`
//!     unit constants.
//!   - Positional: `cover mode`.
//! * `paletteuse`:
//!   - `dither` (int, default `sierra2_4a`, range 0..8) with the
//!     `bayer`/`heckbert`/`floyd_steinberg`/`sierra2`/`sierra2_4a`/
//!     `sierra3`/`burkes`/`atkinson` unit constants.
//!   - `bayer_scale` (int, default 2, range 0..5).
//!   - `diff_mode` (int, default `none`, range 0..1) with the `rectangle`
//!     constant.
//!   - `new` (bool, default 0).
//!   - `alpha_threshold` (int, default 128, range 0..255).
//!   - `debug_kdtree` (string, default NULL).
//!   - Positional: the AVOption table order above.
//! * `latticepal`:
//!   - `density` (int, default 20, range 1..255).
//!   - `max_colors` (int, default 256, range 2..256).
//!   - `alpha` (bool, default 0).
//!   - `refine` (int, default `none`, range 0..3) with the
//!     `none`/`full`/`residual`/`batched` unit constants.
//!   - `dither` (int, default `floyd_steinberg`, range 0..3) with the
//!     `none`/`bayer`/`blue_noise`/`floyd_steinberg` unit constants.
//!   - Positional: `density max_colors alpha refine dither`.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all` (and named unit constants),
//! then the `write_number()` conversions (`llrint` for integers, a float
//! cast for floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`GRAYWORLD_FORMATS`, `RECT_FORMATS`, `PALETTEUSE_*`, `LATTICEPAL_*`).
//! Native little-endian names are used for the `AV_PIX_FMT_*` aliases of
//! this host (`AV_PIX_FMT_RGB32` is `bgra` here).
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): every per-slice loop runs sequentially in the C order.
//! * `framesync` is represented by explicit multi-input entry points:
//!   `PaletteUseFilter::filter_frames(&[main, palette])`. The C `repeatlast`
//!   / `EXT_INFINITY` buffering policy of the palette input is graph
//!   plumbing, not filter math, and the caller repeats the palette frame.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * `find_rect` and `cover_rect` take their object/cover image as an
//!   in-memory `AVFrame` (`set_object` / `set_cover`) instead of loading a
//!   file through `ff_load_image` (this crate has no libavformat/decoder
//!   plumbing). The frame must be GRAY8 for `find_rect` and YUV420P or
//!   YUVJ420P for `cover_rect`, exactly like the C checks.
//! * `paletteuse`'s `debug_kdtree` option produces the Graphviz text in
//!   memory (`dot_text()`) instead of writing a file.
//! * `paletteuse`'s palette input is an RGB32 frame of exactly 256 pixels,
//!   as upstream `config_input_palette` requires.
//! * `paletteuse` and `latticepal` are covered on their 8-bit RGB paths
//!   (`bgra` in / `pal8` out; the ten packed RGB layouts in / `pal8` out),
//!   `find_rect`/`cover_rect` on `yuv420p`/`yuvj420p`, and `grayworld` on
//!   its only (float `GBR(A)F32`) path.
//!
//! # Traps preserved
//!
//! * `grayworld` accumulates the Lab sums row by row in float order and
//!   only subtracts the mean `a`/`b` (the L channel is kept); the alpha
//!   plane is copied only on the non-writable path. Upstream accepts only
//!   `GBRPF32`/`GBRAPF32`, so there is no 8-bit path.
//! * `find_rect`'s mipmap search narrows the window around the *coarse*
//!   result with `2*sub +/- 4`, the `last_x/last_y` warm start is clamped to
//!   the +/-8 window, and the score string is `%f` (six decimals). The
//!   recursive call's `sub_x/sub_y` are uninitialised in C when the range
//!   is empty; the port seeds them with 0.
//! * `cover_rect`'s blur reads its neighbours through the raw C pointer
//!   expressions: the left tap is always column `ox-1` and the top tap
//!   always row `oy-1` (no `x`/`y` term), while the right tap is the fixed
//!   column `ox+w` and the bottom tap the fixed row `oy+h`. It also accepts
//!   empty metadata values as 0 (`strtol` endptr at the NUL), clips
//!   negative rectangles, and writes in place row by row.
//! * `paletteuse` sorts the palette and the median-cut candidates with the
//!   C `qsort`; the port reproduces the Universal CRT algorithm
//!   (`av_qsort`) because its unstable order among equal keys is
//!   observable. The KD tree stores Oklab integers built with the
//!   `(1<<16)-1` fixed-point constants of `palette.c`, and the rectangle
//!   diff mode only copies the rows/columns it proved equal.
//! * `latticepal` reuses its `list`/`touched` arrays across frames exactly
//!   like the C (`nb_used`/`nb_touched` are cursors, not lengths), maps
//!   lattice indices with `lrintf(i * 255 / N)`, keeps palette slots stable
//!   through `prev_pal`, and seeds its blue-noise masks with
//!   `0xB1DE + channel` through the MD5-seeded lagged Fibonacci generator.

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
    clippy::too_many_lines
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVFrame, av_clip_uint8, av_dict_get, av_dict_set, av_dict_set_int, av_expr_parse_and_eval,
    av_frame_copy, av_frame_copy_props, av_md5_digest, av_pix_fmt_desc_get, AVDictionaryEntry,
};
use rustmpeg_util::opt::AV_DICT_MATCH_CASE;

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
    let d = av_expr_parse_and_eval(&t, &names, &values, &[], &[], &[], &[], &mut opaque)?;
    if d < min || d > max {
        return Err(EINVAL);
    }
    Ok(d)
}

/// `llrint()` (round to nearest, ties to even, the default FP rounding mode).
fn llrint(d: f64) -> i64 {
    d.round_ties_even() as i64
}

/// `lrintf()`.
fn lrintf(d: f32) -> i32 {
    d.round_ties_even() as i32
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

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// C `printf("%f")` for the values these filters log (finite doubles plus
/// the C spellings of the non-finite ones).
fn c_printf_f(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v < 0.0 { "-inf".to_string() } else { "inf".to_string() }
    } else {
        format!("{v:.6}")
    }
}

/// C `strtol(s, &end, 10)` restricted to what `cover_rect` checks: the value
/// and whether `*end` is the terminating NUL.
fn c_strtol10(s: &str) -> (i64, bool) {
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
    let start = i;
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
        i += 1;
    }
    if i == start {
        return (0, i >= b.len());
    }
    (sign * v, i >= b.len())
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

// =============================================================== grayworld
//
// Port of `vf_grayworld.c`.

const AVCOL_TRC_UNSPECIFIED: i32 = 2;
const AVCOL_TRC_LINEAR: i32 = 8;

const LMS2LAB: [[f32; 3]; 3] = [
    [0.5774, 0.5774, 0.5774],
    [0.40825, 0.40825, -0.816458],
    [0.707, -0.707, 0.0],
];

const LAB2LMS: [[f32; 3]; 3] = [
    [0.57735, 0.40825, 0.707],
    [0.57735, 0.40825, -0.707],
    [0.57735, -0.8165, 0.0],
];

const RGB2LMS: [[f32; 3]; 3] = [
    [0.3811, 0.5783, 0.0402],
    [0.1967, 0.7244, 0.0782],
    [0.0241, 0.1288, 0.8444],
];

const LMS2RGB: [[f32; 3]; 3] = [
    [4.4679, -3.5873, 0.1193],
    [-1.2186, 2.3809, -0.1624],
    [0.0497, -0.2439, 1.2045],
];

/// `grayworld`'s accepted formats.
pub const GRAYWORLD_FORMATS: &[&str] = &["gbrpf32le", "gbrapf32le"];

/// `apply_matrix()`.
fn apply_matrix3(m: &[[f32; 3]; 3], input: &[f32; 3]) -> [f32; 3] {
    [
        m[0][0] * input[0] + m[0][1] * input[1] + m[0][2] * input[2],
        m[1][0] * input[0] + m[1][1] * input[1] + m[1][2] * input[2],
        m[2][0] * input[0] + m[2][1] * input[1] + m[2][2] * input[2],
    ]
}

/// `rgb2lab()`.
fn rgb2lab(rgb: &[f32; 3]) -> [f32; 3] {
    let mut lms = apply_matrix3(&RGB2LMS, rgb);
    for v in &mut lms {
        *v = if *v > 0.0 { v.ln() } else { -1024.0 };
    }
    apply_matrix3(&LMS2LAB, &lms)
}

/// `lab2rgb()`.
fn lab2rgb(lab: &[f32; 3]) -> [f32; 3] {
    let mut lms = apply_matrix3(&LAB2LMS, lab);
    for v in &mut lms {
        *v = v.exp();
    }
    apply_matrix3(&LMS2RGB, &lms)
}

/// Read one native-endian `f32` at byte offset `off`.
fn get_f32(plane: &[u8], off: usize) -> f32 {
    if off + 4 <= plane.len() {
        f32::from_ne_bytes([plane[off], plane[off + 1], plane[off + 2], plane[off + 3]])
    } else {
        0.0
    }
}

fn put_f32(plane: &mut [u8], off: usize, v: f32) {
    let b = v.to_ne_bytes();
    if off + 4 <= plane.len() {
        plane[off..off + 4].copy_from_slice(&b);
    }
}

/// `vf_grayworld.c`.
pub struct GrayWorldFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    tmpplab: Vec<f32>,
    line_count_pels: Vec<i32>,
    line_sum: Vec<f32>,
    width: usize,
    height: usize,
    format: i32,
    configured: bool,
    /// C `av_log` messages emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl GrayWorldFilter {
    /// Parse `grayworld` arguments (the filter has no options).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            tmpplab: Vec::new(),
            line_count_pels: Vec::new(),
            line_sum: Vec::new(),
            width: 0,
            height: 0,
            format: -1,
            configured: false,
            logs: Vec::new(),
        });
        walk_opts(args, &[], |_key, _val| Err(EINVAL))?;
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Accepted formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        GRAYWORLD_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`: allocate the LAB scratch buffers.
    fn setup(&mut self, w: usize, h: usize) -> Result<(), i32> {
        self.width = w;
        self.height = h;
        self.tmpplab = vec![0.0; w * h * 3];
        self.line_count_pels = vec![0; h];
        self.line_sum = vec![0.0; h * 2];
        self.configured = true;
        Ok(())
    }

    /// `filter_frame()` (single slice job).
    pub fn filter(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        if !self.configured {
            self.setup(w, h)?;
        }
        self.format = frame.format;

        // convert_frame(): RGB -> logspace LAB, per-row channel totals.
        {
            let g_plane = frame.plane(0);
            let b_plane = frame.plane(1);
            let r_plane = frame.plane(2);
            let gls = frame.linesize[0].max(0) as usize;
            let bls = frame.linesize[1].max(0) as usize;
            let rls = frame.linesize[2].max(0) as usize;
            for i in 0..h {
                let mut arow = 0.0f32;
                let mut brow = 0.0f32;
                for j in 0..w {
                    let rgb = [
                        get_f32(r_plane, i * rls + j * 4),
                        get_f32(g_plane, i * gls + j * 4),
                        get_f32(b_plane, i * bls + j * 4),
                    ];
                    let lab = rgb2lab(&rgb);
                    self.tmpplab[i * w + j] = lab[0];
                    self.tmpplab[i * w + w * h + j] = lab[1];
                    self.tmpplab[i * w + 2 * w * h + j] = lab[2];
                    arow += lab[1];
                    brow += lab[2];
                }
                self.line_sum[i] = arow;
                self.line_sum[i + h] = brow;
                self.line_count_pels[i] = w as i32;
            }
        }

        // compute_correction().
        let mut asum = 0.0f32;
        let mut bsum = 0.0f32;
        let mut pixels = 0i32;
        for y in 0..h {
            asum += self.line_sum[y];
            bsum += self.line_sum[y + h];
            pixels += self.line_count_pels[y];
        }
        let a_avg = asum / pixels as f32;
        let b_avg = bsum / pixels as f32;

        let trc = frame.color_trc;
        let mut out = if frame.is_writable() {
            frame
        } else {
            let mut o = alloc_video_frame(frame.format, frame.width, frame.height)?;
            av_frame_copy_props(&mut o, &frame);
            if frame.plane_exists(3) && o.plane_exists(3) {
                let sls = frame.linesize[3].max(0) as usize;
                let dls = o.linesize[3].max(0) as usize;
                let src = frame.plane(3);
                let dst = o.plane_mut(3);
                for i in 0..h {
                    let n = w * 4;
                    dst[i * dls..i * dls + n].copy_from_slice(&src[i * sls..i * sls + n]);
                }
            }
            o
        };

        // Color transfer tag handling.
        if trc == AVCOL_TRC_UNSPECIFIED {
            self.logs.push("Untagged transfer, assuming linear light.".to_string());
            out.color_trc = AVCOL_TRC_LINEAR;
        } else if trc != AVCOL_TRC_LINEAR {
            self.logs
                .push("Gray world color correction works on linear light only.".to_string());
        }

        // correct_frame(): subtract the mean a/b and convert back.
        for i in 0..h {
            let mut rout = vec![0f32; w];
            let mut gout = vec![0f32; w];
            let mut bout = vec![0f32; w];
            for j in 0..w {
                let lab = [
                    self.tmpplab[i * w + j],
                    self.tmpplab[i * w + w * h + j] - a_avg,
                    self.tmpplab[i * w + 2 * w * h + j] - b_avg,
                ];
                let rgb = lab2rgb(&lab);
                rout[j] = rgb[0];
                gout[j] = rgb[1];
                bout[j] = rgb[2];
            }
            let gls = out.linesize[0].max(0) as usize;
            let bls = out.linesize[1].max(0) as usize;
            let rls = out.linesize[2].max(0) as usize;
            let g = out.plane_mut(0);
            for (j, v) in gout.iter().enumerate() {
                put_f32(g, i * gls + j * 4, *v);
            }
            let b = out.plane_mut(1);
            for (j, v) in bout.iter().enumerate() {
                put_f32(b, i * bls + j * 4, *v);
            }
            let r = out.plane_mut(2);
            for (j, v) in rout.iter().enumerate() {
                put_f32(r, i * rls + j * 4, *v);
            }
        }

        Ok(out)
    }
}

impl FilterInstance for GrayWorldFilter {
    fn name(&self) -> &str {
        "grayworld"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        Self::formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, GRAYWORLD_FORMATS) {
            return Err(EINVAL);
        }
        self.format = link.format;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

// =============================================================== find_rect
//
// Port of `vf_find_rect.c`.

const MAX_MIPMAPS: usize = 5;

/// `find_rect` / `cover_rect` accepted formats.
pub const RECT_FORMATS: &[&str] = &["yuv420p", "yuvj420p"];

/// Read a byte from a plane, treating out-of-range reads like the C padding
/// (zero) instead of panicking.
fn plane_get(plane: &[u8], idx: isize) -> u8 {
    if idx < 0 {
        0
    } else {
        plane.get(idx as usize).copied().unwrap_or(0)
    }
}

/// `vf_find_rect.c`.
pub struct FindRectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold` option (0..1, default 0.5).
    pub threshold: f32,
    /// `mipmaps` option (1..5, default 3).
    pub mipmaps: i32,
    /// `xmin` option.
    pub xmin: i32,
    /// `ymin` option.
    pub ymin: i32,
    /// `xmax` option.
    pub xmax: i32,
    /// `ymax` option.
    pub ymax: i32,
    /// `discard` option.
    pub discard: bool,
    obj_frame: Option<AVFrame>,
    needle_frame: [Option<AVFrame>; MAX_MIPMAPS],
    haystack_frame: [Option<AVFrame>; MAX_MIPMAPS],
    last_x: i32,
    last_y: i32,
    /// `inl->frame_count_out` at the next processed frame.
    pub nb_frames: i64,
    time_base: rustmpeg_util::AVRational,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl FindRectFilter {
    /// Parse `find_rect` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 0.5,
            mipmaps: 3,
            xmin: 0,
            ymin: 0,
            xmax: i32::MAX,
            ymax: i32::MAX,
            discard: false,
            obj_frame: None,
            needle_frame: Default::default(),
            haystack_frame: Default::default(),
            last_x: 0,
            last_y: 0,
            nb_frames: 0,
            time_base: rustmpeg_util::AVRational::new(0, 1),
            logs: Vec::new(),
        });
        let positional = [
            "object", "threshold", "mipmaps", "xmin", "ymin", "xmax", "ymax", "discard",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "object" => { /* the object frame is supplied through set_object() */ }
                "threshold" => s.threshold = parse_float_opt(val, 0.0, 1.0, 0.5)?,
                "mipmaps" => s.mipmaps = parse_int_opt(val, 1.0, MAX_MIPMAPS as f64, 3.0)?,
                "xmin" => s.xmin = parse_int_opt(val, 0.0, i32::MAX as f64, 0.0)?,
                "ymin" => s.ymin = parse_int_opt(val, 0.0, i32::MAX as f64, 0.0)?,
                "xmax" => s.xmax = parse_int_opt(val, 0.0, i32::MAX as f64, i32::MAX as f64)?,
                "ymax" => s.ymax = parse_int_opt(val, 0.0, i32::MAX as f64, i32::MAX as f64)?,
                "discard" => s.discard = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let fmts: Vec<i32> = RECT_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        for pad in &mut s.in_pads {
            pad.formats.clone_from(&fmts);
        }
        Ok(s)
    }

    /// `init()`'s object loading (must be GRAY8), plus the mipmap chain.
    pub fn set_object(&mut self, object: AVFrame) -> Result<(), i32> {
        if object.format != AV_PIX_FMT_GRAY8 {
            return Err(EINVAL);
        }
        self.needle_frame[0] = Some(object.clone_ref());
        self.obj_frame = Some(object);
        for i in 1..self.mipmaps as usize {
            let prev = self.needle_frame[i - 1].as_ref().unwrap();
            self.needle_frame[i] = Some(Self::downscale(prev)?);
        }
        Ok(())
    }

    /// `downscale()`: 2x2 box average of plane 0.
    fn downscale(input: &AVFrame) -> Result<AVFrame, i32> {
        let mut frame = AVFrame::new();
        frame.format = input.format;
        frame.width = (input.width + 1) / 2;
        frame.height = (input.height + 1) / 2;
        let ret = rustmpeg_util::av_frame_get_buffer(&mut frame, 0);
        if ret < 0 {
            return Err(ret);
        }
        let src_plane = input.plane(0).to_vec();
        let src_ls = input.linesize[0].max(0) as usize;
        let dst_ls = frame.linesize[0].max(0) as usize;
        let fw = frame.width.max(0) as usize;
        let fh = frame.height.max(0) as usize;
        let w2 = input.width / 2;
        let h2 = input.height / 2;
        let dst = frame.plane_mut(0);
        for y in 0..h2 {
            for x in 0..w2 {
                let s = (y as usize) * 2 * src_ls + 2 * x as usize;
                let v = i32::from(src_plane[s])
                    + i32::from(src_plane[s + 1])
                    + i32::from(src_plane[s + src_ls])
                    + i32::from(src_plane[s + src_ls + 1]);
                dst[y as usize * dst_ls + x as usize] = ((v + 2) >> 2) as u8;
            }
        }
        for y in 0..fh {
            let yd = if (y as i32) < h2 { src_ls } else { 0 };
            let mut x = if yd != 0 { w2 as usize } else { 0 };
            while x < fw {
                let s = y * 2 * src_ls;
                let a = plane_get(&src_plane, (s + 2 * x) as isize);
                let b = plane_get(&src_plane, (s + (2 * x + 1).min(w2 as usize)) as isize);
                let c = plane_get(&src_plane, (s + 2 * x + yd) as isize);
                let e = plane_get(&src_plane, (s + (2 * x + 1).min(w2 as usize) + yd) as isize);
                dst[y * dst_ls + x] = ((i32::from(a) + i32::from(b) + i32::from(c) + i32::from(e) + 2) >> 2) as u8;
                x += 1;
            }
        }
        Ok(frame)
    }

    /// `compare()`: 1 - |normalized cross correlation|.
    fn compare(haystack: &AVFrame, obj: &AVFrame, offx: i32, offy: i32) -> f32 {
        let n = obj.height * obj.width;
        let odat = obj.plane(0);
        let hdat = haystack.plane(0);
        let ols = obj.linesize[0].max(0) as usize;
        let hls = haystack.linesize[0].max(0) as usize;
        let mut o_sum_v: i32 = 0;
        let mut h_sum_v: i32 = 0;
        let mut oo_sum_v: i64 = 0;
        let mut hh_sum_v: i64 = 0;
        let mut oh_sum_v: i64 = 0;
        for y in 0..obj.height.max(0) as usize {
            for x in 0..obj.width.max(0) as usize {
                let o_v = i32::from(plane_get(odat, (y * ols + x) as isize));
                let h_v = i32::from(plane_get(
                    hdat,
                    (offy as isize + y as isize) * hls as isize + offx as isize + x as isize,
                ));
                o_sum_v += o_v;
                h_sum_v += h_v;
                oo_sum_v += i64::from(o_v * o_v);
                hh_sum_v += i64::from(h_v * h_v);
                oh_sum_v += i64::from(o_v * h_v);
            }
        }
        let o_sigma = i64::from(n) * oo_sum_v - i64::from(o_sum_v) * i64::from(o_sum_v);
        let h_sigma = i64::from(n) * hh_sum_v - i64::from(h_sum_v) * i64::from(h_sum_v);
        if o_sigma == 0 || h_sigma == 0 {
            return 1.0;
        }
        let c = (i64::from(n) * oh_sum_v - i64::from(o_sum_v) * i64::from(h_sum_v)) as f64
            / ((o_sigma as f64).sqrt() * (h_sigma as f64).sqrt());
        (1.0 - c.abs()) as f32
    }

    /// `search()`: hierarchical window search over the mipmap chain.
    fn search(
        &self,
        pass: usize,
        maxpass: usize,
        mut xmin: i32,
        mut xmax: i32,
        mut ymin: i32,
        mut ymax: i32,
        mut best_x: i32,
        mut best_y: i32,
        mut best_score: f32,
    ) -> (f32, i32, i32) {
        if pass + 1 <= maxpass {
            // C passes uninitialised sub_x/sub_y when the range is empty; the
            // port seeds them with 0 (documented).
            let (_, sub_x, sub_y) = self.search(
                pass + 1,
                maxpass,
                xmin >> 1,
                (xmax + 1) >> 1,
                ymin >> 1,
                (ymax + 1) >> 1,
                0,
                0,
                2.0,
            );
            xmin = xmin.max(2 * sub_x - 4);
            xmax = xmax.min(2 * sub_x + 4);
            ymin = ymin.max(2 * sub_y - 4);
            ymax = ymax.min(2 * sub_y + 4);
        }
        let haystack = self.haystack_frame[pass].as_ref().unwrap();
        let needle = self.needle_frame[pass].as_ref().unwrap();
        for y in ymin..=ymax {
            for x in xmin..=xmax {
                let score = Self::compare(haystack, needle, x, y);
                if score < best_score {
                    best_score = score;
                    best_x = x;
                    best_y = y;
                }
            }
        }
        (best_score, best_x, best_y)
    }

    /// `filter_frame()`: returns `None` when the frame is discarded.
    pub fn filter(&mut self, frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        let obj = self.obj_frame.as_ref().ok_or(EINVAL)?;
        let xmin = self.xmin.max(0);
        let ymin = self.ymin.max(0);
        let xmax = self.xmax.min(frame.width - obj.width);
        let ymax = self.ymax.min(frame.height - obj.height);

        if xmin > xmax || ymin > ymax {
            self.logs
                .push("x/y min/max are invalid for the current frame".to_string());
        }

        self.haystack_frame[0] = Some(frame.clone_ref());
        for i in 1..self.mipmaps as usize {
            let prev = self.haystack_frame[i - 1].as_ref().unwrap();
            self.haystack_frame[i] = Some(Self::downscale(prev)?);
        }

        let (mut best_score, mut best_x, mut best_y) = self.search(
            0,
            0,
            xmin.max(self.last_x - 8),
            xmax.min(self.last_x + 8),
            ymin.max(self.last_y - 8),
            ymax.min(self.last_y + 8),
            0,
            0,
            2.0,
        );
        let (score, x, y) = self.search(
            0,
            self.mipmaps as usize - 1,
            xmin,
            xmax,
            ymin,
            ymax,
            best_x,
            best_y,
            best_score,
        );
        best_score = score;
        best_x = x;
        best_y = y;

        for i in 0..MAX_MIPMAPS {
            self.haystack_frame[i] = None;
        }

        let n = self.nb_frames;
        self.nb_frames += 1;

        if best_score > self.threshold {
            return if self.discard {
                Ok(None)
            } else {
                Ok(Some(frame))
            };
        }

        let pts_time = if frame.pts == rustmpeg_util::AV_NOPTS_VALUE {
            f64::NAN
        } else {
            frame.pts as f64 * (self.time_base.num as f64 / self.time_base.den as f64)
        };
        self.logs.push(format!(
            "Found at n={} pts_time={} x={} y={} with score={}",
            n,
            c_printf_f(pts_time),
            best_x,
            best_y,
            c_printf_f(f64::from(best_score))
        ));
        self.last_x = best_x;
        self.last_y = best_y;

        let mut out = frame;
        av_dict_set_int(&mut out.metadata, Some("lavfi.rect.w"), i64::from(obj.width), 0);
        av_dict_set_int(&mut out.metadata, Some("lavfi.rect.h"), i64::from(obj.height), 0);
        av_dict_set_int(&mut out.metadata, Some("lavfi.rect.x"), i64::from(best_x), 0);
        av_dict_set_int(&mut out.metadata, Some("lavfi.rect.y"), i64::from(best_y), 0);
        av_dict_set(
            &mut out.metadata,
            Some("lavfi.rect.score"),
            Some(&c_printf_f(f64::from(best_score))),
            0,
        );
        Ok(Some(out))
    }
}

impl FilterInstance for FindRectFilter {
    fn name(&self) -> &str {
        "find_rect"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        RECT_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, RECT_FORMATS) {
            return Err(EINVAL);
        }
        self.time_base = link.time_base;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)?.ok_or(EINVAL)
    }
}

impl StreamFilter for FindRectFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.filter(frame)?.into_iter().collect())
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================== cover_rect
//
// Port of `vf_cover_rect.c`.

/// C `enum mode` of `vf_cover_rect.c`.
pub const MODE_COVER: i32 = 0;
/// C `MODE_BLUR`.
pub const MODE_BLUR: i32 = 1;

/// `vf_cover_rect.c`.
pub struct CoverRectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` option (default `blur`).
    pub mode: i32,
    /// `cover` option string.
    pub cover_filename: Option<String>,
    cover_frame: Option<AVFrame>,
    width: i32,
    height: i32,
}

impl CoverRectFilter {
    /// Parse `cover_rect` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: MODE_BLUR,
            cover_filename: None,
            cover_frame: None,
            width: 0,
            height: 0,
        });
        let positional = ["cover", "mode"];
        let named = [("cover", MODE_COVER as f64), ("blur", MODE_BLUR as f64)];
        walk_opts(args, &positional, |key, val| {
            match key {
                "cover" => s.cover_filename = Some(parse_string_opt(val)),
                "mode" => s.mode = parse_int_unit_opt(val, 0.0, 1.0, MODE_BLUR as f64, &named)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let fmts: Vec<i32> = RECT_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        for pad in &mut s.in_pads {
            pad.formats.clone_from(&fmts);
        }
        Ok(s)
    }

    /// `init()`'s cover image loading/validation.
    pub fn set_cover(&mut self, cover: AVFrame) -> Result<(), i32> {
        if cover.format != AV_PIX_FMT_YUV420P && cover.format != AV_PIX_FMT_YUVJ420P {
            return Err(EINVAL);
        }
        self.cover_frame = Some(cover);
        Ok(())
    }

    /// `filter_frame()`.
    pub fn filter(&mut self, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let mut x: i32 = -1;
        let mut y: i32 = -1;
        let mut w: i32 = -1;
        let mut h: i32 = -1;
        let mut ok = false;
        {
            let md = frame.metadata.as_ref();
            let ex: Option<&AVDictionaryEntry> = av_dict_get(md, "lavfi.rect.x", None, AV_DICT_MATCH_CASE);
            let ey = av_dict_get(md, "lavfi.rect.y", None, AV_DICT_MATCH_CASE);
            let ew = av_dict_get(md, "lavfi.rect.w", None, AV_DICT_MATCH_CASE);
            let eh = av_dict_get(md, "lavfi.rect.h", None, AV_DICT_MATCH_CASE);
            if let (Some(ex), Some(ey), Some(ew), Some(eh)) = (ex, ey, ew, eh) {
                let xv_s = ex.value.as_deref().unwrap_or("");
                let yv_s = ey.value.as_deref().unwrap_or("");
                let wv_s = ew.value.as_deref().unwrap_or("");
                let hv_s = eh.value.as_deref().unwrap_or("");
                let (xv, xok) = c_strtol10(xv_s);
                let (yv, yok) = c_strtol10(yv_s);
                let (wv, wok) = c_strtol10(wv_s);
                let (hv, hok) = c_strtol10(hv_s);
                if xok && yok && wok && hok {
                    x = xv as i32;
                    y = yv as i32;
                    w = wv as i32;
                    h = hv as i32;
                    ok = true;
                }
            }
        }
        if !ok {
            return Ok(frame);
        }

        if x < 0 {
            w += x;
            x = 0;
        }
        if y < 0 {
            h += y;
            y = 0;
        }
        w = w.min(frame.width - x);
        h = h.min(frame.height - y);

        if w > frame.width || h > frame.height || w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        if let Some(c) = &self.cover_frame {
            if w != c.width || h != c.height {
                return Err(EINVAL);
            }
        }
        self.width = w;
        self.height = h;
        x = x.clamp(0, frame.width - w);
        y = y.clamp(0, frame.height - h);

        if !frame.is_writable() {
            let mut o = alloc_video_frame(frame.format, frame.width, frame.height)?;
            let ret = av_frame_copy(&mut o, &frame);
            if ret < 0 {
                return Err(ret);
            }
            av_frame_copy_props(&mut o, &frame);
            frame = o;
        }

        if self.mode == MODE_BLUR {
            self.blur(&mut frame, x, y);
        } else {
            self.cover_rect(&mut frame, x, y);
        }
        Ok(frame)
    }

    /// `cover_rect()`: copy the cover bitmap.
    fn cover_rect(&self, frame: &mut AVFrame, offx: i32, offy: i32) {
        let cover = match &self.cover_frame {
            Some(c) => c,
            None => return,
        };
        for p in 0..3usize {
            let sub = i32::from(p != 0);
            let w = ceil_rshift(cover.width, sub);
            let h = ceil_rshift(cover.height, sub);
            let src_ls = cover.linesize[p].max(0) as usize;
            let dst_ls = frame.linesize[p].max(0) as usize;
            let src = cover.plane(p).to_vec();
            let dst = frame.plane_mut(p);
            let x0 = (offx >> sub) as usize;
            let y0 = (offy >> sub) as usize;
            for row in 0..h.max(0) as usize {
                for col in 0..w.max(0) as usize {
                    let si = row * src_ls + col;
                    let di = (y0 + row) * dst_ls + x0 + col;
                    if si < src.len() && di < dst.len() {
                        dst[di] = src[si];
                    }
                }
            }
        }
    }

    /// `blur()`: one-neighbour weighted average, in place.
    fn blur(&self, frame: &mut AVFrame, offx: i32, offy: i32) {
        for p in 0..3usize {
            let sub = i32::from(p != 0);
            let ox = offx >> sub;
            let oy = offy >> sub;
            let iw = ceil_rshift(frame.width, sub);
            let ih = ceil_rshift(frame.height, sub);
            let w = ceil_rshift(self.width, sub);
            let h = ceil_rshift(self.height, sub);
            let stride = frame.linesize[p].max(0) as usize;
            let plane = frame.plane_mut(p);
            for yy in 0..h.max(0) {
                for xx in 0..w.max(0) {
                    let mut c: i32 = 0;
                    let mut s: i32 = 0;
                    let idx = |px: i32, py: i32| -> usize { (py as usize) * stride + px as usize };
                    if ox != 0 {
                        let scale = 65536 / (xx + 1);
                        s += i32::from(plane_get(plane, idx(ox - 1, oy + yy) as isize)) * scale;
                        c += scale;
                    }
                    if oy != 0 {
                        let scale = 65536 / (yy + 1);
                        s += i32::from(plane_get(plane, idx(ox + xx, oy - 1) as isize)) * scale;
                        c += scale;
                    }
                    if ox + w < iw {
                        let scale = 65536 / (w - xx);
                        s += i32::from(plane_get(plane, idx(ox + w, oy + yy) as isize)) * scale;
                        c += scale;
                    }
                    if oy + h < ih {
                        let scale = 65536 / (h - yy);
                        s += i32::from(plane_get(plane, idx(ox + xx, oy + h) as isize)) * scale;
                        c += scale;
                    }
                    let v = if c != 0 { ((s + (c >> 1)) / c) as u8 } else { 0 };
                    let at = idx(ox + xx, oy + yy);
                    if at < plane.len() {
                        plane[at] = v;
                    }
                }
            }
        }
    }
}

impl FilterInstance for CoverRectFilter {
    fn name(&self) -> &str {
        "cover_rect"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        RECT_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, RECT_FORMATS) {
            return Err(EINVAL);
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}

// ============================================================== paletteuse
//
// Port of `vf_paletteuse.c` plus the `palette.c` subset it uses
// (`ff_srgb_u8_to_oklab_int`, `ff_lowbias32`).

/// `AVPALETTE_COUNT`.
const AVPALETTE_COUNT: usize = 256;
/// `CACHE_SIZE` of `vf_paletteuse.c`.
const CACHE_SIZE: usize = 1 << 15;

/// `enum dithering_mode`.
pub const DITHERING_NONE: i32 = 0;
pub const DITHERING_BAYER: i32 = 1;
pub const DITHERING_HECKBERT: i32 = 2;
pub const DITHERING_FLOYD_STEINBERG: i32 = 3;
pub const DITHERING_SIERRA2: i32 = 4;
pub const DITHERING_SIERRA2_4A: i32 = 5;
pub const DITHERING_SIERRA3: i32 = 6;
pub const DITHERING_BURKES: i32 = 7;
pub const DITHERING_ATKINSON: i32 = 8;

/// `enum diff_mode`.
pub const DIFF_MODE_NONE: i32 = 0;
pub const DIFF_MODE_RECTANGLE: i32 = 1;

/// `paletteuse`'s main input formats (RGB32 = BGRA on this host).
pub const PALETTEUSE_IN_FORMATS: &[&str] = &["bgra"];
/// `paletteuse`'s palette input formats (RGB32).
pub const PALETTEUSE_PALETTE_FORMATS: &[&str] = &["bgra"];
/// `paletteuse`'s output format.
pub const PALETTEUSE_OUT_FORMATS: &[&str] = &["pal8"];

/// `srgb2linear[]` of `palette.c` (sRGB EOTF remapped to [0;65535]).
const SRGB2LINEAR: [u16; 256] = [
    0x0000, 0x0014, 0x0028, 0x003c, 0x0050, 0x0063, 0x0077, 0x008b,
    0x009f, 0x00b3, 0x00c7, 0x00db, 0x00f1, 0x0108, 0x0120, 0x0139,
    0x0154, 0x016f, 0x018c, 0x01ab, 0x01ca, 0x01eb, 0x020e, 0x0232,
    0x0257, 0x027d, 0x02a5, 0x02ce, 0x02f9, 0x0325, 0x0353, 0x0382,
    0x03b3, 0x03e5, 0x0418, 0x044d, 0x0484, 0x04bc, 0x04f6, 0x0532,
    0x056f, 0x05ad, 0x05ed, 0x062f, 0x0673, 0x06b8, 0x06fe, 0x0747,
    0x0791, 0x07dd, 0x082a, 0x087a, 0x08ca, 0x091d, 0x0972, 0x09c8,
    0x0a20, 0x0a79, 0x0ad5, 0x0b32, 0x0b91, 0x0bf2, 0x0c55, 0x0cba,
    0x0d20, 0x0d88, 0x0df2, 0x0e5e, 0x0ecc, 0x0f3c, 0x0fae, 0x1021,
    0x1097, 0x110e, 0x1188, 0x1203, 0x1280, 0x1300, 0x1381, 0x1404,
    0x1489, 0x1510, 0x159a, 0x1625, 0x16b2, 0x1741, 0x17d3, 0x1866,
    0x18fb, 0x1993, 0x1a2c, 0x1ac8, 0x1b66, 0x1c06, 0x1ca7, 0x1d4c,
    0x1df2, 0x1e9a, 0x1f44, 0x1ff1, 0x20a0, 0x2150, 0x2204, 0x22b9,
    0x2370, 0x242a, 0x24e5, 0x25a3, 0x2664, 0x2726, 0x27eb, 0x28b1,
    0x297b, 0x2a46, 0x2b14, 0x2be3, 0x2cb6, 0x2d8a, 0x2e61, 0x2f3a,
    0x3015, 0x30f2, 0x31d2, 0x32b4, 0x3399, 0x3480, 0x3569, 0x3655,
    0x3742, 0x3833, 0x3925, 0x3a1a, 0x3b12, 0x3c0b, 0x3d07, 0x3e06,
    0x3f07, 0x400a, 0x4110, 0x4218, 0x4323, 0x4430, 0x453f, 0x4651,
    0x4765, 0x487c, 0x4995, 0x4ab1, 0x4bcf, 0x4cf0, 0x4e13, 0x4f39,
    0x5061, 0x518c, 0x52b9, 0x53e9, 0x551b, 0x5650, 0x5787, 0x58c1,
    0x59fe, 0x5b3d, 0x5c7e, 0x5dc2, 0x5f09, 0x6052, 0x619e, 0x62ed,
    0x643e, 0x6591, 0x66e8, 0x6840, 0x699c, 0x6afa, 0x6c5b, 0x6dbe,
    0x6f24, 0x708d, 0x71f8, 0x7366, 0x74d7, 0x764a, 0x77c0, 0x7939,
    0x7ab4, 0x7c32, 0x7db3, 0x7f37, 0x80bd, 0x8246, 0x83d1, 0x855f,
    0x86f0, 0x8884, 0x8a1b, 0x8bb4, 0x8d50, 0x8eef, 0x9090, 0x9235,
    0x93dc, 0x9586, 0x9732, 0x98e2, 0x9a94, 0x9c49, 0x9e01, 0x9fbb,
    0xa179, 0xa339, 0xa4fc, 0xa6c2, 0xa88b, 0xaa56, 0xac25, 0xadf6,
    0xafca, 0xb1a1, 0xb37b, 0xb557, 0xb737, 0xb919, 0xbaff, 0xbce7,
    0xbed2, 0xc0c0, 0xc2b1, 0xc4a5, 0xc69c, 0xc895, 0xca92, 0xcc91,
    0xce94, 0xd099, 0xd2a1, 0xd4ad, 0xd6bb, 0xd8cc, 0xdae0, 0xdcf7,
    0xdf11, 0xe12e, 0xe34e, 0xe571, 0xe797, 0xe9c0, 0xebec, 0xee1b,
    0xf04d, 0xf282, 0xf4ba, 0xf6f5, 0xf933, 0xfb74, 0xfdb8, 0xffff,
];

/// Oklab triple in the integer [0;65535] space of `palette.c`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct OkLab {
    l: i32,
    a: i32,
    b: i32,
}

/// `div_round64()`.
fn div_round64(a: i64, b: i64) -> i64 {
    if (a ^ b) < 0 { (a - b / 2) / b } else { (a + b / 2) / b }
}

/// `cbrt01_int()`: integer cube root in [0;K].
fn cbrt01_int(x: i32) -> i32 {
    const K: i64 = (1 << 16) - 1;
    const K2: i64 = K * K;
    if x <= 0 {
        return 0;
    }
    if x >= K as i32 {
        return K as i32;
    }
    let x = i64::from(x);
    let mut u: i64 = x * (x * (x + -144107) / K + 132114) / K + 14379;
    for _ in 0..2 {
        let u3 = u * u * u;
        let den = x + (2 * u3 + K2 / 2) / K2;
        u = (u * (2 * x + (u3 + K2 / 2) / K2) + den / 2) / den;
    }
    u as i32
}

/// `ff_srgb_u8_to_oklab_int()`.
fn srgb_u8_to_oklab_int(srgb: u32) -> OkLab {
    const K: i64 = (1 << 16) - 1;
    let r = i64::from(SRGB2LINEAR[((srgb >> 16) & 0xff) as usize]);
    let g = i64::from(SRGB2LINEAR[((srgb >> 8) & 0xff) as usize]);
    let b = i64::from(SRGB2LINEAR[(srgb & 0xff) as usize]);

    let l = (27015 * r + 35149 * g + 3372 * b + K / 2) / K;
    let m = (13887 * r + 44610 * g + 7038 * b + K / 2) / K;
    let s = (5787 * r + 18462 * g + 41286 * b + K / 2) / K;

    let l_ = i64::from(cbrt01_int(l as i32));
    let m_ = i64::from(cbrt01_int(m as i32));
    let s_ = i64::from(cbrt01_int(s as i32));

    OkLab {
        l: div_round64(13792 * l_ + 52010 * m_ - 267 * s_, K) as i32,
        a: div_round64(129628 * l_ - 159158 * m_ + 29530 * s_, K) as i32,
        b: div_round64(1698 * l_ + 51299 * m_ - 52997 * s_, K) as i32,
    }
}

/// `ff_lowbias32()`.
fn lowbias32(x: u32) -> u32 {
    let mut x = x;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// `AV_QSORT` = C `qsort()`. The Windows oracle links the Universal CRT;
/// its qsort (a median-of-three quicksort with a 3-way equal-element
/// partition, an 8-element selection-sort cutoff and an explicit stack) is
/// ported literally here because its unstable order among equal keys is
/// observable through `paletteuse`'s KD-tree medians.
pub fn av_qsort<T: Copy>(a: &mut [T], cmp: &dyn Fn(&T, &T) -> i32) {
    const CUTOFF: usize = 8;

    /// `shortsort()`: selection sort of `[lo, hi]`.
    fn shortsort<T: Copy>(a: &mut [T], lo: usize, mut hi: usize, cmp: &dyn Fn(&T, &T) -> i32) {
        while hi > lo {
            let mut max = lo;
            for p in lo + 1..=hi {
                if cmp(&a[p], &a[max]) > 0 {
                    max = p;
                }
            }
            a.swap(max, hi);
            hi -= 1;
        }
    }

    if a.len() < 2 {
        return;
    }
    let mut lostk: Vec<usize> = Vec::new();
    let mut histk: Vec<usize> = Vec::new();
    let mut lo = 0usize;
    let mut hi = a.len() - 1;
    loop {
        let size = hi - lo + 1;
        if size <= CUTOFF {
            shortsort(a, lo, hi, cmp);
        } else {
            let mut mid = lo + size / 2;
            if cmp(&a[lo], &a[mid]) > 0 {
                a.swap(lo, mid);
            }
            if cmp(&a[lo], &a[hi]) > 0 {
                a.swap(lo, hi);
            }
            if cmp(&a[mid], &a[hi]) > 0 {
                a.swap(mid, hi);
            }

            let mut loguy = lo;
            let mut higuy = hi;
            loop {
                if mid > loguy {
                    loop {
                        loguy += 1;
                        if !(loguy < mid && cmp(&a[loguy], &a[mid]) <= 0) {
                            break;
                        }
                    }
                }
                if mid <= loguy {
                    loop {
                        loguy += 1;
                        if !(loguy <= hi && cmp(&a[loguy], &a[mid]) <= 0) {
                            break;
                        }
                    }
                }
                loop {
                    higuy -= 1;
                    if !(higuy > mid && cmp(&a[higuy], &a[mid]) > 0) {
                        break;
                    }
                }
                if higuy < loguy {
                    break;
                }
                a.swap(loguy, higuy);
                if mid == higuy {
                    mid = loguy;
                }
            }

            higuy += 1;
            if mid < higuy {
                loop {
                    higuy -= 1;
                    if !(higuy > mid && cmp(&a[higuy], &a[mid]) == 0) {
                        break;
                    }
                }
            }
            if mid >= higuy {
                loop {
                    higuy -= 1;
                    if !(higuy > lo && cmp(&a[higuy], &a[mid]) == 0) {
                        break;
                    }
                }
            }

            if (higuy as isize - lo as isize) >= (hi as isize - loguy as isize) {
                if lo < higuy {
                    lostk.push(lo);
                    histk.push(higuy);
                }
                if loguy < hi {
                    lo = loguy;
                    continue;
                }
            } else {
                if loguy < hi {
                    lostk.push(loguy);
                    histk.push(hi);
                }
                if lo < higuy {
                    hi = higuy;
                    continue;
                }
            }
        }
        match (lostk.pop(), histk.pop()) {
            (Some(l), Some(h)) => {
                lo = l;
                hi = h;
            }
            _ => break,
        }
    }
}

/// `struct color_info`.
#[derive(Clone, Copy, Default, Debug)]
struct ColorInfo {
    srgb: u32,
    lab: [i32; 3],
}

/// `struct color_node`.
#[derive(Clone, Copy, Debug)]
struct ColorNode {
    c: ColorInfo,
    palette_id: u8,
    split: i32,
    left_id: i32,
    right_id: i32,
}

impl Default for ColorNode {
    fn default() -> Self {
        Self {
            c: ColorInfo::default(),
            palette_id: 0,
            split: 0,
            left_id: -1,
            right_id: -1,
        }
    }
}

/// `struct cached_color`.
#[derive(Clone, Copy, Default)]
struct CachedColor {
    color: u32,
    pal_entry: u8,
}

/// `struct color_rect`.
#[derive(Clone, Copy)]
struct ColorRect {
    min: [i32; 3],
    max: [i32; 3],
}

/// `get_color_from_srgb()`.
fn get_color_from_srgb(srgb: u32) -> ColorInfo {
    let lab = srgb_u8_to_oklab_int(srgb);
    ColorInfo {
        srgb,
        lab: [lab.l, lab.a, lab.b],
    }
}

/// `diff()`: perceptual distance (or the transparency special cases).
fn color_diff(a: &ColorInfo, b: &ColorInfo, trans_thresh: i32) -> i64 {
    let alpha_a = (a.srgb >> 24) as i32;
    let alpha_b = (b.srgb >> 24) as i32;
    if alpha_a < trans_thresh && alpha_b < trans_thresh {
        0
    } else if alpha_a >= trans_thresh && alpha_b >= trans_thresh {
        let dl = i64::from(a.lab[0]) - i64::from(b.lab[0]);
        let da = i64::from(a.lab[1]) - i64::from(b.lab[1]);
        let db = i64::from(a.lab[2]) - i64::from(b.lab[2]);
        let ret = dl * dl + da * da + db * db;
        ret.min(i64::from(i32::MAX) - 1)
    } else {
        i64::from(i32::MAX) - 1
    }
}

/// `struct nearest_color`.
struct NearestColor {
    node_pos: i32,
    dist_sqd: i64,
}

/// `colormap_nearest_node()`.
fn colormap_nearest_node(
    map: &[ColorNode; 256],
    node_pos: usize,
    target: &ColorInfo,
    trans_thresh: i32,
    nearest: &mut NearestColor,
) {
    let kd = &map[node_pos];
    let current = &kd.c;
    let current_to_target = color_diff(target, current, trans_thresh);
    if current_to_target < nearest.dist_sqd {
        nearest.node_pos = node_pos as i32;
        nearest.dist_sqd = current_to_target;
    }
    if kd.left_id != -1 || kd.right_id != -1 {
        let dx = i64::from(target.lab[kd.split as usize]) - i64::from(current.lab[kd.split as usize]);
        let (nearer, further) = if dx <= 0 {
            (kd.left_id, kd.right_id)
        } else {
            (kd.right_id, kd.left_id)
        };
        if nearer != -1 {
            colormap_nearest_node(map, nearer as usize, target, trans_thresh, nearest);
        }
        if further != -1 && dx * dx < nearest.dist_sqd {
            colormap_nearest_node(map, further as usize, target, trans_thresh, nearest);
        }
    }
}

/// `colormap_nearest()`.
fn colormap_nearest(node: &[ColorNode; 256], target: &ColorInfo, trans_thresh: i32) -> u8 {
    let mut res = NearestColor {
        dist_sqd: i64::from(i32::MAX),
        node_pos: -1,
    };
    colormap_nearest_node(node, 0, target, trans_thresh, &mut res);
    if res.node_pos < 0 {
        // C would index node[-1]; the empty-colormap case (an all-transparent
        // palette) is not reachable through valid input here.
        return 0;
    }
    node[res.node_pos as usize].palette_id
}

/// `get_next_color()`: median-cut candidate along the longest Oklab axis.
fn get_next_color(
    color_used: &[bool; 256],
    palette: &[u32; 256],
    component: &mut i32,
    bx: &ColorRect,
) -> i32 {
    let mut ranges = ColorRect {
        min: [0xffff; 3],
        max: [-0xffff; 3],
    };
    let mut tmp_pal: Vec<(OkLab, u8)> = Vec::with_capacity(256);
    for i in 0..AVPALETTE_COUNT {
        let c = palette[i];
        let a = c >> 24;
        let lab = srgb_u8_to_oklab_int(c);
        if color_used[i]
            || a != 0xff
            || lab.l < bx.min[0]
            || lab.a < bx.min[1]
            || lab.b < bx.min[2]
            || lab.l > bx.max[0]
            || lab.a > bx.max[1]
            || lab.b > bx.max[2]
        {
            continue;
        }
        if lab.l < ranges.min[0] { ranges.min[0] = lab.l; }
        if lab.a < ranges.min[1] { ranges.min[1] = lab.a; }
        if lab.b < ranges.min[2] { ranges.min[2] = lab.b; }
        if lab.l > ranges.max[0] { ranges.max[0] = lab.l; }
        if lab.a > ranges.max[1] { ranges.max[1] = lab.a; }
        if lab.b > ranges.max[2] { ranges.max[2] = lab.b; }
        tmp_pal.push((lab, i as u8));
    }
    if tmp_pal.is_empty() {
        return -1;
    }
    let wl = ranges.max[0] - ranges.min[0];
    let wa = ranges.max[1] - ranges.min[1];
    let wb = ranges.max[2] - ranges.min[2];
    let mut longest = 0usize;
    if wb >= wl && wb >= wa {
        longest = 2;
    }
    if wa >= wl && wa >= wb {
        longest = 1;
    }
    if wl >= wa && wl >= wb {
        longest = 0;
    }
    *component = longest as i32;
    av_qsort(&mut tmp_pal, &|x: &(OkLab, u8), y: &(OkLab, u8)| match longest {
        0 => (x.0.l - y.0.l).signum(),
        1 => (x.0.a - y.0.a).signum(),
        _ => (x.0.b - y.0.b).signum(),
    });
    i32::from(tmp_pal[tmp_pal.len() >> 1].1)
}

/// `colormap_insert()`: recursive median-cut KD tree construction.
fn colormap_insert(
    map: &mut [ColorNode; 256],
    color_used: &mut [bool; 256],
    nb_used: &mut usize,
    palette: &[u32; 256],
    trans_thresh: i32,
    bx: &ColorRect,
) -> i32 {
    let mut component = 0i32;
    let pal_id = get_next_color(color_used, palette, &mut component, bx);
    if pal_id < 0 {
        return -1;
    }
    let cur_id = *nb_used;
    *nb_used += 1;
    {
        let node = &mut map[cur_id];
        node.split = component;
        node.palette_id = pal_id as u8;
        node.c = get_color_from_srgb(palette[pal_id as usize]);
    }
    color_used[pal_id as usize] = true;

    let mut box1 = *bx;
    let mut box2 = *bx;
    let comp_value = map[cur_id].c.lab[component as usize];
    box1.max[component as usize] = comp_value;
    box2.min[component as usize] = (comp_value + 1).min(0xffff);

    let node_left_id = colormap_insert(map, color_used, nb_used, palette, trans_thresh, &box1);
    let node_right_id = if box2.min[component as usize] <= box2.max[component as usize] {
        colormap_insert(map, color_used, nb_used, palette, trans_thresh, &box2)
    } else {
        -1
    };
    map[cur_id].left_id = node_left_id;
    map[cur_id].right_id = node_right_id;
    cur_id as i32
}

/// `disp_node()`: Graphviz text (the file-writing part of `debug_kdtree`).
fn disp_node(buf: &mut String, map: &[ColorNode; 256], parent_id: i32, node_id: i32, depth: usize) {
    let node = &map[node_id as usize];
    let fontcolor = if node.c.lab[0] > 0x7fff { 0 } else { 0xffffff };
    let lab_comp = node.split as usize;
    let pre_l = ["[  ", "][ ", " ]["][lab_comp];
    let pre_a = ["][ ", " ][", "[  "][lab_comp];
    let pre_b = [" ][", "[  ", "][ "][lab_comp];
    let post_b = ["  ]", " ]", "]"][lab_comp];
    // `%*c` with width depth*4: one space at depth 0, else depth*4 spaces.
    let ind = if depth == 0 { 1 } else { depth * 4 };
    buf.push_str(&format!(
        "{:ind$}node{} [label=\"{}{}{}{}{}{}{}\" fillcolor=\"#{:06X}\" fontcolor=\"#{:06X}\"]\n",
        "",
        node.palette_id,
        pre_l,
        node.c.lab[0],
        pre_a,
        node.c.lab[1],
        pre_b,
        node.c.lab[2],
        post_b,
        node.c.srgb & 0xffffff,
        fontcolor,
        ind = ind,
    ));
    if parent_id != -1 {
        buf.push_str(&format!(
            "{:ind$}node{} -> node{}\n",
            "",
            map[parent_id as usize].palette_id,
            node.palette_id,
            ind = ind,
        ));
    }
    if node.left_id != -1 {
        disp_node(buf, map, node_id, node.left_id, depth + 1);
    }
    if node.right_id != -1 {
        disp_node(buf, map, node_id, node.right_id, depth + 1);
    }
}

/// `vf_paletteuse.c`.
pub struct PaletteUseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    cache: Vec<Vec<CachedColor>>,
    map: [ColorNode; 256],
    palette: [u32; 256],
    transparency_index: i32,
    trans_thresh: i32,
    palette_loaded: bool,
    /// `dither` option.
    pub dither: i32,
    /// `new` option.
    pub new: bool,
    bayer_scale: i32,
    ordered_dither: [i32; 64],
    /// `diff_mode` option.
    pub diff_mode: i32,
    last_in: Option<AVFrame>,
    last_out: Option<AVFrame>,
    dot_filename: Option<String>,
    dot_text: Option<String>,
}

impl PaletteUseFilter {
    /// Parse `paletteuse` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("palette", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cache: vec![Vec::new(); CACHE_SIZE],
            map: [ColorNode::default(); 256],
            palette: [0; 256],
            transparency_index: -1,
            trans_thresh: 128,
            palette_loaded: false,
            dither: DITHERING_SIERRA2_4A,
            new: false,
            bayer_scale: 2,
            ordered_dither: [0; 64],
            diff_mode: DIFF_MODE_NONE,
            last_in: None,
            last_out: None,
            dot_filename: None,
            dot_text: None,
        });
        let positional = [
            "dither",
            "bayer_scale",
            "diff_mode",
            "new",
            "alpha_threshold",
            "debug_kdtree",
        ];
        let dither_names: &[(&str, f64)] = &[
            ("bayer", DITHERING_BAYER as f64),
            ("heckbert", DITHERING_HECKBERT as f64),
            ("floyd_steinberg", DITHERING_FLOYD_STEINBERG as f64),
            ("sierra2", DITHERING_SIERRA2 as f64),
            ("sierra2_4a", DITHERING_SIERRA2_4A as f64),
            ("sierra3", DITHERING_SIERRA3 as f64),
            ("burkes", DITHERING_BURKES as f64),
            ("atkinson", DITHERING_ATKINSON as f64),
        ];
        let diff_names: &[(&str, f64)] = &[("rectangle", DIFF_MODE_RECTANGLE as f64)];
        walk_opts(args, &positional, |key, val| {
            match key {
                "dither" => {
                    s.dither =
                        parse_int_unit_opt(val, 0.0, 8.0, DITHERING_SIERRA2_4A as f64, dither_names)?
                }
                "bayer_scale" => s.bayer_scale = parse_int_opt(val, 0.0, 5.0, 2.0)?,
                "diff_mode" => s.diff_mode = parse_int_unit_opt(val, 0.0, 1.0, 0.0, diff_names)?,
                "new" => s.new = parse_bool_opt(val)?,
                "alpha_threshold" => s.trans_thresh = parse_int_opt(val, 0.0, 255.0, 128.0)?,
                "debug_kdtree" => s.dot_filename = Some(parse_string_opt(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): per-dither setup.
        if s.dither == DITHERING_BAYER {
            let delta = 1i32 << (5 - s.bayer_scale);
            for i in 0..64 {
                s.ordered_dither[i] = (dither_value(i as i32) >> s.bayer_scale) - delta;
            }
        }
        for pad in &mut s.in_pads {
            pad.formats = Self::main_formats();
        }
        s.in_pads[1].formats = Self::palette_formats();
        Ok(s)
    }

    /// Main input formats as pix fmt ids.
    #[must_use]
    pub fn main_formats() -> Vec<i32> {
        PALETTEUSE_IN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// Palette input formats as pix fmt ids.
    #[must_use]
    pub fn palette_formats() -> Vec<i32> {
        PALETTEUSE_PALETTE_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// Output format as pix fmt ids.
    #[must_use]
    pub fn out_formats() -> Vec<i32> {
        PALETTEUSE_OUT_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// Graphviz text of the KD tree when `debug_kdtree` is set.
    #[must_use]
    pub fn dot_text(&self) -> Option<&str> {
        self.dot_text.as_deref()
    }

    /// `load_colormap()`.
    fn load_colormap(&mut self) {
        let mut color_used = [false; 256];
        if self.transparency_index >= 0 {
            self.palette.swap(self.transparency_index as usize, 255);
        }
        let n = AVPALETTE_COUNT - usize::from(self.transparency_index >= 0);
        let mut sorted = self.palette;
        av_qsort(&mut sorted[..n], &|a: &u32, b: &u32| {
            ((a & 0xffffff) as i32) - ((b & 0xffffff) as i32)
        });
        self.palette = sorted;
        let mut last_color = 0u32;
        for i in 0..AVPALETTE_COUNT {
            let c = self.palette[i];
            if i != 0 && c == last_color {
                color_used[i] = true;
                continue;
            }
            last_color = c;
            if c >> 24 < self.trans_thresh as u32 {
                color_used[i] = true;
                continue;
            }
        }
        let bx = ColorRect {
            min: [-0xffff; 3],
            max: [0xffff; 3],
        };
        let mut nb_used = 0usize;
        let mut map = self.map;
        colormap_insert(
            &mut map,
            &mut color_used,
            &mut nb_used,
            &self.palette,
            self.trans_thresh,
            &bx,
        );
        self.map = map;
        if self.dot_filename.is_some() {
            let mut buf = String::from("digraph {\n    node [style=filled fontsize=10 shape=box]\n");
            if nb_used > 0 {
                disp_node(&mut buf, &self.map, -1, 0, 0);
            }
            buf.push_str("}\n");
            self.dot_text = Some(buf);
        }
    }

    /// `load_palette()`.
    fn load_palette(&mut self, palette_frame: &AVFrame) -> Result<(), i32> {
        let p = palette_frame.plane(0);
        let p_linesize = (palette_frame.linesize[0] >> 2).max(0) as usize;
        self.transparency_index = -1;
        if self.new {
            self.palette = [0; 256];
            self.map = [ColorNode::default(); 256];
            for c in &mut self.cache {
                c.clear();
            }
        }
        let mut i = 0usize;
        for y in 0..palette_frame.height.max(0) as usize {
            for x in 0..palette_frame.width.max(0) as usize {
                let off = (y * p_linesize + x) * 4;
                if off + 4 > p.len() {
                    return Err(EINVAL);
                }
                let v = u32::from_ne_bytes([p[off], p[off + 1], p[off + 2], p[off + 3]]);
                self.palette[i] = v;
                if v >> 24 < self.trans_thresh as u32 {
                    self.transparency_index = i as i32;
                }
                i += 1;
            }
        }
        self.load_colormap();
        if !self.new {
            self.palette_loaded = true;
        }
        Ok(())
    }

    /// `color_get()`.
    fn color_get(&mut self, color: u32) -> i32 {
        let hash = (lowbias32(color) as usize) & (CACHE_SIZE - 1);
        if (color >> 24) < self.trans_thresh as u32 && self.transparency_index >= 0 {
            return self.transparency_index;
        }
        for e in &self.cache[hash] {
            if e.color == color {
                return i32::from(e.pal_entry);
            }
        }
        let clrinfo = get_color_from_srgb(color);
        let entry = colormap_nearest(&self.map, &clrinfo, self.trans_thresh);
        self.cache[hash].push(CachedColor {
            color,
            pal_entry: entry,
        });
        i32::from(entry)
    }

    /// `get_dst_color_err()`.
    fn get_dst_color_err(&mut self, c: u32, er: &mut i32, eg: &mut i32, eb: &mut i32) -> i32 {
        let dstx = self.color_get(c);
        if dstx < 0 {
            return dstx;
        }
        let dstc = self.palette[dstx as usize];
        if dstx == self.transparency_index {
            *er = 0;
            *eg = 0;
            *eb = 0;
        } else {
            let r = (c >> 16 & 0xff) as i32;
            let g = (c >> 8 & 0xff) as i32;
            let b = (c & 0xff) as i32;
            *er = r - ((dstc >> 16 & 0xff) as i32);
            *eg = g - ((dstc >> 8 & 0xff) as i32);
            *eb = b - (dstc & 0xff) as i32;
        }
        dstx
    }

    /// `set_frame()` for one dither mode.
    fn set_frame(
        &mut self,
        out: &mut AVFrame,
        input: &AVFrame,
        x_start: i32,
        y_start: i32,
        mut w: i32,
        mut h: i32,
    ) -> Result<(), i32> {
        let src_linesize = (input.linesize[0] >> 2).max(0) as usize;
        let dst_linesize = out.linesize[0].max(0) as usize;
        let raw = input.plane(0);
        let n_u32 = raw.len() / 4;
        let mut src: Vec<u32> = (0..n_u32)
            .map(|i| u32::from_ne_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]))
            .collect();
        let dst = out.plane_mut(0);
        w += x_start;
        h += y_start;
        let dither = self.dither;
        for y in y_start..h {
            for x in x_start..w {
                let mut er = 0i32;
                let mut eg = 0i32;
                let mut eb = 0i32;
                let pos = y as usize * src_linesize + x as usize;
                let dpos = y as usize * dst_linesize + x as usize;
                if dither == DITHERING_BAYER {
                    let d = self.ordered_dither[((y & 7) << 3 | (x & 7)) as usize];
                    let px = src[pos];
                    let a8 = px >> 24;
                    let r8 = px >> 16 & 0xff;
                    let g8 = px >> 8 & 0xff;
                    let b8 = px & 0xff;
                    let r = av_clip_uint8(r8 as i32 + d);
                    let g = av_clip_uint8(g8 as i32 + d);
                    let b = av_clip_uint8(b8 as i32 + d);
                    let color_new = (a8) << 24 | u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b);
                    let color = self.color_get(color_new);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                } else if dither == DITHERING_HECKBERT {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 3, 3);
                    }
                    if down {
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 3, 3);
                    }
                    if right && down {
                        src[pos + src_linesize + 1] =
                            dither_color(src[pos + src_linesize + 1], er, eg, eb, 2, 3);
                    }
                } else if dither == DITHERING_FLOYD_STEINBERG {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 7, 4);
                    }
                    if left && down {
                        src[pos + src_linesize - 1] =
                            dither_color(src[pos + src_linesize - 1], er, eg, eb, 3, 4);
                    }
                    if down {
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 5, 4);
                    }
                    if right && down {
                        src[pos + src_linesize + 1] =
                            dither_color(src[pos + src_linesize + 1], er, eg, eb, 1, 4);
                    }
                } else if dither == DITHERING_SIERRA2 {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let right2 = x < w - 2;
                    let left2 = x > x_start + 1;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 4, 4);
                    }
                    if right2 {
                        src[pos + 2] = dither_color(src[pos + 2], er, eg, eb, 3, 4);
                    }
                    if down {
                        if left2 {
                            src[pos + src_linesize - 2] =
                                dither_color(src[pos + src_linesize - 2], er, eg, eb, 1, 4);
                        }
                        if left {
                            src[pos + src_linesize - 1] =
                                dither_color(src[pos + src_linesize - 1], er, eg, eb, 2, 4);
                        }
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 3, 4);
                        if right {
                            src[pos + src_linesize + 1] =
                                dither_color(src[pos + src_linesize + 1], er, eg, eb, 2, 4);
                        }
                        if right2 {
                            src[pos + src_linesize + 2] =
                                dither_color(src[pos + src_linesize + 2], er, eg, eb, 1, 4);
                        }
                    }
                } else if dither == DITHERING_SIERRA2_4A {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 2, 2);
                    }
                    if left && down {
                        src[pos + src_linesize - 1] =
                            dither_color(src[pos + src_linesize - 1], er, eg, eb, 1, 2);
                    }
                    if down {
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 1, 2);
                    }
                } else if dither == DITHERING_SIERRA3 {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let right2 = x < w - 2;
                    let down2 = y < h - 2;
                    let left2 = x > x_start + 1;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 5, 5);
                    }
                    if right2 {
                        src[pos + 2] = dither_color(src[pos + 2], er, eg, eb, 3, 5);
                    }
                    if down {
                        if left2 {
                            src[pos + src_linesize - 2] =
                                dither_color(src[pos + src_linesize - 2], er, eg, eb, 2, 5);
                        }
                        if left {
                            src[pos + src_linesize - 1] =
                                dither_color(src[pos + src_linesize - 1], er, eg, eb, 4, 5);
                        }
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 5, 5);
                        if right {
                            src[pos + src_linesize + 1] =
                                dither_color(src[pos + src_linesize + 1], er, eg, eb, 4, 5);
                        }
                        if right2 {
                            src[pos + src_linesize + 2] =
                                dither_color(src[pos + src_linesize + 2], er, eg, eb, 2, 5);
                        }
                        if down2 {
                            if left {
                                src[pos + src_linesize * 2 - 1] =
                                    dither_color(src[pos + src_linesize * 2 - 1], er, eg, eb, 2, 5);
                            }
                            src[pos + src_linesize * 2] =
                                dither_color(src[pos + src_linesize * 2], er, eg, eb, 3, 5);
                            if right {
                                src[pos + src_linesize * 2 + 1] =
                                    dither_color(src[pos + src_linesize * 2 + 1], er, eg, eb, 2, 5);
                            }
                        }
                    }
                } else if dither == DITHERING_BURKES {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let right2 = x < w - 2;
                    let left2 = x > x_start + 1;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 8, 5);
                    }
                    if right2 {
                        src[pos + 2] = dither_color(src[pos + 2], er, eg, eb, 4, 5);
                    }
                    if down {
                        if left2 {
                            src[pos + src_linesize - 2] =
                                dither_color(src[pos + src_linesize - 2], er, eg, eb, 2, 5);
                        }
                        if left {
                            src[pos + src_linesize - 1] =
                                dither_color(src[pos + src_linesize - 1], er, eg, eb, 4, 5);
                        }
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 8, 5);
                        if right {
                            src[pos + src_linesize + 1] =
                                dither_color(src[pos + src_linesize + 1], er, eg, eb, 4, 5);
                        }
                        if right2 {
                            src[pos + src_linesize + 2] =
                                dither_color(src[pos + src_linesize + 2], er, eg, eb, 2, 5);
                        }
                    }
                } else if dither == DITHERING_ATKINSON {
                    let right = x < w - 1;
                    let down = y < h - 1;
                    let left = x > x_start;
                    let right2 = x < w - 2;
                    let down2 = y < h - 2;
                    let color = self.get_dst_color_err(src[pos], &mut er, &mut eg, &mut eb);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                    if right {
                        src[pos + 1] = dither_color(src[pos + 1], er, eg, eb, 1, 3);
                    }
                    if right2 {
                        src[pos + 2] = dither_color(src[pos + 2], er, eg, eb, 1, 3);
                    }
                    if down {
                        if left {
                            src[pos + src_linesize - 1] =
                                dither_color(src[pos + src_linesize - 1], er, eg, eb, 1, 3);
                        }
                        src[pos + src_linesize] =
                            dither_color(src[pos + src_linesize], er, eg, eb, 1, 3);
                        if right {
                            src[pos + src_linesize + 1] =
                                dither_color(src[pos + src_linesize + 1], er, eg, eb, 1, 3);
                        }
                        if down2 {
                            src[pos + src_linesize * 2] =
                                dither_color(src[pos + src_linesize * 2], er, eg, eb, 1, 3);
                        }
                    }
                } else {
                    let color = self.color_get(src[pos]);
                    if color < 0 {
                        return Err(color);
                    }
                    dst[dpos] = color as u8;
                }
            }
        }
        Ok(())
    }

    /// `set_processing_window()`: find (and copy back) the smallest changed
    /// rectangle against the previous input/output pair.
    fn set_processing_window(&self, cur_src: &AVFrame, cur_dst: &mut AVFrame) -> (i32, i32, i32, i32) {
        let mut x_start = 0i32;
        let mut y_start = 0i32;
        let mut width = cur_src.width;
        let mut height = cur_src.height;
        if self.diff_mode == DIFF_MODE_RECTANGLE {
            if let (Some(prv_src), Some(prv_dst)) = (&self.last_in, &self.last_out) {
                if prv_src.plane_exists(0) && prv_dst.plane_exists(0) {
                    let mut y_end = cur_src.height - 1;
                    let mut x_end = cur_src.width - 1;
                    let ps: Vec<u32> = prv_src
                        .plane(0)
                        .chunks(4)
                        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let cs: Vec<u32> = cur_src
                        .plane(0)
                        .chunks(4)
                        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let pd = prv_dst.plane(0).to_vec();
                    let psls = (prv_src.linesize[0] >> 2).max(0) as usize;
                    let csls = (cur_src.linesize[0] >> 2).max(0) as usize;
                    let pdl = prv_dst.linesize[0].max(0) as usize;
                    let cdl = cur_dst.linesize[0].max(0) as usize;
                    let row_len = cur_src.width.max(0) as usize;
                    let mut y = 0i32;
                    while y < y_end
                        && ps[y as usize * psls..y as usize * psls + row_len]
                            == cs[y as usize * csls..y as usize * csls + row_len]
                    {
                        let n = cur_dst.width.max(0) as usize;
                        let prev_row = pd[y as usize * pdl..y as usize * pdl + n].to_vec();
                        let dst = cur_dst.plane_mut(0);
                        dst[y as usize * cdl..y as usize * cdl + n].copy_from_slice(&prev_row);
                        y += 1;
                    }
                    y_start = y;
                    while y_end > y_start
                        && ps[y_end as usize * psls..y_end as usize * psls + row_len]
                            == cs[y_end as usize * csls..y_end as usize * csls + row_len]
                    {
                        let n = cur_dst.width.max(0) as usize;
                        let prev_row = pd[y_end as usize * pdl..y_end as usize * pdl + n].to_vec();
                        let dst = cur_dst.plane_mut(0);
                        dst[y_end as usize * cdl..y_end as usize * cdl + n].copy_from_slice(&prev_row);
                        y_end -= 1;
                    }
                    height = y_end + 1 - y_start;

                    while x_start < x_end {
                        let mut same_column = true;
                        for yy in y_start..=y_end {
                            if ps[yy as usize * psls + x_start as usize]
                                != cs[yy as usize * csls + x_start as usize]
                            {
                                same_column = false;
                                break;
                            }
                        }
                        if !same_column {
                            break;
                        }
                        x_start += 1;
                    }
                    while x_end > x_start {
                        let mut same_column = true;
                        for yy in y_start..=y_end {
                            if ps[yy as usize * psls + x_end as usize]
                                != cs[yy as usize * csls + x_end as usize]
                            {
                                same_column = false;
                                break;
                            }
                        }
                        if !same_column {
                            break;
                        }
                        x_end -= 1;
                    }
                    width = x_end + 1 - x_start;
                    if x_start != 0 {
                        for yy in y_start..=y_end {
                            let prev = pd[yy as usize * pdl..yy as usize * pdl + x_start as usize].to_vec();
                            let dst = cur_dst.plane_mut(0);
                            dst[yy as usize * cdl..yy as usize * cdl + x_start as usize]
                                .copy_from_slice(&prev);
                        }
                    }
                    if x_end != cur_src.width - 1 {
                        let copy_len = (cur_src.width - 1 - x_end).max(0) as usize;
                        for yy in y_start..=y_end {
                            let off = x_end as usize + 1;
                            let prev = pd[yy as usize * pdl + off..yy as usize * pdl + off + copy_len].to_vec();
                            let dst = cur_dst.plane_mut(0);
                            dst[yy as usize * cdl + off..yy as usize * cdl + off + copy_len]
                                .copy_from_slice(&prev);
                        }
                    }
                }
            }
        }
        (x_start, y_start, width, height)
    }

    /// `apply_palette()` on an owned main frame.
    fn apply_palette(&mut self, input: AVFrame) -> Result<AVFrame, i32> {
        let mut out = alloc_video_frame(AV_PIX_FMT_PAL8, input.width, input.height)?;
        av_frame_copy_props(&mut out, &input);

        let (x, y, w, h) = self.set_processing_window(&input, &mut out);

        self.last_in = Some(input.clone_ref());
        if let Some(li) = self.last_in.as_mut() {
            li.make_writable();
        }

        self.set_frame(&mut out, &input, x, y, w, h)?;
        // The C's `last_out` references the same buffer `set_frame` writes
        // into; this crate's `plane_mut` is copy-on-write, so the reference
        // is taken after processing to observe the same final contents.
        self.last_out = Some(out.clone_ref());
        let dst = out.plane_mut(1);
        for (i, c) in self.palette.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&c.to_ne_bytes());
        }
        Ok(out)
    }

    /// `load_apply_palette()`: main frame plus the palette frame.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if frames.len() < 2 {
            return Err(EINVAL);
        }
        let main = frames[0].clone_ref();
        let second = &frames[1];
        if second.width.max(0) * second.height.max(0) != AVPALETTE_COUNT as i32 {
            return Err(EINVAL);
        }
        if !self.palette_loaded {
            self.load_palette(second)?;
        }
        self.apply_palette(main)
    }
}

/// `dither_color()`.
fn dither_color(px: u32, er: i32, eg: i32, eb: i32, scale: i32, shift: i32) -> u32 {
    (px & 0xff00_0000)
        | u32::from(av_clip_uint8((px >> 16 & 0xff) as i32 + (er * scale) / (1 << shift))) << 16
        | u32::from(av_clip_uint8((px >> 8 & 0xff) as i32 + (eg * scale) / (1 << shift))) << 8
        | u32::from(av_clip_uint8((px & 0xff) as i32 + (eb * scale) / (1 << shift)))
}

/// `dither_value()` (bayer index shuffle).
fn dither_value(p: i32) -> i32 {
    let q = p ^ (p >> 3);
    (p & 4) >> 2 | (q & 4) >> 1 | (p & 2) << 1 | (q & 2) << 2 | (p & 1) << 4 | (q & 1) << 5
}

impl FilterInstance for PaletteUseFilter {
    fn name(&self) -> &str {
        "paletteuse"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        Self::main_formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, PALETTEUSE_IN_FORMATS) {
            return Err(EINVAL);
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Multi-input filter: driven through filter_frames().
        Ok(frame)
    }
}

impl StreamFilter for PaletteUseFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![frame])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================== latticepal
//
// Port of `vf_latticepal.c` (+ the `av_lfg` generator of
// `libavutil/lfg.c`).

/// `MAX_DENSITY`.
const MAX_DENSITY: i32 = 255;
/// `MAX_DENSITY_ALPHA`.
const MAX_DENSITY_ALPHA: i32 = 64;

const VC_SHIFT: usize = 6;
const VC_SIZE: usize = 1 << VC_SHIFT;
const VC_AREA: usize = VC_SIZE * VC_SIZE;
const VC_MASK: usize = VC_SIZE - 1;
const VC_SIGMA: f32 = 1.5;
const VC_RADIUS: i32 = 7;
const VC_KSIZE: usize = 2 * VC_RADIUS as usize + 1;

/// `enum dithering_mode` of `vf_latticepal.c`.
pub const LATTICE_DITHERING_NONE: i32 = 0;
pub const LATTICE_DITHERING_BAYER: i32 = 1;
pub const LATTICE_DITHERING_BLUE_NOISE: i32 = 2;
pub const LATTICE_DITHERING_FLOYD_STEINBERG: i32 = 3;

/// `enum refine_mode`.
pub const REFINE_NONE: i32 = 0;
pub const REFINE_FULL: i32 = 1;
pub const REFINE_RESIDUAL: i32 = 2;
pub const REFINE_BATCHED: i32 = 3;

/// `latticepal`'s accepted input formats.
pub const LATTICEPAL_IN_FORMATS: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "rgb0", "bgr0", "0rgb", "0bgr",
];
/// `latticepal`'s output format.
pub const LATTICEPAL_OUT_FORMATS: &[&str] = &["pal8"];

/// `AVLFG` (`libavutil/lfg.h`).
pub struct AVLfg {
    state: [u32; 64],
    index: u32,
}

impl AVLfg {
    /// `av_lfg_init()`: the state is filled from an MD5 chain over the seed.
    #[must_use]
    pub fn init(seed: u32) -> Self {
        let mut state = [0u32; 64];
        let mut tmp = [0u8; 16];
        let mut i = 8usize;
        while i < 64 {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let digest = av_md5_digest(&tmp);
            tmp.copy_from_slice(&digest);
            for k in 0..4 {
                state[i + k] = u32::from_le_bytes([
                    tmp[4 * k],
                    tmp[4 * k + 1],
                    tmp[4 * k + 2],
                    tmp[4 * k + 3],
                ]);
            }
            i += 4;
        }
        Self { state, index: 0 }
    }

    /// `av_lfg_get()`.
    pub fn get(&mut self) -> u32 {
        let idx = self.index & 63;
        let a = self.state[idx.wrapping_sub(24) as usize & 63]
            .wrapping_add(self.state[idx.wrapping_sub(55) as usize & 63]);
        self.state[idx as usize] = a;
        self.index = self.index.wrapping_add(1);
        a
    }
}

/// `struct PalEntry`.
#[derive(Clone, Copy, Default)]
struct PalEntry {
    /// Lattice cell position.
    pos: i32,
    /// Lattice indices of the color.
    ci: [u8; 4],
    /// Still part of the palette while reducing.
    alive: bool,
    /// Nearest live color while reducing, then palette slot.
    nn: i32,
    /// Squared RGB(A) distance to `nn`.
    d2: i32,
    /// Pixels quantizing to this color, incl. absorbed ones.
    count: i64,
}

/// `dither_8x8_73[8][8]` (classic swscale ordered dither matrix).
const DITHER_8X8_73: [[u8; 8]; 8] = [
    [0, 55, 14, 68, 3, 58, 17, 72],
    [37, 18, 50, 32, 40, 22, 54, 35],
    [9, 64, 5, 59, 13, 67, 8, 63],
    [46, 27, 41, 23, 49, 31, 44, 26],
    [2, 57, 16, 71, 1, 56, 15, 70],
    [39, 21, 52, 34, 38, 19, 51, 33],
    [11, 66, 7, 62, 10, 65, 6, 60],
    [48, 30, 43, 25, 47, 29, 42, 24],
];

/// `vc_splat()`: add/remove the Gaussian energy of a pixel on the torus.
fn vc_splat(energy: &mut [f32], kern: &[f32], pos: usize, sign: f32) {
    let px = pos & VC_MASK;
    let py = pos >> VC_SHIFT;
    for dy in -VC_RADIUS..=VC_RADIUS {
        let y = (py as i32 + dy) as usize & VC_MASK;
        let krow = (dy + VC_RADIUS) as usize * VC_KSIZE + VC_RADIUS as usize;
        let erow = y << VC_SHIFT;
        for dx in -VC_RADIUS..=VC_RADIUS {
            let k = kern[(krow as i32 + dx) as usize];
            let idx = erow + ((px as i32 + dx) as usize & VC_MASK);
            energy[idx] += sign * k;
        }
    }
}

/// `vc_extreme()`: tightest cluster (max, among set) or largest void (min,
/// among unset).
fn vc_extreme(energy: &[f32], bits: &[u8], want_set: u8, find_max: bool) -> i32 {
    let mut best = -1i32;
    let mut beste = 0f32;
    for i in 0..VC_AREA {
        if bits[i] != want_set {
            continue;
        }
        if best < 0 || (if find_max { energy[i] > beste } else { energy[i] < beste }) {
            best = i as i32;
            beste = energy[i];
        }
    }
    best
}

/// `vc_generate()`: void-and-cluster blue-noise ranking.
fn vc_generate(rank: &mut [u16], bits: &mut [u8], energy: &mut [f32], e1: &mut [f32], kern: &[f32], lfg: &mut AVLfg) {
    let n1 = VC_AREA / 10;
    let mut b1 = [0u8; VC_AREA];
    bits.fill(0);
    energy.fill(0.0);

    let mut placed = 0usize;
    while placed < n1 {
        let pos = (lfg.get() as usize) & (VC_AREA - 1);
        if bits[pos] == 0 {
            bits[pos] = 1;
            vc_splat(energy, kern, pos, 1.0);
            placed += 1;
        }
    }

    for _ in 0..VC_AREA * 8 {
        let pos = vc_extreme(energy, bits, 1, true);
        bits[pos as usize] = 0;
        vc_splat(energy, kern, pos as usize, -1.0);
        let vp = vc_extreme(energy, bits, 0, false);
        bits[vp as usize] = 1;
        vc_splat(energy, kern, vp as usize, 1.0);
        if vp == pos {
            break;
        }
    }

    b1.copy_from_slice(bits);
    e1.copy_from_slice(energy);
    for r in (0..n1).rev() {
        let pos = vc_extreme(e1, &b1, 1, true);
        b1[pos as usize] = 0;
        vc_splat(e1, kern, pos as usize, -1.0);
        rank[pos as usize] = r as u16;
    }

    for r in n1..VC_AREA {
        let pos = vc_extreme(energy, bits, 0, false);
        bits[pos as usize] = 1;
        vc_splat(energy, kern, pos as usize, 1.0);
        rank[pos as usize] = r as u16;
    }
}

/// `struct HeapEnt`.
#[derive(Clone, Copy, Default)]
struct HeapEnt {
    imp: i64,
    idx: i32,
}

/// `heap_push()`.
fn heap_push(heap: &mut Vec<HeapEnt>, imp: i64, idx: i32) {
    let mut i = heap.len();
    heap.push(HeapEnt { imp, idx });
    while i > 0 && heap[(i - 1) / 2].imp > imp {
        heap[i] = heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    heap[i] = HeapEnt { imp, idx };
}

/// `heap_pop()`.
fn heap_pop(heap: &mut Vec<HeapEnt>) -> HeapEnt {
    let top = heap[0];
    let last = heap.pop().unwrap();
    let nb = heap.len();
    let mut i = 0usize;
    loop {
        let mut c = 2 * i + 1;
        if c >= nb {
            break;
        }
        if c + 1 < nb && heap[c + 1].imp < heap[c].imp {
            c += 1;
        }
        if heap[c].imp >= last.imp {
            break;
        }
        heap[i] = heap[c];
        i = c;
    }
    if nb > 0 {
        heap[i] = last;
    }
    top
}

/// `nearest_alive()`: nearest live color of the used list, excluding `self`.
fn nearest_alive(
    list: &[PalEntry],
    alive_arr: &[i32],
    nb_alive: usize,
    cell: &[i32],
    idx2val: &[u8],
    dim: i32,
    min_gap: i32,
    nc: i32,
    ci: &[u8; 4],
    self_idx: i32,
    out_d2: &mut i32,
) -> i32 {
    let i0 = i32::from(ci[0]);
    let i1 = i32::from(ci[1]);
    let i2 = i32::from(ci[2]);
    let i3 = i32::from(ci[3]);
    let v0 = i32::from(idx2val[ci[0] as usize]);
    let v1 = i32::from(idx2val[ci[1] as usize]);
    let v2 = i32::from(idx2val[ci[2] as usize]);
    let v3 = i32::from(idx2val[ci[3] as usize]);
    let mut best = -1i32;
    let mut bestd = i32::MAX;

    if nb_alive > 0 && nb_alive <= 1024 {
        for k in 0..nb_alive {
            let j = alive_arr[k];
            if j == self_idx {
                continue;
            }
            let o = &list[j as usize];
            let mut d2;
            let mut dv = i32::from(idx2val[o.ci[0] as usize]) - v0;
            d2 = dv * dv;
            dv = i32::from(idx2val[o.ci[1] as usize]) - v1;
            d2 += dv * dv;
            dv = i32::from(idx2val[o.ci[2] as usize]) - v2;
            d2 += dv * dv;
            dv = i32::from(idx2val[o.ci[3] as usize]) - v3;
            d2 += dv * dv;
            if d2 < bestd {
                bestd = d2;
                best = j;
            }
        }
        *out_d2 = if best >= 0 { bestd } else { 0 };
        return best;
    }

    macro_rules! check3 {
        ($a:expr, $b:expr, $c:expr) => {{
            let a = $a as i32;
            let b = $b as i32;
            let c = $c as i32;
            let e = cell[((a * dim + b) * dim + c) as usize];
            if e > 0 && e - 1 != self_idx && list[(e - 1) as usize].alive {
                let dr = i32::from(idx2val[a as usize]) - v0;
                let dg = i32::from(idx2val[b as usize]) - v1;
                let db = i32::from(idx2val[c as usize]) - v2;
                let d2 = dr * dr + dg * dg + db * db;
                if d2 < bestd {
                    bestd = d2;
                    best = e - 1;
                }
            }
        }};
    }
    macro_rules! check4 {
        ($a:expr, $b:expr, $c:expr, $l:expr) => {{
            let a = $a as i32;
            let b = $b as i32;
            let c = $c as i32;
            let l = $l as i32;
            let e = cell[(((a * dim + b) * dim + c) * dim + l) as usize];
            if e > 0 && e - 1 != self_idx && list[(e - 1) as usize].alive {
                let dr = i32::from(idx2val[a as usize]) - v0;
                let dg = i32::from(idx2val[b as usize]) - v1;
                let db = i32::from(idx2val[c as usize]) - v2;
                let da = i32::from(idx2val[l as usize]) - v3;
                let d2 = dr * dr + dg * dg + db * db + da * da;
                if d2 < bestd {
                    bestd = d2;
                    best = e - 1;
                }
            }
        }};
    }

    for r in 1..dim {
        if best >= 0 && i64::from(r) * i64::from(min_gap) * i64::from(r) * i64::from(min_gap) > i64::from(bestd) {
            break;
        }
        for a in (i0 - r).max(0)..=(i0 + r).min(dim - 1) {
            let da = (a - i0).abs();
            for b in (i1 - r).max(0)..=(i1 + r).min(dim - 1) {
                let dab = da.max((b - i1).abs());
                if nc == 3 {
                    if dab == r {
                        for c in (i2 - r).max(0)..=(i2 + r).min(dim - 1) {
                            if (a + b + c) & 1 == 0 {
                                check3!(a, b, c);
                            }
                        }
                    } else {
                        if i2 - r >= 0 && (a + b + i2 - r) & 1 == 0 {
                            check3!(a, b, i2 - r);
                        }
                        if i2 + r < dim && (a + b + i2 + r) & 1 == 0 {
                            check3!(a, b, i2 + r);
                        }
                    }
                } else {
                    for c in (i2 - r).max(0)..=(i2 + r).min(dim - 1) {
                        if dab.max((c - i2).abs()) == r {
                            for l in (i3 - r).max(0)..=(i3 + r).min(dim - 1) {
                                if (a + b + c + l) & 1 == 0 {
                                    check4!(a, b, c, l);
                                }
                            }
                        } else {
                            if i3 - r >= 0 && (a + b + c + i3 - r) & 1 == 0 {
                                check4!(a, b, c, i3 - r);
                            }
                            if i3 + r < dim && (a + b + c + i3 + r) & 1 == 0 {
                                check4!(a, b, c, i3 + r);
                            }
                        }
                    }
                }
            }
        }
    }

    *out_d2 = if best >= 0 { bestd } else { 0 };
    best
}

/// `vf_latticepal.c`.
pub struct LatticePalFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `density` option.
    pub density: i32,
    /// `max_colors` option.
    pub max_colors: i32,
    /// `alpha` option.
    pub alpha: bool,
    /// `refine` option.
    pub refine: i32,
    /// `dither` option.
    pub dither: i32,

    ro: i32,
    go: i32,
    bo: i32,
    ao: i32,
    nc: i32,
    pixstep: i32,
    scale: f32,
    idx2val: [u8; 256],
    ordered_dither: [[i32; 64]; 4],
    blue_dither: [Vec<i32>; 4],
    err: [Vec<i32>; 2],

    dim: i32,
    min_gap: i32,
    cell: Vec<i32>,
    pixpos: Vec<u32>,
    list: Vec<PalEntry>,
    nb_used: i32,
    alive_arr: Vec<i32>,
    alive_pos: Vec<i32>,
    nb_alive: i32,
    alive_alloc: usize,
    prev_pal: [u32; 256],
    touched: Vec<i32>,
    nb_touched: usize,
    /// C `av_log` lines emitted so far (without the context prefix).
    pub logs: Vec<String>,
}

impl LatticePalFilter {
    /// Parse `latticepal` arguments.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            density: 20,
            max_colors: 256,
            alpha: false,
            refine: REFINE_NONE,
            dither: LATTICE_DITHERING_FLOYD_STEINBERG,
            ro: 0,
            go: 0,
            bo: 0,
            ao: -1,
            nc: 3,
            pixstep: 0,
            scale: 0.0,
            idx2val: [0; 256],
            ordered_dither: [[0; 64]; 4],
            blue_dither: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            err: [Vec::new(), Vec::new()],
            dim: 0,
            min_gap: 0,
            cell: Vec::new(),
            pixpos: Vec::new(),
            list: Vec::new(),
            nb_used: 0,
            alive_arr: Vec::new(),
            alive_pos: Vec::new(),
            nb_alive: 0,
            alive_alloc: 0,
            prev_pal: [0; 256],
            touched: Vec::new(),
            nb_touched: 0,
            logs: Vec::new(),
        });
        let positional = ["density", "max_colors", "alpha", "refine", "dither"];
        let refine_names: &[(&str, f64)] = &[
            ("none", REFINE_NONE as f64),
            ("full", REFINE_FULL as f64),
            ("residual", REFINE_RESIDUAL as f64),
            ("batched", REFINE_BATCHED as f64),
        ];
        let dither_names: &[(&str, f64)] = &[
            ("none", LATTICE_DITHERING_NONE as f64),
            ("bayer", LATTICE_DITHERING_BAYER as f64),
            ("blue_noise", LATTICE_DITHERING_BLUE_NOISE as f64),
            ("floyd_steinberg", LATTICE_DITHERING_FLOYD_STEINBERG as f64),
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "density" => s.density = parse_int_opt(val, 1.0, MAX_DENSITY as f64, 20.0)?,
                "max_colors" => s.max_colors = parse_int_opt(val, 2.0, 256.0, 256.0)?,
                "alpha" => s.alpha = parse_bool_opt(val)?,
                "refine" => s.refine = parse_int_unit_opt(val, 0.0, 3.0, 0.0, refine_names)?,
                "dither" => {
                    s.dither = parse_int_unit_opt(
                        val,
                        0.0,
                        3.0,
                        LATTICE_DITHERING_FLOYD_STEINBERG as f64,
                        dither_names,
                    )?
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let fmts: Vec<i32> = LATTICEPAL_IN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect();
        for pad in &mut s.in_pads {
            pad.formats.clone_from(&fmts);
        }
        Ok(s)
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, LATTICEPAL_IN_FORMATS) {
            return Err(EINVAL);
        }
        let n = self.density;
        self.pixstep = desc.comp[0].step;
        self.ro = desc.comp[0].offset;
        self.go = desc.comp[1].offset;
        self.bo = desc.comp[2].offset;
        self.ao = if desc.nb_components == 4
            && desc.flags & rustmpeg_util::AV_PIX_FMT_FLAG_ALPHA != 0
        {
            desc.comp[3].offset
        } else {
            -1
        };
        self.nc = if self.alpha { 4 } else { 3 };

        if self.alpha && n > MAX_DENSITY_ALPHA {
            self.logs.push(format!(
                "density is limited to {} when the alpha channel is quantized",
                MAX_DENSITY_ALPHA
            ));
            return Err(EINVAL);
        }

        self.scale = n as f32 / 255.0;
        for i in 0..=n as usize {
            self.idx2val[i] = lrintf(i as f32 * 255.0 / n as f32) as u8;
        }
        self.prev_pal = [0xFF00_0000; 256];
        self.dim = n + 1;
        self.min_gap = 255;
        for i in 1..=n as usize {
            self.min_gap = self.min_gap.min(i32::from(self.idx2val[i]) - i32::from(self.idx2val[i - 1]));
        }
        let cells = if self.nc == 4 {
            (self.dim as usize).pow(4)
        } else {
            (self.dim as usize).pow(3)
        };
        self.cell = vec![0; cells];
        self.pixpos = vec![0; link.w.max(0) as usize * link.h.max(0) as usize];

        if self.dither == LATTICE_DITHERING_BAYER {
            let amp = 2.0f32 * 255.0 / n as f32;
            for y in 0..8usize {
                for x in 0..8usize {
                    let i = y << 3 | x;
                    self.ordered_dither[0][i] = lrintf(
                        ((f32::from(DITHER_8X8_73[y][x]) + 0.5) / 64.0 - 0.5) * amp,
                    );
                    self.ordered_dither[1][i] = lrintf(
                        ((f32::from(DITHER_8X8_73[y][(x + 1) & 7]) + 0.5) / 64.0 - 0.5) * amp,
                    );
                    self.ordered_dither[2][i] = lrintf(
                        ((f32::from(DITHER_8X8_73[y ^ 7][x]) + 0.5) / 64.0 - 0.5) * amp,
                    );
                    self.ordered_dither[3][i] = lrintf(
                        ((f32::from(DITHER_8X8_73[y ^ 7][(x + 1) & 7]) + 0.5) / 64.0 - 0.5)
                            * amp,
                    );
                }
            }
        } else if self.dither == LATTICE_DITHERING_BLUE_NOISE {
            let step = 255.0f32 / n as f32;
            let mut kern = [0f32; VC_KSIZE * VC_KSIZE];
            for dy in -VC_RADIUS..=VC_RADIUS {
                for dx in -VC_RADIUS..=VC_RADIUS {
                    kern[((dy + VC_RADIUS) as usize) * VC_KSIZE + (dx + VC_RADIUS) as usize] =
                        (-((dx * dx + dy * dy) as f32) / (2.0 * VC_SIGMA * VC_SIGMA)).exp();
                }
            }
            let mut bits = [0u8; VC_AREA];
            let mut energy = [0f32; VC_AREA];
            let mut e1 = [0f32; VC_AREA];
            let mut ranks = [[0u16; VC_AREA]; 4];
            for p in 0..self.nc as usize {
                let mut lfg = AVLfg::init(0xB1DE + p as u32);
                vc_generate(
                    &mut ranks[p],
                    &mut bits,
                    &mut energy,
                    &mut e1,
                    &kern,
                    &mut lfg,
                );
            }
            if self.blue_dither[0].is_empty() {
                for p in 0..4 {
                    self.blue_dither[p] = vec![0; VC_AREA];
                }
            }
            for i in 0..VC_AREA {
                let a = (f32::from(ranks[0][i]) + 0.5) / VC_AREA as f32;
                let b = (f32::from(ranks[1][i]) + 0.5) / VC_AREA as f32;
                let c = (f32::from(ranks[2][i]) + 0.5) / VC_AREA as f32;
                self.blue_dither[0][i] = lrintf(step * (a + b - 1.0));
                self.blue_dither[1][i] = lrintf(step * (a - b));
                if self.nc == 4 {
                    let dd = (f32::from(ranks[3][i]) + 0.5) / VC_AREA as f32;
                    self.blue_dither[2][i] = lrintf(step * (c + dd - 1.0));
                    self.blue_dither[3][i] = lrintf(step * (c - dd));
                } else {
                    self.blue_dither[2][i] = lrintf(step * (2.0 * c - 1.0));
                }
            }
        }
        if self.dither == LATTICE_DITHERING_FLOYD_STEINBERG || self.refine != REFINE_NONE {
            for i in 0..2 {
                self.err[i] = vec![0; (link.w.max(0) as usize + 2) * self.nc as usize];
            }
        }
        Ok(())
    }

    /// `quant_dn()`: nearest lattice point (round, fix parity).
    fn quant_dn(&self, input: &[i32; 4], f: &mut [i32; 4]) {
        let n = self.density;
        let nc = self.nc as usize;
        let mut sum = 0i32;
        let mut d = [0f32; 4];
        for i in 0..nc {
            let u = (input[i] as f32 * self.scale).clamp(0.0, n as f32);
            f[i] = lrintf(u);
            d[i] = u - f[i] as f32;
            sum += f[i];
        }
        if sum & 1 != 0 {
            let mut k = 0usize;
            for i in 1..nc {
                if d[i].abs() > d[k].abs() {
                    k = i;
                }
            }
            let mut dir = if d[k] >= 0.0 { 1 } else { -1 };
            if f[k] + dir < 0 || f[k] + dir > n {
                dir = -dir;
            }
            f[k] += dir;
        }
    }

    /// `color_inc()`: register a used lattice color and count one pixel.
    fn color_inc(&mut self, f: &[i32; 4]) -> i32 {
        let mut pos = f[0];
        for i in 1..self.nc as usize {
            pos = pos * self.dim + f[i];
        }
        let mut idx = self.cell[pos as usize];
        if idx == 0 {
            // The C reuses `s->list[s->nb_used]` (the array persists across
            // frames); only the fields assigned below are overwritten, so
            // `nn`/`d2` keep their previous values.
            let i = self.nb_used as usize;
            let old = self.list.get(i).copied().unwrap_or_default();
            let e = PalEntry {
                pos,
                ci: [
                    f[0] as u8,
                    f[1] as u8,
                    f[2] as u8,
                    if self.nc == 4 { f[3] as u8 } else { 0 },
                ],
                alive: true,
                nn: old.nn,
                d2: old.d2,
                count: 0,
            };
            if i < self.list.len() {
                self.list[i] = e;
            } else {
                self.list.push(e);
            }
            self.nb_used += 1;
            idx = self.nb_used;
            self.cell[pos as usize] = idx;
        }
        self.list[(idx - 1) as usize].count += 1;
        pos
    }

    /// `nn_search()`.
    fn nn_search(&mut self, i: usize) {
        let mut d2 = 0i32;
        let ci = self.list[i].ci;
        let best = nearest_alive(
            &self.list,
            &self.alive_arr,
            self.nb_alive as usize,
            &self.cell,
            &self.idx2val,
            self.dim,
            self.min_gap,
            self.nc,
            &ci,
            i as i32,
            &mut d2,
        );
        self.list[i].nn = best;
        self.list[i].d2 = d2;
    }

    /// `reduce_colors()`: greedily drop the least-impact color.
    fn reduce_colors(&mut self, target: i32) -> Result<(), i32> {
        let mut heap: Vec<HeapEnt> = Vec::with_capacity(self.nb_used as usize + 64);
        if self.alive_alloc < self.nb_used as usize {
            self.alive_arr = vec![0; self.nb_used as usize];
            self.alive_pos = vec![0; self.nb_used as usize];
            self.alive_alloc = self.nb_used as usize;
        }
        self.nb_alive = 0;
        for i in 0..self.nb_used as usize {
            if !self.list[i].alive {
                continue;
            }
            self.alive_pos[i] = self.nb_alive;
            self.alive_arr[self.nb_alive as usize] = i as i32;
            self.nb_alive += 1;
        }
        let mut alive = self.nb_alive;

        for k in 0..self.nb_alive as usize {
            let i = self.alive_arr[k] as usize;
            self.nn_search(i);
            heap_push(&mut heap, self.list[i].count * i64::from(self.list[i].d2), i as i32);
        }

        while alive > target {
            let top = heap_pop(&mut heap);
            let i = top.idx as usize;
            if !self.list[i].alive {
                continue;
            }
            if !self.list[self.list[i].nn as usize].alive {
                self.nn_search(i);
            }
            let imp = self.list[i].count * i64::from(self.list[i].d2);
            if imp != top.imp {
                heap_push(&mut heap, imp, i as i32);
                continue;
            }
            self.list[i].alive = false;
            let nn = self.list[i].nn as usize;
            let cnt = self.list[i].count;
            self.list[nn].count += cnt;
            alive -= 1;
            let pos_i = self.alive_pos[i];
            self.nb_alive -= 1;
            let last = self.alive_arr[self.nb_alive as usize];
            self.alive_arr[pos_i as usize] = last;
            self.alive_pos[last as usize] = pos_i;
        }
        Ok(())
    }

    /// `s->touched[s->nb_touched++] = pos` on the persistent array.
    fn touch_cell(&mut self, pos: i32) {
        if (self.nb_touched as usize) < self.touched.len() {
            self.touched[self.nb_touched] = pos;
        } else {
            self.touched.push(pos);
        }
        self.nb_touched += 1;
    }

    /// `entry_color()`: AARRGGBB palette value of a used color.
    fn entry_color(&self, e: &PalEntry) -> u32 {
        let a = if self.nc == 4 {
            u32::from(self.idx2val[e.ci[3] as usize]) << 24
        } else {
            0xFF00_0000
        };
        a | u32::from(self.idx2val[e.ci[0] as usize]) << 16
            | u32::from(self.idx2val[e.ci[1] as usize]) << 8
            | u32::from(self.idx2val[e.ci[2] as usize])
    }

    /// `refine_full()`: rediffuse the whole frame against the final palette.
    fn refine_full(&mut self, out: &mut AVFrame, input: &AVFrame) -> Result<(), i32> {
        let w = input.width.max(0) as usize;
        let h = input.height.max(0) as usize;
        let nc = self.nc as usize;
        let in_ls = input.linesize[0].max(0) as usize;
        let out_ls = out.linesize[0].max(0) as usize;
        let pal: Vec<u32> = {
            let p = out.plane(1);
            (0..AVPALETTE_COUNT)
                .map(|i| u32::from_ne_bytes([p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]]))
                .collect()
        };
        let pixstep = self.pixstep as usize;
        let (ro, go, bo, ao) = (self.ro, self.go, self.bo, self.ao);
        let mut err0 = std::mem::take(&mut self.err[0]);
        let mut err1 = std::mem::take(&mut self.err[1]);
        for i in 0..2 {
            for v in &mut [&mut err0, &mut err1][i][..(w + 2) * nc] {
                *v = 0;
            }
        }
        let dst_plane = out.plane_mut(0);
        for y in 0..h {
            let src = input.plane(0);
            let src_row = y * in_ls;
            let dir: i32 = if y & 1 != 0 { -1 } else { 1 };
            let x0: i32 = if dir > 0 { 0 } else { w as i32 - 1 };
            let (err_cur, err_next) = if y & 1 == 0 {
                (&mut err0, &mut err1)
            } else {
                (&mut err1, &mut err0)
            };
            for v in &mut err_next[..(w + 2) * nc] {
                *v = 0;
            }
            let mut px = [0i32; 4];
            let mut f = [0i32; 4];
            px[3] = 255;
            for k in 0..w {
                let x = (x0 + k as i32 * dir) as usize;
                let c: u32;
                px[0] = av_clip_uint8(i32::from(src[src_row + x * pixstep + ro as usize]) + ((err_cur[nc + x * nc] + 8) >> 4)) as i32;
                px[1] = av_clip_uint8(i32::from(src[src_row + x * pixstep + go as usize]) + ((err_cur[nc + x * nc + 1] + 8) >> 4)) as i32;
                px[2] = av_clip_uint8(i32::from(src[src_row + x * pixstep + bo as usize]) + ((err_cur[nc + x * nc + 2] + 8) >> 4)) as i32;
                if nc == 4 {
                    let av = if ao >= 0 { i32::from(src[src_row + x * pixstep + ao as usize]) } else { 255 };
                    px[3] = av_clip_uint8(av + ((err_cur[nc + x * nc + 3] + 8) >> 4)) as i32;
                }
                self.quant_dn(&px, &mut f);
                let mut pos = f[0];
                for i in 1..nc {
                    pos = pos * self.dim + f[i];
                }
                let mut slot1 = self.cell[pos as usize];
                if slot1 == 0 {
                    let mut bd = i32::MAX;
                    for kk in 0..self.nb_alive as usize {
                        let o = &self.list[self.alive_arr[kk] as usize];
                        let mut d2;
                        let mut dv = i32::from(self.idx2val[o.ci[0] as usize]) - i32::from(self.idx2val[f[0] as usize]);
                        d2 = dv * dv;
                        dv = i32::from(self.idx2val[o.ci[1] as usize]) - i32::from(self.idx2val[f[1] as usize]);
                        d2 += dv * dv;
                        dv = i32::from(self.idx2val[o.ci[2] as usize]) - i32::from(self.idx2val[f[2] as usize]);
                        d2 += dv * dv;
                        if nc == 4 {
                            dv = i32::from(self.idx2val[o.ci[3] as usize]) - i32::from(self.idx2val[f[3] as usize]);
                            d2 += dv * dv;
                        }
                        if d2 < bd {
                            bd = d2;
                            slot1 = o.nn + 1;
                        }
                    }
                    self.touch_cell(pos);
                    self.cell[pos as usize] = slot1;
                }
                dst_plane[y * out_ls + x] = (slot1 - 1) as u8;

                c = pal[(slot1 - 1) as usize];
                for i in 0..nc {
                    const SH: [u32; 4] = [16, 8, 0, 24];
                    let qerr = px[i] - ((c >> SH[i] & 0xff) as i32);
                    err_cur[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr * 7;
                    err_next[(nc as i32 + (x as i32 - dir) * nc as i32) as usize + i] += qerr * 3;
                    err_next[nc + x * nc + i] += qerr * 5;
                    err_next[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr;
                }
            }
        }
        self.err[0] = err0;
        self.err[1] = err1;
        Ok(())
    }

    /// `refine_residual()`: rediffuse only the error of the dropped colors.
    fn refine_residual(&mut self, out: &mut AVFrame, _input: &AVFrame) -> Result<(), i32> {
        let w = out.width.max(0) as usize;
        let h = out.height.max(0) as usize;
        let nc = self.nc as usize;
        let out_ls = out.linesize[0].max(0) as usize;
        let pal: Vec<u32> = {
            let p = out.plane(1);
            (0..AVPALETTE_COUNT)
                .map(|i| u32::from_ne_bytes([p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]]))
                .collect()
        };
        let mut err0 = std::mem::take(&mut self.err[0]);
        let mut err1 = std::mem::take(&mut self.err[1]);
        for v in &mut err0[..(w + 2) * nc] {
            *v = 0;
        }
        for v in &mut err1[..(w + 2) * nc] {
            *v = 0;
        }
        let dst_plane = out.plane_mut(0);
        for y in 0..h {
            let ppos_row = y * w;
            let dir: i32 = if y & 1 != 0 { -1 } else { 1 };
            let x0: i32 = if dir > 0 { 0 } else { w as i32 - 1 };
            let (err_cur, err_next) = if y & 1 == 0 {
                (&mut err0, &mut err1)
            } else {
                (&mut err1, &mut err0)
            };
            for v in &mut err_next[..(w + 2) * nc] {
                *v = 0;
            }
            let mut px = [0i32; 4];
            let mut f = [0i32; 4];
            px[3] = 255;
            for k in 0..w {
                let x = (x0 + k as i32 * dir) as usize;
                let e1_idx = self.cell[self.pixpos[ppos_row + x] as usize] - 1;
                let e1 = self.list[e1_idx as usize];
                let has_err = err_cur[nc + x * nc] | err_cur[nc + x * nc + 1] | err_cur[nc + x * nc + 2]
                    | if nc == 4 { err_cur[nc + x * nc + 3] } else { 0 };
                if e1.alive && has_err == 0 {
                    dst_plane[y * out_ls + x] = e1.nn as u8;
                    continue;
                }
                for i in 0..nc {
                    px[i] = av_clip_uint8(
                        i32::from(self.idx2val[e1.ci[i] as usize]) + ((err_cur[nc + x * nc + i] + 8) >> 4),
                    ) as i32;
                }
                self.quant_dn(&px, &mut f);
                let mut pos = f[0];
                for i in 1..nc {
                    pos = pos * self.dim + f[i];
                }
                let v = self.cell[pos as usize];
                let slot;
                if v > 0 {
                    slot = self.list[(v - 1) as usize].nn;
                } else if v < 0 {
                    slot = -v - 1;
                } else {
                    let mut bd = i32::MAX;
                    let mut best = 0i32;
                    for j in 0..self.nb_alive as usize {
                        let o = &self.list[self.alive_arr[j] as usize];
                        let mut d2;
                        let mut dv = i32::from(self.idx2val[o.ci[0] as usize]) - i32::from(self.idx2val[f[0] as usize]);
                        d2 = dv * dv;
                        dv = i32::from(self.idx2val[o.ci[1] as usize]) - i32::from(self.idx2val[f[1] as usize]);
                        d2 += dv * dv;
                        dv = i32::from(self.idx2val[o.ci[2] as usize]) - i32::from(self.idx2val[f[2] as usize]);
                        d2 += dv * dv;
                        if nc == 4 {
                            dv = i32::from(self.idx2val[o.ci[3] as usize]) - i32::from(self.idx2val[f[3] as usize]);
                            d2 += dv * dv;
                        }
                        if d2 < bd {
                            bd = d2;
                            best = o.nn;
                        }
                    }
                    slot = best;
                    self.touch_cell(pos);
                    self.cell[pos as usize] = -(slot + 1);
                }
                dst_plane[y * out_ls + x] = slot as u8;
                let c = pal[slot as usize];
                for i in 0..nc {
                    const SH: [u32; 4] = [16, 8, 0, 24];
                    let qerr = px[i] - ((c >> SH[i] & 0xff) as i32);
                    err_cur[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr * 7;
                    err_next[(nc as i32 + (x as i32 - dir) * nc as i32) as usize + i] += qerr * 3;
                    err_next[nc + x * nc + i] += qerr * 5;
                    err_next[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr;
                }
            }
        }
        self.err[0] = err0;
        self.err[1] = err1;
        Ok(())
    }

    /// `batch_assign()`: rediffuse against the live colors, recounting use.
    fn batch_assign(&mut self, input: &AVFrame) -> Result<(), i32> {
        let w = input.width.max(0) as usize;
        let h = input.height.max(0) as usize;
        let in_ls = input.linesize[0].max(0) as usize;
        let nc = self.nc as usize;
        let pixstep = self.pixstep as usize;
        let (ro, go, bo, ao) = (self.ro, self.go, self.bo, self.ao);
        for k in 0..self.nb_alive as usize {
            let idx = self.alive_arr[k] as usize;
            self.list[idx].count = 0;
        }
        let mut err0 = std::mem::take(&mut self.err[0]);
        let mut err1 = std::mem::take(&mut self.err[1]);
        for v in &mut err0[..(w + 2) * nc] {
            *v = 0;
        }
        for v in &mut err1[..(w + 2) * nc] {
            *v = 0;
        }
        let src_plane = input.plane(0).to_vec();
        for y in 0..h {
            let src_row = y * in_ls;
            let dir: i32 = if y & 1 != 0 { -1 } else { 1 };
            let x0: i32 = if dir > 0 { 0 } else { w as i32 - 1 };
            let (err_cur, err_next) = if y & 1 == 0 {
                (&mut err0, &mut err1)
            } else {
                (&mut err1, &mut err0)
            };
            for v in &mut err_next[..(w + 2) * nc] {
                *v = 0;
            }
            let mut px = [0i32; 4];
            let mut f = [0i32; 4];
            px[3] = 255;
            for k in 0..w {
                let x = (x0 + k as i32 * dir) as usize;
                px[0] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + ro as usize]) + ((err_cur[nc + x * nc] + 8) >> 4)) as i32;
                px[1] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + go as usize]) + ((err_cur[nc + x * nc + 1] + 8) >> 4)) as i32;
                px[2] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + bo as usize]) + ((err_cur[nc + x * nc + 2] + 8) >> 4)) as i32;
                if nc == 4 {
                    let av = if ao >= 0 { i32::from(src_plane[src_row + x * pixstep + ao as usize]) } else { 255 };
                    px[3] = av_clip_uint8(av + ((err_cur[nc + x * nc + 3] + 8) >> 4)) as i32;
                }
                self.quant_dn(&px, &mut f);
                let mut pos = f[0];
                for i in 1..nc {
                    pos = pos * self.dim + f[i];
                }
                let v = self.cell[pos as usize];
                let j;
                if v > 0 && self.list[(v - 1) as usize].alive {
                    j = v - 1;
                } else if v < 0 && self.list[(-v - 1) as usize].alive {
                    j = -v - 1;
                } else {
                    let fci = [f[0] as u8, f[1] as u8, f[2] as u8, if nc == 4 { f[3] as u8 } else { 0 }];
                    let mut d2 = 0i32;
                    let best = nearest_alive(
                        &self.list,
                        &self.alive_arr,
                        self.nb_alive as usize,
                        &self.cell,
                        &self.idx2val,
                        self.dim,
                        self.min_gap,
                        self.nc,
                        &fci,
                        -1,
                        &mut d2,
                    );
                    j = best;
                    if v == 0 {
                        self.touch_cell(pos);
                    }
                    self.cell[pos as usize] = -(j + 1);
                }
                self.list[j as usize].count += 1;
                self.pixpos[y * w + x] = j as u32;

                let o = self.list[j as usize];
                for i in 0..nc {
                    let qerr = px[i] - i32::from(self.idx2val[o.ci[i] as usize]);
                    err_cur[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr * 7;
                    err_next[(nc as i32 + (x as i32 - dir) * nc as i32) as usize + i] += qerr * 3;
                    err_next[nc + x * nc + i] += qerr * 5;
                    err_next[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr;
                }
            }
        }
        self.err[0] = err0;
        self.err[1] = err1;
        Ok(())
    }

    /// `reduce_batched()`: drop half the excess, rediffuse, recount, repeat.
    fn reduce_batched(&mut self, input: &AVFrame) -> Result<(), i32> {
        let mut alive = self.nb_used;
        while alive > self.max_colors {
            let excess = alive - self.max_colors;
            let target = self.max_colors + excess / 2;
            self.reduce_colors(target)?;
            alive = target;
            self.batch_assign(input)?;
            let mut k = 0usize;
            while k < self.nb_alive as usize {
                let i = self.alive_arr[k];
                if self.list[i as usize].count == 0 {
                    self.list[i as usize].alive = false;
                    self.nb_alive -= 1;
                    let last = self.alive_arr[self.nb_alive as usize];
                    self.alive_arr[k] = last;
                    self.alive_pos[last as usize] = k as i32;
                    alive -= 1;
                } else {
                    k += 1;
                }
            }
        }
        Ok(())
    }

    /// `filter_frame()`: quantize one frame to a lattice palette.
    pub fn filter(&mut self, input: AVFrame) -> Result<AVFrame, i32> {
        let w = input.width.max(0) as usize;
        let h = input.height.max(0) as usize;
        let in_ls = input.linesize[0].max(0) as usize;
        let nc = self.nc as usize;
        let pixstep = self.pixstep as usize;
        let (ro, go, bo, ao) = (self.ro, self.go, self.bo, self.ao);
        let src_plane = input.plane(0).to_vec();
        let mut out = alloc_video_frame(AV_PIX_FMT_PAL8, input.width, input.height)?;
        av_frame_copy_props(&mut out, &input);

        self.nb_used = 0;
        self.nb_alive = 0;
        let uses_err = self.dither == LATTICE_DITHERING_FLOYD_STEINBERG || self.refine != REFINE_NONE;
        let mut err0 = if uses_err { std::mem::take(&mut self.err[0]) } else { Vec::new() };
        let mut err1 = if uses_err { std::mem::take(&mut self.err[1]) } else { Vec::new() };
        if self.dither == LATTICE_DITHERING_FLOYD_STEINBERG {
            for v in &mut err0[..(w + 2) * nc] {
                *v = 0;
            }
            for v in &mut err1[..(w + 2) * nc] {
                *v = 0;
            }
        }

        // First pass: quantize, collect used colors and pixel counts.
        // (err0/err1 are only borrowed here; they are put back below.)
        for y in 0..h {
            let src_row = y * in_ls;
            let mut px = [0i32; 4];
            let mut f = [0i32; 4];
            px[3] = 255;
            if self.dither == LATTICE_DITHERING_FLOYD_STEINBERG {
                let dir: i32 = if y & 1 != 0 { -1 } else { 1 };
                let x0: i32 = if dir > 0 { 0 } else { w as i32 - 1 };
                let (err_cur, err_next) = if y & 1 == 0 {
                    (&mut err0, &mut err1)
                } else {
                    (&mut err1, &mut err0)
                };
                for v in &mut err_next[..(w + 2) * nc] {
                    *v = 0;
                }
                for k in 0..w {
                    let x = (x0 + k as i32 * dir) as usize;
                    px[0] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + ro as usize]) + ((err_cur[nc + x * nc] + 8) >> 4)) as i32;
                    px[1] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + go as usize]) + ((err_cur[nc + x * nc + 1] + 8) >> 4)) as i32;
                    px[2] = av_clip_uint8(i32::from(src_plane[src_row + x * pixstep + bo as usize]) + ((err_cur[nc + x * nc + 2] + 8) >> 4)) as i32;
                    if nc == 4 {
                        let av = if ao >= 0 { i32::from(src_plane[src_row + x * pixstep + ao as usize]) } else { 255 };
                        px[3] = av_clip_uint8(av + ((err_cur[nc + x * nc + 3] + 8) >> 4)) as i32;
                    }
                    self.quant_dn(&px, &mut f);
                    let pos = self.color_inc(&f);
                    self.pixpos[y * w + x] = pos as u32;
                    for i in 0..nc {
                        let qerr = px[i] - i32::from(self.idx2val[f[i] as usize]);
                        err_cur[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr * 7;
                        err_next[(nc as i32 + (x as i32 - dir) * nc as i32) as usize + i] += qerr * 3;
                        err_next[nc + x * nc + i] += qerr * 5;
                        err_next[(nc as i32 + (x as i32 + dir) * nc as i32) as usize + i] += qerr;
                    }
                }
            } else if self.dither == LATTICE_DITHERING_BAYER
                || self.dither == LATTICE_DITHERING_BLUE_NOISE
            {
                let blue = self.dither == LATTICE_DITHERING_BLUE_NOISE;
                let mask = if blue { VC_MASK } else { 7 };
                let rowoff = if blue { (y & VC_MASK) << VC_SHIFT } else { (y & 7) << 3 };
                for x in 0..w {
                    for i in 0..nc {
                        let d = if blue {
                            self.blue_dither[i][rowoff + (x & mask)]
                        } else {
                            self.ordered_dither[i][rowoff + (x & mask)]
                        };
                        let v = if i < 3 {
                            i32::from(src_plane[src_row + x * pixstep + [ro, go, bo][i] as usize])
                        } else if ao >= 0 {
                            i32::from(src_plane[src_row + x * pixstep + ao as usize])
                        } else {
                            255
                        };
                        px[i] = v + d;
                    }
                    self.quant_dn(&px, &mut f);
                    let pos = self.color_inc(&f);
                    self.pixpos[y * w + x] = pos as u32;
                }
            } else {
                for x in 0..w {
                    px[0] = i32::from(src_plane[src_row + x * pixstep + ro as usize]);
                    px[1] = i32::from(src_plane[src_row + x * pixstep + go as usize]);
                    px[2] = i32::from(src_plane[src_row + x * pixstep + bo as usize]);
                    if nc == 4 {
                        px[3] = if ao >= 0 { i32::from(src_plane[src_row + x * pixstep + ao as usize]) } else { 255 };
                    }
                    self.quant_dn(&px, &mut f);
                    let pos = self.color_inc(&f);
                    self.pixpos[y * w + x] = pos as u32;
                }
            }
        }

        if uses_err {
            self.err[0] = err0;
            self.err[1] = err1;
        }

        let mut reduced = false;
        if self.nb_used > self.max_colors {
            reduced = true;
            if self.refine == REFINE_BATCHED {
                self.reduce_batched(&input)?;
            } else {
                self.reduce_colors(self.max_colors)?;
            }
            self.logs.push(format!(
                "pts {}: {} lattice colors used, {} dropped",
                input.pts,
                self.nb_used,
                self.nb_used - self.nb_alive
            ));
        }

        // Stable palette slot assignment against the previous frame.
        {
            let mut claimed = [false; AVPALETTE_COUNT];
            for i in 0..self.nb_used as usize {
                if !self.list[i].alive {
                    continue;
                }
                self.list[i].nn = -1;
                let c = self.entry_color(&self.list[i]);
                for slot in 0..AVPALETTE_COUNT {
                    if !claimed[slot] && self.prev_pal[slot] == c {
                        claimed[slot] = true;
                        self.list[i].nn = slot as i32;
                        break;
                    }
                }
            }
            for i in 0..self.nb_used as usize {
                if !self.list[i].alive || self.list[i].nn >= 0 {
                    continue;
                }
                let c = self.entry_color(&self.list[i]);
                let mut bslot = -1i32;
                let mut bd = i64::MAX;
                for slot in 0..AVPALETTE_COUNT {
                    let p = self.prev_pal[slot];
                    let da = (p >> 24) as i32 - (c >> 24) as i32;
                    let dr = ((p >> 16) & 0xff) as i32 - ((c >> 16) & 0xff) as i32;
                    let dg = ((p >> 8) & 0xff) as i32 - ((c >> 8) & 0xff) as i32;
                    let db = (p & 0xff) as i32 - (c & 0xff) as i32;
                    let d2 = i64::from(da) * i64::from(da)
                        + i64::from(dr) * i64::from(dr)
                        + i64::from(dg) * i64::from(dg)
                        + i64::from(db) * i64::from(db);
                    if !claimed[slot] && d2 < bd {
                        bd = d2;
                        bslot = slot as i32;
                    }
                }
                claimed[bslot as usize] = true;
                self.list[i].nn = bslot;
            }
            let mut pal = self.prev_pal;
            for i in 0..self.nb_used as usize {
                if self.list[i].alive {
                    let c = self.entry_color(&self.list[i]);
                    pal[self.list[i].nn as usize] = c;
                }
            }
            self.prev_pal = pal;
            let dst = out.plane_mut(1);
            for (i, c) in pal.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&c.to_ne_bytes());
            }
        }

        if !(self.refine == REFINE_BATCHED && reduced) {
            for i in 0..self.nb_used as usize {
                if !self.list[i].alive {
                    self.nn_search(i);
                    let nn = self.list[i].nn as usize;
                    self.list[i].nn = self.list[nn].nn;
                }
            }
        }

        if self.refine == REFINE_BATCHED && reduced {
            let out_ls = out.linesize[0].max(0) as usize;
            let dst = out.plane_mut(0);
            for y in 0..h {
                for x in 0..w {
                    dst[y * out_ls + x] = self.list[self.pixpos[y * w + x] as usize].nn as u8;
                }
            }
        } else if self.refine == REFINE_RESIDUAL && reduced {
            self.refine_residual(&mut out, &input)?;
        } else if self.refine == REFINE_FULL && reduced {
            for i in 0..self.nb_used as usize {
                let pos = self.list[i].pos as usize;
                self.cell[pos] = self.list[i].nn + 1;
            }
            self.refine_full(&mut out, &input)?;
        } else {
            for i in 0..self.nb_used as usize {
                let pos = self.list[i].pos as usize;
                self.cell[pos] = self.list[i].nn;
            }
            let out_ls = out.linesize[0].max(0) as usize;
            let dst = out.plane_mut(0);
            for y in 0..h {
                for x in 0..w {
                    dst[y * out_ls + x] = self.cell[self.pixpos[y * w + x] as usize] as u8;
                }
            }
        }

        // Reset the cell table for the next frame.
        for i in 0..self.nb_used as usize {
            let pos = self.list[i].pos as usize;
            self.cell[pos] = 0;
        }
        for i in 0..self.nb_touched {
            let pos = self.touched[i] as usize;
            self.cell[pos] = 0;
        }
        self.nb_touched = 0;

        Ok(out)
    }
}

impl FilterInstance for LatticePalFilter {
    fn name(&self) -> &str {
        "latticepal"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        LATTICEPAL_IN_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.filter(frame)
    }
}
