//! Filter batch 43: stack, vif, xpsnr, vmafmotion and fsync (wave-101).
//!
//! Clean-room ports of `libavfilter/vf_stack.c` (hstack/vstack/xstack),
//! `libavfilter/vf_vif.c`, `libavfilter/vf_xpsnr.c` (+ `psnr.c` sse_line
//! and `xpsnr.h`), `libavfilter/vf_vmafmotion.c` (+ `vmaf_motion.h`) and
//! `libavfilter/vf_fsync.c`, plus the `drawutils.c` subset stack's `fill`
//! option needs (`ff_draw_init`/`ff_draw_color`/`ff_fill_rectangle`), against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`hstack`, `vstack`,
//! `xstack`, `vif`, `xpsnr`, `vmafmotion`, `fsync`). None needs a GPU, an
//! external library, a neural-network backend, the libavutil FFT or a
//! hardware frame pool, and all are deterministic scalar C once
//! `-cpuflags 0` disables SIMD. `vf_detelecine.c` is a documented reject in
//! `.rustmpeg/JOURNAL.md` ("detelecine 9.1 is not oracle-stable") and was
//! not picked. Earlier batches' prose lists some of these files as
//! "rejected candidates"; those are preference notes, not JOURNAL rejects
//! (batch 42/41 later ported several files listed the same way).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `hstack` / `vstack`:
//!   - `inputs` (int, default 2, range 2..INT_MAX).
//!   - `shortest` (bool, default 0, range 0..1).
//!   - Positional: `inputs shortest`.
//! * `xstack`:
//!   - `inputs` (int, default 2, range 2..INT_MAX).
//!   - `layout` (string, default NULL).
//!   - `grid` (image size, default NULL) - `WxH` via `av_parse_video_size`.
//!   - `shortest` (bool, default 0, range 0..1).
//!   - `fill` (string, default `none`, parsed with `av_parse_color`; an
//!     unparsable colour silently disables filling like the C `>= 0` test).
//!   - Positional: `inputs layout grid shortest fill`.
//! * `vif`: no options (`options` is `{ NULL }`); the framesync child
//!   options (`eof_action`, `shortest`, `repeatlast`, `ts_sync_mode`) are
//!   graph plumbing and are not modelled here.
//! * `xpsnr`:
//!   - `stats_file` / `f` (string, default NULL).
//! * `vmafmotion`:
//!   - `stats_file` (string, default NULL).
//! * `fsync`:
//!   - `file` / `f` (string, default "").
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! constants `default`/`max`/`min`/`none`/`all`, then the `write_number()`
//! conversions (`llrint` for integers, a float cast for floats).
//!
//! # Pixel formats
//!
//! * `stack` accepts every format without the bitstream/hwaccel/palette
//!   flags (`ff_formats_pixdesc_filter(0, reject_flags)`), and - when
//!   `fill` is enabled - every format `ff_draw_init` accepts (the
//!   `ff_draw_supported_pixel_formats(0)` list: native-endian 8..16-bit
//!   planar/packed formats without exotic component layouts).
//! * `vif`'s exact `pix_fmts[]` list is reproduced as `VIF_FORMATS`.
//! * `xpsnr`'s exact `pix_fmts[]` list is reproduced as `XPSNR_FORMATS`.
//! * `vmafmotion` derives its list at query time (non-RGB, non-hw,
//!   non-bitstream, non-palette, planar or gray, 8-bit plus native-endian
//!   10-bit) as `vmafmotion_formats()`.
//! * `fsync` is passthrough (`FF_FILTER_FORMATS_PASSTHROUGH`).
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): every per-slice loop runs sequentially in the C order.
//! * Framesync is represented by explicit multi-input entry points
//!   (`filter_frames(&[main, reference, ...])`); the C
//!   `EXT_STOP`/`EXT_INFINITY` buffering policy and the
//!   `eof_action`/`repeatlast` options are graph plumbing, not filter math.
//! * `stack`'s `shortest` only affects that framesync policy; the port keeps
//!   the option value but processes lockstep frames.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * `vif`, `xpsnr` and `vmafmotion` are metadata-only: the frame is
//!   returned unchanged with the `lavfi.*` metadata entries, `log_lines()`
//!   reproduces the C `uninit()` summary and `stats_text()` the optional
//!   stats file.
//! * `xpsnr`'s `frame_rate` (only used to choose first/second order temporal
//!   filtering above HD) is derived from the input link's `time_base`
//!   (`den/num`) since this crate's `Link` has no `frame_rate` field.
//! * `fsync` reads its map from memory (`init_map(map_text)`); the crate has
//!   no AVIO file sink/source and the filter is otherwise a literal port of
//!   the line-buffer state machine, including the `buf_reload` compaction.
//!
//! # Traps preserved
//!
//! * `stack`'s xstack layout parser adds `inputs[size]->w` for `h%d` tokens
//!   in the vertical half (upstream bug), treats `w%d` in the vertical half
//!   as a width too, and `av_strtok` skips empty tokens.
//! * `stack`'s grid path ignores `layout` only after the "both specified"
//!   check; with neither, exactly two inputs imply a 1x2 grid.
//! * `vif` filters twice per scale > 0 (once before decimation, once after)
//!   and decimates `mu1`/`mu2` into the scale buffers with the C loop order.
//! * `xpsnr`'s `highds` result is discarded when `w_act <= 12` (missing
//!   assignment upstream), `min-smoothing` runs only up to 640x480, and the
//!   metadata values pass through `float` before `%f`.
//! * `vmafmotion` mirrors border taps with a single reflection
//!   (`w - (tap - w + 1)`), computes the score only from the second frame
//!   on, and swaps the blur buffers after each frame.
//! * `fsync`'s `buf_reload` compacts the tail, fills the rest and resets
//!   `cur` to the buffer start; the buffered last input frame is discarded
//!   when the map runs out, and one map line can emit the same frame
//!   repeatedly.
//!
//! Additional limits:
//!
//! * `stack`'s `fill` needs the input link's colour space/range. This crate's
//!   `Link` has no colour fields, so `StackFilter` carries public
//!   `colorspace`/`color_range` (default UNSPECIFIED). The rawvideo decoder
//!   tags e.g. `gray` as full range, which the oracle tests supply.
//! * `xpsnr`'s `b_val > 1` branch (frames larger than 2048x1152) is ported
//!   (`highds`, `diff1st`, `diff2nd`) but not oracle-covered: a single such
//!   frame would dwarf the embedded fixtures.
//! * `xpsnr`'s chroma weighting indexes the luma block weight table; for
//!   odd dimensions the C can read past it, the port treats the missing
//!   weight as 0.
//! * `vmafmotion` computes the score denominator in 64 bits (the C uses a
//!   32-bit int expression that overflows on huge frames).
//! * `fsync`'s `filter_frame` returns only the first emitted frame; the full
//!   one-to-many behaviour is exposed through `push()`/`flush()`.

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
    clippy::large_enum_variant
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{
    AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_BE, AV_PIX_FMT_FLAG_BITSTREAM, AV_PIX_FMT_FLAG_HWACCEL,
    AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_RGB, AVFrame, PixDesc, av_dict_set,
    av_expr_parse_and_eval, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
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

/// `AV_OPT_TYPE_INT` value parsing.
fn parse_int_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i32, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?) as i32)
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

// ------------------------------------------------------------- helpers

/// `ff_fill_rgba_map()` (drawutils.c `fill_map()` for RGB formats).
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    use rustmpeg_util::{AV_PIX_FMT_FLAG_ALPHA, AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_RGB};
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

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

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

/// `avpriv_mirror` (libavutil/internal.h).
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

/// C `printf("%f")` for the values these filters log (finite doubles plus
/// the C spellings of the non-finite ones).
fn c_printf_f(v: f64) -> String {
    if v.is_nan() {
        if v.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        }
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

/// `av_strtok()`: delimiter-set tokenizer with an external cursor.
fn strtok<'a>(s: &'a str, delims: &str, pos: &mut usize) -> Option<&'a str> {
    let bytes = s.as_bytes();
    let is_delim = |b: u8| delims.as_bytes().contains(&b);
    let mut i = *pos;
    while i < bytes.len() && is_delim(bytes[i]) {
        i += 1;
    }
    if i >= bytes.len() {
        *pos = i;
        return None;
    }
    let start = i;
    while i < bytes.len() && !is_delim(bytes[i]) {
        i += 1;
    }
    *pos = i + 1;
    Some(&s[start..i])
}

/// `sscanf`-style decimal prefix parse (`%d`): optional whitespace, sign,
/// digits. Returns the value and whether a conversion happened.
fn scan_int_prefix(t: &str) -> Option<(i64, usize)> {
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
    if i == start {
        return None;
    }
    Some((sign * v, i))
}

// ================================================================== stack
//
// Port of `vf_stack.c`.

/// Flags rejected by stack's default format query.
pub const STACK_REJECT_FLAGS: u64 =
    AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | rustmpeg_util::AV_PIX_FMT_FLAG_PALETTE;

/// `StackItem`.
#[derive(Clone, Copy, Default, Debug)]
pub struct StackItem {
    pub x: [i32; 4],
    pub y: [i32; 4],
    pub linesize: [i32; 4],
    pub height: [i32; 4],
}

// ---------------------------------------------------------- drawutils
//
// The `drawutils.c` subset used by stack's `fill` option: `ff_draw_init2`
// (default colour space/range/alpha mode), `ff_draw_color` and
// `ff_fill_rectangle` on the output frame.

const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;
const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_SPC_RGB: i32 = 0;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;
const AVCOL_SPC_SMPTE170M: i32 = 6;

/// `FFDrawContext` (the parts `fill` uses).
#[derive(Clone, Debug)]
struct DrawContext {
    nb_planes: usize,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    range: i32,
    is_rgb: bool,
    nb_components: usize,
    depth: [i32; 4],
    shift: [i32; 4],
    offset: [i32; 4],
    plane: [i32; 4],
    rgb2yuv: [[f64; 3]; 3],
}

/// `FFDrawColor`.
#[derive(Clone, Copy, Debug, Default)]
struct DrawColor {
    /// Raw per-plane component bytes (u8 or native u16 at `offset`).
    comp: [[u8; 8]; 4],
}

/// `ff_matrix_mul_3x3_vec()`.
fn matrix_mul_3x3_vec(v: &[f64; 3], m: &[[f64; 3]; 3]) -> [f64; 3] {
    [
        v[0] * m[0][0] + v[1] * m[0][1] + v[2] * m[0][2],
        v[0] * m[1][0] + v[1] * m[1][1] + v[2] * m[1][2],
        v[0] * m[2][0] + v[1] * m[2][1] + v[2] * m[2][2],
    ]
}

/// `AVLumaCoefficients` for the colour spaces `av_csp_luma_coeffs_from_avcsp`
/// knows, as `(cr, cg, cb)`.
fn luma_coeffs(csp: i32) -> Option<(f64, f64, f64)> {
    match csp {
        AVCOL_SPC_RGB => Some((1.0, 1.0, 1.0)),
        1 => Some((0.2126, 0.7152, 0.0722)), // BT709
        4 => Some((0.30, 0.59, 0.11)),       // FCC
        5 => Some((0.299, 0.587, 0.114)),    // BT470BG
        AVCOL_SPC_SMPTE170M => Some((0.299, 0.587, 0.114)),
        7 => Some((0.212, 0.701, 0.087)),         // SMPTE240M
        8 => Some((0.25, 0.5, 0.25)),             // YCGCO
        9 | 10 => Some((0.2627, 0.6780, 0.0593)), // BT2020_NCL / CL
        _ => None,
    }
}

/// `ff_fill_rgb2yuv_table()`.
fn fill_rgb2yuv_table(cr: f64, cg: f64, cb: f64) -> [[f64; 3]; 3] {
    if cr == 0.25 && cg == 0.5 && cb == 0.25 {
        return [[0.25, 0.5, 0.25], [-0.25, 0.5, -0.25], [0.5, 0.0, -0.5]];
    }
    if cr == 1.0 && cg == 1.0 && cb == 1.0 {
        return [[0.0, 1.0, 0.0], [0.0, -0.5, 0.5], [0.5, -0.5, 0.0]];
    }
    let mut m = [[0.0f64; 3]; 3];
    m[0] = [cr, cg, cb];
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    m[1] = [bscale * cr, bscale * cg, 0.5];
    m[2] = [0.5, rscale * cg, rscale * cb];
    m
}

impl DrawContext {
    /// `ff_draw_init2()` with unspecified `alpha` and no flags.
    fn init(desc: &PixDesc, colorspace: i32, color_range: i32) -> Option<Self> {
        if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return None;
        }
        if desc.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0
        {
            return None;
        }
        let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
        // AVCOL_SPC_UNSPECIFIED -> RGB for RGB formats, SMPTE170M otherwise.
        let csp = if colorspace == AVCOL_SPC_UNSPECIFIED {
            if is_rgb {
                AVCOL_SPC_RGB
            } else {
                AVCOL_SPC_SMPTE170M
            }
        } else {
            colorspace
        };
        let range = if color_range == AVCOL_RANGE_UNSPECIFIED {
            if matches!(
                desc.name,
                "yuvj420p" | "yuvj422p" | "yuvj444p" | "yuvj411p" | "yuvj440p"
            ) || csp == AVCOL_SPC_RGB
            {
                AVCOL_RANGE_JPEG
            } else {
                AVCOL_RANGE_MPEG
            }
        } else {
            color_range
        };
        let mut nb_planes = 0usize;
        let mut pixelstep = [0i32; 4];
        let mut depthb = 0i32;
        for i in 0..desc.nb_components.max(0) as usize {
            let c = &desc.comp[i];
            if c.depth < 8 || c.depth > 16 {
                return None;
            }
            if c.plane < 0 || c.plane >= 4 {
                return None;
            }
            if c.shift != 0 && ((c.shift + c.depth) & 0x7) != 0 {
                return None;
            }
            let db = (c.depth + 7) / 8;
            if depthb != 0 && depthb != db {
                return None;
            }
            depthb = db;
            if db * (c.offset + 1) > 16 {
                return None;
            }
            if c.offset % db != 0 {
                return None;
            }
            if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
                return None;
            }
            pixelstep[c.plane as usize] = c.step;
            if pixelstep[c.plane as usize] >= 8 {
                return None;
            }
            nb_planes = nb_planes.max(c.plane as usize + 1);
        }
        let mut draw = Self {
            nb_planes,
            pixelstep,
            hsub: [0; 4],
            vsub: [0; 4],
            range,
            is_rgb,
            nb_components: desc.nb_components.max(0) as usize,
            depth: [0; 4],
            shift: [0; 4],
            offset: [0; 4],
            plane: [0; 4],
            rgb2yuv: [[0.0; 3]; 3],
        };
        if !is_rgb {
            let (cr, cg, cb) = luma_coeffs(csp)?;
            draw.rgb2yuv = fill_rgb2yuv_table(cr, cg, cb);
        }
        draw.hsub[1] = desc.log2_chroma_w;
        draw.hsub[2] = desc.log2_chroma_w;
        draw.vsub[1] = desc.log2_chroma_h;
        draw.vsub[2] = desc.log2_chroma_h;
        for i in 0..draw.nb_components {
            draw.depth[i] = desc.comp[i].depth;
            draw.shift[i] = desc.comp[i].shift;
            draw.offset[i] = desc.comp[i].offset;
            draw.plane[i] = desc.comp[i].plane;
        }
        Some(draw)
    }

    /// `ff_draw_color()`.
    fn color(&self, rgba: [u8; 4]) -> DrawColor {
        let mut color = DrawColor {
            comp: [[0u8; 8]; 4],
        };
        let mut rgbad = [0.0f64; 4];
        for i in 0..4 {
            rgbad[i] = f64::from(rgba[i]) / 255.0;
        }
        let mut yuvad = [0.0f64; 4];
        if self.is_rgb {
            yuvad[..3].copy_from_slice(&rgbad[..3]);
        } else {
            let y = matrix_mul_3x3_vec(&[rgbad[0], rgbad[1], rgbad[2]], &self.rgb2yuv);
            yuvad[..3].copy_from_slice(&y);
        }
        yuvad[3] = rgbad[3];
        for i in 0..3 {
            let chroma = !self.is_rgb && i > 0;
            if self.range == AVCOL_RANGE_MPEG {
                yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
                yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
            } else if chroma {
                yuvad[i] += 0.5;
            }
        }
        // Ensure the alpha is placed appropriately for gray formats.
        if self.nb_components <= 2 {
            yuvad[1] = yuvad[3];
        }
        for i in 0..self.nb_components {
            let max = ((1i64 << (self.depth[i] + self.shift[i])) - 1) as f64;
            let val = (yuvad[i] * max + 0.5) as u32;
            let plane = self.plane[i] as usize;
            let off = self.offset[i] as usize;
            if self.depth[i] > 8 {
                color.comp[plane][off..off + 2].copy_from_slice(&(val as u16).to_ne_bytes());
            } else {
                color.comp[plane][off] = val as u8;
            }
        }
        color
    }

    /// `ff_fill_rectangle()` on the output frame.
    fn fill_rectangle(
        &self,
        out: &mut AVFrame,
        color: &DrawColor,
        dst_x: i32,
        dst_y: i32,
        w: i32,
        h: i32,
    ) {
        for plane in 0..self.nb_planes {
            let linesize = out.linesize[plane].max(0) as usize;
            let p0 = (dst_y >> self.vsub[plane]) as usize * linesize
                + (dst_x >> self.hsub[plane]) as usize * self.pixelstep[plane].max(0) as usize;
            let wp = ceil_rshift(w, self.hsub[plane]).max(0) as usize;
            let hp = ceil_rshift(h, self.vsub[plane]).max(0) as usize;
            if hp == 0 {
                return;
            }
            let step = self.pixelstep[plane].max(0) as usize;
            let plane_data = out.plane_mut(plane);
            for x in 0..wp {
                plane_data[p0 + x * step..p0 + x * step + step]
                    .copy_from_slice(&color.comp[plane][..step]);
            }
            let row = wp * step;
            let first = plane_data[p0..p0 + row].to_vec();
            for y in 1..hp {
                let off = p0 + y * linesize;
                plane_data[off..off + row].copy_from_slice(&first);
            }
        }
    }
}

/// `ff_draw_supported_pixel_formats(0)`.
#[must_use]
pub fn draw_supported_formats() -> Vec<i32> {
    let mut out = Vec::new();
    for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        if let Some(desc) = av_pix_fmt_desc_get(fmt) {
            if DrawContext::init(&desc, AVCOL_SPC_UNSPECIFIED, AVCOL_RANGE_UNSPECIFIED).is_some() {
                out.push(fmt);
            }
        }
    }
    out
}

/// `vf_stack.c`.
pub struct StackFilter {
    name: &'static str,
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `inputs` option (2..INT_MAX, default 2).
    pub nb_inputs: i32,
    /// `layout` option (xstack).
    pub layout: Option<String>,
    /// `shortest` option.
    pub shortest: bool,
    /// Set for `vstack`.
    pub is_vertical: bool,
    /// Set for `hstack`.
    pub is_horizontal: bool,
    /// `grid` option columns (xstack).
    pub nb_grid_columns: i32,
    /// `grid` option rows (xstack).
    pub nb_grid_rows: i32,
    /// Parsed `fill` colour.
    pub fillcolor: [u8; 4],
    /// `fill` option string.
    pub fillcolor_str: String,
    /// Whether `fill` parsed to a colour.
    pub fillcolor_enable: bool,
    /// Link colour space (`AVCOL_SPC_*`, default UNSPECIFIED).
    pub colorspace: i32,
    /// Link colour range (`AVCOL_RANGE_*`, default UNSPECIFIED).
    pub color_range: i32,
    /// Per-input placement.
    pub items: Vec<StackItem>,
    /// Output plane count.
    pub nb_planes: usize,
    /// Output width after `config_output()`.
    pub out_w: i32,
    /// Output height after `config_output()`.
    pub out_h: i32,
    draw: Option<DrawContext>,
    color: DrawColor,
    format: i32,
    configured: bool,
}

impl StackFilter {
    /// Parse `hstack` / `vstack` / `xstack` arguments.
    pub fn parse(name: &str, args: &str) -> Result<Box<Self>, i32> {
        let (name, positional): (&'static str, &[&str]) = match name {
            "hstack" => ("hstack", &["inputs", "shortest"]),
            "vstack" => ("vstack", &["inputs", "shortest"]),
            "xstack" => ("xstack", &["inputs", "layout", "grid", "shortest", "fill"]),
            _ => return Err(EINVAL),
        };
        let mut s = Box::new(Self {
            name,
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            nb_inputs: 2,
            layout: None,
            shortest: false,
            is_vertical: name == "vstack",
            is_horizontal: name == "hstack",
            nb_grid_columns: 0,
            nb_grid_rows: 0,
            fillcolor: [0; 4],
            fillcolor_str: "none".to_string(),
            fillcolor_enable: false,
            colorspace: AVCOL_SPC_UNSPECIFIED,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            items: Vec::new(),
            nb_planes: 0,
            out_w: 0,
            out_h: 0,
            draw: None,
            color: DrawColor::default(),
            format: -1,
            configured: false,
        });
        walk_opts(args, positional, |key, val| {
            match key {
                "inputs" => s.nb_inputs = parse_int_opt(val, 2.0, i32::MAX as f64, 2.0)?,
                "shortest" => s.shortest = parse_bool_opt(val)?,
                "layout" => s.layout = Some(parse_string_opt(val)),
                "grid" => {
                    let (w, h) = rustmpeg_util::av_parse_video_size(&strip_quotes(val))?;
                    s.nb_grid_columns = w;
                    s.nb_grid_rows = h;
                }
                "fill" => s.fillcolor_str = parse_string_opt(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.init()?;
        Ok(s)
    }

    /// `init()`.
    fn init(&mut self) -> Result<(), i32> {
        if self.name == "xstack" {
            if self.fillcolor_str != "none" {
                if let Ok(c) = rustmpeg_util::av_parse_color(&self.fillcolor_str) {
                    self.fillcolor = c;
                    self.fillcolor_enable = true;
                }
            }
            let mut is_grid = self.nb_grid_rows != 0 && self.nb_grid_columns != 0;
            if self.layout.is_some() && is_grid {
                return Err(EINVAL);
            }
            if self.layout.is_none() && !is_grid {
                if self.nb_inputs == 2 {
                    self.nb_grid_rows = 1;
                    self.nb_grid_columns = 2;
                    is_grid = true;
                } else {
                    return Err(EINVAL);
                }
            }
            if is_grid {
                if self.nb_grid_rows > i32::MAX / self.nb_grid_columns {
                    return Err(EINVAL);
                }
                self.nb_inputs = self.nb_grid_rows * self.nb_grid_columns;
            }
        }
        if self.nb_inputs < 2 {
            return Err(EINVAL);
        }
        for i in 0..self.nb_inputs {
            self.in_pads
                .push(FilterPad::new(&format!("input{i}"), MEDIA_VIDEO));
        }
        Ok(())
    }

    /// Supported input/output formats (`query_formats()`).
    #[must_use]
    pub fn formats(&self) -> Vec<i32> {
        if self.fillcolor_enable {
            return draw_supported_formats();
        }
        let mut out = Vec::new();
        for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
            if let Some(desc) = av_pix_fmt_desc_get(fmt) {
                if desc.flags & STACK_REJECT_FLAGS == 0 {
                    out.push(fmt);
                }
            }
        }
        out
    }

    /// `config_output()` using the dimensions of the lockstep input frames.
    fn config_output(&mut self, frames: &[AVFrame]) -> Result<(), i32> {
        if frames.len() != self.nb_inputs as usize {
            return Err(EINVAL);
        }
        let fmt = frames[0].format;
        if frames.iter().any(|f| f.format != fmt) {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
        self.format = fmt;
        if self.fillcolor_enable {
            let draw = DrawContext::init(&desc, self.colorspace, self.color_range).ok_or(EINVAL)?;
            self.color = draw.color(self.fillcolor);
            self.draw = Some(draw);
        }
        self.items = vec![StackItem::default(); self.nb_inputs as usize];
        let mut width = frames[0].width;
        let mut height = frames[0].height;
        if self.is_vertical {
            for i in 0..self.nb_inputs as usize {
                let inlink = &frames[i];
                let item = &mut self.items[i];
                if inlink.width != width {
                    return Err(EINVAL);
                }
                item.linesize = av_image_fill_linesizes(fmt, inlink.width).map_err(|_| EINVAL)?;
                item.height[1] = ceil_rshift(inlink.height, desc.log2_chroma_h);
                item.height[2] = item.height[1];
                item.height[0] = inlink.height;
                item.height[3] = inlink.height;
                if i > 0 {
                    item.y[1] = ceil_rshift(height, desc.log2_chroma_h);
                    item.y[2] = item.y[1];
                    item.y[0] = height;
                    item.y[3] = height;
                    if height > i32::MAX - inlink.height {
                        return Err(EINVAL);
                    }
                    height += inlink.height;
                }
            }
        } else if self.is_horizontal {
            for i in 0..self.nb_inputs as usize {
                let inlink = &frames[i];
                let item = &mut self.items[i];
                if inlink.height != height {
                    return Err(EINVAL);
                }
                item.linesize = av_image_fill_linesizes(fmt, inlink.width).map_err(|_| EINVAL)?;
                item.height[1] = ceil_rshift(inlink.height, desc.log2_chroma_h);
                item.height[2] = item.height[1];
                item.height[0] = inlink.height;
                item.height[3] = inlink.height;
                if i > 0 {
                    item.x = av_image_fill_linesizes(fmt, width).map_err(|_| EINVAL)?;
                    if width > i32::MAX - inlink.width {
                        return Err(EINVAL);
                    }
                    width += inlink.width;
                }
            }
        } else if self.nb_grid_rows != 0 && self.nb_grid_columns != 0 {
            let mut inh = 0i32;
            let mut k = 0usize;
            let mut row_height;
            height = 0;
            width = 0;
            for i in 0..self.nb_grid_rows as usize {
                row_height = frames[i * self.nb_grid_columns as usize].height;
                let mut inw = 0i32;
                for _j in 0..self.nb_grid_columns as usize {
                    let inlink = &frames[k];
                    let item = &mut self.items[k];
                    if inlink.height != row_height {
                        return Err(EINVAL);
                    }
                    item.linesize =
                        av_image_fill_linesizes(fmt, inlink.width).map_err(|_| EINVAL)?;
                    item.height[1] = ceil_rshift(inlink.height, desc.log2_chroma_h);
                    item.height[2] = item.height[1];
                    item.height[0] = inlink.height;
                    item.height[3] = inlink.height;
                    item.x = av_image_fill_linesizes(fmt, inw).map_err(|_| EINVAL)?;
                    item.y[1] = ceil_rshift(inh, desc.log2_chroma_h);
                    item.y[2] = item.y[1];
                    item.y[0] = inh;
                    item.y[3] = inh;
                    if inw > i32::MAX - inlink.width {
                        return Err(EINVAL);
                    }
                    inw += inlink.width;
                    k += 1;
                }
                if height > i32::MAX - row_height {
                    return Err(EINVAL);
                }
                height += row_height;
                inh += row_height;
                if i == 0 {
                    width = inw;
                }
                if i > 0 && width != inw {
                    return Err(EINVAL);
                }
            }
        } else {
            let layout = self.layout.clone().ok_or(EINVAL)?;
            for i in 0..self.nb_inputs as usize {
                let inlink = &frames[i];
                let item = &mut self.items[i];
                // One `arg` per input: re-tokenize from the start each time and
                // advance tokens (av_strtok skips empty tokens).
                let mut p = 0usize;
                let mut arg = None;
                for _ in 0..=i {
                    arg = strtok(&layout, "|", &mut p);
                }
                let arg = arg.ok_or(EINVAL)?;
                item.linesize = av_image_fill_linesizes(fmt, inlink.width).map_err(|_| EINVAL)?;
                item.height[1] = ceil_rshift(inlink.height, desc.log2_chroma_h);
                item.height[2] = item.height[1];
                item.height[0] = inlink.height;
                item.height[3] = inlink.height;
                let mut inw = 0i32;
                let mut inh = 0i32;
                let mut p2 = 0usize;
                for j in 0..2 {
                    let part = strtok(arg, "_", &mut p2).ok_or(EINVAL)?;
                    let mut p3 = 0usize;
                    while let Some(tok) = strtok(part, "+", &mut p3) {
                        let size;
                        if let Some(rest) = tok.strip_prefix('w') {
                            let (v, _) = scan_int_prefix(rest).ok_or(EINVAL)?;
                            size = v as i32;
                            if size == i as i32 || size < 0 || size >= self.nb_inputs {
                                return Err(EINVAL);
                            }
                            if j == 0 {
                                if inw > i32::MAX - frames[size as usize].width {
                                    return Err(EINVAL);
                                }
                                inw += frames[size as usize].width;
                            } else {
                                // Upstream adds the *width* in the vertical half.
                                if inh > i32::MAX - frames[size as usize].width {
                                    return Err(EINVAL);
                                }
                                inh += frames[size as usize].width;
                            }
                        } else if let Some(rest) = tok.strip_prefix('h') {
                            let (v, _) = scan_int_prefix(rest).ok_or(EINVAL)?;
                            size = v as i32;
                            if size == i as i32 || size < 0 || size >= self.nb_inputs {
                                return Err(EINVAL);
                            }
                            if j == 0 {
                                if inw > i32::MAX - frames[size as usize].height {
                                    return Err(EINVAL);
                                }
                                inw += frames[size as usize].height;
                            } else {
                                if inh > i32::MAX - frames[size as usize].height {
                                    return Err(EINVAL);
                                }
                                inh += frames[size as usize].height;
                            }
                        } else if let Some((v, _)) = scan_int_prefix(tok) {
                            size = v as i32;
                            if size < 0 {
                                return Err(EINVAL);
                            }
                            if j == 0 {
                                if inw > i32::MAX - size {
                                    return Err(EINVAL);
                                }
                                inw += size;
                            } else {
                                if inh > i32::MAX - size {
                                    return Err(EINVAL);
                                }
                                inh += size;
                            }
                        } else {
                            return Err(EINVAL);
                        }
                    }
                }
                item.x = av_image_fill_linesizes(fmt, inw).map_err(|_| EINVAL)?;
                item.y[1] = ceil_rshift(inh, desc.log2_chroma_h);
                item.y[2] = item.y[1];
                item.y[0] = inh;
                item.y[3] = inh;
                if inlink.width > i32::MAX - inw || inlink.height > i32::MAX - inh {
                    return Err(EINVAL);
                }
                width = width.max(inlink.width + inw);
                height = height.max(inlink.height + inh);
            }
        }
        self.nb_planes = av_pix_fmt_count_planes(fmt).map_err(|_| EINVAL)? as usize;
        self.out_w = width;
        self.out_h = height;
        self.configured = true;
        Ok(())
    }

    /// `process_frame()` on lockstep inputs.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured {
            self.config_output(frames)?;
        }
        if frames.len() != self.nb_inputs as usize {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.out_w, self.out_h)?;
        av_frame_copy_props(&mut out, &frames[0]);
        out.pts = frames[0].pts;
        out.sample_aspect_ratio = frames[0].sample_aspect_ratio;
        if self.fillcolor_enable {
            if let Some(draw) = &self.draw {
                draw.fill_rectangle(&mut out, &self.color, 0, 0, self.out_w, self.out_h);
            }
        }
        for i in 0..self.nb_inputs as usize {
            let item = self.items[i];
            for p in 0..self.nb_planes {
                let src_ls = frames[i].linesize[p].max(0) as usize;
                let dst_ls = out.linesize[p].max(0) as usize;
                let w = item.linesize[p].max(0) as usize;
                let h = item.height[p].max(0) as usize;
                let x = item.x[p].max(0) as usize;
                let y = item.y[p].max(0) as usize;
                let src_plane = frames[i].plane(p);
                for row in 0..h {
                    let s = &src_plane[row * src_ls..row * src_ls + w];
                    let d_off = (y + row) * dst_ls + x;
                    out.plane_mut(p)[d_off..d_off + w].copy_from_slice(s);
                }
            }
        }
        Ok(out)
    }
}

impl FilterInstance for StackFilter {
    fn name(&self) -> &str {
        self.name
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        self.formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        // The real configuration needs every input's dimensions; it happens
        // in filter_frames(). The link only fixes the pixel format.
        self.format = link.format;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Multi-input filter: driven through filter_frames().
        Ok(frame)
    }
}

// ==================================================================== vif
//
// Port of `vf_vif.c`.

/// `vif`'s `pix_fmts[]` list (LE names on this host).
pub const VIF_FORMATS: &[&str] = &[
    "gray",
    "gray9le",
    "gray10le",
    "gray12le",
    "gray14le",
    "gray16le",
    "yuv420p",
    "yuv422p",
    "yuv444p",
    "yuv440p",
    "yuv411p",
    "yuv410p",
    "yuvj411p",
    "yuvj420p",
    "yuvj422p",
    "yuvj440p",
    "yuvj444p",
    "yuv420p9le",
    "yuv422p9le",
    "yuv444p9le",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
    "yuv420p12le",
    "yuv422p12le",
    "yuv444p12le",
    "yuv420p14le",
    "yuv422p14le",
    "yuv444p14le",
    "yuv420p16le",
    "yuv422p16le",
    "yuv444p16le",
];

const VIF_FILTER1D_WIDTH: [usize; 4] = [17, 9, 5, 3];

const VIF_FILTER1D_TABLE: [[f32; 17]; 4] = [
    [
        0.00745626912,
        0.0142655009,
        0.0250313189,
        0.0402820669,
        0.0594526194,
        0.0804751068,
        0.0999041125,
        0.113746084,
        0.118773937,
        0.113746084,
        0.0999041125,
        0.0804751068,
        0.0594526194,
        0.0402820669,
        0.0250313189,
        0.0142655009,
        0.00745626912,
    ],
    [
        0.0189780835,
        0.0558981746,
        0.120920904,
        0.192116052,
        0.224173605,
        0.192116052,
        0.120920904,
        0.0558981746,
        0.0189780835,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.054488685,
        0.244201347,
        0.402619958,
        0.244201347,
        0.054488685,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    [
        0.166378498,
        0.667243004,
        0.166378498,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
];

/// `vif_filter1d()` for one job (`-filter_threads 1`).
fn vif_filter1d(
    filter: &[f32],
    src: &[f32],
    dst: &mut [f32],
    temp: &mut [f32],
    w: usize,
    h: usize,
    src_stride: usize,
    dst_stride: usize,
    filter_width: usize,
) {
    let fw2 = filter_width as i32 / 2;
    for i in 0..h {
        // Vertical pass.
        for j in 0..w {
            let mut sum = 0.0f32;
            if (i as i32) >= fw2 && (i as i32) < h as i32 - fw2 - 1 {
                for filt_i in 0..filter_width {
                    let ii = (i as i32 - fw2 + filt_i as i32) as usize;
                    sum += filter[filt_i] * src[ii * src_stride + j];
                }
            } else {
                for filt_i in 0..filter_width {
                    let ii = avpriv_mirror(i as i32 - fw2 + filt_i as i32, h as i32 - 1);
                    sum += filter[filt_i] * src[ii as usize * src_stride + j];
                }
            }
            temp[j] = sum;
        }
        // Horizontal pass.
        for j in 0..w {
            let mut sum = 0.0f32;
            if (j as i32) >= fw2 && (j as i32) < w as i32 - fw2 - 1 {
                for filt_j in 0..filter_width {
                    let jj = (j as i32 - fw2 + filt_j as i32) as usize;
                    sum += filter[filt_j] * temp[jj];
                }
            } else {
                for filt_j in 0..filter_width {
                    let jj = avpriv_mirror(j as i32 - fw2 + filt_j as i32, w as i32 - 1);
                    sum += filter[filt_j] * temp[jj as usize];
                }
            }
            dst[i * dst_stride + j] = sum;
        }
    }
}

/// `vif_dec2()`.
fn vif_dec2(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    src_stride: usize,
    dst_stride: usize,
) {
    let dst_px_stride = dst_stride / 2;
    for i in 0..h / 2 {
        for j in 0..w / 2 {
            dst[i * dst_px_stride + j] = src[(i * 2) * src_stride + (j * 2)];
        }
    }
}

/// `vif_statistic()`.
fn vif_statistic(
    mu1_sq: &[f32],
    mu2_sq: &[f32],
    mu1_mu2: &[f32],
    xx_filt: &[f32],
    yy_filt: &[f32],
    xy_filt: &[f32],
    num: &mut f32,
    den: &mut f32,
    w: usize,
    h: usize,
) {
    let sigma_nsq = 2.0f32;
    let eps = 1.0e-10f32;
    let gain_limit = 100.0f32;
    let mut accum_num = 0.0f32;
    let mut accum_den = 0.0f32;
    for i in 0..h {
        let mut accum_inner_num = 0.0f32;
        let mut accum_inner_den = 0.0f32;
        for j in 0..w {
            let mu1_sq_val = mu1_sq[i * w + j];
            let mu2_sq_val = mu2_sq[i * w + j];
            let mu1_mu2_val = mu1_mu2[i * w + j];
            let xx_filt_val = xx_filt[i * w + j];
            let yy_filt_val = yy_filt[i * w + j];
            let xy_filt_val = xy_filt[i * w + j];

            let mut sigma1_sq = xx_filt_val - mu1_sq_val;
            let mut sigma2_sq = yy_filt_val - mu2_sq_val;
            let mut sigma12 = xy_filt_val - mu1_mu2_val;

            sigma1_sq = sigma1_sq.max(0.0);
            sigma2_sq = sigma2_sq.max(0.0);
            sigma12 = sigma12.max(0.0);

            let mut g = sigma12 / (sigma1_sq + eps);
            let mut sv_sq = sigma2_sq - g * sigma12;

            if sigma1_sq < eps {
                g = 0.0;
                sv_sq = sigma2_sq;
                sigma1_sq = 0.0;
            }
            if sigma2_sq < eps {
                g = 0.0;
                sv_sq = 0.0;
            }
            if g < 0.0 {
                sv_sq = sigma2_sq;
                g = 0.0;
            }
            sv_sq = sv_sq.max(eps);
            g = g.min(gain_limit);

            let num_val = (1.0f32 + g * g * sigma1_sq / (sv_sq + sigma_nsq)).log2();
            let den_val = (1.0f32 + sigma1_sq / sigma_nsq).log2();
            let (num_val, den_val) = if den_val.is_nan() {
                (1.0f32, 1.0f32)
            } else {
                (num_val, den_val)
            };
            accum_inner_num += num_val;
            accum_inner_den += den_val;
        }
        accum_num += accum_inner_num;
        accum_den += accum_inner_den;
    }
    *num = accum_num;
    *den = accum_den;
}

/// `vif_xx_yy_xy()`.
fn vif_xx_yy_xy(
    x: &[f32],
    y: &[f32],
    xx: &mut [f32],
    yy: &mut [f32],
    xy: &mut [f32],
    w: usize,
    h: usize,
) {
    for i in 0..h {
        for j in 0..w {
            let xval = x[i * w + j];
            let yval = y[i * w + j];
            xx[i * w + j] = xval * xval;
            yy[i * w + j] = yval * yval;
            xy[i * w + j] = xval * yval;
        }
    }
}

/// The 13 float work buffers of `compute_vif2()`.
#[derive(Default)]
struct VifBufs {
    ref_scale: Vec<f32>,
    main_scale: Vec<f32>,
    ref_sq: Vec<f32>,
    main_sq: Vec<f32>,
    ref_main: Vec<f32>,
    mu1: Vec<f32>,
    mu2: Vec<f32>,
    mu1_sq: Vec<f32>,
    mu2_sq: Vec<f32>,
    mu1_mu2: Vec<f32>,
    ref_sq_filt: Vec<f32>,
    main_sq_filt: Vec<f32>,
    ref_main_filt: Vec<f32>,
}

/// `compute_vif2()` for one thread.
fn compute_vif2(
    ref_in: &[f32],
    main_in: &[f32],
    w0: usize,
    h0: usize,
    score: &mut [f32; 4],
    bufs: &mut VifBufs,
    temp: &mut [f32],
) {
    let VifBufs {
        ref_scale,
        main_scale,
        ref_sq,
        main_sq,
        ref_main,
        mu1,
        mu2,
        mu1_sq,
        mu2_sq,
        mu1_mu2,
        ref_sq_filt,
        main_sq_filt,
        ref_main_filt,
    } = bufs;
    let mut curr_ref_scale: &[f32] = ref_in;
    let mut curr_main_scale: &[f32] = main_in;
    let mut curr_ref_stride = w0;
    let mut curr_main_stride = w0;
    let mut w = w0;
    let mut h = h0;

    for scale in 0..4 {
        let filter = &VIF_FILTER1D_TABLE[scale];
        let filter_width = VIF_FILTER1D_WIDTH[scale];
        let buf_valid_w = w;
        let buf_valid_h = h;

        if scale > 0 {
            vif_filter1d(
                filter,
                curr_ref_scale,
                mu1,
                temp,
                w,
                h,
                curr_ref_stride,
                w,
                filter_width,
            );
            vif_filter1d(
                filter,
                curr_main_scale,
                mu2,
                temp,
                w,
                h,
                curr_main_stride,
                w,
                filter_width,
            );
            vif_dec2(mu1, ref_scale, buf_valid_w, buf_valid_h, w, w);
            vif_dec2(mu2, main_scale, buf_valid_w, buf_valid_h, w, w);

            w = buf_valid_w / 2;
            h = buf_valid_h / 2;

            curr_ref_scale = ref_scale;
            curr_main_scale = main_scale;
            curr_ref_stride = w;
            curr_main_stride = w;
        }

        vif_filter1d(
            filter,
            curr_ref_scale,
            mu1,
            temp,
            w,
            h,
            curr_ref_stride,
            w,
            filter_width,
        );
        vif_filter1d(
            filter,
            curr_main_scale,
            mu2,
            temp,
            w,
            h,
            curr_main_stride,
            w,
            filter_width,
        );

        vif_xx_yy_xy(mu1, mu2, mu1_sq, mu2_sq, mu1_mu2, w, h);
        vif_xx_yy_xy(
            curr_ref_scale,
            curr_main_scale,
            ref_sq,
            main_sq,
            ref_main,
            w,
            h,
        );

        vif_filter1d(filter, ref_sq, ref_sq_filt, temp, w, h, w, w, filter_width);
        vif_filter1d(
            filter,
            main_sq,
            main_sq_filt,
            temp,
            w,
            h,
            w,
            w,
            filter_width,
        );
        vif_filter1d(
            filter,
            ref_main,
            ref_main_filt,
            temp,
            w,
            h,
            w,
            w,
            filter_width,
        );

        let mut num = 0.0f32;
        let mut den = 0.0f32;
        vif_statistic(
            mu1_sq,
            mu2_sq,
            mu1_mu2,
            ref_sq_filt,
            main_sq_filt,
            ref_main_filt,
            &mut num,
            &mut den,
            w,
            h,
        );
        score[scale] = if den <= f32::EPSILON { 1.0 } else { num / den };
    }
}

/// `vf_vif.c`.
pub struct VifFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Per-scale running sum (`vif_sum[4]`).
    pub vif_sum: [f64; 4],
    /// Per-scale minimum (`vif_min[4]`).
    pub vif_min: [f64; 4],
    /// Per-scale maximum (`vif_max[4]`).
    pub vif_max: [f64; 4],
    /// Number of processed frames.
    pub nb_frames: u64,
    /// `factor = 1 / (1 << (depth - 8))`.
    pub factor: f32,
    ref_data: Vec<f32>,
    main_data: Vec<f32>,
    bufs: VifBufs,
    temp: Vec<f32>,
    width: usize,
    height: usize,
    depth: i32,
    format: i32,
    configured: bool,
}

impl VifFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            vif_sum: [0.0; 4],
            vif_min: [f64::MAX; 4],
            vif_max: [-f64::MAX; 4],
            nb_frames: 0,
            factor: 1.0,
            ref_data: Vec::new(),
            main_data: Vec::new(),
            bufs: VifBufs::default(),
            temp: Vec::new(),
            width: 0,
            height: 0,
            depth: 8,
            format: -1,
            configured: false,
        });
        walk_opts(args, &[], |_key, _val| Err(EINVAL))?;
        for pad in &mut s.in_pads {
            pad.formats = Self::formats();
        }
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        VIF_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input_ref()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, VIF_FORMATS) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.width = link.w.max(0) as usize;
        self.height = link.h.max(0) as usize;
        self.factor = 1.0 / (1 << (self.depth - 8)) as f32;
        let n = self.width * self.height;
        self.ref_data = vec![0.0; n];
        self.main_data = vec![0.0; n];
        self.bufs = VifBufs {
            ref_scale: vec![0.0; n],
            main_scale: vec![0.0; n],
            ref_sq: vec![0.0; n],
            main_sq: vec![0.0; n],
            ref_main: vec![0.0; n],
            mu1: vec![0.0; n],
            mu2: vec![0.0; n],
            mu1_sq: vec![0.0; n],
            mu2_sq: vec![0.0; n],
            mu1_mu2: vec![0.0; n],
            ref_sq_filt: vec![0.0; n],
            main_sq_filt: vec![0.0; n],
            ref_main_filt: vec![0.0; n],
        };
        self.temp = vec![0.0; self.width];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `offset_8bit` / `offset_16bit`: only plane 0 is used.
    fn offset_frame(&mut self, main: &AVFrame, reference: &AVFrame) {
        let w = self.width;
        let h = self.height;
        let factor = self.factor;
        let depth = self.depth;
        let mls = main.linesize[0].max(0) as usize;
        let rls = reference.linesize[0].max(0) as usize;
        let mp = main.plane(0);
        let rp = reference.plane(0);
        for i in 0..h {
            for j in 0..w {
                let (mv, rv) = if depth <= 8 {
                    (f32::from(mp[i * mls + j]), f32::from(rp[i * rls + j]))
                } else {
                    let m = u16::from_le_bytes([mp[i * mls + 2 * j], mp[i * mls + 2 * j + 1]]);
                    let r = u16::from_le_bytes([rp[i * rls + 2 * j], rp[i * rls + 2 * j + 1]]);
                    (f32::from(m), f32::from(r))
                };
                self.main_data[i * w + j] = mv * factor - 128.0;
                self.ref_data[i * w + j] = rv * factor - 128.0;
            }
        }
    }

    /// `do_vif()`: one main/reference pair.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if frames.len() < 2 {
            return Err(EINVAL);
        }
        let (main, reference) = (&frames[0], &frames[1]);
        if main.width != reference.width || main.height != reference.height {
            return Err(EINVAL);
        }
        if !self.configured {
            let mut link = Link::new(MEDIA_VIDEO);
            link.w = reference.width;
            link.h = reference.height;
            link.format = reference.format;
            self.setup(&link)?;
        }
        self.offset_frame(main, reference);
        let mut score = [0.0f32; 4];
        compute_vif2(
            &self.ref_data,
            &self.main_data,
            self.width,
            self.height,
            &mut score,
            &mut self.bufs,
            &mut self.temp,
        );
        let mut out = main.clone_ref();
        for i in 0..4 {
            let key = format!("lavfi.vif.scale.{i}");
            let value = format!("{:.6}", f64::from(score[i]));
            av_dict_set(&mut out.metadata, Some(&key), Some(&value), 0);
            self.vif_min[i] = self.vif_min[i].min(f64::from(score[i]));
            self.vif_max[i] = self.vif_max[i].max(f64::from(score[i]));
            self.vif_sum[i] += f64::from(score[i]);
        }
        self.nb_frames += 1;
        Ok(out)
    }

    /// `uninit()`'s summary log lines (without the av_log prefix).
    #[must_use]
    pub fn log_lines(&self) -> Vec<String> {
        if self.nb_frames == 0 {
            return Vec::new();
        }
        (0..4)
            .map(|i| {
                format!(
                    "VIF scale={} average:{} min:{}: max:{}",
                    i,
                    c_printf_f(self.vif_sum[i] / self.nb_frames as f64),
                    c_printf_f(self.vif_min[i]),
                    c_printf_f(self.vif_max[i])
                )
            })
            .collect()
    }
}

impl FilterInstance for VifFilter {
    fn name(&self) -> &str {
        "vif"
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
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Multi-input filter: driven through filter_frames().
        Ok(frame)
    }
}

// =================================================================== xpsnr
//
// Port of `vf_xpsnr.c` (+ `psnr.c` sse_line and `xpsnr.h`).

/// `xpsnr`'s `pix_fmts[]` list (LE names on this host).
pub const XPSNR_FORMATS: &[&str] = &[
    "gray",
    "gray9le",
    "gray10le",
    "gray12le",
    "gray14le",
    "gray16le",
    "yuv420p",
    "yuv422p",
    "yuv444p",
    "yuva420p",
    "yuva422p",
    "yuva444p",
    "yuv420p9le",
    "yuv422p9le",
    "yuv444p9le",
    "yuva420p9le",
    "yuva422p9le",
    "yuva444p9le",
    "yuv420p10le",
    "yuv422p10le",
    "yuv444p10le",
    "yuva420p10le",
    "yuva422p10le",
    "yuva444p10le",
    "yuv420p12le",
    "yuv422p12le",
    "yuv444p12le",
    "yuv420p14le",
    "yuv422p14le",
    "yuv444p14le",
    "yuv420p16le",
    "yuv422p16le",
    "yuv444p16le",
    "yuva420p16le",
    "yuva422p16le",
    "yuva444p16le",
    "yuv440p",
    "yuv411p",
    "yuv410p",
    "yuvj411p",
    "yuvj420p",
    "yuvj422p",
    "yuvj440p",
    "yuvj444p",
    "gbrp",
    "gbrp9le",
    "gbrp10le",
    "gbrp12le",
    "gbrp14le",
    "gbrp16le",
    "gbrap",
    "gbrap10le",
    "gbrap12le",
    "gbrap16le",
];

/// `XPSNR_GAMMA`.
const XPSNR_GAMMA: u64 = 2;

/// `sse_line_16bit()` from `psnr.c` (`ff_psnr_init(dsp, 15)` always picks it).
fn sse_line_16bit(main_line: &[i16], ref_line: &[i16], outw: usize) -> u64 {
    let mut m2 = 0u64;
    for j in 0..outw {
        let error = (i32::from(main_line[j]) - i32::from(ref_line[j])) as u32;
        m2 += u64::from(error.wrapping_mul(error));
    }
    m2
}

/// C `printf("%.4f")` including the non-finite spellings.
fn c_printf_4(v: f64) -> String {
    if v.is_nan() {
        if v.is_sign_negative() {
            "-nan".to_string()
        } else {
            "nan".to_string()
        }
    } else if v.is_infinite() {
        if v < 0.0 {
            "-inf".to_string()
        } else {
            "inf".to_string()
        }
    } else {
        format!("{v:.4}")
    }
}

/// One internal 16-bit plane: sample storage plus the stride in samples.
struct I16Plane {
    data: Vec<i16>,
    stride: usize,
    base: usize,
}

impl I16Plane {
    fn new(stride: usize, height: usize) -> Self {
        let base = 8usize;
        Self {
            data: vec![0; base + stride * height + 8],
            stride,
            base,
        }
    }
    fn set(&mut self, y: usize, x: usize, v: i16) {
        self.data[self.base + y * self.stride + x] = v;
    }
    fn slice(&self) -> &[i16] {
        &self.data
    }
}

/// `highds()` from `vf_xpsnr.c`.
fn highds(
    x_act: i32,
    y_act: i32,
    w_act: i32,
    h_act: i32,
    o_m0: &[i16],
    base: usize,
    o: i32,
) -> u64 {
    let mut sa_act = 0u64;
    let o = o as usize;
    let idx = |y: i32, x: i32| -> usize {
        (base as isize + y as isize * o as isize + x as isize) as usize
    };
    let mut y = y_act;
    while y < h_act {
        let mut x = x_act;
        while x < w_act {
            let f = 12
                * (i32::from(o_m0[idx(y, x)])
                    + i32::from(o_m0[idx(y, x + 1)])
                    + i32::from(o_m0[idx(y + 1, x)])
                    + i32::from(o_m0[idx(y + 1, x + 1)]))
                - 3 * (i32::from(o_m0[idx(y - 1, x)])
                    + i32::from(o_m0[idx(y - 1, x + 1)])
                    + i32::from(o_m0[idx(y + 2, x)])
                    + i32::from(o_m0[idx(y + 2, x + 1)]))
                - 3 * (i32::from(o_m0[idx(y, x - 1)])
                    + i32::from(o_m0[idx(y, x + 2)])
                    + i32::from(o_m0[idx(y + 1, x - 1)])
                    + i32::from(o_m0[idx(y + 1, x + 2)]))
                - 2 * (i32::from(o_m0[idx(y - 1, x - 1)])
                    + i32::from(o_m0[idx(y - 1, x + 2)])
                    + i32::from(o_m0[idx(y + 2, x - 1)])
                    + i32::from(o_m0[idx(y + 2, x + 2)]))
                - (i32::from(o_m0[idx(y - 2, x - 1)])
                    + i32::from(o_m0[idx(y - 2, x)])
                    + i32::from(o_m0[idx(y - 2, x + 1)])
                    + i32::from(o_m0[idx(y - 2, x + 2)])
                    + i32::from(o_m0[idx(y + 3, x - 1)])
                    + i32::from(o_m0[idx(y + 3, x)])
                    + i32::from(o_m0[idx(y + 3, x + 1)])
                    + i32::from(o_m0[idx(y + 3, x + 2)])
                    + i32::from(o_m0[idx(y - 1, x - 2)])
                    + i32::from(o_m0[idx(y, x - 2)])
                    + i32::from(o_m0[idx(y + 1, x - 2)])
                    + i32::from(o_m0[idx(y + 2, x - 2)])
                    + i32::from(o_m0[idx(y - 1, x + 3)])
                    + i32::from(o_m0[idx(y, x + 3)])
                    + i32::from(o_m0[idx(y + 1, x + 3)])
                    + i32::from(o_m0[idx(y + 2, x + 3)]));
            sa_act += f.unsigned_abs() as u64;
            x += 2;
        }
        y += 2;
    }
    sa_act
}

/// `diff1st()` from `vf_xpsnr.c`.
fn diff1st(w_act: u32, h_act: u32, o_m0: &[i16], o_m1: &mut [i16], base: usize, o: i32) -> u64 {
    let mut ta_act = 0u64;
    let o = o as usize;
    let idx = |y: usize, x: usize| -> usize { base + y * o + x };
    let mut y = 0usize;
    while (y as u32) < h_act {
        let mut x = 0usize;
        while (x as u32) < w_act {
            let t = i32::from(o_m0[idx(y, x)])
                + i32::from(o_m0[idx(y, x + 1)])
                + i32::from(o_m0[idx(y + 1, x)])
                + i32::from(o_m0[idx(y + 1, x + 1)])
                - (i32::from(o_m1[idx(y, x)])
                    + i32::from(o_m1[idx(y, x + 1)])
                    + i32::from(o_m1[idx(y + 1, x)])
                    + i32::from(o_m1[idx(y + 1, x + 1)]));
            ta_act += t.unsigned_abs() as u64;
            o_m1[idx(y, x)] = o_m0[idx(y, x)];
            o_m1[idx(y + 1, x)] = o_m0[idx(y + 1, x)];
            o_m1[idx(y, x + 1)] = o_m0[idx(y, x + 1)];
            o_m1[idx(y + 1, x + 1)] = o_m0[idx(y + 1, x + 1)];
            x += 2;
        }
        y += 2;
    }
    ta_act * XPSNR_GAMMA
}

/// `diff2nd()` from `vf_xpsnr.c`.
fn diff2nd(
    w_act: u32,
    h_act: u32,
    o_m0: &[i16],
    o_m1: &mut [i16],
    o_m2: &mut [i16],
    base: usize,
    o: i32,
) -> u64 {
    let mut ta_act = 0u64;
    let o = o as usize;
    let idx = |y: usize, x: usize| -> usize { base + y * o + x };
    let mut y = 0usize;
    while (y as u32) < h_act {
        let mut x = 0usize;
        while (x as u32) < w_act {
            let t = i32::from(o_m0[idx(y, x)])
                + i32::from(o_m0[idx(y, x + 1)])
                + i32::from(o_m0[idx(y + 1, x)])
                + i32::from(o_m0[idx(y + 1, x + 1)])
                - 2 * (i32::from(o_m1[idx(y, x)])
                    + i32::from(o_m1[idx(y, x + 1)])
                    + i32::from(o_m1[idx(y + 1, x)])
                    + i32::from(o_m1[idx(y + 1, x + 1)]))
                + i32::from(o_m2[idx(y, x)])
                + i32::from(o_m2[idx(y, x + 1)])
                + i32::from(o_m2[idx(y + 1, x)])
                + i32::from(o_m2[idx(y + 1, x + 1)]);
            ta_act += t.unsigned_abs() as u64;
            o_m2[idx(y, x)] = o_m1[idx(y, x)];
            o_m2[idx(y + 1, x)] = o_m1[idx(y + 1, x)];
            o_m2[idx(y, x + 1)] = o_m1[idx(y, x + 1)];
            o_m2[idx(y + 1, x + 1)] = o_m1[idx(y + 1, x + 1)];
            o_m1[idx(y, x)] = o_m0[idx(y, x)];
            o_m1[idx(y + 1, x)] = o_m0[idx(y + 1, x)];
            o_m1[idx(y, x + 1)] = o_m0[idx(y, x + 1)];
            o_m1[idx(y + 1, x + 1)] = o_m0[idx(y + 1, x + 1)];
            x += 2;
        }
        y += 2;
    }
    ta_act * XPSNR_GAMMA
}

/// `calc_squared_error()` over an `I16Plane`.
fn calc_squared_error(
    org: &I16Plane,
    org_off_y: usize,
    org_off_x: usize,
    rec: &I16Plane,
    rec_off_y: usize,
    rec_off_x: usize,
    block_width: usize,
    block_height: usize,
) -> u64 {
    let mut sse = 0u64;
    let org_base = org.base + org_off_y * org.stride + org_off_x;
    let rec_base = rec.base + rec_off_y * rec.stride + rec_off_x;
    for y in 0..block_height {
        let o_row = &org.data[org_base + y * org.stride..];
        let r_row = &rec.data[rec_base + y * rec.stride..];
        sse += sse_line_16bit(o_row, r_row, block_width);
    }
    sse
}

/// `get_avg_xpsnr()`.
fn get_avg_xpsnr(
    sqrt_wsse_val: f64,
    sum_xpsnr_val: f64,
    image_width: u32,
    image_height: u32,
    max_error_64: u64,
    num_frames_64: u64,
) -> f64 {
    if num_frames_64 == 0 {
        return f64::INFINITY;
    }
    if sqrt_wsse_val >= num_frames_64 as f64 {
        let avg_dist = sqrt_wsse_val / num_frames_64 as f64;
        let num64 = u64::from(image_width) * u64::from(image_height) * max_error_64;
        return 10.0 * ((num64 as f64) / (avg_dist * avg_dist)).log10();
    }
    sum_xpsnr_val / num_frames_64 as f64
}

/// `vf_xpsnr.c`.
pub struct XpsnrFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `stats_file` option (no AVIO sink: see `stats_text()`).
    pub stats_file: Option<String>,
    /// Packed bytes per sample (1 or 2).
    pub bpp: i32,
    /// Component depth.
    pub depth: i32,
    /// Component letters (`y u v` or `r g b`).
    pub comps: [char; 4],
    /// Number of compared components (max 3).
    pub num_comps: usize,
    /// Number of processed frames.
    pub num_frames_64: u64,
    /// Frame rate used for temporal-difference order.
    pub frame_rate: u32,
    /// `rgba_map[]`.
    pub rgba_map: [u8; 4],
    /// `is_rgb`.
    pub is_rgb: bool,
    /// Per-component running WSSE root sum.
    pub sum_wdist: [f64; 3],
    /// Per-component running XPSNR sum.
    pub sum_xpsnr: [f64; 3],
    /// Whether every per-frame XPSNR was infinite.
    pub and_is_inf: [bool; 3],
    /// `max_error_64`.
    pub max_error_64: u64,
    /// Per-plane dimensions.
    pub plane_width: [usize; 4],
    /// Per-plane dimensions.
    pub plane_height: [usize; 4],
    line_sizes: [i32; 4],
    sse_luma: Vec<f64>,
    weights: Vec<f64>,
    buf_org_m1: Vec<i16>,
    buf_org_m2: Vec<i16>,
    stats: String,
    format: i32,
    configured: bool,
}

impl XpsnrFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            stats_file: None,
            bpp: 1,
            depth: 8,
            comps: ['\0'; 4],
            num_comps: 0,
            num_frames_64: 0,
            frame_rate: 0,
            rgba_map: [0; 4],
            is_rgb: false,
            sum_wdist: [0.0; 3],
            sum_xpsnr: [0.0; 3],
            and_is_inf: [true; 3],
            max_error_64: 0,
            plane_width: [0; 4],
            plane_height: [0; 4],
            line_sizes: [0; 4],
            sse_luma: Vec::new(),
            weights: Vec::new(),
            buf_org_m1: Vec::new(),
            buf_org_m2: Vec::new(),
            stats: String::new(),
            format: -1,
            configured: false,
        });
        walk_opts(args, &["stats_file"], |key, val| {
            match key {
                "stats_file" | "f" => s.stats_file = Some(parse_string_opt(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        for pad in &mut s.in_pads {
            pad.formats = Self::formats();
        }
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        XPSNR_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input_ref()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, XPSNR_FORMATS) {
            return Err(EINVAL);
        }
        self.bpp = if d.comp[0].depth <= 8 { 1 } else { 2 };
        self.depth = d.comp[0].depth;
        self.max_error_64 = (1u64 << self.depth) - 1;
        self.max_error_64 *= self.max_error_64;
        self.frame_rate = if link.time_base.den != 0 && link.time_base.num != 0 {
            (link.time_base.den / link.time_base.num).max(0) as u32
        } else {
            0
        };
        self.num_comps = d.nb_components.clamp(0, 3) as usize;
        self.is_rgb = fill_rgba_map(&d).is_ok();
        if self.is_rgb {
            self.rgba_map = fill_rgba_map(&d)?;
        }
        self.comps[0] = if self.is_rgb { 'r' } else { 'y' };
        self.comps[1] = if self.is_rgb { 'g' } else { 'u' };
        self.comps[2] = if self.is_rgb { 'b' } else { 'v' };
        self.comps[3] = 'a';
        self.plane_width[1] = ceil_rshift(link.w, d.log2_chroma_w).max(0) as usize;
        self.plane_width[2] = self.plane_width[1];
        self.plane_width[0] = link.w.max(0) as usize;
        self.plane_width[3] = self.plane_width[0];
        self.plane_height[1] = ceil_rshift(link.h, d.log2_chroma_h).max(0) as usize;
        self.plane_height[2] = self.plane_height[1];
        self.plane_height[0] = link.h.max(0) as usize;
        self.plane_height[3] = self.plane_height[0];
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// Build the internal 16-bit planes exactly as `do_xpsnr()` does.
    fn make_planes(
        &mut self,
        master: &AVFrame,
        reference: &AVFrame,
    ) -> ([I16Plane; 4], [I16Plane; 4]) {
        let mut org: [I16Plane; 4] = std::array::from_fn(|_| I16Plane::new(1, 1));
        let mut rec: [I16Plane; 4] = std::array::from_fn(|_| I16Plane::new(1, 1));
        for c in 0..self.num_comps {
            self.line_sizes[c] = master.linesize[c];
            let h = self.plane_height[c];
            let w = self.plane_width[c];
            let mls = master.linesize[c].max(0) as usize;
            let rls = reference.linesize[c].max(0) as usize;
            let stride_org = if self.bpp == 1 { w } else { mls / 2 };
            let stride_rec = w;
            let mut po = I16Plane::new(stride_org.max(1), h);
            let mut pr = I16Plane::new(stride_rec.max(1), h);
            let mp = master.plane(c);
            let rp = reference.plane(c);
            if self.bpp == 1 {
                for y in 0..h {
                    for x in 0..w {
                        po.set(y, x, i16::from(mp[y * mls + x]));
                        pr.set(y, x, i16::from(rp[y * rls + x]));
                    }
                }
            } else {
                for y in 0..h {
                    for x in 0..w {
                        let m = u16::from_le_bytes([mp[y * mls + 2 * x], mp[y * mls + 2 * x + 1]]);
                        let r = u16::from_le_bytes([rp[y * rls + 2 * x], rp[y * rls + 2 * x + 1]]);
                        po.set(y, x, m as i16);
                        pr.set(y, x, r as i16);
                    }
                }
            }
            org[c] = po;
            rec[c] = pr;
        }
        (org, rec)
    }

    /// `calc_squared_error_and_weight()`.
    fn calc_squared_error_and_weight(
        &self,
        org: &I16Plane,
        org_m1: &mut [i16],
        org_m2: &mut [i16],
        rec: &I16Plane,
        offset_x: usize,
        offset_y: usize,
        block_width: usize,
        block_height: usize,
        ms_act: &mut f64,
    ) -> f64 {
        let o = org.stride as i32;
        let o_base = org.base + offset_y * org.stride + offset_x;
        let m1_base = offset_y * org.stride + offset_x;
        let m2_base = offset_y * org.stride + offset_x;
        let b_val: i32 = if self.plane_width[0] * self.plane_height[0] > 2048 * 1152 {
            2
        } else {
            1
        };
        let x_act = if offset_x > 0 { 0 } else { b_val };
        let y_act = if offset_y > 0 { 0 } else { b_val };
        let w_act = if offset_x + block_width < self.plane_width[0] {
            block_width as i32
        } else {
            block_width as i32 - b_val
        };
        let h_act = if offset_y + block_height < self.plane_height[0] {
            block_height as i32
        } else {
            block_height as i32 - b_val
        };

        let sse = calc_squared_error(
            org,
            offset_y,
            offset_x,
            rec,
            offset_y,
            offset_x,
            block_width,
            block_height,
        ) as f64;
        let mut sa_act = 0u64;
        let mut ta_act = 0u64;

        if w_act <= x_act || h_act <= y_act {
            return sse;
        }

        if b_val > 1 {
            if w_act > 12 {
                sa_act = highds(x_act, y_act, w_act, h_act, org.slice(), o_base, o);
            } else {
                // Upstream drops the result here (missing assignment).
                let _ = highds(x_act, y_act, w_act, h_act, org.slice(), o_base, o);
            }
        } else {
            let at = |y: i32, x: i32| -> i32 {
                i32::from(
                    org.slice()[(o_base as isize + y as isize * o as isize + x as isize) as usize],
                )
            };
            for y in y_act..h_act {
                for x in x_act..w_act {
                    let f = 12 * at(y, x)
                        - 2 * (at(y, x - 1) + at(y, x + 1) + at(y - 1, x) + at(y + 1, x))
                        - (at(y - 1, x - 1)
                            + at(y - 1, x + 1)
                            + at(y + 1, x - 1)
                            + at(y + 1, x + 1));
                    sa_act += f.unsigned_abs() as u64;
                }
            }
        }

        *ms_act = sa_act as f64 / ((w_act - x_act) as f64 * (h_act - y_act) as f64);

        if b_val > 1 {
            if self.frame_rate < 32 {
                ta_act = diff1st(
                    block_width as u32,
                    block_height as u32,
                    org.slice(),
                    org_m1,
                    m1_base,
                    o,
                );
            } else {
                ta_act = diff2nd(
                    block_width as u32,
                    block_height as u32,
                    org.slice(),
                    org_m1,
                    org_m2,
                    m1_base,
                    o,
                );
            }
        } else if self.frame_rate < 32 {
            for y in 0..block_height {
                for x in 0..block_width {
                    let t = i32::from(org.slice()[o_base + y * org.stride + x])
                        - i32::from(org_m1[m1_base + y * org.stride + x]);
                    ta_act += XPSNR_GAMMA * t.unsigned_abs() as u64;
                    org_m1[m1_base + y * org.stride + x] = org.slice()[o_base + y * org.stride + x];
                }
            }
        } else {
            for y in 0..block_height {
                for x in 0..block_width {
                    let t = i32::from(org.slice()[o_base + y * org.stride + x])
                        - 2 * i32::from(org_m1[m1_base + y * org.stride + x])
                        + i32::from(org_m2[m2_base + y * org.stride + x]);
                    ta_act += XPSNR_GAMMA * t.unsigned_abs() as u64;
                    org_m2[m2_base + y * org.stride + x] = org_m1[m1_base + y * org.stride + x];
                    org_m1[m1_base + y * org.stride + x] = org.slice()[o_base + y * org.stride + x];
                }
            }
        }

        *ms_act += ta_act as f64 / (block_width as f64 * block_height as f64);
        if *ms_act < (1u64 << (self.depth - 6)) as f64 {
            *ms_act = (1u64 << (self.depth - 6)) as f64;
        }
        *ms_act *= *ms_act;
        sse
    }

    /// `get_wsse()`.
    fn get_wsse(
        &mut self,
        org: &[I16Plane; 4],
        org_m1: &mut [i16],
        org_m2: &mut [i16],
        rec: &[I16Plane; 4],
        wsse64: &mut [u64; 3],
    ) -> Result<(), i32> {
        let w = self.plane_width[0];
        let h = self.plane_height[0];
        if self.depth < 6
            || self.depth > 16
            || self.num_comps == 0
            || self.num_comps > 3
            || w == 0
            || h == 0
        {
            return Err(EINVAL);
        }
        let r = (w * h) as f64 / (3840.0 * 2160.0);
        let b = (4 * (32.0 * r.sqrt() + 0.5) as i32).max(1) as usize;
        let w_blk = (w + b - 1) / b;
        let h_blk = (h + b - 1) / b;
        let avg_act = (16.0 * (1u64 << (2 * self.depth - 9)) as f64 / r.max(0.00001).sqrt()).sqrt();

        let nblk = w_blk * h_blk;
        self.sse_luma = vec![0.0; nblk];
        self.weights = vec![0.0; nblk];

        if b >= 4 {
            let mut idx_blk = 0usize;
            let mut y = 0usize;
            while y < h {
                let block_height = (y + b).min(h) - y;
                let mut x = 0usize;
                while x < w {
                    let block_width = (x + b).min(w) - x;
                    let mut ms_act = 1.0f64;
                    let sse = self.calc_squared_error_and_weight(
                        &org[0],
                        org_m1,
                        org_m2,
                        &rec[0],
                        x,
                        y,
                        block_width,
                        block_height,
                        &mut ms_act,
                    );
                    self.sse_luma[idx_blk] = sse;
                    self.weights[idx_blk] = 1.0 / ms_act.sqrt();

                    if w * h <= 640 * 480 {
                        let mut ms_act_prev;
                        if x == 0 {
                            ms_act_prev = if idx_blk > 1 {
                                self.weights[idx_blk - 2]
                            } else {
                                0.0
                            };
                        } else {
                            ms_act_prev = if x > b {
                                self.weights[idx_blk - 2].max(self.weights[idx_blk])
                            } else {
                                self.weights[idx_blk]
                            };
                        }
                        if idx_blk > w_blk {
                            ms_act_prev = ms_act_prev.max(self.weights[idx_blk - 1 - w_blk]);
                        }
                        if idx_blk > 0 && self.weights[idx_blk - 1] > ms_act_prev {
                            self.weights[idx_blk - 1] = ms_act_prev;
                        }
                        if x + b >= w && y + b >= h && idx_blk > w_blk {
                            ms_act_prev =
                                self.weights[idx_blk - 1].max(self.weights[idx_blk - w_blk]);
                            if self.weights[idx_blk] > ms_act_prev {
                                self.weights[idx_blk] = ms_act_prev;
                            }
                        }
                    }
                    idx_blk += 1;
                    x += b;
                }
                y += b;
            }
            let mut wsse_luma = 0.0f64;
            let mut idx_blk = 0usize;
            let mut y = 0usize;
            while y < h {
                let mut x = 0usize;
                while x < w {
                    wsse_luma += self.sse_luma[idx_blk] * self.weights[idx_blk];
                    idx_blk += 1;
                    x += b;
                }
                y += b;
            }
            wsse64[0] = if wsse_luma <= 0.0 {
                0
            } else {
                (wsse_luma * avg_act + 0.5) as u64
            };
        }

        for c in 0..self.num_comps {
            let w_pln = self.plane_width[c];
            let h_pln = self.plane_height[c];
            if b < 4 {
                wsse64[c] = calc_squared_error(&org[c], 0, 0, &rec[c], 0, 0, w_pln, h_pln);
            } else if c > 0 {
                let bx = (b * w_pln) / w;
                let by = (b * h_pln) / h;
                let mut wsse_chroma = 0.0f64;
                let mut idx_blk = 0usize;
                let mut y = 0usize;
                while y < h_pln {
                    let block_height = (y + by).min(h_pln) - y;
                    let mut x = 0usize;
                    while x < w_pln {
                        let block_width = (x + bx).min(w_pln) - x;
                        let wgt = self.weights.get(idx_blk).copied().unwrap_or(0.0);
                        wsse_chroma += calc_squared_error(
                            &org[c],
                            y,
                            x,
                            &rec[c],
                            y,
                            x,
                            block_width,
                            block_height,
                        ) as f64
                            * wgt;
                        idx_blk += 1;
                        x += bx;
                    }
                    y += by;
                }
                wsse64[c] = if wsse_chroma <= 0.0 {
                    0
                } else {
                    (wsse_chroma * avg_act + 0.5) as u64
                };
            }
        }
        Ok(())
    }

    /// `do_xpsnr()` on a main/reference pair.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if frames.len() < 2 {
            return Err(EINVAL);
        }
        let (master, reference) = (&frames[0], &frames[1]);
        if master.width != reference.width || master.height != reference.height {
            return Err(EINVAL);
        }
        if master.format != reference.format {
            return Err(EINVAL);
        }
        if !self.configured {
            let mut link = Link::new(MEDIA_VIDEO);
            link.w = reference.width;
            link.h = reference.height;
            link.format = reference.format;
            link.time_base = reference.time_base;
            self.setup(&link)?;
        }

        let (org, rec) = self.make_planes(master, reference);
        let ph = self.plane_height[0];
        let stride_org_bpp = if self.bpp == 1 {
            self.plane_width[0]
        } else {
            self.line_sizes[0].max(0) as usize / self.bpp as usize
        };
        if self.buf_org_m1.len() < stride_org_bpp * ph + 16 {
            self.buf_org_m1 = vec![0; stride_org_bpp * ph + 16];
            self.buf_org_m2 = vec![0; stride_org_bpp * ph + 16];
        }
        let mut m1 = std::mem::take(&mut self.buf_org_m1);
        let mut m2 = std::mem::take(&mut self.buf_org_m2);
        let mut wsse64 = [0u64; 3];
        self.get_wsse(&org, &mut m1, &mut m2, &rec, &mut wsse64)?;
        self.buf_org_m1 = m1;
        self.buf_org_m2 = m2;

        let mut out = master.clone_ref();
        let mut cur_xpsnr = [f64::INFINITY; 3];
        for c in 0..self.num_comps {
            let sqrt_wsse = (wsse64[c] as f64).sqrt();
            cur_xpsnr[c] = get_avg_xpsnr(
                sqrt_wsse,
                f64::INFINITY,
                self.plane_width[c] as u32,
                self.plane_height[c] as u32,
                self.max_error_64,
                1,
            );
            self.sum_wdist[c] += sqrt_wsse;
            self.sum_xpsnr[c] += cur_xpsnr[c];
            self.and_is_inf[c] &= cur_xpsnr[c].is_infinite();
        }
        self.num_frames_64 += 1;

        for j in 0..self.num_comps {
            let c = if self.is_rgb {
                self.rgba_map[j] as usize
            } else {
                j
            };
            let key = format!("lavfi.xpsnr.xpsnr.{}", self.comps[j]);
            let value = c_printf_f(f64::from(cur_xpsnr[c] as f32));
            av_dict_set(&mut out.metadata, Some(&key), Some(&value), 0);
        }

        if self.stats_file.is_some() {
            self.stats.push_str(&format!("n: {:4}", self.num_frames_64));
            for c in 0..self.num_comps {
                self.stats.push_str(&format!(
                    "  XPSNR {}: {}",
                    self.comps[c],
                    c_printf_4(cur_xpsnr[c])
                ));
            }
            self.stats.push('\n');
        }
        Ok(out)
    }

    /// The stats file text (`stats_text()`), including `uninit()`'s average
    /// block.
    #[must_use]
    pub fn stats_text(&self) -> String {
        let mut t = self.stats.clone();
        if self.stats_file.is_some() && self.num_frames_64 > 0 {
            let xpsnr_luma = get_avg_xpsnr(
                self.sum_wdist[0],
                self.sum_xpsnr[0],
                self.plane_width[0] as u32,
                self.plane_height[0] as u32,
                self.max_error_64,
                self.num_frames_64,
            );
            t.push_str(&format!(
                "\nXPSNR average, {} frames  {}: {}",
                self.num_frames_64,
                self.comps[0],
                c_printf_4(xpsnr_luma)
            ));
            let mut xpsnr_min = xpsnr_luma;
            for c in 1..self.num_comps {
                let v = get_avg_xpsnr(
                    self.sum_wdist[c],
                    self.sum_xpsnr[c],
                    self.plane_width[c] as u32,
                    self.plane_height[c] as u32,
                    self.max_error_64,
                    self.num_frames_64,
                );
                if xpsnr_min > v {
                    xpsnr_min = v;
                }
                t.push_str(&format!("  {}: {}", self.comps[c], c_printf_4(v)));
            }
            if self.num_comps > 1 {
                t.push_str(&format!("  (minimum: {})\n", c_printf_4(xpsnr_min)));
            } else {
                t.push('\n');
            }
        }
        t
    }

    /// `uninit()`'s summary log line (without the av_log prefix), if any
    /// frame was processed.
    #[must_use]
    pub fn log_line(&self) -> Option<String> {
        if self.num_frames_64 == 0 {
            return None;
        }
        let xpsnr_luma = get_avg_xpsnr(
            self.sum_wdist[0],
            self.sum_xpsnr[0],
            self.plane_width[0] as u32,
            self.plane_height[0] as u32,
            self.max_error_64,
            self.num_frames_64,
        );
        let mut line = format!("XPSNR  {}: {}", self.comps[0], c_printf_4(xpsnr_luma));
        let mut xpsnr_min = xpsnr_luma;
        for c in 1..self.num_comps {
            let v = get_avg_xpsnr(
                self.sum_wdist[c],
                self.sum_xpsnr[c],
                self.plane_width[c] as u32,
                self.plane_height[c] as u32,
                self.max_error_64,
                self.num_frames_64,
            );
            if xpsnr_min > v {
                xpsnr_min = v;
            }
            line.push_str(&format!("  {}: {}", self.comps[c], c_printf_4(v)));
        }
        if self.num_comps > 1 {
            line.push_str(&format!("  (minimum: {})", c_printf_4(xpsnr_min)));
        }
        Some(line)
    }
}

impl FilterInstance for XpsnrFilter {
    fn name(&self) -> &str {
        "xpsnr"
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
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Multi-input filter: driven through filter_frames().
        Ok(frame)
    }
}

// ============================================================= vmafmotion
//
// Port of `vf_vmafmotion.c` (+ `vmaf_motion.h`).

const VMAF_FILTER_5: [f32; 5] = [
    0.054488685,
    0.244201342,
    0.402619947,
    0.244201342,
    0.054488685,
];

const VMAF_BIT_SHIFT: u32 = 15;

/// `vmafmotion`'s runtime format list (query_formats()).
#[must_use]
pub fn vmafmotion_formats() -> Vec<i32> {
    let big_endian = cfg!(target_endian = "big");
    let mut out = Vec::new();
    for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        let Some(desc) = av_pix_fmt_desc_get(fmt) else {
            continue;
        };
        let depth = desc.comp[0].depth;
        if desc.flags
            & (AV_PIX_FMT_FLAG_RGB
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BITSTREAM
                | rustmpeg_util::AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            continue;
        }
        if desc.flags & AV_PIX_FMT_FLAG_PLANAR == 0 && desc.nb_components != 1 {
            continue;
        }
        if !((desc.flags & AV_PIX_FMT_FLAG_BE != 0) == big_endian) && depth != 8 {
            continue;
        }
        if depth != 8 && depth != 10 {
            continue;
        }
        out.push(fmt);
    }
    out
}

/// `convolution_y` for the 8-bit template.
fn vmaf_convolution_y8(
    filter: &[u16; 5],
    src: &[u8],
    src_stride: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    let radius = 2i32;
    let borders_top = radius;
    let borders_bottom = h as i32 - (5 - radius);
    for i in 0..borders_top {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut i_tap = (i - radius + k as i32).unsigned_abs() as i32;
                if i_tap >= h as i32 {
                    i_tap = h as i32 - (i_tap - h as i32 + 1);
                }
                sum += i32::from(filter[k]) * i32::from(src[i_tap as usize * src_stride + j]);
            }
            dst[i as usize * dst_stride + j] = (sum >> 8) as u16;
        }
    }
    for i in borders_top..borders_bottom {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                sum += i32::from(filter[k])
                    * i32::from(src[(i - radius + k as i32) as usize * src_stride + j]);
            }
            dst[i as usize * dst_stride + j] = (sum >> 8) as u16;
        }
    }
    for i in borders_bottom..h as i32 {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut i_tap = (i - radius + k as i32).unsigned_abs() as i32;
                if i_tap >= h as i32 {
                    i_tap = h as i32 - (i_tap - h as i32 + 1);
                }
                sum += i32::from(filter[k]) * i32::from(src[i_tap as usize * src_stride + j]);
            }
            dst[i as usize * dst_stride + j] = (sum >> 8) as u16;
        }
    }
}

/// `convolution_y` for the 10-bit template.
fn vmaf_convolution_y10(
    filter: &[u16; 5],
    src: &[u8],
    src_stride_bytes: usize,
    dst: &mut [u16],
    dst_stride: usize,
    w: usize,
    h: usize,
) {
    let src_stride = src_stride_bytes / 2;
    let sample = |i: usize, j: usize| -> i32 {
        let o = i * src_stride * 2 + 2 * j;
        i32::from(u16::from_le_bytes([src[o], src[o + 1]]))
    };
    let radius = 2i32;
    let borders_top = radius;
    let borders_bottom = h as i32 - (5 - radius);
    for i in 0..borders_top {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut i_tap = (i - radius + k as i32).unsigned_abs() as i32;
                if i_tap >= h as i32 {
                    i_tap = h as i32 - (i_tap - h as i32 + 1);
                }
                sum += i32::from(filter[k]) * sample(i_tap as usize, j);
            }
            dst[i as usize * dst_stride + j] = (sum >> 10) as u16;
        }
    }
    for i in borders_top..borders_bottom {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                sum += i32::from(filter[k]) * sample((i - radius + k as i32) as usize, j);
            }
            dst[i as usize * dst_stride + j] = (sum >> 10) as u16;
        }
    }
    for i in borders_bottom..h as i32 {
        for j in 0..w {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut i_tap = (i - radius + k as i32).unsigned_abs() as i32;
                if i_tap >= h as i32 {
                    i_tap = h as i32 - (i_tap - h as i32 + 1);
                }
                sum += i32::from(filter[k]) * sample(i_tap as usize, j);
            }
            dst[i as usize * dst_stride + j] = (sum >> 10) as u16;
        }
    }
}

/// `convolution_x`.
fn vmaf_convolution_x(
    filter: &[u16; 5],
    src: &[u16],
    dst: &mut [u16],
    w: usize,
    h: usize,
    src_stride: usize,
    dst_stride: usize,
) {
    let radius = 2i32;
    let borders_left = radius;
    let borders_right = w as i32 - (5 - radius);
    for i in 0..h {
        for j in 0..borders_left {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut j_tap = (j - radius + k as i32).unsigned_abs() as i32;
                if j_tap >= w as i32 {
                    j_tap = w as i32 - (j_tap - w as i32 + 1);
                }
                sum += i32::from(filter[k]) * i32::from(src[i * src_stride + j_tap as usize]);
            }
            dst[i * dst_stride + j as usize] = (sum >> VMAF_BIT_SHIFT) as u16;
        }
        for j in borders_left..borders_right {
            let mut sum = 0i32;
            for k in 0..5usize {
                sum += i32::from(filter[k])
                    * i32::from(src[i * src_stride + (j - radius + k as i32) as usize]);
            }
            dst[i * dst_stride + j as usize] = (sum >> VMAF_BIT_SHIFT) as u16;
        }
        for j in borders_right..w as i32 {
            let mut sum = 0i32;
            for k in 0..5usize {
                let mut j_tap = (j - radius + k as i32).unsigned_abs() as i32;
                if j_tap >= w as i32 {
                    j_tap = w as i32 - (j_tap - w as i32 + 1);
                }
                sum += i32::from(filter[k]) * i32::from(src[i * src_stride + j_tap as usize]);
            }
            dst[i * dst_stride + j as usize] = (sum >> VMAF_BIT_SHIFT) as u16;
        }
    }
}

/// `image_sad()`.
fn image_sad(
    img1: &[u16],
    img2: &[u16],
    w: usize,
    h: usize,
    img1_stride: usize,
    img2_stride: usize,
) -> u64 {
    let mut sum = 0u64;
    for i in 0..h {
        for j in 0..w {
            sum += u64::from(
                (i32::from(img1[i * img1_stride + j]) - i32::from(img2[i * img2_stride + j]))
                    .unsigned_abs(),
            );
        }
    }
    sum
}

/// `vf_vmafmotion.c`.
pub struct VmafMotionFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `stats_file` option (in-memory text output).
    pub stats_file: Option<String>,
    /// Input width.
    pub width: i32,
    /// Input height.
    pub height: i32,
    /// Aligned line size in bytes (`FFALIGN(w * 2, 32)`).
    pub stride: usize,
    /// Fixed-point 5-tap filter.
    pub filter: [u16; 5],
    /// Rolling blur buffers (`blur_data[2]`).
    pub blur_data: [Vec<u16>; 2],
    /// Temporary vertical-filter buffer.
    pub temp_data: Vec<u16>,
    /// Sum of per-frame motion scores.
    pub motion_sum: f64,
    /// Number of processed frames.
    pub nb_frames: u64,
    stats: String,
    depth: i32,
    format: i32,
    configured: bool,
}

impl VmafMotionFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("reference", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            stats_file: None,
            width: 0,
            height: 0,
            stride: 0,
            filter: [0; 5],
            blur_data: [Vec::new(), Vec::new()],
            temp_data: Vec::new(),
            motion_sum: 0.0,
            nb_frames: 0,
            stats: String::new(),
            depth: 8,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["stats_file"], |key, val| {
            match key {
                "stats_file" => s.stats_file = Some(parse_string_opt(val)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        for pad in &mut s.in_pads {
            pad.formats = vmafmotion_formats();
        }
        Ok(s)
    }

    /// `ff_vmafmotion_init()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !vmafmotion_formats().contains(&link.format) {
            return Err(EINVAL);
        }
        if link.w < 3 || link.h < 3 {
            return Err(EINVAL);
        }
        self.width = link.w;
        self.height = link.h;
        self.depth = d.comp[0].depth;
        self.stride = (((link.w * 2) as usize) + 31) & !31usize;
        let n = self.stride / 2 * link.h as usize;
        self.blur_data = [vec![0u16; n], vec![0u16; n]];
        self.temp_data = vec![0u16; n];
        for i in 0..5 {
            // C: lrint(FILTER_5[i] * (1 << BIT_SHIFT)) - float product first.
            let prod = VMAF_FILTER_5[i] * (1u32 << VMAF_BIT_SHIFT) as f32;
            self.filter[i] = llrint(f64::from(prod)) as u16;
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `ff_vmafmotion_process()`.
    pub fn process_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let dst_stride = self.stride / 2;
        let mut temp = std::mem::take(&mut self.temp_data);
        let mut blur0 = std::mem::take(&mut self.blur_data[0]);
        if self.depth == 10 {
            vmaf_convolution_y10(
                &self.filter,
                frame.plane(0),
                frame.linesize[0].max(0) as usize,
                &mut temp,
                dst_stride,
                w,
                h,
            );
        } else {
            vmaf_convolution_y8(
                &self.filter,
                frame.plane(0),
                frame.linesize[0].max(0) as usize,
                &mut temp,
                dst_stride,
                w,
                h,
            );
        }
        vmaf_convolution_x(
            &self.filter,
            &temp,
            &mut blur0,
            w,
            h,
            dst_stride,
            dst_stride,
        );
        self.temp_data = temp;
        self.blur_data[0] = blur0;

        let score = if self.nb_frames == 0 {
            0.0
        } else {
            let sad = image_sad(
                &self.blur_data[1],
                &self.blur_data[0],
                w,
                h,
                dst_stride,
                dst_stride,
            );
            let den = (self.width as i64 * self.height as i64) << (VMAF_BIT_SHIFT - 8);
            (sad as f64 * 1.0) / den as f64
        };
        self.blur_data.swap(0, 1);
        self.nb_frames += 1;
        self.motion_sum += score;

        let mut out = frame;
        let key = "lavfi.vmafmotion.score";
        let value = format!("{:.2}", f64::from(score as f32));
        av_dict_set(&mut out.metadata, Some(key), Some(&value), 0);
        if self.stats_file.is_some() {
            self.stats
                .push_str(&format!("n:{} motion:{:.2}\n", self.nb_frames, score));
        }
        Ok(out)
    }

    /// The stats file text (`n:%lld motion:%0.2lf` lines).
    #[must_use]
    pub fn stats_text(&self) -> &str {
        &self.stats
    }

    /// `uninit()`'s average log line (without the av_log prefix).
    #[must_use]
    pub fn log_line(&self) -> Option<String> {
        if self.nb_frames == 0 {
            return None;
        }
        let avg = self.motion_sum / self.nb_frames as f64;
        Some(format!("VMAF Motion avg: {avg:.3}"))
    }
}

impl FilterInstance for VmafMotionFilter {
    fn name(&self) -> &str {
        "vmafmotion"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vmafmotion_formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process_frame(link, frame)
    }
}

// =================================================================== fsync
//
// Port of `vf_fsync.c`.

/// One `activate()` outcome.
enum FsyncStep {
    Output(AVFrame),
    Progress,
    NeedInput,
}

/// `vf_fsync.c`.
pub struct FsyncFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `file`/`f` option.
    pub filename: String,
    buf: [u8; 257],
    cur: usize,
    end: usize,
    src: Vec<u8>,
    src_pos: usize,
    eof: bool,
    /// The frame buffered for duplication, exactly `s->last_frame`.
    pub last_frame: Option<AVFrame>,
    /// Input pts to map to output pts.
    pub ptsi: i64,
    /// Output pts.
    pub pts: i64,
    /// Output time base numerator.
    pub tb_num: i32,
    /// Output time base denominator.
    pub tb_den: i32,
    queue: std::collections::VecDeque<AVFrame>,
}

impl FsyncFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            filename: String::new(),
            buf: [0; 257],
            cur: 0,
            end: 256,
            src: Vec::new(),
            src_pos: 0,
            eof: false,
            last_frame: None,
            ptsi: 0,
            pts: 0,
            tb_num: 0,
            tb_den: 0,
            queue: std::collections::VecDeque::new(),
        });
        walk_opts(args, &["file"], |key, val| {
            match key {
                "file" | "f" => s.filename = parse_string_opt(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `fsync_init()` + `fsync_config_props()` on an in-memory map file.
    /// The map text replaces the `avio_open(filename)` source.
    pub fn init_map(&mut self, map_text: &str) -> Result<(), i32> {
        self.src = map_text.as_bytes().to_vec();
        self.src_pos = 0;
        self.cur = 0;
        self.end = 256;
        self.buf = [0; 257];
        self.buf[self.end] = 0;
        self.eof = false;
        let ret = self.buf_fill()?;
        if ret < 0 {
            return Err(ret);
        }
        let ret = self.scan_line();
        if ret != 4 {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `buf_fill()`.
    fn buf_fill(&mut self) -> Result<i32, i32> {
        let num = self.end - self.cur;
        let avail = self.src.len() - self.src_pos;
        let n = num.min(avail);
        self.buf[self.cur..self.cur + n].copy_from_slice(&self.src[self.src_pos..self.src_pos + n]);
        self.src_pos += n;
        if n < num {
            self.buf[self.cur + n] = 0;
            self.eof = true;
        }
        if n == 0 && self.eof {
            return Err(rustmpeg_util::AVERROR_EOF);
        }
        Ok(n as i32)
    }

    /// `buf_reload()`.
    fn buf_reload(&mut self) -> Result<i32, i32> {
        let num = self.end - self.cur;
        for i in 0..num {
            self.buf[i] = self.buf[self.cur + i];
        }
        self.cur = num;
        let ret = self.buf_fill()?;
        self.cur = 0;
        Ok(ret)
    }

    /// `buf_skip_eol()`.
    fn buf_skip_eol(&mut self) {
        let mut i = self.cur;
        while i < self.end {
            if self.buf[i] != b'\n' {
                break;
            }
            i += 1;
        }
        self.cur = i;
    }

    /// `buf_get_line_count()`.
    fn buf_get_line_count(&self) -> i32 {
        let mut ret = 0i32;
        let mut i = self.cur;
        while i < self.end {
            if self.buf[i] == 0 || self.buf[i] == b'\n' {
                return ret;
            }
            ret += 1;
            i += 1;
        }
        -1
    }

    /// `buf_get_zero()` (`av_strnlen`).
    fn buf_get_zero(&self) -> usize {
        let max = self.end - self.cur;
        let mut n = 0usize;
        while n < max && self.buf[self.cur + n] != 0 {
            n += 1;
        }
        n
    }

    /// `av_sscanf(cur, "%"PRId64" %"PRId64" %d/%d", ...)`.
    fn scan_line(&mut self) -> i32 {
        let text: Vec<u8> = self.buf[self.cur..]
            .iter()
            .copied()
            .take_while(|b| *b != 0)
            .collect();
        let mut p = 0usize;
        let skip_ws = |p: &mut usize| {
            while *p < text.len() && (text[*p] as char).is_ascii_whitespace() {
                *p += 1;
            }
        };
        skip_ws(&mut p);
        let Some((v, n)) = scan_i64(&text[p..]) else {
            return 0;
        };
        self.ptsi = v;
        p += n;
        skip_ws(&mut p);
        let Some((v, n)) = scan_i64(&text[p..]) else {
            return 1;
        };
        self.pts = v;
        p += n;
        skip_ws(&mut p);
        let Some((v, n)) = scan_i32(&text[p..]) else {
            return 2;
        };
        self.tb_num = v;
        p += n;
        if p >= text.len() || text[p] != b'/' {
            return 3;
        }
        p += 1;
        let Some((v, n)) = scan_i32(&text[p..]) else {
            return 3;
        };
        self.tb_den = v;
        p += n;
        let _ = p;
        4
    }

    /// One iteration of `activate()` after the buffer bookkeeping.
    fn step(&mut self) -> Result<FsyncStep, i32> {
        self.buf_skip_eol();
        let mut line_count = self.buf_get_line_count();
        if line_count < 0 {
            let ret = self.buf_reload()?;
            let _ = ret;
            line_count = self.buf_get_line_count();
            if line_count < 0 {
                return Err(-1);
            }
        }
        if self.eof && self.buf_get_zero() < 3 {
            self.last_frame = None;
            if let Some(f) = self.queue.pop_front() {
                self.last_frame = Some(f);
                return Ok(FsyncStep::Progress);
            }
            return Ok(FsyncStep::NeedInput);
        }
        if let Some(last) = self.last_frame.as_ref() {
            let pts_last = last.pts;
            let ret = self.scan_line();
            if ret != 4 {
                return Err(rustmpeg_util::AVERROR_INVALIDDATA);
            }
            if pts_last >= self.ptsi {
                let mut frame = self.last_frame.as_ref().unwrap().clone_ref();
                frame.pts = self.pts;
                frame.time_base = rustmpeg_util::AVRational::new(self.tb_num, self.tb_den);
                self.cur += line_count as usize;
                return Ok(FsyncStep::Output(frame));
            } else if pts_last < self.ptsi {
                self.last_frame = None;
                return Ok(FsyncStep::Progress);
            }
        }
        self.last_frame = None;
        if let Some(f) = self.queue.pop_front() {
            self.last_frame = Some(f);
            return Ok(FsyncStep::Progress);
        }
        Ok(FsyncStep::NeedInput)
    }

    fn run(&mut self) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        loop {
            match self.step()? {
                FsyncStep::Output(f) => out.push(f),
                FsyncStep::Progress => {}
                FsyncStep::NeedInput => break,
            }
        }
        Ok(out)
    }

    /// Feed one input frame; returns every output frame it triggers.
    pub fn push(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.queue.push_back(frame);
        self.run()
    }

    /// Run the remaining map lines after the last input frame.
    pub fn flush(&mut self) -> Result<Vec<AVFrame>, i32> {
        self.run()
    }
}

/// `strtoll`-style signed 64-bit prefix (`%lld`).
fn scan_i64(t: &[u8]) -> Option<(i64, usize)> {
    let mut i = 0usize;
    while i < t.len() && (t[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut sign = 1i64;
    if i < t.len() && (t[i] == b'+' || t[i] == b'-') {
        if t[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let start = i;
    let mut v: i64 = 0;
    while i < t.len() && t[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add(i64::from(t[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    Some((sign * v, i))
}

/// `strtol`-style signed 32-bit prefix (`%d`).
fn scan_i32(t: &[u8]) -> Option<(i32, usize)> {
    let (v, n) = scan_i64(t)?;
    Some((v as i32, n))
}

impl FilterInstance for FsyncFilter {
    fn name(&self) -> &str {
        "fsync"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        // FF_FILTER_FORMATS_PASSTHROUGH
        Vec::new()
    }
    fn configure(&mut self, _link: &Link) -> Result<(), i32> {
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let out = self.push(frame)?;
        Ok(out.into_iter().next().unwrap_or_else(AVFrame::new))
    }
}
