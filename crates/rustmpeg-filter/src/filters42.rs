//! Filter batch 42: exposure, multiply, remap, psnr and colormap (wave-100).
//!
//! Clean-room ports of `libavfilter/vf_exposure.c`,
//! `libavfilter/vf_multiply.c`, `libavfilter/vf_remap.c`,
//! `libavfilter/vf_psnr.c` (+ `psnr.c`) and `libavfilter/vf_colormap.c`
//! against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`exposure`, `multiply`,
//! `remap`, `psnr`, `colormap`). None needs a GPU, an external library, a
//! neural-network backend, the libavutil FFT or an image file loader, and
//! all are deterministic scalar C once `-cpuflags 0` disables SIMD.
//! `vf_detelecine.c` is a documented reject in `.rustmpeg/JOURNAL.md`
//! ("detelecine 9.1 is not oracle-stable") and was not picked. Earlier
//! batches' prose lists some of these files as "rejected candidates" - those
//! are preference notes from a time when multi-input plumbing or float
//! formats were out of scope (batch 40/41 later ported several of them); the
//! only JOURNAL-documented, still-valid reject is `detelecine`.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `exposure`:
//!   - `exposure` (float, default 0, range -3..3, runtime).
//!   - `black` (float, default 0, range -1..1, runtime).
//!   - Positional: `exposure black`.
//! * `multiply`:
//!   - `scale` (float, default 1, range 0..9, runtime).
//!   - `offset` (float, default 0.5, range -1..1, runtime).
//!   - `planes` (flags, default 0xF, range 0..0xF, runtime).
//!   - Positional: `scale offset planes`.
//! * `remap`:
//!   - `format` (int, default 0) with the `color`/`gray` unit constants.
//!   - `fill` (color, default `black`).
//!   - Positional: `format fill`.
//! * `psnr`:
//!   - `stats_file` / `f` (string, default NULL).
//!   - `stats_version` (int, default 1, range 1..2).
//!   - `output_max` (bool, default 0).
//!   - The framesync child options (`eof_action`, `shortest`, `repeatlast`,
//!     `ts_sync_mode`) are not filter options and are not modelled here.
//! * `colormap`:
//!   - `patch_size` (image size, default `64x64`).
//!   - `nb_patches` (int, default 0, range 0..64).
//!   - `type` (int, default 1) with `relative`/`absolute`.
//!   - `kernel` (int, default 0) with `euclidean`/`weuclidean`.
//!   - Positional: `patch_size nb_patches type kernel`.
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! unit constants plus `default`/`max`/`min`/`none`/`all`, then the
//! `write_number()` conversions (`llrint` for integers, a float cast for
//! floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`EXPOSURE_FORMATS`, `MULTIPLY_FORMATS`, `REMAP_FORMATS`,
//! `REMAP_GRAY_FORMATS`, `PSNR_FORMATS`, `COLORMAP_FORMATS`). Native
//! little-endian names are used for the `AV_PIX_FMT_*` aliases of this host.
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the oracle
//!   setting): every per-slice loop runs sequentially in the C order.
//! * Framesync is represented by explicit multi-input entry points:
//!   `filter_frames(&[main, reference, ...])` or `filter_pair(main, ref)`.
//!   The C `EXT_STOP`/`EXT_INFINITY` buffering policy and the
//!   `eof_action`/`repeatlast` options are graph plumbing, not filter math; a
//!   missing reference passes the main frame through exactly like
//!   `ff_framesync_dualinput_get()` returning NULL.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at configure
//!   time.
//! * `psnr` is metadata-only: the frame is returned unchanged with the
//!   `lavfi.psnr.*` metadata entries, `log_line()` reproduces the C
//!   `uninit()` summary and `stats_text()` the optional stats file.
//! * `exposure`, `multiply` and `colormap` only accept
//!   `AV_PIX_FMT_GBRPF32`/`GBRAPF32` upstream, so they have no 8-bit path;
//!   `remap` and `psnr` are covered on their 8-bit formats (and `remap` on
//!   the 16-bit path).
//! * `remap`'s map inputs are frames (`gray16`), not filenames: the C filter
//!   takes the PGM maps as streams, so no file loader is involved.
//! * `psnr`'s `stats_file` output is modelled as an in-memory text
//!   accessor instead of writing to a file (the crate has no AVIO sink).
//! * `colormap` writes only the three colour planes; on a non-writable
//!   `GBRAPF32` input the C leaves the alpha plane untouched in its freshly
//!   allocated output buffer (the port's allocator yields zeroes there). The
//!   port reproduces that by only processing planes 0..2.
//!
//! # Traps preserved
//!
//! * `exposure` computes `scale = 1 / max(|exp2(-exposure) - black|, 1/1024)`
//!   once per frame with `exp2f`; the alpha plane is only touched on the
//!   copy path (`in != out`).
//! * `multiply`'s `planes` copy branch copies from the **factor** input, not
//!   from the source, and only `linesize[p]` bytes per row.
//! * `remap`'s fill colour goes through the BT.709 fixed-point macros for
//!   non-RGB formats (and `rgba_map` for RGB), the alpha suffix truncates
//!   (`255 * 0.5 = 127`), and the packed path indexes the fill by component
//!   while the planar path indexes it by plane.
//! * `psnr` narrows `comp_mse` to float for the metadata values (the summary
//!   keeps doubles), `average_max` is `lrint()` of the weighted maxima, and
//!   the stats file's `%0.2f` fields keep the doubles.
//! * `colormap` samples palette patches from `(patch/2, patch/2)` with a
//!   stride of the patch size, solves the coefficient map with the exact
//!   in-place Gauss elimination (double), and only applies the kernel when
//!   `nb_maps > 4`.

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
    clippy::single_match_else
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{
    AVFrame, PixDesc, av_dict_set, av_expr_parse_and_eval, av_frame_copy_props,
    av_image_fill_linesizes, av_pix_fmt_count_planes, av_pix_fmt_desc_get,
};
use std::fmt::Write as _;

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

// ------------------------------------------------------------- helpers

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

/// `fill_map` from drawutils.c (packed and planar RGB formats).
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

/// `FIX(x)` from libavutil/colorspace.h.
fn fix(x: f64) -> i32 {
    (x * 1024.0 + 0.5) as i32
}

/// `RGB_TO_Y_BT709`.
fn rgb_to_y_bt709(r: i32, g: i32, b: i32) -> i32 {
    (fix(0.21260 * 219.0 / 255.0) * r
        + fix(0.71520 * 219.0 / 255.0) * g
        + fix(0.07220 * 219.0 / 255.0) * b
        + (512 + (16 << 10)))
        >> 10
}

/// `RGB_TO_U_BT709`.
fn rgb_to_u_bt709(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((-fix(0.11457 * 224.0 / 255.0) * r - fix(0.38543 * 224.0 / 255.0) * g
        + fix(0.50000 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (10 + shift))
        + 128
}

/// `RGB_TO_V_BT709`.
fn rgb_to_v_bt709(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((fix(0.50000 * 224.0 / 255.0) * r
        - fix(0.45415 * 224.0 / 255.0) * g
        - fix(0.04585 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (10 + shift))
        + 128
}

/// `AV_OPT_TYPE_COLOR` value parsing: `av_parse_color()` on top of the
/// shared named-colour table. The alpha suffix keeps the C arithmetic:
/// `alpha = 255 * norm` as a double, truncated to `uint8_t` on store.
fn parse_color_opt(s: &str) -> Result<[u8; 4], i32> {
    let mut rgba = crate::filters2::parse_color(s)?;
    let t = strip_quotes(s);
    let body = t
        .strip_prefix('#')
        .or_else(|| t.strip_prefix("0x"))
        .unwrap_or(&t);
    if let Some((_, alpha_string)) = body.split_once('@') {
        let (alpha, used) = if let Some(hex) = alpha_string.strip_prefix("0x") {
            // strtoul(alpha, &tail, 16)
            let n = hex.bytes().take_while(u8::is_ascii_hexdigit).count();
            if n == 0 {
                return Err(EINVAL);
            }
            let v = u64::from_str_radix(&hex[..n], 16).map_err(|_| EINVAL)?;
            (v as f64, 2 + n)
        } else {
            // strtod: longest prefix that parses.
            let mut best: Option<(f64, usize)> = None;
            for i in (1..=alpha_string.len()).rev() {
                if let Ok(v) = alpha_string[..i].parse::<f64>() {
                    best = Some((v, i));
                    break;
                }
            }
            let (norm, n) = best.ok_or(EINVAL)?;
            let alpha = if !(0.0..=1.0).contains(&norm) {
                256.0
            } else {
                255.0 * norm
            };
            (alpha, n)
        };
        if used != alpha_string.len() || alpha > 255.0 || alpha < 0.0 {
            return Err(EINVAL);
        }
        rgba[3] = alpha as u8;
    }
    Ok(rgba)
}

// ================================================================ exposure
//
// Port of `vf_exposure.c`.

/// `exposure`'s `pix_fmts[]` list (LE names on this host).
pub const EXPOSURE_FORMATS: &[&str] = &["gbrpf32le", "gbrapf32le"];

/// Read a native little-endian f32 from a byte plane.
fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// Write a native little-endian f32 into a byte plane.
fn set_f32(b: &mut [u8], i: usize, v: f32) {
    b[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}

/// Read a native little-endian u16 from a byte plane.
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

/// Write a native little-endian u16 into a byte plane.
fn set_u16(b: &mut [u8], i: usize, v: u16) {
    b[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
}

/// `vf_exposure.c`.
pub struct ExposureFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `exposure` option (-3..3, default 0).
    pub exposure: f32,
    /// `black` option (-1..1, default 0).
    pub black: f32,
    /// `scale` computed per frame in `filter_frame()`.
    pub scale: f32,
    format: i32,
    configured: bool,
}

impl ExposureFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            exposure: 0.0,
            black: 0.0,
            scale: 0.0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["exposure", "black"], |key, val| {
            match key {
                "exposure" => s.exposure = parse_float_opt(val, -3.0, 3.0, 0.0)?,
                "black" => s.black = parse_float_opt(val, -1.0, 1.0, 0.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.in_pads[0].formats = Self::formats();
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        EXPOSURE_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`: the slice function is selected (a no-op here).
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, EXPOSURE_FORMATS) {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn process_inplace(dst: &mut [u8], w: usize, h: usize, dls: usize, black: f32, scale: f32) {
        for y in 0..h {
            let row = &mut dst[y * dls..];
            for x in 0..w {
                let v = f32_at(row, x);
                set_f32(row, x, (v - black) * scale);
            }
        }
    }

    fn process_copy(
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        sls: usize,
        dls: usize,
        black: f32,
        scale: f32,
    ) {
        for y in 0..h {
            let srow = &src[y * sls..];
            let drow = &mut dst[y * dls..];
            for x in 0..w {
                set_f32(drow, x, (f32_at(srow, x) - black) * scale);
            }
        }
    }
}

impl FilterInstance for ExposureFilter {
    fn name(&self) -> &str {
        "exposure"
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
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        let diff = (f32::exp2(-self.exposure) - self.black).abs();
        let diff = if diff > 0.0 { diff } else { 1.0 / 1024.0 };
        self.scale = 1.0 / diff;
        if frame.is_writable() {
            let mut out = frame;
            for p in 0..3 {
                let dls = out.linesize[p].max(0) as usize;
                Self::process_inplace(out.plane_mut(p), w, h, dls, self.black, self.scale);
            }
            Ok(out)
        } else {
            let mut out = alloc_video_frame(self.format, frame.width, frame.height)?;
            av_frame_copy_props(&mut out, &frame);
            for p in 0..3 {
                let sls = frame.linesize[p].max(0) as usize;
                let dls = out.linesize[p].max(0) as usize;
                Self::process_copy(
                    frame.plane(p),
                    out.plane_mut(p),
                    w,
                    h,
                    sls,
                    dls,
                    self.black,
                    self.scale,
                );
            }
            // `if (td->in->data[3] && td->in->linesize[3] && td->in != td->out)`
            if frame.plane_exists(3) && frame.linesize[3] != 0 {
                let sls = frame.linesize[3].max(0) as usize;
                let dls = out.linesize[3].max(0) as usize;
                let src = frame.plane(3);
                let dst = out.plane_mut(3);
                for y in 0..h {
                    dst[y * dls..y * dls + w * 4].copy_from_slice(&src[y * sls..y * sls + w * 4]);
                }
            }
            Ok(out)
        }
    }
}

// ================================================================ multiply
//
// Port of `vf_multiply.c`.

/// `multiply`'s `pix_fmts[]` list (LE names on this host).
pub const MULTIPLY_FORMATS: &[&str] = &["gbrpf32le", "gbrapf32le"];

/// `vf_multiply.c`.
pub struct MultiplyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `scale` option (0..9, default 1).
    pub scale: f32,
    /// `offset` option (-1..1, default 0.5).
    pub offset: f32,
    /// `planes` option (0..0xF, default 0xF).
    pub planes: i32,
    linesize: [i32; 4],
    nb_planes: usize,
    format: i32,
    configured: bool,
}

impl MultiplyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("factor", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            scale: 1.0,
            offset: 0.5,
            planes: 0xF,
            linesize: [0; 4],
            nb_planes: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["scale", "offset", "planes"], |key, val| {
            match key {
                "scale" => s.scale = parse_float_opt(val, 0.0, 9.0, 1.0)?,
                "offset" => s.offset = parse_float_opt(val, -1.0, 1.0, 0.5)?,
                "planes" => s.planes = parse_int_opt(val, 0.0, 0xF as f64, 0xF as f64)?,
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
        MULTIPLY_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, MULTIPLY_FORMATS) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.linesize = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `multiply()`: one row of `w` floats.
    fn multiply_row(src: &[u8], rf: &[u8], dst: &mut [u8], scale: f32, offset: f32, w: usize) {
        for x in 0..w {
            let factor = (f32_at(rf, x) + offset) * scale;
            set_f32(dst, x, f32_at(src, x) * factor);
        }
    }

    /// `process_frame()` with both inputs in lockstep.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured || frames.len() != 2 {
            return Err(EINVAL);
        }
        let src = &frames[0];
        let rf = &frames[1];
        if src.width != rf.width || src.height != rf.height {
            return Err(EINVAL);
        }
        let w = src.width.max(0) as usize;
        let h = src.height.max(0) as usize;
        let mut out = alloc_video_frame(self.format, src.width, src.height)?;
        av_frame_copy_props(&mut out, src);
        out.pts = src.pts;
        for p in 0..self.nb_planes {
            let sls = src.linesize[p].max(0) as usize;
            let rls = rf.linesize[p].max(0) as usize;
            let dls = out.linesize[p].max(0) as usize;
            if (1 << p) & self.planes == 0 {
                let n = self.linesize[p].max(0) as usize;
                for y in 0..h {
                    let s = &rf.plane(p)[y * rls..y * rls + n];
                    let d = &mut out.plane_mut(p)[y * dls..y * dls + n];
                    d.copy_from_slice(s);
                }
                continue;
            }
            for y in 0..h {
                let s = &src.plane(p)[y * sls..];
                let r = &rf.plane(p)[y * rls..];
                let d = &mut out.plane_mut(p)[y * dls..];
                Self::multiply_row(s, r, d, self.scale, self.offset, w);
            }
        }
        Ok(out)
    }
}

impl FilterInstance for MultiplyFilter {
    fn name(&self) -> &str {
        "multiply"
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
        // Multi-input filters are driven through filter_frames().
        Ok(frame)
    }
}

// =================================================================== remap
//
// Port of `vf_remap.c`.

/// `remap`'s colour-format `pix_fmts[]` list (LE names on this host).
pub const REMAP_FORMATS: &[&str] = &[
    "yuva444p",
    "yuv444p",
    "yuvj444p",
    "rgb24",
    "bgr24",
    "argb",
    "abgr",
    "rgba",
    "bgra",
    "gbrp",
    "gbrap",
    "yuv444p9le",
    "yuv444p10le",
    "yuv444p12le",
    "yuv444p14le",
    "yuv444p16le",
    "yuva444p9le",
    "yuva444p10le",
    "yuva444p12le",
    "yuva444p16le",
    "gbrp9le",
    "gbrp10le",
    "gbrp12le",
    "gbrp14le",
    "gbrp16le",
    "gbrap10le",
    "gbrap12le",
    "gbrap16le",
    "rgb48le",
    "bgr48le",
    "rgba64le",
    "bgra64le",
];

/// `remap`'s `gray_pix_fmts[]` list for `format=gray`.
pub const REMAP_GRAY_FORMATS: &[&str] = &[
    "gray", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
];

/// `remap`'s `map_fmts[]` list: the x/y maps are native 16-bit gray.
pub const REMAP_MAP_FORMATS: &[&str] = &["gray16le"];

/// `vf_remap.c`.
pub struct RemapFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `format` option (0 = color, 1 = gray).
    pub format: i32,
    /// `fill` option, RGBA 8-bit.
    pub fill_rgba: [u8; 4],
    /// `fill_color[]` computed in `config_input()`.
    pub fill_color: [i32; 4],
    nb_planes: usize,
    nb_components: usize,
    step: usize,
    depth: i32,
    format_id: i32,
    configured: bool,
}

impl RemapFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("xmap", MEDIA_VIDEO),
                FilterPad::new("ymap", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            format: 0,
            fill_rgba: [0, 0, 0, 255],
            fill_color: [0; 4],
            nb_planes: 0,
            nb_components: 0,
            step: 1,
            depth: 8,
            format_id: -1,
            configured: false,
        });
        walk_opts(args, &["format", "fill"], |key, val| {
            match key {
                "format" => {
                    s.format =
                        parse_int_unit_opt(val, 0.0, 1.0, 0.0, &[("color", 0.0), ("gray", 1.0)])?
                }
                "fill" => s.fill_rgba = parse_color_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.in_pads[0].formats = s.formats();
        s.in_pads[1].formats = Self::map_formats();
        s.in_pads[2].formats = Self::map_formats();
        Ok(s)
    }

    /// Main-input pixel formats (`query_formats()`).
    #[must_use]
    pub fn formats(&self) -> Vec<i32> {
        let list = if self.format != 0 {
            REMAP_GRAY_FORMATS
        } else {
            REMAP_FORMATS
        };
        list.iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// Map-input pixel formats (`map_fmts[]`).
    #[must_use]
    pub fn map_formats() -> Vec<i32> {
        REMAP_MAP_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`: fill-colour conversion and dispatch selection.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        let allowed = if self.format != 0 {
            REMAP_GRAY_FORMATS
        } else {
            REMAP_FORMATS
        };
        if !named_in(&d, allowed) {
            return Err(EINVAL);
        }
        let depth = d.comp[0].depth;
        let is_rgb = d.flags & rustmpeg_util::AV_PIX_FMT_FLAG_RGB != 0;
        let factor = 1i32 << (depth - 8);
        let [r, g, b, a] = self.fill_rgba.map(i32::from);
        if is_rgb {
            let map = fill_rgba_map(&d)?;
            self.fill_color[map[0] as usize] = r * factor;
            self.fill_color[map[1] as usize] = g * factor;
            self.fill_color[map[2] as usize] = b * factor;
            self.fill_color[map[3] as usize] = a * factor;
        } else {
            self.fill_color[0] = rgb_to_y_bt709(r, g, b) * factor;
            self.fill_color[1] = rgb_to_u_bt709(r, g, b, 0) * factor;
            self.fill_color[2] = rgb_to_v_bt709(r, g, b, 0) * factor;
            self.fill_color[3] = a * factor;
        }
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.nb_components = d.nb_components.max(0) as usize;
        self.step =
            (rustmpeg_util::pixscore::av_get_padded_bits_per_pixel(link.format) >> 3) as usize;
        self.depth = depth;
        self.format_id = link.format;
        self.configured = true;
        Ok(())
    }

    /// `remap_planar8_nearest_slice`.
    fn remap_planar8(&self, frames: &[AVFrame], out: &mut AVFrame, w: usize, h: usize) {
        let (input, xin, yin) = (&frames[0], &frames[1], &frames[2]);
        for plane in 0..self.nb_planes {
            let dls = out.linesize[plane].max(0) as usize;
            let sls = input.linesize[plane].max(0) as usize;
            let xls = xin.linesize[0].max(0) as usize / 2;
            let yls = yin.linesize[0].max(0) as usize / 2;
            let src = input.plane(plane);
            let xmap = xin.plane(0);
            let ymap = yin.plane(0);
            let color = self.fill_color[plane] as u8;
            let iw = input.width.max(0) as usize;
            let ih = input.height.max(0) as usize;
            for y in 0..h {
                let xrow = &xmap[y * xls * 2..];
                let yrow = &ymap[y * yls * 2..];
                let drow = &mut out.plane_mut(plane)[y * dls..];
                for x in 0..w {
                    let xm = usize::from(u16_at(xrow, x));
                    let ym = usize::from(u16_at(yrow, x));
                    drow[x] = if ym < ih && xm < iw {
                        src[ym * sls + xm]
                    } else {
                        color
                    };
                }
            }
        }
    }

    /// `remap_planar16_nearest_slice`.
    fn remap_planar16(&self, frames: &[AVFrame], out: &mut AVFrame, w: usize, h: usize) {
        let (input, xin, yin) = (&frames[0], &frames[1], &frames[2]);
        for plane in 0..self.nb_planes {
            let dls = out.linesize[plane].max(0) as usize / 2;
            let sls = input.linesize[plane].max(0) as usize / 2;
            let xls = xin.linesize[0].max(0) as usize / 2;
            let yls = yin.linesize[0].max(0) as usize / 2;
            let src = input.plane(plane);
            let xmap = xin.plane(0);
            let ymap = yin.plane(0);
            let color = self.fill_color[plane] as u16;
            let iw = input.width.max(0) as usize;
            let ih = input.height.max(0) as usize;
            for y in 0..h {
                let xrow = &xmap[y * xls * 2..];
                let yrow = &ymap[y * yls * 2..];
                let drow = &mut out.plane_mut(plane)[y * dls * 2..];
                for x in 0..w {
                    let xm = usize::from(u16_at(xrow, x));
                    let ym = usize::from(u16_at(yrow, x));
                    let v = if ym < ih && xm < iw {
                        u16_at(src, ym * sls + xm)
                    } else {
                        color
                    };
                    set_u16(drow, x, v);
                }
            }
        }
    }

    /// `remap_packed8_nearest_slice`.
    fn remap_packed8(&self, frames: &[AVFrame], out: &mut AVFrame, w: usize, h: usize) {
        let (input, xin, yin) = (&frames[0], &frames[1], &frames[2]);
        let dls = out.linesize[0].max(0) as usize;
        let sls = input.linesize[0].max(0) as usize;
        let xls = xin.linesize[0].max(0) as usize / 2;
        let yls = yin.linesize[0].max(0) as usize / 2;
        let src = input.plane(0);
        let xmap = xin.plane(0);
        let ymap = yin.plane(0);
        let step = self.step;
        let iw = input.width.max(0) as usize;
        let ih = input.height.max(0) as usize;
        for y in 0..h {
            let xrow = &xmap[y * xls * 2..];
            let yrow = &ymap[y * yls * 2..];
            let drow = &mut out.plane_mut(0)[y * dls..];
            for x in 0..w {
                let xm = usize::from(u16_at(xrow, x));
                let ym = usize::from(u16_at(yrow, x));
                for c in 0..self.nb_components {
                    drow[x * step + c] = if ym < ih && xm < iw {
                        src[ym * sls + xm * step + c]
                    } else {
                        self.fill_color[c] as u8
                    };
                }
            }
        }
    }

    /// `remap_packed16_nearest_slice`.
    fn remap_packed16(&self, frames: &[AVFrame], out: &mut AVFrame, w: usize, h: usize) {
        let (input, xin, yin) = (&frames[0], &frames[1], &frames[2]);
        let dls = out.linesize[0].max(0) as usize / 2;
        let sls = input.linesize[0].max(0) as usize / 2;
        let xls = xin.linesize[0].max(0) as usize / 2;
        let yls = yin.linesize[0].max(0) as usize / 2;
        let src = input.plane(0);
        let xmap = xin.plane(0);
        let ymap = yin.plane(0);
        let step = self.step / 2;
        let iw = input.width.max(0) as usize;
        let ih = input.height.max(0) as usize;
        for y in 0..h {
            let xrow = &xmap[y * xls * 2..];
            let yrow = &ymap[y * yls * 2..];
            let drow = &mut out.plane_mut(0)[y * dls * 2..];
            for x in 0..w {
                let xm = usize::from(u16_at(xrow, x));
                let ym = usize::from(u16_at(yrow, x));
                for c in 0..self.nb_components {
                    let v = if ym < ih && xm < iw {
                        u16_at(src, ym * sls + xm * step + c)
                    } else {
                        self.fill_color[c] as u16
                    };
                    set_u16(drow, x * step + c, v);
                }
            }
        }
    }

    /// `process_frame()` with all three inputs in lockstep.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured || frames.len() != 3 {
            return Err(EINVAL);
        }
        let (xin, yin) = (&frames[1], &frames[2]);
        if xin.width != yin.width || xin.height != yin.height {
            return Err(EINVAL);
        }
        let xd = av_pix_fmt_desc_get(xin.format).ok_or(EINVAL)?;
        if xd.comp[0].depth != 16 || xd.nb_components != 1 {
            return Err(EINVAL);
        }
        let w = xin.width.max(0) as usize;
        let h = xin.height.max(0) as usize;
        let mut out = alloc_video_frame(self.format_id, xin.width, xin.height)?;
        av_frame_copy_props(&mut out, &frames[0]);
        out.pts = frames[0].pts;
        if self.depth == 8 {
            if self.nb_planes > 1 || self.nb_components == 1 {
                self.remap_planar8(frames, &mut out, w, h);
            } else {
                self.remap_packed8(frames, &mut out, w, h);
            }
        } else if self.nb_planes > 1 || self.nb_components == 1 {
            self.remap_planar16(frames, &mut out, w, h);
        } else {
            self.remap_packed16(frames, &mut out, w, h);
        }
        Ok(out)
    }
}

impl FilterInstance for RemapFilter {
    fn name(&self) -> &str {
        "remap"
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
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        // Multi-input filters are driven through filter_frames().
        Ok(frame)
    }
}

// ==================================================================== psnr
//
// Port of `vf_psnr.c` (+ `psnr.c`).

/// `psnr`'s `pix_fmts[]` list (LE names on this host).
pub const PSNR_FORMATS: &[&str] = &[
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

/// `sse_line` for 8-bit planes (`psnr.c`).
fn sse_line_8bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u64 {
    let mut m2 = 0u64;
    for j in 0..outw {
        let error = i32::from(main_line[j]) - i32::from(ref_line[j]);
        let e = error as u32;
        m2 += u64::from(e.wrapping_mul(e));
    }
    m2
}

/// `sse_line` for 16-bit planes (`psnr.c`).
fn sse_line_16bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u64 {
    let mut m2 = 0u64;
    for j in 0..outw {
        let error = i32::from(u16_at(main_line, j)) - i32::from(u16_at(ref_line, j));
        let e = error as u32;
        m2 += u64::from(e.wrapping_mul(e));
    }
    m2
}

/// `pow_2()` from `vf_psnr.c`: unsigned multiplication.
fn pow_2(base: u32) -> u32 {
    base.wrapping_mul(base)
}

/// `get_psnr()` from `vf_psnr.c`.
fn get_psnr(mse: f64, nb_frames: u64, max: i32) -> f64 {
    10.0 * (f64::from(pow_2(max as u32)) / (mse / nb_frames as f64)).log10()
}

/// `vf_psnr.c`.
pub struct PsnrFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `stats_file` option (no AVIO sink: see `stats_text()`).
    pub stats_file: Option<String>,
    /// `stats_version` option (1..2, default 1).
    pub stats_version: i32,
    /// `output_max` option (default false).
    pub output_max: bool,
    /// Accumulated `mse`.
    pub mse: f64,
    /// Accumulated minimum per-frame `mse`.
    pub min_mse: f64,
    /// Accumulated maximum per-frame `mse`.
    pub max_mse: f64,
    /// Accumulated per-component `mse`.
    pub mse_comp: [f64; 4],
    /// Number of processed frames.
    pub nb_frames: u64,
    /// Per-component maximum sample value.
    pub max: [i32; 4],
    /// `lrint()` of the weighted component maxima.
    pub average_max: i32,
    /// `is_rgb` from `ff_fill_rgba_map()`.
    pub is_rgb: bool,
    /// `rgba_map` from `ff_fill_rgba_map()`.
    pub rgba_map: [u8; 4],
    /// Component letters (`y u v a` or `r g b a`).
    pub comps: [char; 4],
    /// Number of components of the negotiated format.
    pub nb_components: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    planeweight: [f64; 4],
    stats_lines: Vec<String>,
    stats_header_written: bool,
    depth: i32,
    format: i32,
    configured: bool,
}

impl PsnrFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            stats_file: None,
            stats_version: 1,
            output_max: false,
            mse: 0.0,
            min_mse: f64::INFINITY,
            max_mse: f64::NEG_INFINITY,
            mse_comp: [0.0; 4],
            nb_frames: 0,
            max: [0; 4],
            average_max: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            comps: ['\0'; 4],
            nb_components: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            planeweight: [0.0; 4],
            stats_lines: Vec::new(),
            stats_header_written: false,
            depth: 8,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["stats_file", "stats_version", "output_max"],
            |key, val| {
                match key {
                    "stats_file" | "f" => s.stats_file = Some(parse_string_opt(val)),
                    "stats_version" => {
                        s.stats_version = parse_int_opt(val, 1.0, 2.0, 1.0)?;
                    }
                    "output_max" => s.output_max = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): stats_add_max needs stats_version >= 2.
        if s.stats_file.is_some() && s.stats_version < 2 && s.output_max {
            return Err(EINVAL);
        }
        for pad in &mut s.in_pads {
            pad.formats = Self::formats();
        }
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        PSNR_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input_ref()` on the reference input.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, PSNR_FORMATS) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.nb_components = d.nb_components.max(0) as usize;
        self.max[0] = (1 << d.comp[0].depth) - 1;
        self.max[1] = (1 << d.comp[1].depth) - 1;
        self.max[2] = (1 << d.comp[2].depth) - 1;
        self.max[3] = (1 << d.comp[3].depth) - 1;
        self.is_rgb = fill_rgba_map(&d).is_ok();
        if self.is_rgb {
            self.rgba_map = fill_rgba_map(&d)?;
        }
        self.comps[0] = if self.is_rgb { 'r' } else { 'y' };
        self.comps[1] = if self.is_rgb { 'g' } else { 'u' };
        self.comps[2] = if self.is_rgb { 'b' } else { 'v' };
        self.comps[3] = 'a';
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        let mut sum = 0u64;
        for j in 0..self.nb_components {
            sum += (self.planeheight[j] * self.planewidth[j]).max(0) as u64;
        }
        let mut average_max = 0.0f64;
        for j in 0..self.nb_components {
            self.planeweight[j] =
                f64::from(self.planeheight[j]) * f64::from(self.planewidth[j]) / sum as f64;
            average_max += f64::from(self.max[j]) * self.planeweight[j];
        }
        self.average_max = llrint(average_max) as i32;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `set_meta()`: a `%f` of the value narrowed to float.
    fn set_meta(metadata: &mut Option<rustmpeg_util::AVDictionary>, key: &str, comp: char, d: f32) {
        let value = c_printf_f(f64::from(d));
        if comp != '\0' {
            let key2 = format!("{key}{comp}");
            av_dict_set(metadata, Some(&key2), Some(&value), 0);
        } else {
            av_dict_set(metadata, Some(key), Some(&value), 0);
        }
    }

    fn sse_plane(&self, main: &AVFrame, reference: &AVFrame, c: usize) -> u64 {
        let w = self.planewidth[c].max(0) as usize;
        let h = self.planeheight[c].max(0) as usize;
        let mls = main.linesize[c].max(0) as usize;
        let rls = reference.linesize[c].max(0) as usize;
        let md = main.plane(c);
        let rd = reference.plane(c);
        let mut m = 0u64;
        for i in 0..h {
            let mrow = &md[i * mls..];
            let rrow = &rd[i * rls..];
            m += if self.depth > 8 {
                sse_line_16bit(mrow, rrow, w)
            } else {
                sse_line_8bit(mrow, rrow, w)
            };
        }
        m
    }

    /// `do_psnr()` for one pair of frames.
    pub fn filter_pair(
        &mut self,
        mut master: AVFrame,
        reference: &AVFrame,
    ) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // config_input_ref(): both inputs must have the same dimensions.
        if reference.width != self.planewidth[0] || reference.height != self.planeheight[0] {
            return Err(EINVAL);
        }
        let mut comp_mse = [0.0f64; 4];
        let mut comp_sum = [0u64; 4];
        for c in 0..self.nb_components {
            comp_sum[c] = self.sse_plane(&master, reference, c);
        }
        for c in 0..self.nb_components {
            comp_mse[c] = comp_sum[c] as f64
                / (f64::from(self.planewidth[c]) * f64::from(self.planeheight[c]));
        }
        let mut mse = 0.0;
        for c in 0..self.nb_components {
            mse += comp_mse[c] * self.planeweight[c];
        }
        self.min_mse = self.min_mse.min(mse);
        self.max_mse = self.max_mse.max(mse);
        self.mse += mse;
        for j in 0..self.nb_components {
            self.mse_comp[j] += comp_mse[j];
        }
        self.nb_frames += 1;

        for j in 0..self.nb_components {
            let c = if self.is_rgb {
                self.rgba_map[j] as usize
            } else {
                j
            };
            Self::set_meta(
                &mut master.metadata,
                "lavfi.psnr.mse.",
                self.comps[j],
                comp_mse[c] as f32,
            );
            Self::set_meta(
                &mut master.metadata,
                "lavfi.psnr.psnr.",
                self.comps[j],
                get_psnr(comp_mse[c], 1, self.max[c]) as f32,
            );
        }
        Self::set_meta(&mut master.metadata, "lavfi.psnr.mse_avg", '\0', mse as f32);
        Self::set_meta(
            &mut master.metadata,
            "lavfi.psnr.psnr_avg",
            '\0',
            get_psnr(mse, 1, self.average_max) as f32,
        );

        if self.stats_file.is_some() {
            self.write_stats_line(&comp_mse, mse);
        }
        Ok(master)
    }

    /// The stats-file body of one frame (`fprintf` sequence in `do_psnr()`).
    fn write_stats_line(&mut self, comp_mse: &[f64; 4], mse: f64) {
        if self.stats_version == 2 && !self.stats_header_written {
            let mut header = String::from("psnr_log_version:2 fields:n");
            header.push_str(",mse_avg");
            for j in 0..self.nb_components {
                let _ = write!(header, ",mse_{}", self.comps[j]);
            }
            header.push_str(",psnr_avg");
            for j in 0..self.nb_components {
                let _ = write!(header, ",psnr_{}", self.comps[j]);
            }
            if self.output_max {
                header.push_str(",max_avg");
                for j in 0..self.nb_components {
                    let _ = write!(header, ",max_{}", self.comps[j]);
                }
            }
            self.stats_lines.push(header);
            self.stats_header_written = true;
        }
        let mut line = format!("n:{} mse_avg:{:.2} ", self.nb_frames, mse);
        for j in 0..self.nb_components {
            let c = if self.is_rgb {
                self.rgba_map[j] as usize
            } else {
                j
            };
            let _ = write!(line, "mse_{}:{:.2} ", self.comps[j], comp_mse[c]);
        }
        let _ = write!(line, "psnr_avg:{:.2} ", get_psnr(mse, 1, self.average_max));
        for j in 0..self.nb_components {
            let c = if self.is_rgb {
                self.rgba_map[j] as usize
            } else {
                j
            };
            let _ = write!(
                line,
                "psnr_{}:{:.2} ",
                self.comps[j],
                get_psnr(comp_mse[c], 1, self.max[c])
            );
        }
        if self.stats_version == 2 && self.output_max {
            let _ = write!(line, "max_avg:{} ", self.average_max);
            for j in 0..self.nb_components {
                let c = if self.is_rgb {
                    self.rgba_map[j] as usize
                } else {
                    j
                };
                let _ = write!(line, "max_{}:{} ", self.comps[j], self.max[c]);
            }
        }
        self.stats_lines.push(line);
    }

    /// The accumulated stats-file text (each C `fprintf` line, newline
    /// separated), or an empty string when `stats_file` is unset.
    #[must_use]
    pub fn stats_text(&self) -> String {
        if self.stats_file.is_none() {
            return String::new();
        }
        let mut out = self.stats_lines.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }

    /// The C `uninit()` summary line (`AV_LOG_INFO`), without the newline.
    #[must_use]
    pub fn log_line(&self) -> String {
        if self.nb_frames == 0 {
            return String::new();
        }
        let mut buf = String::new();
        for j in 0..self.nb_components {
            let c = if self.is_rgb {
                self.rgba_map[j] as usize
            } else {
                j
            };
            let _ = write!(
                buf,
                " {}:{}",
                self.comps[j],
                c_printf_f(get_psnr(self.mse_comp[c], self.nb_frames, self.max[c]))
            );
        }
        format!(
            "PSNR{} average:{} min:{} max:{}",
            buf,
            c_printf_f(get_psnr(self.mse, self.nb_frames, self.average_max)),
            c_printf_f(get_psnr(self.max_mse, 1, self.average_max)),
            c_printf_f(get_psnr(self.min_mse, 1, self.average_max))
        )
    }
}

impl FilterInstance for PsnrFilter {
    fn name(&self) -> &str {
        "psnr"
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
        // Without a reference frame framesync passes the main frame through.
        Ok(frame)
    }
}

// ================================================================ colormap
//
// Port of `vf_colormap.c`.

const MAX_SIZE: usize = 64;

/// `colormap`'s `pix_fmts[]` list (LE names on this host).
pub const COLORMAP_FORMATS: &[&str] = &["gbrpf32le", "gbrapf32le"];

/// `colormap`'s kernel types.
pub const EUCLIDEAN: i32 = 0;
/// `colormap`'s kernel types.
pub const WEUCLIDEAN: i32 = 1;

/// `P2()` from `vf_colormap.c`.
fn p2(x: f32) -> f32 {
    x * x
}

/// `euclidean_kernel()`.
fn euclidean_kernel(x: &[f32], y: &[f32]) -> f32 {
    let d2 = p2(x[0] - y[0]) + p2(x[1] - y[1]) + p2(x[2] - y[2]);
    d2.sqrt()
}

/// `weuclidean_kernel()`.
fn weuclidean_kernel(x: &[f32], y: &[f32]) -> f32 {
    let rm = (x[0] + y[0]) * 0.5;
    let d2 = p2(x[0] - y[0]) * (2.0 + rm) + p2(x[1] - y[1]) * 4.0 + p2(x[2] - y[2]) * (3.0 - rm);
    d2.sqrt()
}

/// `gauss_make_triangular()`.
fn gauss_make_triangular(a: &mut [f64], p: &mut [i32], n: usize) -> bool {
    p[n - 1] = (n - 1) as i32;
    for k in 0..n {
        let mut m = k;
        for i in k + 1..n {
            if a[k + n * i].abs() > a[k + n * m].abs() {
                m = i;
            }
        }
        p[k] = m as i32;
        let t1 = a[k + n * m];
        a[k + n * m] = a[k + n * k];
        a[k + n * k] = t1;
        if t1 != 0.0 {
            for i in k + 1..n {
                a[k + n * i] /= -t1;
            }
            if k != m {
                for i in k + 1..n {
                    a.swap(i + n * m, i + n * k);
                }
            }
            for j in k + 1..n {
                for i in k + 1..n {
                    a[i + n * j] += a[k + j * n] * a[i + k * n];
                }
            }
        } else {
            return false;
        }
    }
    true
}

/// `gauss_solve_triangular()`.
fn gauss_solve_triangular(a: &[f64], p: &[i32], b: &mut [f64], n: usize) {
    for k in 0..n.saturating_sub(1) {
        let m = p[k] as usize;
        let t = b[m];
        b[m] = b[k];
        b[k] = t;
        for i in k + 1..n {
            b[i] += a[k + n * i] * t;
        }
    }
    for k in (1..n).rev() {
        b[k] /= a[k + n * k];
        let t = b[k];
        for i in 0..k {
            b[i] -= a[k + n * i] * t;
        }
    }
    b[0] /= a[0];
}

/// `vf_colormap.c`.
pub struct ColorMapFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `patch_size` width (default 64).
    pub patch_w: i32,
    /// `patch_size` height (default 64).
    pub patch_h: i32,
    /// `nb_patches` option (0..64, default 0).
    pub size: i32,
    /// `type` option (0 = relative, 1 = absolute, default 1).
    pub target_type: i32,
    /// `kernel` option (0 = euclidean, 1 = weuclidean, default 0).
    pub kernel_type: i32,
    /// `nb_maps` after `import_map()`.
    pub nb_maps: i32,
    changed: [bool; 2],
    source: [[f32; 4]; MAX_SIZE],
    ttarget: [[f32; 4]; MAX_SIZE],
    target: [[f32; 4]; MAX_SIZE],
    icoeff: [[f32; 4]; 4],
    coeff: [[f32; 4]; MAX_SIZE],
    a: Vec<f64>,
    b: Vec<f64>,
    pivot: Vec<i32>,
    format: i32,
    configured: bool,
}

impl ColorMapFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("target", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            patch_w: 64,
            patch_h: 64,
            size: 0,
            target_type: 1,
            kernel_type: 0,
            nb_maps: 0,
            changed: [false; 2],
            source: [[0.0; 4]; MAX_SIZE],
            ttarget: [[0.0; 4]; MAX_SIZE],
            target: [[0.0; 4]; MAX_SIZE],
            icoeff: [[0.0; 4]; 4],
            coeff: [[0.0; 4]; MAX_SIZE],
            a: vec![0.0; (MAX_SIZE + 4) * (MAX_SIZE + 4)],
            b: vec![0.0; MAX_SIZE + 4],
            pivot: vec![0; MAX_SIZE + 4],
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["patch_size", "nb_patches", "type", "kernel"],
            |key, val| {
                match key {
                    "patch_size" => {
                        let (w, h) = parse_image_size_opt(val)?;
                        s.patch_w = w;
                        s.patch_h = h;
                    }
                    "nb_patches" => s.size = parse_int_opt(val, 0.0, 64.0, 0.0)?,
                    "type" => {
                        s.target_type = parse_int_unit_opt(
                            val,
                            0.0,
                            1.0,
                            1.0,
                            &[("relative", 0.0), ("absolute", 1.0)],
                        )?
                    }
                    "kernel" => {
                        s.kernel_type = parse_int_unit_opt(
                            val,
                            0.0,
                            (2 - 1) as f64,
                            0.0,
                            &[("euclidean", 0.0), ("weuclidean", 1.0)],
                        )?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        for pad in &mut s.in_pads {
            pad.formats = Self::formats();
        }
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        COLORMAP_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_output()`: only the output format is checked here.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, COLORMAP_FORMATS) {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `import_map()`: sample one colour per patch from a palette frame.
    fn import_map(&mut self, input: &AVFrame, is_target: bool) {
        let pw = self.patch_w;
        let pw2 = self.patch_w / 2;
        let ph = self.patch_h;
        let ph2 = self.patch_h / 2;
        let mut changed = false;
        let mut idx = 0usize;
        for plane in 0..3usize {
            let c = match plane {
                0 => 1,
                1 => 2,
                _ => 0,
            };
            idx = 0;
            let ls = input.linesize[plane].max(0) as usize;
            let data = input.plane(plane);
            let mut y = ph2;
            while y < input.height && idx < MAX_SIZE {
                let row = &data[y.max(0) as usize * ls..];
                let mut x = pw2;
                while x < input.width && idx < MAX_SIZE {
                    let value = f32_at(row, x.max(0) as usize);
                    if is_target {
                        if self.ttarget[idx][c] != value {
                            changed = true;
                        }
                        self.ttarget[idx][c] = value;
                    } else {
                        if self.source[idx][c] != value {
                            changed = true;
                        }
                        self.source[idx][c] = value;
                    }
                    idx += 1;
                    x += pw;
                }
                y += ph;
            }
        }
        if changed {
            self.changed[usize::from(is_target)] = true;
        }
        if self.size == 0 {
            self.size = i32::try_from(idx.min(MAX_SIZE)).unwrap_or(MAX_SIZE as i32);
        }
        if !is_target {
            self.nb_maps = idx.min(self.size.max(0) as usize) as i32;
        }
    }

    /// The selected kernel function.
    fn kernel(&self, x: &[f32], y: &[f32]) -> f32 {
        match self.kernel_type {
            WEUCLIDEAN => weuclidean_kernel(x, y),
            _ => euclidean_kernel(x, y),
        }
    }

    /// `build_map()`.
    fn build_map(&mut self) {
        for j in 0..self.nb_maps.max(0) as usize {
            for c in 0..3 {
                self.target[j][c] = if self.target_type == 0 {
                    self.source[j][c] + self.ttarget[j][c]
                } else {
                    self.ttarget[j][c]
                };
            }
        }
        for c in 0..3usize {
            for j in 0..self.nb_maps.max(0) as usize {
                self.coeff[j][c] = 0.0;
            }
            for j in 0..4 {
                self.icoeff[j][c] = 0.0;
            }
            self.icoeff[c + 1][c] = 1.0;
            match self.nb_maps {
                1 => {
                    let div = if self.source[0][c].abs() < 1e-6 {
                        1e-6
                    } else {
                        self.source[0][c]
                    };
                    self.icoeff[1 + c][c] = self.target[0][c] / div;
                }
                2 => {
                    let mut a = [
                        1.0,
                        f64::from(self.source[0][c]),
                        1.0,
                        f64::from(self.source[1][c]),
                    ];
                    let mut b = [f64::from(self.target[0][c]), f64::from(self.target[1][c])];
                    let mut p = [0i32; 3];
                    if !gauss_make_triangular(&mut a, &mut p, 2) {
                        continue;
                    }
                    gauss_solve_triangular(&a, &p, &mut b, 2);
                    self.icoeff[0][c] = b[0] as f32;
                    self.icoeff[1 + c][c] = b[1] as f32;
                }
                3 => {
                    let idx: [[usize; 3]; 3] = [[0, 1, 2], [1, 0, 2], [2, 0, 1]];
                    let didx: [[usize; 4]; 3] = [[0, 1, 2, 2], [0, 2, 1, 2], [0, 2, 2, 1]];
                    let c0 = idx[c][0];
                    let c1 = idx[c][1];
                    let c2 = idx[c][2];
                    let mut a = [
                        1.0,
                        f64::from(self.source[0][c0]),
                        f64::from(self.source[0][c1] + self.source[0][c2]),
                        1.0,
                        f64::from(self.source[1][c0]),
                        f64::from(self.source[1][c1] + self.source[1][c2]),
                        1.0,
                        f64::from(self.source[2][c0]),
                        f64::from(self.source[2][c1] + self.source[2][c2]),
                    ];
                    let mut b = [
                        f64::from(self.target[0][c]),
                        f64::from(self.target[1][c]),
                        f64::from(self.target[2][c]),
                    ];
                    let mut p = [0i32; 3];
                    if !gauss_make_triangular(&mut a, &mut p, 3) {
                        continue;
                    }
                    gauss_solve_triangular(&a, &p, &mut b, 3);
                    self.icoeff[0][c] = b[didx[c][0]] as f32;
                    self.icoeff[1][c] = b[didx[c][1]] as f32;
                    self.icoeff[2][c] = b[didx[c][2]] as f32;
                    self.icoeff[3][c] = b[didx[c][3]] as f32;
                }
                4 => {
                    let mut a = [
                        1.0,
                        f64::from(self.source[0][0]),
                        f64::from(self.source[0][1]),
                        f64::from(self.source[0][2]),
                        1.0,
                        f64::from(self.source[1][0]),
                        f64::from(self.source[1][1]),
                        f64::from(self.source[1][2]),
                        1.0,
                        f64::from(self.source[2][0]),
                        f64::from(self.source[2][1]),
                        f64::from(self.source[2][2]),
                        1.0,
                        f64::from(self.source[3][0]),
                        f64::from(self.source[3][1]),
                        f64::from(self.source[3][2]),
                    ];
                    let mut b = [
                        f64::from(self.target[0][c]),
                        f64::from(self.target[1][c]),
                        f64::from(self.target[2][c]),
                        f64::from(self.target[3][c]),
                    ];
                    let mut pivot = [0i32; 4];
                    if !gauss_make_triangular(&mut a, &mut pivot, 4) {
                        continue;
                    }
                    gauss_solve_triangular(&a, &pivot, &mut b, 4);
                    self.icoeff[0][c] = b[0] as f32;
                    self.icoeff[1][c] = b[1] as f32;
                    self.icoeff[2][c] = b[2] as f32;
                    self.icoeff[3][c] = b[3] as f32;
                }
                _ => {
                    let n = self.nb_maps.max(0) as usize;
                    let n4 = n + 4;
                    for j in 0..n {
                        for i in j..n {
                            let v = self.kernel(&self.source[i], &self.source[j]);
                            self.a[j * n4 + i] = f64::from(v);
                            self.a[i * n4 + j] = f64::from(v);
                        }
                    }
                    for i in 0..n {
                        self.a[i * n4 + n] = 1.0;
                        self.a[n * n4 + i] = 1.0;
                    }
                    for i in 0..n {
                        self.a[i * n4 + n + 1] = f64::from(self.source[i][0]);
                        self.a[(n + 1) * n4 + i] = f64::from(self.source[i][0]);
                    }
                    for i in 0..n {
                        self.a[i * n4 + n + 2] = f64::from(self.source[i][1]);
                        self.a[(n + 2) * n4 + i] = f64::from(self.source[i][1]);
                    }
                    for i in 0..n {
                        self.a[i * n4 + n + 3] = f64::from(self.source[i][2]);
                        self.a[(n + 3) * n4 + i] = f64::from(self.source[i][2]);
                    }
                    for j in n..n4 {
                        for i in n..n4 {
                            self.a[j * n4 + i] = 0.0;
                        }
                    }
                    let mut a = std::mem::take(&mut self.a);
                    let mut pivot = std::mem::take(&mut self.pivot);
                    let mut b = std::mem::take(&mut self.b);
                    let ok = gauss_make_triangular(&mut a, &mut pivot, n4);
                    if ok {
                        for i in 0..n {
                            b[i] = f64::from(self.target[i][c]);
                        }
                        for i in n..n + 4 {
                            b[i] = 0.0;
                        }
                        gauss_solve_triangular(&a, &pivot, &mut b, n4);
                        for i in 0..n {
                            self.coeff[i][c] = b[i] as f32;
                        }
                        for i in 0..4 {
                            self.icoeff[i][c] = b[n + i] as f32;
                        }
                    }
                    self.a = a;
                    self.pivot = pivot;
                    self.b = b;
                }
            }
        }
    }

    /// `process_frame()` with all three inputs in lockstep.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured || frames.len() != 3 {
            return Err(EINVAL);
        }
        self.import_map(&frames[1], false);
        self.import_map(&frames[2], true);
        if self.changed[0] || self.changed[1] {
            self.build_map();
            self.changed = [false, false];
        }
        let in_frame = &frames[0];
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        let mut out = if in_frame.is_writable() {
            in_frame.clone_ref()
        } else {
            let mut o = alloc_video_frame(self.format, in_frame.width, in_frame.height)?;
            av_frame_copy_props(&mut o, in_frame);
            o
        };
        out.pts = in_frame.pts;

        let maps = self.nb_maps.max(0) as usize;
        let icoeff = self.icoeff;
        let coeff = self.coeff;
        let source = self.source;
        let kernel_type = self.kernel_type;
        let ls0 = in_frame.linesize[0].max(0) as usize;
        let ls1 = in_frame.linesize[1].max(0) as usize;
        let ls2 = in_frame.linesize[2].max(0) as usize;
        let ld0 = out.linesize[0].max(0) as usize;
        let ld1 = out.linesize[1].max(0) as usize;
        let ld2 = out.linesize[2].max(0) as usize;
        for y in 0..h {
            let mut row_r = vec![0f32; w];
            let mut row_g = vec![0f32; w];
            let mut row_b = vec![0f32; w];
            {
                let sr = &in_frame.plane(2)[y * ls2..];
                let sg = &in_frame.plane(0)[y * ls0..];
                let sb = &in_frame.plane(1)[y * ls1..];
                for x in 0..w {
                    let input = [f32_at(sr, x), f32_at(sg, x), f32_at(sb, x)];
                    let srv = input[0];
                    let sgv = input[1];
                    let sbv = input[2];
                    let mut rv = icoeff[0][0];
                    let mut gv = icoeff[0][1];
                    let mut bv = icoeff[0][2];
                    rv += icoeff[1][0] * srv + icoeff[2][0] * sgv + icoeff[3][0] * sbv;
                    gv += icoeff[1][1] * srv + icoeff[2][1] * sgv + icoeff[3][1] * sbv;
                    bv += icoeff[1][2] * srv + icoeff[2][2] * sgv + icoeff[3][2] * sbv;
                    if maps > 4 {
                        for z in 0..maps {
                            let cf = coeff[z];
                            let f = match kernel_type {
                                WEUCLIDEAN => weuclidean_kernel(&input, &source[z]),
                                _ => euclidean_kernel(&input, &source[z]),
                            };
                            rv += f * cf[0];
                            gv += f * cf[1];
                            bv += f * cf[2];
                        }
                    }
                    row_r[x] = rv;
                    row_g[x] = gv;
                    row_b[x] = bv;
                }
            }
            {
                let dr = &mut out.plane_mut(2)[y * ld2..];
                for x in 0..w {
                    set_f32(dr, x, row_r[x]);
                }
            }
            {
                let dg = &mut out.plane_mut(0)[y * ld0..];
                for x in 0..w {
                    set_f32(dg, x, row_g[x]);
                }
            }
            {
                let db = &mut out.plane_mut(1)[y * ld1..];
                for x in 0..w {
                    set_f32(db, x, row_b[x]);
                }
            }
        }
        Ok(out)
    }
}

impl FilterInstance for ColorMapFilter {
    fn name(&self) -> &str {
        "colormap"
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
        // Multi-input filters are driven through filter_frames().
        Ok(frame)
    }
}

// ------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::pixfmt::{AV_PIX_FMT_GRAY8, AV_PIX_FMT_YUV420P};

    fn all_names_resolve(list: &[&str]) {
        for name in list {
            assert!(
                rustmpeg_util::pixfmt::av_pix_fmt_from_name(name).is_some(),
                "unknown pixel format name {name}"
            );
        }
    }

    #[test]
    fn format_lists_resolve() {
        all_names_resolve(EXPOSURE_FORMATS);
        all_names_resolve(MULTIPLY_FORMATS);
        all_names_resolve(REMAP_FORMATS);
        all_names_resolve(REMAP_GRAY_FORMATS);
        all_names_resolve(REMAP_MAP_FORMATS);
        all_names_resolve(PSNR_FORMATS);
        all_names_resolve(COLORMAP_FORMATS);
        assert_eq!(EXPOSURE_FORMATS.len(), 2);
        assert_eq!(MULTIPLY_FORMATS.len(), 2);
        assert_eq!(REMAP_FORMATS.len(), 32);
        assert_eq!(REMAP_GRAY_FORMATS.len(), 6);
        assert_eq!(PSNR_FORMATS.len(), 54);
        assert_eq!(COLORMAP_FORMATS.len(), 2);
    }

    #[test]
    fn exposure_parse() {
        let f = ExposureFilter::parse("").unwrap();
        assert_eq!((f.exposure, f.black), (0.0, 0.0));
        let f = ExposureFilter::parse("-1:0.5").unwrap();
        assert_eq!((f.exposure, f.black), (-1.0, 0.5));
        assert!(ExposureFilter::parse("exposure=3.5").is_err());
        assert!(ExposureFilter::parse("black=2").is_err());
    }

    #[test]
    fn multiply_parse() {
        let f = MultiplyFilter::parse("").unwrap();
        assert_eq!((f.scale, f.offset, f.planes), (1.0, 0.5, 0xF));
        let f = MultiplyFilter::parse("2:0.25:3").unwrap();
        assert_eq!((f.scale, f.offset, f.planes), (2.0, 0.25, 3));
        assert!(MultiplyFilter::parse("scale=-1").is_err());
    }

    #[test]
    fn remap_parse() {
        let f = RemapFilter::parse("").unwrap();
        assert_eq!((f.format, f.fill_rgba), (0, [0, 0, 0, 255]));
        let f = RemapFilter::parse("gray:red@0.5").unwrap();
        assert_eq!((f.format, f.fill_rgba), (1, [255, 0, 0, 127]));
        let f = RemapFilter::parse("fill=0x112233").unwrap();
        assert_eq!(f.fill_rgba, [0x11, 0x22, 0x33, 255]);
        let f = RemapFilter::parse("format=gray").unwrap();
        assert!(f.formats().contains(&AV_PIX_FMT_GRAY8));
        // invalid alpha suffix
        assert!(RemapFilter::parse("fill=red@2").is_err());
        assert!(RemapFilter::parse("fill=red@0.5x").is_err());
    }

    #[test]
    fn remap_fill_colors() {
        let mut f = RemapFilter::parse("fill=red").unwrap();
        let link = {
            let mut l = Link::new(MEDIA_VIDEO);
            l.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P;
            l.w = 32;
            l.h = 24;
            l
        };
        f.configure(&link).unwrap();
        // RGB_TO_Y/U/V_BT709(255, 0, 0, 0)
        assert_eq!(f.fill_color, [63, 102, 240, 255]);
        let mut f = RemapFilter::parse("fill=blue").unwrap();
        let link = {
            let mut l = Link::new(MEDIA_VIDEO);
            l.format = rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
            l.w = 32;
            l.h = 24;
            l
        };
        f.configure(&link).unwrap();
        // rgba_map for rgb24 is {0,1,2,3}
        assert_eq!(f.fill_color, [0, 0, 255, 255]);
    }

    #[test]
    fn psnr_parse_and_setup() {
        let f = PsnrFilter::parse("").unwrap();
        assert_eq!(
            (f.stats_version, f.output_max, f.stats_file.is_none()),
            (1, false, true)
        );
        assert!(PsnrFilter::parse("stats_version=2:output_max=1").is_ok());
        let mut f = PsnrFilter::parse("").unwrap();
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = AV_PIX_FMT_YUV420P;
        l.w = 32;
        l.h = 24;
        f.configure(&l).unwrap();
        assert_eq!(f.average_max, 255);
        assert_eq!(f.nb_components, 3);
        assert_eq!((f.planewidth[1], f.planeheight[1]), (16, 12));
        assert_eq!(f.comps[0], 'y');
        assert!(!f.is_rgb);
    }

    #[test]
    fn psnr_rgb_setup() {
        let mut f = PsnrFilter::parse("").unwrap();
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP;
        l.w = 32;
        l.h = 24;
        f.configure(&l).unwrap();
        assert!(f.is_rgb);
        assert_eq!(f.comps[..3], ['r', 'g', 'b']);
        // gbrp plane order: R is plane 2, G plane 0, B plane 1
        assert_eq!(f.rgba_map, [2, 0, 1, 3]);
    }

    #[test]
    fn colormap_parse() {
        let f = ColorMapFilter::parse("").unwrap();
        assert_eq!(
            (f.patch_w, f.patch_h, f.size, f.target_type, f.kernel_type),
            (64, 64, 0, 1, 0)
        );
        let f = ColorMapFilter::parse("vga:8:relative:weuclidean").unwrap();
        assert_eq!(
            (f.patch_w, f.patch_h, f.size, f.target_type, f.kernel_type),
            (640, 480, 8, 0, 1)
        );
        assert!(ColorMapFilter::parse("patch_size=0x0").is_err());
        assert!(ColorMapFilter::parse("patch_size=64").is_err());
        assert!(ColorMapFilter::parse("nb_patches=65").is_err());
    }
}
