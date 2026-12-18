//! Filter batch 41: limitdiff, mergeplanes, varblur, identity/msad and corr
//! (wave-99).
//!
//! Clean-room ports of `libavfilter/vf_limitdiff.c`,
//! `libavfilter/vf_mergeplanes.c`, `libavfilter/vf_varblur.c`,
//! `libavfilter/vf_identity.c` and `libavfilter/vf_corr.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING for `libavfilter` and no `libavfilter` entry is IN_PROGRESS. The
//! system ffmpeg 9.1 on PATH exposes every filter (`limitdiff`, `mergeplanes`,
//! `varblur`, `identity`, `msad`, `corr`). None needs a GPU, an external
//! library, a neural-network backend, the libavutil FFT or a hardware frame
//! pool, and all are deterministic scalar C once `-cpuflags 0` disables SIMD.
//! `vf_detelecine.c` is a documented reject in `.rustmpeg/JOURNAL.md`
//! ("detelecine 9.1 is not oracle-stable") and was not picked.
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `limitdiff`:
//!   - `threshold` (float, default `1/255`, range 0..1, runtime).
//!   - `elasticity` (float, default 2, range 0..10, runtime).
//!   - `reference` (bool, default 0, range 0..1).
//!   - `planes` (int, default 0xF, range 0..0xF, runtime).
//!   - Positional: `threshold elasticity reference planes`.
//! * `mergeplanes`:
//!   - `mapping` (int, default -1, range -1..0x33333333, deprecated).
//!   - `format` (pixel format, default `yuva444p`, range 0..INT_MAX).
//!   - `map0s`/`map0p` ... `map3s`/`map3p` (int, default 0, range 0..3).
//!   - Positional: `mapping format map0s map0p map1s map1p map2s map2p
//!     map3s map3p`.
//! * `varblur`:
//!   - `min_r` (int, default 0, range 0..254, runtime).
//!   - `max_r` (int, default 8, range 1..255, runtime).
//!   - `planes` (int, default 0xF, range 0..0xF, runtime).
//!   - Positional: `min_r max_r planes`.
//! * `identity`/`msad`: no options (`options` is `{ NULL }`); the
//!   framesync child options (`eof_action`, `shortest`, `repeatlast`,
//!   `ts_sync_mode`) are not filter options and are not modelled here.
//! * `corr`: no options (`options` is `{ NULL }`).
//!
//! Numeric option values use the C `av_expr_parse_and_eval` path with the
//! unit constants plus `default`/`max`/`min`/`none`/`all`, then the
//! `write_number()` conversions (`llrint` for integers, a float cast for
//! floats).
//!
//! # Pixel formats
//!
//! The exact upstream `pix_fmts[]` lists are reproduced as name constants
//! (`LIMITDIFF_FORMATS`, `VARBLUR_FORMATS`, `IDENTITY_FORMATS`). Native
//! little-endian names are used for the `AV_PIX_FMT_*` aliases of this host.
//! `mergeplanes` derives its input list at init from the output descriptor
//! (same depth, same endianness beyond 8 bits, one plane per component).
//!
//! # Port notes / limits
//!
//! * Slice threading collapses to one job (`-filter_threads 1` is the oracle
//!   setting): every per-slice loop runs sequentially in the C order.
//! * Framesync is represented by explicit multi-input entry points: callers
//!   hand frames in lockstep (`filter_frames(&[main, reference, ...])` or
//!   `filter_pair(main, Some(reference))`). The C `EXT_STOP`/`EXT_INFINITY`
//!   buffering policy and the `eof_action`/`repeatlast` options are graph
//!   plumbing, not filter math; a missing reference passes the main frame
//!   through exactly like `ff_framesync_dualinput_get()` returning NULL.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * `identity`/`corr` are metadata-only: the frame is returned unchanged
//!   with the `lavfi.<name>.<name>.<comp>` and `..._avg` metadata entries,
//!   and `log_line()` reproduces the C `uninit()` summary.
//! * `mergeplanes`' input pads are dynamic (`in0`..`in3`); `filter_frames`
//!   validates plane existence, depth, width and height like
//!   `config_output()` does.
//! * `varblur` reads the radius frame plane by plane. The C has no NULL
//!   check there (a radius frame with fewer planes crashes); the port
//!   returns `EINVAL` instead.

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
use std::fmt::Write as _;
use rustmpeg_util::pixfmt::{AV_PIX_FMT_FLAG_BAYER, AV_PIX_FMT_FLAG_XYZ};
use rustmpeg_util::{
    av_expr_parse_and_eval, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get, AVFrame, PixDesc, AV_PIX_FMT_FLAG_ALPHA,
    AV_PIX_FMT_FLAG_BE, AV_PIX_FMT_FLAG_BITSTREAM, AV_PIX_FMT_FLAG_HWACCEL,
    AV_PIX_FMT_FLAG_PLANAR, AV_PIX_FMT_FLAG_PALETTE, AV_PIX_FMT_FLAG_RGB,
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


/// `AV_OPT_TYPE_INT64` value parsing.
fn parse_int64_opt(s: &str, min: f64, max: f64, default: f64) -> Result<i64, i32> {
    Ok(llrint(eval_number(s, min, max, &[], default)?))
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

/// `av_clip_uintp2_c()`.
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1 << p) - 1) as u32
    } else {
        a as u32
    }
}

/// `av_clipd()`.
fn av_clipd(a: f64, min: f64, max: f64) -> f64 {
    if a < min {
        min
    } else if a > max {
        max
    } else {
        a
    }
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
        if v < 0.0 { "-inf".to_string() } else { "inf".to_string() }
    } else {
        format!("{v:.6}")
    }
}


// =============================================================== limitdiff
//
// Port of `vf_limitdiff.c`.

/// `limitdiff`'s `pix_fmts[]` list (LE names on this host).
pub const LIMITDIFF_FORMATS: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p",
    "yuva422p", "yuv422p", "yuva420p", "yuv420p", "yuvj422p", "yuvj420p",
    "yuvj411p", "yuv411p", "yuv410p",
    "yuv420p9le", "yuv422p9le", "yuv444p9le",
    "yuv420p10le", "yuv422p10le", "yuv444p10le",
    "yuv420p12le", "yuv422p12le", "yuv444p12le", "yuv440p12le",
    "yuv420p14le", "yuv422p14le", "yuv444p14le",
    "yuv420p16le", "yuv422p16le", "yuv444p16le",
    "yuva420p9le", "yuva422p9le", "yuva444p9le",
    "yuva420p10le", "yuva422p10le", "yuva444p10le",
    "yuva422p12le", "yuva444p12le",
    "yuva420p16le", "yuva422p16le", "yuva444p16le",
    "gbrp", "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le", "gbrp16le",
    "gbrap", "gbrap10le", "gbrap12le", "gbrap16le",
    "gray", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
];

/// `vf_limitdiff.c`.
pub struct LimitDiffFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold` option (0..1, default 1/255).
    pub threshold: f32,
    /// `elasticity` option (0..10, default 2).
    pub elasticity: f32,
    /// `reference` option (default false).
    pub reference: bool,
    /// `planes` option (0..0xF, default 0xF).
    pub planes: i32,
    /// `thr1` computed in `config_input()`.
    pub thr1: i32,
    /// `thr2` computed in `config_input()`.
    pub thr2: i32,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    nb_planes: usize,
    depth: i32,
    format: i32,
    configured: bool,
}

impl LimitDiffFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 1.0 / 255.0,
            elasticity: 2.0,
            reference: false,
            planes: 0xF,
            thr1: 0,
            thr2: 0,
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            depth: 8,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["threshold", "elasticity", "reference", "planes"],
            |key, val| {
                match key {
                    "threshold" => {
                        s.threshold = parse_float_opt(val, 0.0, 1.0, 1.0 / 255.0)?;
                    }
                    "elasticity" => {
                        s.elasticity = parse_float_opt(val, 0.0, 10.0, 2.0)?;
                    }
                    "reference" => s.reference = parse_bool_opt(val)?,
                    "planes" => s.planes = parse_int_opt(val, 0.0, 0xF as f64, 0xF as f64)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.in_pads.push(FilterPad::new("filtered", MEDIA_VIDEO));
        s.in_pads.push(FilterPad::new("source", MEDIA_VIDEO));
        if s.reference {
            s.in_pads.push(FilterPad::new("reference", MEDIA_VIDEO));
        }
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        LIMITDIFF_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_input()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, LIMITDIFF_FORMATS) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.linesize =
            av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.depth = d.comp[0].depth;
        self.thr1 = (self.threshold * ((1 << self.depth) - 1) as f32) as i32;
        self.thr2 = (self.thr1 as f32 * self.elasticity) as i32;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `limitdiff8()`.
    fn limitdiff8(
        filtered: &[u8],
        dst: &mut [u8],
        source: &[u8],
        reference: &[u8],
        thr1: i32,
        thr2: i32,
        w: usize,
    ) {
        for x in 0..w {
            let diff = i32::from(filtered[x]) - i32::from(source[x]);
            let diff_ref = (i32::from(filtered[x]) - i32::from(reference[x])).abs();
            dst[x] = if diff_ref <= thr1 {
                filtered[x]
            } else if diff_ref >= thr2 {
                source[x]
            } else {
                rustmpeg_util::av_clip_uint8(
                    i32::from(source[x]) + diff * (thr2 - diff_ref) / (thr2 - thr1),
                ) as u8
            };
        }
    }

    /// `limitdiff16()`.
    fn limitdiff16(
        filtered: &[u8],
        dst: &mut [u8],
        source: &[u8],
        reference: &[u8],
        thr1: i32,
        thr2: i32,
        w: usize,
        depth: i32,
    ) {
        for x in 0..w {
            let f = u16::from_le_bytes([filtered[2 * x], filtered[2 * x + 1]]);
            let src = u16::from_le_bytes([source[2 * x], source[2 * x + 1]]);
            let r = u16::from_le_bytes([reference[2 * x], reference[2 * x + 1]]);
            let diff = i32::from(f) - i32::from(src);
            let diff_ref = (i32::from(f) - i32::from(r)).abs();
            let v = if diff_ref <= thr1 {
                i32::from(f)
            } else if diff_ref >= thr2 {
                i32::from(src)
            } else {
                av_clip_uintp2(
                    i32::from(src) + diff * (thr2 - diff_ref) / (thr2 - thr1),
                    depth,
                ) as i32
            };
            dst[2 * x..2 * x + 2].copy_from_slice(&(v as u16).to_le_bytes());
        }
    }

    /// `limitdiff_slice()` for one output frame with all inputs in lockstep.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let need = 2 + usize::from(self.reference);
        if frames.len() != need {
            return Err(EINVAL);
        }
        let filtered = &frames[0];
        let source = &frames[1];
        let reference = if self.reference { &frames[2] } else { &frames[1] };
        if filtered.width != source.width
            || filtered.height != source.height
            || filtered.width != reference.width
            || filtered.height != reference.height
        {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, filtered.width, filtered.height)?;
        av_frame_copy_props(&mut out, filtered);
        out.pts = filtered.pts;

        let depth = self.depth;
        let is8 = depth == 8;
        for p in 0..self.nb_planes {
            let h = self.planeheight[p].max(0) as usize;
            let w = self.planewidth[p].max(0) as usize;
            let ls = self.linesize[p].max(0) as usize;
            let dls = out.linesize[p].max(0) as usize;
            let fls = filtered.linesize[p].max(0) as usize;
            let sls = source.linesize[p].max(0) as usize;
            let rls = reference.linesize[p].max(0) as usize;
            if (1 << p) & self.planes == 0 {
                for y in 0..h {
                    let src = &filtered.plane(p)[y * fls..y * fls + ls];
                    let dst = &mut out.plane_mut(p)[y * dls..y * dls + ls];
                    dst.copy_from_slice(src);
                }
                continue;
            }
            for y in 0..h {
                let f = &filtered.plane(p)[y * fls..y * fls + ls];
                let src = &source.plane(p)[y * sls..y * sls + sls.min(ls)];
                let r = &reference.plane(p)[y * rls..y * rls + rls.min(ls)];
                let dst = &mut out.plane_mut(p)[y * dls..y * dls + ls];
                if is8 {
                    Self::limitdiff8(f, dst, src, r, self.thr1, self.thr2, w);
                } else {
                    Self::limitdiff16(f, dst, src, r, self.thr1, self.thr2, w, depth);
                }
            }
        }
        Ok(out)
    }
}

impl FilterInstance for LimitDiffFilter {
    fn name(&self) -> &str {
        "limitdiff"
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
        // Single-input fallback: without the second input framesync produces
        // no output; the port passes the frame through.
        Ok(frame)
    }
}

// ============================================================== mergeplanes
//
// Port of `vf_mergeplanes.c`.

/// One entry of `Mapping`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// `input` stream index.
    pub input: i32,
    /// `plane` index inside that input.
    pub plane: i32,
}

/// `AV_OPT_TYPE_PIXEL_FMT` value parsing (`set_string_fmt()`).
fn parse_pix_fmt_opt(s: &str) -> Result<i32, i32> {
    let t = strip_quotes(s);
    if t == "none" {
        return Ok(-1);
    }
    if let Some(f) = rustmpeg_util::pixfmt::av_pix_fmt_from_name(&t) {
        return Ok(f);
    }
    // strtol(val, &tail, 0) fallback: decimal or 0x hex, fully consumed.
    let (neg, body) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.as_str()),
    };
    let v = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| EINVAL)?
    } else {
        body.parse::<i64>().map_err(|_| EINVAL)?
    };
    let v = if neg { -v } else { v };
    if !(0..270).contains(&v) {
        return Err(EINVAL);
    }
    Ok(v as i32)
}

/// `vf_mergeplanes.c`.
pub struct MergePlanesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mapping` option (deprecated, default -1, range -1..0x33333333).
    pub mapping: i64,
    /// `format` option (default `yuva444p`).
    pub out_fmt: i32,
    /// `map[4]` after `init()`.
    pub map: [Mapping; 4],
    /// Number of dynamic inputs (`init()`).
    pub nb_inputs: usize,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    configured: bool,
}

impl MergePlanesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mapping: -1,
            out_fmt: 79, // AV_PIX_FMT_YUVA444P
            map: [Mapping::default(); 4],
            nb_inputs: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            configured: false,
        });
        walk_opts(
            args,
            &[
                "mapping", "format", "map0s", "map0p", "map1s", "map1p", "map2s", "map2p",
                "map3s", "map3p",
            ],
            |key, val| {
                match key {
                    "mapping" => {
                        s.mapping = parse_int64_opt(val, -1.0, 0x3333_3333 as f64, -1.0)?;
                    }
                    "format" => s.out_fmt = parse_pix_fmt_opt(val)?,
                    "map0s" => s.map[0].input = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map0p" => s.map[0].plane = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map1s" => s.map[1].input = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map1p" => s.map[1].plane = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map2s" => s.map[2].input = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map2p" => s.map[2].plane = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map3s" => s.map[3].input = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    "map3p" => s.map[3].plane = parse_int_opt(val, 0.0, 3.0, 0.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.init()?;
        Ok(s)
    }

    /// `init()`: resolve the deprecated `mapping` option, validate the
    /// planes and create the dynamic input pads.
    fn init(&mut self) -> Result<(), i32> {
        let outdesc = av_pix_fmt_desc_get(self.out_fmt).ok_or(EINVAL)?;
        if outdesc.flags & AV_PIX_FMT_FLAG_PLANAR == 0 || outdesc.nb_components < 2 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(self.out_fmt).map_err(|_| EINVAL)? as usize;
        let mut m = self.mapping;
        for i in (0..self.nb_planes).rev() {
            if m >= 0 && m <= 0x3333_3333 {
                self.map[i].plane = (m & 0xf) as i32;
                m >>= 4;
                self.map[i].input = (m & 0xf) as i32;
                m >>= 4;
            }
            if self.map[i].plane > 3 || self.map[i].input > 3 {
                return Err(EINVAL);
            }
            self.nb_inputs = self.nb_inputs.max(self.map[i].input as usize + 1);
        }
        if self.nb_inputs == 0 || self.nb_inputs > 4 {
            return Err(EINVAL);
        }
        let fmts = Self::input_formats(&outdesc);
        for i in 0..self.nb_inputs {
            self.in_pads.push(FilterPad::with_formats(
                &format!("in{i}"),
                MEDIA_VIDEO,
                &fmts,
            ));
        }
        Ok(())
    }

    /// `query_formats()` input list: every format with the output's depth,
    /// matching endianness beyond 8 bits and one plane per component.
    #[must_use]
    pub fn input_formats(outdesc: &PixDesc) -> Vec<i32> {
        let mut out = Vec::new();
        for fmt in 0..rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
            let Some(desc) = av_pix_fmt_desc_get(fmt) else {
                continue;
            };
            if desc.comp[0].depth != outdesc.comp[0].depth {
                continue;
            }
            if desc.comp[0].depth > 8
                && (desc.flags & AV_PIX_FMT_FLAG_BE) != (outdesc.flags & AV_PIX_FMT_FLAG_BE)
            {
                continue;
            }
            if av_pix_fmt_count_planes(fmt).ok() != Some(desc.nb_components) {
                continue;
            }
            out.push(fmt);
        }
        out
    }

    /// Output pixel formats (`ff_add_format(&formats, s->out_fmt)`).
    #[must_use]
    pub fn output_formats(&self) -> Vec<i32> {
        vec![self.out_fmt]
    }

    /// `config_output()` dimension bookkeeping.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let outdesc = av_pix_fmt_desc_get(self.out_fmt).ok_or(EINVAL)?;
        self.planewidth[1] = ceil_rshift(link.w, outdesc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, outdesc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.configured = true;
        Ok(())
    }

    /// `process_frame()`: copy each mapped input plane into the output.
    pub fn filter_frames(&mut self, frames: &[AVFrame]) -> Result<AVFrame, i32> {
        if !self.configured || frames.len() != self.nb_inputs {
            return Err(EINVAL);
        }
        let outdesc = av_pix_fmt_desc_get(self.out_fmt).ok_or(EINVAL)?;
        let mut out = alloc_video_frame(self.out_fmt, frames[0].width, frames[0].height)?;
        out.pts = frames[0].pts;
        for i in 0..self.nb_planes {
            let input = self.map[i].input as usize;
            let plane = self.map[i].plane as usize;
            let indesc = av_pix_fmt_desc_get(frames[input].format).ok_or(EINVAL)?;
            let in_nb_planes =
                av_pix_fmt_count_planes(frames[input].format).map_err(|_| EINVAL)? as usize;
            if plane + 1 > in_nb_planes {
                return Err(EINVAL);
            }
            if outdesc.comp[i].depth != indesc.comp[plane].depth {
                return Err(EINVAL);
            }
            let iw = if plane == 1 || plane == 2 {
                ceil_rshift(frames[input].width, indesc.log2_chroma_w)
            } else {
                frames[input].width
            };
            let ih = if plane == 1 || plane == 2 {
                ceil_rshift(frames[input].height, indesc.log2_chroma_h)
            } else {
                frames[input].height
            };
            if self.planewidth[i] != iw || self.planeheight[i] != ih {
                return Err(EINVAL);
            }
            let bytes =
                self.planewidth[i].max(0) as usize * ((indesc.comp[plane].depth + 7) / 8) as usize;
            let src_ls = frames[input].linesize[plane].max(0) as usize;
            let dst_ls = out.linesize[i].max(0) as usize;
            for y in 0..self.planeheight[i].max(0) as usize {
                let src = &frames[input].plane(plane)[y * src_ls..y * src_ls + bytes];
                let dst = &mut out.plane_mut(i)[y * dst_ls..y * dst_ls + bytes];
                dst.copy_from_slice(src);
            }
        }
        Ok(out)
    }
}

impl FilterInstance for MergePlanesFilter {
    fn name(&self) -> &str {
        "mergeplanes"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        self.output_formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        if self.nb_inputs == 1 {
            self.filter_frames(&[frame])
        } else {
            // Multi-input filters are driven through filter_frames().
            Ok(frame)
        }
    }
}

// ================================================================== varblur
//
// Port of `vf_varblur.c`.

/// `varblur`'s `pix_fmts[]` list (LE names on this host).
pub const VARBLUR_FORMATS: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p",
    "yuva422p", "yuv422p", "yuva420p", "yuv420p", "yuvj422p", "yuvj420p",
    "yuvj411p", "yuv411p", "yuv410p",
    "yuv420p9le", "yuv422p9le", "yuv444p9le",
    "yuv420p10le", "yuv422p10le", "yuv444p10le",
    "yuv420p12le", "yuv422p12le", "yuv444p12le", "yuv440p12le",
    "yuv420p14le", "yuv422p14le", "yuv444p14le",
    "yuv420p16le", "yuv422p16le", "yuv444p16le",
    "yuva420p9le", "yuva422p9le", "yuva444p9le",
    "yuva420p10le", "yuva422p10le", "yuva444p10le",
    "yuva422p12le", "yuva444p12le",
    "yuva420p16le", "yuva422p16le", "yuva444p16le",
    "gbrp", "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le", "gbrp16le",
    "gbrap", "gbrap10le", "gbrap12le", "gbrap16le",
    "gray", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
    "gbrpf32le", "gbrapf32le",
];

fn sat_get_u32(buf: &[u8], idx: usize) -> u32 {
    u32::from_le_bytes([buf[4 * idx], buf[4 * idx + 1], buf[4 * idx + 2], buf[4 * idx + 3]])
}

fn sat_set_u32(buf: &mut [u8], idx: usize, v: u32) {
    buf[4 * idx..4 * idx + 4].copy_from_slice(&v.to_le_bytes());
}

fn sat_get_u64(buf: &[u8], idx: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[8 * idx..8 * idx + 8]);
    u64::from_le_bytes(b)
}

fn sat_set_u64(buf: &mut [u8], idx: usize, v: u64) {
    buf[8 * idx..8 * idx + 8].copy_from_slice(&v.to_le_bytes());
}

fn sat_get_f64(buf: &[u8], idx: usize) -> f64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[8 * idx..8 * idx + 8]);
    f64::from_le_bytes(b)
}

fn sat_set_f64(buf: &mut [u8], idx: usize, v: f64) {
    buf[8 * idx..8 * idx + 8].copy_from_slice(&v.to_le_bytes());
}

fn f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

/// `lerpf()`.
fn lerpf(v0: f32, v1: f32, f: f32) -> f32 {
    v0 + (v1 - v0) * f
}

/// `vf_varblur.c`.
pub struct VarBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `min_r` option (0..254, default 0).
    pub min_radius: i32,
    /// `max_r` option (1..255, default 8).
    pub max_radius: i32,
    /// `planes` option (0..0xF, default 0xF).
    pub planes: i32,
    depth: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    nb_planes: usize,
    sat: [Vec<u8>; 4],
    sat_linesize: [usize; 4],
    format: i32,
    configured: bool,
}

impl VarBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("radius", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            min_radius: 0,
            max_radius: 8,
            planes: 0xF,
            depth: 8,
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            sat: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            sat_linesize: [0; 4],
            format: -1,
            configured: false,
        });
        walk_opts(args, &["min_r", "max_r", "planes"], |key, val| {
            match key {
                "min_r" => s.min_radius = parse_int_opt(val, 0.0, 254.0, 0.0)?,
                "max_r" => s.max_radius = parse_int_opt(val, 1.0, 255.0, 8.0)?,
                "planes" => s.planes = parse_int_opt(val, 0.0, 0xF as f64, 0xF as f64)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        VARBLUR_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    /// `config_output()` plus the per-plane buffers of `config_output()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, VARBLUR_FORMATS) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        for p in 0..self.nb_planes {
            // The C sizes every plane's SAT from the full output dimensions.
            self.sat_linesize[p] = (link.w + 1) as usize * (4 + 4 * usize::from(self.depth > 8));
            self.sat[p] = vec![0u8; self.sat_linesize[p] * (link.h + 1) as usize];
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `COMPUTE_SAT` for the 8-bit template.
    fn compute_sat8(
        src: &[u8],
        linesize: usize,
        w: usize,
        h: usize,
        dst: &mut [u8],
        dst_linesize: usize,
    ) {
        let dst_ls = dst_linesize / 4;
        let mut drow = dst_ls; // dst += dst_linesize (in samples)
        for y in 0..h {
            let s = &src[y * linesize..];
            let mut sum: u32 = 0;
            for x in 1..w {
                sum = sum.wrapping_add(u32::from(s[x - 1]));
                let prev = sat_get_u32(dst, drow + x - dst_ls);
                sat_set_u32(dst, drow + x, sum.wrapping_add(prev));
            }
            drow += dst_ls;
        }
    }

    /// `COMPUTE_SAT` for the 16-bit template.
    fn compute_sat16(
        src: &[u8],
        linesize: usize,
        w: usize,
        h: usize,
        dst: &mut [u8],
        dst_linesize: usize,
    ) {
        let dst_ls = dst_linesize / 8;
        let mut drow = dst_ls;
        for y in 0..h {
            let s = &src[y * linesize..];
            let mut sum: u64 = 0;
            for x in 1..w {
                sum = sum.wrapping_add(u64::from(u16_le(&s[2 * (x - 1)..])));
                let prev = sat_get_u64(dst, drow + x - dst_ls);
                sat_set_u64(dst, drow + x, sum.wrapping_add(prev));
            }
            drow += dst_ls;
        }
    }

    /// `COMPUTE_SAT` for the float template.
    fn compute_sat32(
        src: &[u8],
        linesize: usize,
        w: usize,
        h: usize,
        dst: &mut [u8],
        dst_linesize: usize,
    ) {
        let dst_ls = dst_linesize / 8;
        let mut drow = dst_ls;
        for y in 0..h {
            let s = &src[y * linesize..];
            let mut sum = 0.0f64;
            for x in 1..w {
                sum += f64::from(f32_le(&s[4 * (x - 1)..]));
                let prev = sat_get_f64(dst, drow + x - dst_ls);
                sat_set_f64(dst, drow + x, sum + prev);
            }
            drow += dst_ls;
        }
    }

    /// `BLUR_PLANE` for the 8-bit template.
    fn blur_plane8(
        &self,
        ddst: &mut [u8],
        ddst_linesize: usize,
        rrptr: &[u8],
        rrptr_linesize: usize,
        w: i32,
        h: i32,
        pptr: &[u8],
        pptr_linesize: usize,
        slice_start: usize,
        slice_end: usize,
    ) {
        let ddepth = self.depth;
        let dst_linesize = ddst_linesize;
        let ptr_linesize = pptr_linesize / 4;
        let rptr_linesize = rrptr_linesize;
        let minr = 2.0f32 * self.min_radius as f32 + 1.0;
        let maxr = 2.0f32 * self.max_radius as f32 + 1.0;
        let scaler = (maxr - minr) / ((1i64 << ddepth) - 1) as f32;
        for y in slice_start..slice_end {
            let rrow = &rrptr[y * rptr_linesize..];
            let drow_off = y * dst_linesize;
            for x in 0..w as usize {
                let radiusf = minr + (2.0 * f32::from(rrow[x]) + 1.0 - minr).max(0.0) * scaler;
                let radius = radiusf.floor() as i32;
                let factor = radiusf - radius as f32;
                let nradius = radius + 1;
                let l = radius.min(x as i32);
                let r = radius.min(w - x as i32 - 1);
                let t = radius.min(y as i32);
                let b = radius.min(h - y as i32 - 1);
                let nl = nradius.min(x as i32);
                let nr = nradius.min(w - x as i32 - 1);
                let nt = nradius.min(y as i32);
                let nb = nradius.min(h - y as i32 - 1);
                let tl = sat_get_u32(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let tr = sat_get_u32(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let bl = sat_get_u32(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let br = sat_get_u32(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let ntl = sat_get_u32(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let ntr = sat_get_u32(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let nbl = sat_get_u32(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let nbr = sat_get_u32(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let div = ((l + r) * (t + b)) as u32;
                let ndiv = ((nl + nr) * (nt + nb)) as u32;
                let p0 = (br.wrapping_add(tl).wrapping_sub(bl).wrapping_sub(tr)) / div;
                let n0 = (nbr.wrapping_add(ntl).wrapping_sub(nbl).wrapping_sub(ntr)) / ndiv;
                let v = lerpf(p0 as f32, n0 as f32, factor).round_ties_even() as i32;
                ddst[drow_off + x] = av_clip_uintp2(v, ddepth) as u8;
            }
        }
    }

    /// `BLUR_PLANE` for the 16-bit template.
    fn blur_plane16(
        &self,
        ddst: &mut [u8],
        ddst_linesize: usize,
        rrptr: &[u8],
        rrptr_linesize: usize,
        w: i32,
        h: i32,
        pptr: &[u8],
        pptr_linesize: usize,
        slice_start: usize,
        slice_end: usize,
    ) {
        let ddepth = self.depth;
        let dst_linesize = ddst_linesize / 2;
        let ptr_linesize = pptr_linesize / 8;
        let rptr_linesize = rrptr_linesize / 2;
        let minr = 2.0f32 * self.min_radius as f32 + 1.0;
        let maxr = 2.0f32 * self.max_radius as f32 + 1.0;
        let scaler = (maxr - minr) / ((1i64 << ddepth) - 1) as f32;
        for y in slice_start..slice_end {
            let rrow = &rrptr[y * rptr_linesize * 2..];
            let drow_off = y * dst_linesize;
            for x in 0..w as usize {
                let radiusf =
                    minr + (2.0 * f32::from(u16_le(&rrow[2 * x..])) + 1.0 - minr).max(0.0) * scaler;
                let radius = radiusf.floor() as i32;
                let factor = radiusf - radius as f32;
                let nradius = radius + 1;
                let l = radius.min(x as i32);
                let r = radius.min(w - x as i32 - 1);
                let t = radius.min(y as i32);
                let b = radius.min(h - y as i32 - 1);
                let nl = nradius.min(x as i32);
                let nr = nradius.min(w - x as i32 - 1);
                let nt = nradius.min(y as i32);
                let nb = nradius.min(h - y as i32 - 1);
                let tl = sat_get_u64(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let tr = sat_get_u64(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let bl = sat_get_u64(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let br = sat_get_u64(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let ntl = sat_get_u64(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let ntr = sat_get_u64(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let nbl = sat_get_u64(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let nbr = sat_get_u64(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let div = ((l + r) * (t + b)) as u64;
                let ndiv = ((nl + nr) * (nt + nb)) as u64;
                let p0 = (br.wrapping_add(tl).wrapping_sub(bl).wrapping_sub(tr)) / div;
                let n0 = (nbr.wrapping_add(ntl).wrapping_sub(nbl).wrapping_sub(ntr)) / ndiv;
                let v = lerpf(p0 as f32, n0 as f32, factor).round_ties_even() as i32;
                let clip = av_clip_uintp2(v, ddepth);
                ddst[2 * (drow_off + x)..2 * (drow_off + x) + 2]
                    .copy_from_slice(&(clip as u16).to_le_bytes());
            }
        }
    }

    /// `BLUR_PLANE` for the float template.
    fn blur_plane32(
        &self,
        ddst: &mut [u8],
        ddst_linesize: usize,
        rrptr: &[u8],
        rrptr_linesize: usize,
        w: i32,
        h: i32,
        pptr: &[u8],
        pptr_linesize: usize,
        slice_start: usize,
        slice_end: usize,
    ) {
        let dst_linesize = ddst_linesize / 4;
        let ptr_linesize = pptr_linesize / 8;
        let rptr_linesize = rrptr_linesize / 4;
        let minr = 2.0f32 * self.min_radius as f32 + 1.0;
        let maxr = 2.0f32 * self.max_radius as f32 + 1.0;
        let scaler = (maxr - minr) / 1.0; // ddepth == 1 for the float template
        for y in slice_start..slice_end {
            let rrow = &rrptr[y * rptr_linesize * 4..];
            let drow_off = y * dst_linesize;
            for x in 0..w as usize {
                let radiusf =
                    minr + (2.0 * f32_le(&rrow[4 * x..]) + 1.0 - minr).max(0.0) * scaler;
                let radius = radiusf.floor() as i32;
                let factor = radiusf - radius as f32;
                let nradius = radius + 1;
                let l = radius.min(x as i32);
                let r = radius.min(w - x as i32 - 1);
                let t = radius.min(y as i32);
                let b = radius.min(h - y as i32 - 1);
                let nl = nradius.min(x as i32);
                let nr = nradius.min(w - x as i32 - 1);
                let nt = nradius.min(y as i32);
                let nb = nradius.min(h - y as i32 - 1);
                let tl = sat_get_f64(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let tr = sat_get_f64(pptr, ((y as i32 - t) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let bl = sat_get_f64(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 - l) as usize);
                let br = sat_get_f64(pptr, ((y as i32 + b) as usize) * ptr_linesize + (x as i32 + r) as usize);
                let ntl = sat_get_f64(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let ntr = sat_get_f64(pptr, ((y as i32 - nt) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let nbl = sat_get_f64(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 - nl) as usize);
                let nbr = sat_get_f64(pptr, ((y as i32 + nb) as usize) * ptr_linesize + (x as i32 + nr) as usize);
                let div = ((l + r) * (t + b)) as f64;
                let ndiv = ((nl + nr) * (nt + nb)) as f64;
                let p0 = (br + tl - bl - tr) / div;
                let n0 = (nbr + ntl - nbl - ntr) / ndiv;
                let v = lerpf(p0 as f32, n0 as f32, factor);
                ddst[4 * (drow_off + x)..4 * (drow_off + x) + 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    /// `blur_frame()`: compute the SAT of each selected plane then blur.
    fn blur_frame(&mut self, inp: &AVFrame, radius: &AVFrame) -> Result<AVFrame, i32> {
        if inp.width != radius.width || inp.height != radius.height {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, inp.width, inp.height)?;
        av_frame_copy_props(&mut out, inp);
        out.pts = inp.pts;

        for p in 0..self.nb_planes {
            if (1 << p) & self.planes == 0 {
                continue;
            }
            let linesize = inp.linesize[p].max(0) as usize;
            let width = self.planewidth[p].max(0) as usize;
            let height = self.planeheight[p].max(0) as usize;
            let src = inp.plane(p).to_vec();
            let dst_ls = self.sat_linesize[p];
            let dst = &mut self.sat[p];
            if self.depth <= 8 {
                Self::compute_sat8(&src, linesize, width, height, dst, dst_ls);
            } else if self.depth <= 16 {
                Self::compute_sat16(&src, linesize, width, height, dst, dst_ls);
            } else {
                Self::compute_sat32(&src, linesize, width, height, dst, dst_ls);
            }
        }

        for p in 0..self.nb_planes {
            let h = self.planeheight[p].max(0) as usize;
            let w = self.planewidth[p].max(0) as usize;
            let ls = inp.linesize[p].max(0) as usize;
            let dls = out.linesize[p].max(0) as usize;
            if (1 << p) & self.planes == 0 {
                let bytes = w * ((self.depth as usize + 7) / 8);
                for y in 0..h {
                    let src = &inp.plane(p)[y * ls..y * ls + bytes];
                    let dst = &mut out.plane_mut(p)[y * dls..y * dls + bytes];
                    dst.copy_from_slice(src);
                }
                continue;
            }
            // The C reads radius->data[p] without a NULL check; a radius
            // frame without that plane would crash there. Reject instead.
            if !radius.plane_exists(p) {
                return Err(EINVAL);
            }
            let rls = radius.linesize[p].max(0) as usize;
            let sat_ls = self.sat_linesize[p];
            let rad_plane = radius.plane(p).to_vec();
            let dst = out.plane_mut(p);
            match self.depth {
                0..=8 => self.blur_plane8(
                    dst, dls, &rad_plane, rls, self.planewidth[p], self.planeheight[p],
                    &self.sat[p], sat_ls, 0, h,
                ),
                9..=16 => self.blur_plane16(
                    dst, dls, &rad_plane, rls, self.planewidth[p], self.planeheight[p],
                    &self.sat[p], sat_ls, 0, h,
                ),
                _ => self.blur_plane32(
                    dst, dls, &rad_plane, rls, self.planewidth[p], self.planeheight[p],
                    &self.sat[p], sat_ls, 0, h,
                ),
            }
        }
        Ok(out)
    }

    /// `varblur_frame()`: main frame plus optional radius frame.
    pub fn filter_pair(&mut self, main: AVFrame, radius: Option<&AVFrame>) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        match radius {
            None => Ok(main),
            Some(r) => {
                if self.max_radius <= self.min_radius {
                    self.max_radius = self.min_radius + 1;
                }
                self.blur_frame(&main, r)
            }
        }
    }
}

impl FilterInstance for VarBlurFilter {
    fn name(&self) -> &str {
        "varblur"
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
        Ok(frame)
    }
}

// =========================================================== identity / msad
//
// Port of `vf_identity.c`.

/// `identity`/`msad`/`corr`'s shared `pix_fmts[]` list (LE names on this
/// host).
pub const IDENTITY_FORMATS: &[&str] = &[
    "gray", "gray9le", "gray10le", "gray12le", "gray14le", "gray16le",
    "yuv420p", "yuv422p", "yuv444p",
    "yuva420p", "yuva422p", "yuva444p",
    "yuv420p9le", "yuv422p9le", "yuv444p9le",
    "yuva420p9le", "yuva422p9le", "yuva444p9le",
    "yuv420p10le", "yuv422p10le", "yuv444p10le",
    "yuva420p10le", "yuva422p10le", "yuva444p10le",
    "yuv420p12le", "yuv422p12le", "yuv444p12le",
    "yuv420p14le", "yuv422p14le", "yuv444p14le",
    "yuv420p16le", "yuv422p16le", "yuv444p16le",
    "yuva420p16le", "yuva422p16le", "yuva444p16le",
    "yuv440p", "yuv411p", "yuv410p",
    "yuvj411p", "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p",
    "gbrp", "gbrp9le", "gbrp10le", "gbrp12le", "gbrp14le", "gbrp16le",
    "gbrap", "gbrap10le", "gbrap12le", "gbrap16le",
];

/// `ff_fill_rgba_map()` (only the RGB branch; `None` means the format is not
/// RGB or the map cannot be built).
fn fill_rgba_map(desc: &PixDesc) -> Option<[u8; 4]> {
    if desc.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return None;
    }
    if desc.flags
        & (AV_PIX_FMT_FLAG_BITSTREAM
            | AV_PIX_FMT_FLAG_HWACCEL
            | AV_PIX_FMT_FLAG_BAYER
            | AV_PIX_FMT_FLAG_XYZ
            | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return None;
    }
    let mut map = [0u8; 4];
    if desc.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        if desc.nb_components != av_pix_fmt_count_planes(desc.fmt).ok()? {
            return None;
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
        let mut depthb = 0i32;
        for i in 0..desc.nb_components.max(0) as usize {
            let db = (desc.comp[i].depth + 7) / 8;
            let pos = desc.comp[i].offset / db;
            if depthb != 0 && depthb != db {
                return None;
            }
            if desc.comp[i].offset % db != 0 {
                return None;
            }
            had0 |= pos == 0;
            map[i] = pos as u8;
            depthb = db;
        }
        if desc.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    Some(map)
}

/// `identity_line_8bit()`.
fn identity_line_8bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u32 {
    let mut score = 0u32;
    for j in 0..outw {
        score += (main_line[j] == ref_line[j]) as u32;
    }
    score
}

/// `identity_line_16bit()`.
fn identity_line_16bit(main_line: &[u8], ref_line: &[u8], outw: usize) -> u32 {
    let mut score = 0u32;
    for j in 0..outw {
        score += (u16_le(&main_line[2 * j..]) == u16_le(&ref_line[2 * j..])) as u32;
    }
    score
}

/// `ff_scene_sad_c()`.
fn scene_sad8(
    src1: &[u8],
    stride1: usize,
    src2: &[u8],
    stride2: usize,
    width: usize,
    height: usize,
) -> u64 {
    let mut sad = 0u64;
    for y in 0..height {
        for x in 0..width {
            sad += u64::from((i32::from(src1[y * stride1 + x]) - i32::from(src2[y * stride2 + x])).unsigned_abs());
        }
    }
    sad
}

/// `ff_scene_sad16_c()`.
fn scene_sad16(
    src1: &[u8],
    stride1: usize,
    src2: &[u8],
    stride2: usize,
    width: usize,
    height: usize,
) -> u64 {
    let mut sad = 0u64;
    for y in 0..height {
        for x in 0..width {
            let a = i32::from(u16_le(&src1[y * stride1 + 2 * x..]));
            let b = i32::from(u16_le(&src2[y * stride2 + 2 * x..]));
            sad += (a - b).unsigned_abs() as u64;
        }
    }
    sad
}

/// `vf_identity.c` (also registers `msad`).
pub struct IdentityFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `is_msad`: the filter name is `msad`.
    pub is_msad: bool,
    nb_components: usize,
    is_rgb: bool,
    rgba_map: [u8; 4],
    comps: [char; 4],
    max: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    /// Running total of per-frame averages.
    pub score: f64,
    /// Smallest per-frame average.
    pub min_score: f64,
    /// Largest per-frame average.
    pub max_score: f64,
    /// Running per-component totals.
    pub score_comp: [f64; 4],
    /// Number of processed frames.
    pub nb_frames: u64,
    /// Per-component scores of the last frame.
    pub last_comp_score: [f64; 4],
    format: i32,
    configured: bool,
}

impl IdentityFilter {
    fn parse_impl(args: &str, is_msad: bool) -> Result<Box<Self>, i32> {
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            is_msad,
            nb_components: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            comps: ['Y', 'U', 'V', 'A'],
            max: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            score: 0.0,
            min_score: f64::INFINITY,
            max_score: f64::NEG_INFINITY,
            score_comp: [0.0; 4],
            nb_frames: 0,
            last_comp_score: [0.0; 4],
            format: -1,
            configured: false,
        }))
    }

    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, false)
    }

    pub fn parse_msad(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, true)
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        IDENTITY_FORMATS
            .iter()
            .filter_map(|n| rustmpeg_util::pixfmt::av_pix_fmt_from_name(n))
            .collect()
    }

    fn name(&self) -> &'static str {
        if self.is_msad { "msad" } else { "identity" }
    }

    /// `config_input_ref()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, IDENTITY_FORMATS) {
            return Err(EINVAL);
        }
        self.nb_components = d.nb_components.max(0) as usize;
        self.is_rgb = match fill_rgba_map(&d) {
            Some(m) => {
                self.rgba_map = m;
                true
            }
            None => false,
        };
        self.comps[0] = if self.is_rgb { 'R' } else { 'Y' };
        self.comps[1] = if self.is_rgb { 'G' } else { 'U' };
        self.comps[2] = if self.is_rgb { 'B' } else { 'V' };
        self.comps[3] = 'A';
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        for c in 0..4 {
            let depth = if c < self.nb_components {
                d.comp[c].depth
            } else {
                0
            };
            self.max[c] = (1 << depth) - 1;
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `set_meta()`.
    fn set_meta_named(
        &self,
        metadata: &mut Option<rustmpeg_util::AVDictionary>,
        key: &str,
        comp: char,
        d: f32,
    ) {
        let value = c_printf_f(f64::from(d));
        let key2 = if comp != '\0' {
            format!("lavfi.{}.{}{}{}", self.name(), self.name(), key, comp)
        } else {
            format!("lavfi.{}.{}{}", self.name(), self.name(), key)
        };
        rustmpeg_util::av_dict_set(metadata, Some(&key2), Some(&value), 0);
    }

    /// `do_identity()`: returns the main frame with metadata filled in.
    pub fn filter_pair(
        &mut self,
        mut master: AVFrame,
        reference: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let Some(reference) = reference else {
            return Ok(master);
        };
        if master.width != reference.width || master.height != reference.height {
            return Err(EINVAL);
        }
        let is16 = av_pix_fmt_desc_get(self.format).is_some_and(|d| d.comp[0].depth > 8);
        let mut comp_sum = [0u64; 4];
        for c in 0..self.nb_components {
            let w = self.planewidth[c].max(0) as usize;
            let h = self.planeheight[c].max(0) as usize;
            let mls = master.linesize[c].max(0) as usize;
            let rls = reference.linesize[c].max(0) as usize;
            let mplane = master.plane(c);
            let rplane = reference.plane(c);
            let mut m = 0u64;
            if self.is_msad {
                m = if is16 {
                    scene_sad16(mplane, mls, rplane, rls, w, h)
                } else {
                    scene_sad8(mplane, mls, rplane, rls, w, h)
                };
            } else {
                for i in 0..h {
                    let ml = &mplane[i * mls..];
                    let rl = &rplane[i * rls..];
                    m += u64::from(if is16 {
                        identity_line_16bit(ml, rl, w)
                    } else {
                        identity_line_8bit(ml, rl, w)
                    });
                }
            }
            comp_sum[c] = m;
        }

        let mut comp_score = [0f64; 4];
        for c in 0..self.nb_components {
            comp_score[c] =
                comp_sum[c] as f64 / (f64::from(self.planewidth[c]) * f64::from(self.planeheight[c]));
            if self.is_msad {
                comp_score[c] /= f64::from(self.max[c]);
            }
        }
        let mut score = 0f64;
        for c in 0..self.nb_components {
            score += comp_score[c];
        }
        score /= self.nb_components as f64;

        self.min_score = self.min_score.min(score);
        self.max_score = self.max_score.max(score);
        self.score += score;
        for j in 0..self.nb_components {
            self.score_comp[j] += comp_score[j];
        }
        self.nb_frames += 1;
        self.last_comp_score = comp_score;

        for j in 0..self.nb_components {
            let c = if self.is_rgb { self.rgba_map[j] as usize } else { j };
            self.set_meta_named(&mut master.metadata, ".", self.comps[j], comp_score[c] as f32);
        }
        self.set_meta_named(&mut master.metadata, "_avg", '\0', score as f32);
        Ok(master)
    }

    /// The C `uninit()` summary line (`AV_LOG_INFO`), without the newline.
    #[must_use]
    pub fn log_line(&self) -> String {
        if self.nb_frames == 0 {
            return String::new();
        }
        let mut buf = String::new();
        for j in 0..self.nb_components {
            let c = if self.is_rgb { self.rgba_map[j] as usize } else { j };
            let _ = write!(
                buf,
                " {}:{}",
                self.comps[j],
                c_printf_f(self.score_comp[c] / self.nb_frames as f64)
            );
        }
        format!(
            "{}{} average:{} min:{} max:{}",
            self.name(),
            buf,
            c_printf_f(self.score / self.nb_frames as f64),
            c_printf_f(self.min_score),
            c_printf_f(self.max_score)
        )
    }
}

impl FilterInstance for IdentityFilter {
    fn name(&self) -> &str {
        if self.is_msad { "msad" } else { "identity" }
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
        Ok(frame)
    }
}

// ===================================================================== corr
//
// Port of `vf_corr.c`.

/// `vf_corr.c`.
pub struct CorrFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    nb_components: usize,
    is_rgb: bool,
    rgba_map: [u8; 4],
    comps: [char; 4],
    max: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    mean: [[f32; 2]; 4],
    /// Running total of per-frame averages.
    pub score: f64,
    /// Smallest per-frame average.
    pub min_score: f64,
    /// Largest per-frame average.
    pub max_score: f64,
    /// Running per-component totals.
    pub score_comp: [f64; 4],
    /// Number of processed frames.
    pub nb_frames: u64,
    /// Per-component scores of the last frame.
    pub last_comp_score: [f64; 4],
    format: i32,
    configured: bool,
}

impl CorrFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        walk_opts(args, &[], |_, _| Err(EINVAL))?;
        Ok(Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            nb_components: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            comps: ['Y', 'U', 'V', 'A'],
            max: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            mean: [[0.0; 2]; 4],
            score: 0.0,
            min_score: f64::INFINITY,
            max_score: f64::NEG_INFINITY,
            score_comp: [0.0; 4],
            nb_frames: 0,
            last_comp_score: [0.0; 4],
            format: -1,
            configured: false,
        }))
    }

    /// Supported formats as pix fmt ids.
    #[must_use]
    pub fn formats() -> Vec<i32> {
        IdentityFilter::formats()
    }

    /// `config_input_ref()`.
    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&d, IDENTITY_FORMATS) {
            return Err(EINVAL);
        }
        self.nb_components = d.nb_components.max(0) as usize;
        self.is_rgb = match fill_rgba_map(&d) {
            Some(m) => {
                self.rgba_map = m;
                true
            }
            None => false,
        };
        self.comps[0] = if self.is_rgb { 'R' } else { 'Y' };
        self.comps[1] = if self.is_rgb { 'G' } else { 'U' };
        self.comps[2] = if self.is_rgb { 'B' } else { 'V' };
        self.comps[3] = 'A';
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        for c in 0..4 {
            let depth = if c < self.nb_components {
                d.comp[c].depth
            } else {
                0
            };
            self.max[c] = (1 << depth) - 1;
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn set_meta(
        &self,
        metadata: &mut Option<rustmpeg_util::AVDictionary>,
        key: &str,
        comp: char,
        d: f32,
    ) {
        let value = c_printf_f(f64::from(d));
        let key2 = if comp != '\0' {
            format!("lavfi.corr.corr{key}{comp}")
        } else {
            format!("lavfi.corr.corr{key}")
        };
        rustmpeg_util::av_dict_set(metadata, Some(&key2), Some(&value), 0);
    }

    /// `do_corr()`: returns the main frame with metadata filled in.
    pub fn filter_pair(
        &mut self,
        mut master: AVFrame,
        reference: Option<&AVFrame>,
    ) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let Some(reference) = reference else {
            return Ok(master);
        };
        if master.width != reference.width || master.height != reference.height {
            return Err(EINVAL);
        }
        let is16 = av_pix_fmt_desc_get(self.format).is_some_and(|d| d.comp[0].depth > 8);
        for c in 0..self.nb_components {
            let w = self.planewidth[c].max(0) as usize;
            let h = self.planeheight[c].max(0) as usize;
            let mls = master.linesize[c].max(0) as usize;
            let rls = reference.linesize[c].max(0) as usize;
            let mplane = master.plane(c);
            let rplane = reference.plane(c);
            let mut sum1 = 0u64;
            let mut sum2 = 0u64;
            for y in 0..h {
                for x in 0..w {
                    if is16 {
                        sum1 += u64::from(u16_le(&mplane[y * mls + 2 * x..]));
                        sum2 += u64::from(u16_le(&rplane[y * rls + 2 * x..]));
                    } else {
                        sum1 += u64::from(mplane[y * mls + x]);
                        sum2 += u64::from(rplane[y * rls + x]);
                    }
                }
            }
            let scale = 1.0f32 / self.max[c] as f32;
            let npix = (w * h) as f64;
            self.mean[c][0] = (f64::from(scale) * (sum1 as f64 / npix)) as f32;
            self.mean[c][1] = (f64::from(scale) * (sum2 as f64 / npix)) as f32;
        }

        let mut comp_score = [0f64; 4];
        for c in 0..self.nb_components {
            let w = self.planewidth[c].max(0) as usize;
            let h = self.planeheight[c].max(0) as usize;
            let mls = master.linesize[c].max(0) as usize;
            let rls = reference.linesize[c].max(0) as usize;
            let mplane = master.plane(c);
            let rplane = reference.plane(c);
            let scale = 1.0f32 / self.max[c] as f32;
            let mean1 = self.mean[c][0];
            let mean2 = self.mean[c][1];
            let mut sum12 = 0f32;
            let mut sum1q = 0f32;
            let mut sum2q = 0f32;
            for y in 0..h {
                for x in 0..w {
                    let (a, b) = if is16 {
                        (
                            f32::from(u16_le(&mplane[y * mls + 2 * x..])),
                            f32::from(u16_le(&rplane[y * rls + 2 * x..])),
                        )
                    } else {
                        (
                            f32::from(mplane[y * mls + x]),
                            f32::from(rplane[y * rls + x]),
                        )
                    };
                    let f1 = scale * a - mean1;
                    let f2 = scale * b - mean2;
                    sum12 += f1 * f2;
                    sum1q += f1 * f1;
                    sum2q += f2 * f2;
                }
            }
            // `s->qsums[job * nb_components + c]`, accumulated into doubles
            // by the main thread.
            let d12 = f64::from(sum12);
            let d1q = f64::from(sum1q);
            let d2q = f64::from(sum2q);
            let sumq = (d1q * d2q).sqrt();
            comp_score[c] = if sumq > 0.0 {
                av_clipd(d12 / sumq, -1.0, 1.0)
            } else {
                0.0
            };
        }

        let mut score = 0f64;
        for c in 0..self.nb_components {
            score += comp_score[c];
        }
        score /= self.nb_components as f64;
        self.score += score;
        self.min_score = self.min_score.min(score);
        self.max_score = self.max_score.max(score);
        for c in 0..self.nb_components {
            self.score_comp[c] += comp_score[c];
        }
        self.nb_frames += 1;
        self.last_comp_score = comp_score;

        for j in 0..self.nb_components {
            let c = if self.is_rgb { self.rgba_map[j] as usize } else { j };
            self.set_meta(&mut master.metadata, ".", self.comps[j], comp_score[c] as f32);
        }
        self.set_meta(&mut master.metadata, "_avg", '\0', score as f32);
        Ok(master)
    }

    /// The C `uninit()` summary line (`AV_LOG_INFO`), without the newline.
    #[must_use]
    pub fn log_line(&self) -> String {
        if self.nb_frames == 0 {
            return String::new();
        }
        let mut buf = String::new();
        for j in 0..self.nb_components {
            let c = if self.is_rgb { self.rgba_map[j] as usize } else { j };
            let _ = write!(
                buf,
                " {}:{}",
                self.comps[j],
                c_printf_f(self.score_comp[c] / self.nb_frames as f64)
            );
        }
        format!(
            "corr{} average:{} min:{} max:{}",
            buf,
            c_printf_f(self.score / self.nb_frames as f64),
            c_printf_f(self.min_score),
            c_printf_f(self.max_score)
        )
    }
}

impl FilterInstance for CorrFilter {
    fn name(&self) -> &str {
        "corr"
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
        Ok(frame)
    }
}

// ------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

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
        all_names_resolve(LIMITDIFF_FORMATS);
        all_names_resolve(VARBLUR_FORMATS);
        all_names_resolve(IDENTITY_FORMATS);
        assert_eq!(LIMITDIFF_FORMATS.len(), 57);
        assert_eq!(VARBLUR_FORMATS.len(), 59);
        assert_eq!(IDENTITY_FORMATS.len(), 54);
    }

    #[test]
    fn limitdiff_parse() {
        let f = LimitDiffFilter::parse("").unwrap();
        assert_eq!(f.threshold, 1.0 / 255.0);
        assert_eq!(f.elasticity, 2.0);
        assert!(!f.reference);
        assert_eq!(f.planes, 0xF);
        assert_eq!(f.inputs().len(), 2);
        let f = LimitDiffFilter::parse("0.2:3:1:15").unwrap();
        assert_eq!(f.threshold, 0.2f32);
        assert_eq!(f.elasticity, 3.0);
        assert!(f.reference);
        assert_eq!(f.planes, 15);
        assert_eq!(f.inputs().len(), 3);
        assert_eq!(f.inputs()[2].name, "reference");
        assert!(LimitDiffFilter::parse("threshold=-1").is_err());
        assert!(LimitDiffFilter::parse("planes=16").is_err());
        assert!(LimitDiffFilter::parse("nope=1").is_err());
    }

    #[test]
    fn limitdiff_threshold_math() {
        let mut f = LimitDiffFilter::parse("").unwrap();
        f.configure(&{
            let mut l = Link::new(MEDIA_VIDEO);
            l.format = rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
            l.w = 32;
            l.h = 24;
            l
        })
        .unwrap();
        // thr1 = (float)1/255 * 255 truncated; thr2 = thr1 * elasticity
        assert_eq!(f.thr1, 1);
        assert_eq!(f.thr2, 2);
    }

    #[test]
    fn mergeplanes_mapping() {
        let f = MergePlanesFilter::parse("").unwrap();
        assert_eq!(f.out_fmt, rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA444P);
        assert_eq!(f.nb_inputs, 1);
        let f = MergePlanesFilter::parse("format=yuv444p:mapping=0x10").unwrap();
        assert_eq!(f.nb_inputs, 2);
        assert_eq!(f.map[2], Mapping { input: 1, plane: 0 });
        assert_eq!(f.map[0], Mapping { input: 0, plane: 0 });
        // explicit map options are overridden by the deprecated mapping
        let f = MergePlanesFilter::parse("format=yuv444p:mapping=0x10:map2p=3").unwrap();
        assert_eq!(f.map[2], Mapping { input: 1, plane: 0 });
        assert!(MergePlanesFilter::parse("format=rgb24").is_err());
        assert!(MergePlanesFilter::parse("map3p=4").is_err());
    }

    #[test]
    fn mergeplanes_input_format_rules() {
        let desc = av_pix_fmt_desc_get(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P).unwrap();
        let fmts = MergePlanesFilter::input_formats(&desc);
        assert!(fmts.contains(&rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P));
        assert!(fmts.contains(&rustmpeg_util::pixfmt::AV_PIX_FMT_GRAY8));
        // packed RGB has one plane for three components: rejected
        assert!(!fmts.contains(&rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24));
        // different depth: rejected
        assert!(!fmts.contains(&rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE));
    }

    #[test]
    fn varblur_parse() {
        let f = VarBlurFilter::parse("").unwrap();
        assert_eq!((f.min_radius, f.max_radius, f.planes), (0, 8, 0xF));
        let f = VarBlurFilter::parse("2:6:1").unwrap();
        assert_eq!((f.min_radius, f.max_radius, f.planes), (2, 6, 1));
        assert!(VarBlurFilter::parse("min_r=-1").is_err());
        assert!(VarBlurFilter::parse("max_r=256").is_err());
        assert!(VarBlurFilter::parse("planes=16").is_err());
        assert!(VarBlurFilter::parse("nope=1").is_err());
    }

    #[test]
    fn identity_corr_parse() {
        let f = IdentityFilter::parse("").unwrap();
        assert!(!f.is_msad);
        assert_eq!(f.nb_frames, 0);
        assert_eq!(f.log_line(), "");
        let f = IdentityFilter::parse_msad("").unwrap();
        assert!(f.is_msad);
        assert!(IdentityFilter::parse("nope=1").is_err());
        let f = CorrFilter::parse("").unwrap();
        assert_eq!(f.nb_frames, 0);
        assert!(CorrFilter::parse("nope=1").is_err());
    }

    #[test]
    fn rgba_map_matches_upstream() {
        // GBRP: R is on plane 2, G on plane 0, B on plane 1.
        let d = av_pix_fmt_desc_get(rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP).unwrap();
        assert_eq!(fill_rgba_map(&d), Some([2, 0, 1, 3]));
        // YUV is not RGB.
        let d = av_pix_fmt_desc_get(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P).unwrap();
        assert_eq!(fill_rgba_map(&d), None);
    }
}
