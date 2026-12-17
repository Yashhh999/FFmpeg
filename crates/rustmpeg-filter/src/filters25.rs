//! Filter batch 25: threshold, super2xsai, xmedian/tmedian, vfrdet and ssim
//! (wave-77).
//!
//! Clean-room ports of `libavfilter/vf_threshold.c` (with
//! `libavfilter/vf_threshold_init.h`), `libavfilter/vf_super2xsai.c`,
//! `libavfilter/vf_xmedian.c`, `libavfilter/vf_vfrdet.c` and
//! `libavfilter/vf_ssim.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Final selection: `vf_threshold.c`, `vf_super2xsai.c`, `vf_xmedian.c`
//! (both the `xmedian` and `tmedian` filters), `vf_vfrdet.c` and
//! `vf_ssim.c`.
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING, and the system ffmpeg 9.1 on PATH exposes all five filter
//! families (`threshold`, `super2xsai`, `xmedian`, `tmedian`, `vfrdet`,
//! `ssim`). All are deterministic. `threshold`, `super2xsai`,
//! `xmedian`/`tmedian` transform pixels and are compared byte-exactly;
//! `vfrdet` and `ssim` are metadata-only (their computed values are compared
//! against the oracle's log/stats output). The other candidates were
//! rejected: `vf_sab.c` needs libswscale's Gaussian scaler,
//! `vf_scale2ref`/`vf_v360`/`vf_tonemap_opencl` are out of scope, and
//! `vf_shear`, `vf_smartblur`, `vf_stereo3d` are already DONE in earlier
//! batches.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `threshold`:
//!   - `planes` (int, default 15, range 0..15, runtime option) - bitmask of
//!     processed planes; other planes are copied from the first input.
//!   - Positional: `planes`.
//!   - Framesync options (shared with `xmedian`/`tmedian`/`ssim`):
//!     `eof_action` (int, default `repeat` = 0, range 0..2, unit
//!     `eof_action`: `repeat`=0, `endall`=1, `pass`=2), `shortest` (bool,
//!     default 0), `repeatlast` (bool, default 1), `ts_sync_mode` (int,
//!     default `default` = 0, range 0..1, unit `ts_sync_mode`: `default`=0,
//!     `nearest`=1).
//! * `super2xsai`: no options.
//! * `xmedian` (from `vf_xmedian.c`):
//!   - `inputs` (int, default 3, range 3..255).
//!   - `planes` (int, default 15, range 0..15, runtime option).
//!   - `percentile` (float, default 0.5, range 0..1, runtime option).
//!   - Positional: `inputs planes percentile`, then framesync options.
//! * `tmedian` (same file):
//!   - `radius` (int, default 1, range 1..127).
//!   - `planes` (int, default 15, range 0..15, runtime option).
//!   - `percentile` (float, default 0.5, range 0..1, runtime option).
//!   - Positional: `radius planes percentile`, then framesync options.
//! * `vfrdet`: no options.
//! * `ssim`:
//!   - `stats_file`/`f` (string, default NULL) - per-frame stats output
//!     file (`-` means stdout), then framesync options.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `threshold`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (the 8-bit members of its `pix_fmts[]`; the 9..16-bit
//!   members are rejected).
//! * `super2xsai`: `rgba bgra argb abgr rgb24 bgr24 rgb565be bgr565be
//!   rgb555be bgr555be rgb565le bgr565le rgb555le bgr555le`.
//! * `xmedian`/`tmedian`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p
//!   yuv444p yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p
//!   yuva422p yuva444p gbrap` (the 8-bit members of its `pix_fmts[]`; the
//!   9..16-bit members are rejected).
//! * `vfrdet`: every video format (pass-through).
//! * `ssim`: `gray yuv420p yuv422p yuv444p yuv440p yuv411p yuv410p
//!   yuvj411p yuvj420p yuvj422p yuvj440p yuvj444p gbrp` (the 8-bit members
//!   of its `pix_fmts[]`; the 9..16-bit members are rejected).
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. The skipped paths are
//!   `threshold16` (`uint16_t` samples), `median_frames16` (`uint16_t`
//!   values), and SSIM's `ssim_plane_16bit`/`ssim_4x4xn_16bit`/
//!   `ssim_endn_16bit`. Formats whose sample depth is above 8 are rejected
//!   at configure time by `threshold`, `xmedian`/`tmedian` and `ssim`;
//!   `super2xsai` and `vfrdet` have no depth-specific code.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates (threshold, xmedian,
//!   tmedian) and timeline `is_disabled` handling are not modelled by this
//!   crate's filter API: options apply at configure time.
//! * The shared framesync AVOptions are parsed, range-checked and normalised
//!   (`FrameSyncOpts::normalize`). Inputs are paired by index, so
//!   `ts_sync_mode` (timestamp-based matching) is not simulated;
//!   `repeatlast` is honoured by `xmedian` and `ssim`, and missing inputs
//!   where upstream uses `EXT_STOP` make the filter return
//!   `AVERROR(EAGAIN)`.
//! * `threshold` pairs its four inputs by index (`default`, `threshold`,
//!   `min`, `max`), like the framesync `sync = 1` configuration does for
//!   equal-rate inputs. Secondary frames are supplied through
//!   [`ThresholdFilter::set_threshold`], [`ThresholdFilter::set_min`] and
//!   [`ThresholdFilter::set_max`].
//! * `xmedian` has a dynamic number of inputs (`input0`..`inputN-1`),
//!   supplied through [`XMedianFilter::set_input`]. `tmedian` is the
//!   single-input sliding-window variant from the same file, exposed
//!   through [`TMedianFilter`]; like upstream it emits nothing for the
//!   first `radius * 2` frames and drops the tail of the window at EOF.
//! * `super2xsai` reads up to three pixels past the right edge exactly like
//!   upstream's `READ_COLOR*` reads; bytes outside the plane are read as
//!   zero instead of upstream's frame padding.
//! * `vfrdet` passes every frame through unchanged and accumulates the
//!   upstream statistics; [`VfrdetFilter::log_line`] returns the exact
//!   message the C `uninit` logs (including the `nan` of the empty
//!   `VFR:nan (0/0)` case). The ffmpeg CLI instantiates the filter twice (the
//!   unused instance logs `VFR:nan (0/0)`), so the oracle fixture only
//!   compares the final line.
//! * `ssim` pairs `main`/`reference` by index; the reference frame comes
//!   from [`SsimFilter::set_reference`]. Per-frame scores are written into
//!   the output frame's metadata exactly like upstream (`lavfi.ssim.Y`,
//!   `lavfi.ssim.All`, `lavfi.ssim.dB`, ...), [`SsimFilter::stats_text`]
//!   returns the `stats_file` lines (always accumulated; the file itself is
//!   appended to when the option is set) and [`SsimFilter::summary`] the
//!   exact `uninit` summary message. Only the scalar C DSP paths are ported
//!   (`-cpuflags 0` oracle); `%f` formatting reproduces C's `inf`/`nan`
//!   spellings.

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
    clippy::field_reassign_with_default,
    clippy::never_loop,
    clippy::format_push_string,
    clippy::if_not_else
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::opt::av_dict_set;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

const AV_NOPTS_VALUE: i64 = i64::MIN;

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

/// `AV_OPT_TYPE_BOOL` value parsing (`av_opt_parse_bool`: number 0/1 plus
/// `true/y/yes/enable/enabled/on` and the matching false names).
fn parse_bool_opt(s: &str, min: f64, max: f64) -> Result<i32, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let n: i32 = if t == "auto" {
        -1
    } else if rustmpeg_util::opt::av_match_name(t, "true,y,yes,enable,enabled,on") {
        1
    } else if rustmpeg_util::opt::av_match_name(t, "false,n,no,disable,disabled,off") {
        0
    } else {
        // c_strtol: optional sign and decimal digits covering the whole string
        let (neg, digits) = if let Some(r) = t.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = t.strip_prefix('+') {
            (false, r)
        } else {
            (false, t)
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(EINVAL);
        }
        let v: i64 = digits.parse().map_err(|_| EINVAL)?;
        (if neg { -v } else { v }).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    };
    if f64::from(n) < min || f64::from(n) > max {
        return Err(EINVAL);
    }
    Ok(n)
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

// --------------------------------------------------------------- framesync
//
// `libavfilter/framesync.c` AVOptions shared by every framesync filter.

/// `EOF_ACTION_REPEAT`.
pub const EOF_ACTION_REPEAT: i32 = 0;
/// `EOF_ACTION_ENDALL`.
pub const EOF_ACTION_ENDALL: i32 = 1;
/// `EOF_ACTION_PASS`.
pub const EOF_ACTION_PASS: i32 = 2;
/// `TS_DEFAULT`.
pub const TS_DEFAULT: i32 = 0;
/// `TS_NEAREST`.
pub const TS_NEAREST: i32 = 1;

const EOF_ACTION_NAMES: &[(&str, i64)] = &[("repeat", 0), ("endall", 1), ("pass", 2)];
const TS_SYNC_MODE_NAMES: &[(&str, i64)] = &[("default", 0), ("nearest", 1)];

/// Framesync AVOptions (`eof_action`, `shortest`, `repeatlast`,
/// `ts_sync_mode`) with upstream defaults and ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSyncOpts {
    /// `eof_action` (`repeat` = 0, `endall` = 1, `pass` = 2).
    pub eof_action: i32,
    /// `shortest` bool.
    pub shortest: i32,
    /// `repeatlast` bool.
    pub repeatlast: i32,
    /// `ts_sync_mode` (`default` = 0, `nearest` = 1).
    pub ts_sync_mode: i32,
}

impl Default for FrameSyncOpts {
    fn default() -> Self {
        Self {
            eof_action: EOF_ACTION_REPEAT,
            shortest: 0,
            repeatlast: 1,
            ts_sync_mode: TS_DEFAULT,
        }
    }
}

impl FrameSyncOpts {
    /// One `key=value` segment; returns false when `key` is not a framesync
    /// option.
    pub fn set(&mut self, key: &str, val: &str) -> Result<bool, i32> {
        match key {
            "eof_action" => {
                self.eof_action = parse_int_named(val, EOF_ACTION_NAMES, 0.0, 2.0)? as i32;
            }
            "shortest" => self.shortest = parse_bool_opt(val, 0.0, 1.0)?,
            "repeatlast" => self.repeatlast = parse_bool_opt(val, 0.0, 1.0)?,
            "ts_sync_mode" => {
                self.ts_sync_mode = parse_int_named(val, TS_SYNC_MODE_NAMES, 0.0, 1.0)? as i32;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The two normalisation blocks of `ff_framesync_configure()`.
    pub fn normalize(&mut self) {
        if self.repeatlast == 0 || self.eof_action == EOF_ACTION_PASS {
            self.repeatlast = 0;
            self.eof_action = EOF_ACTION_PASS;
        }
        if self.shortest != 0 || self.eof_action == EOF_ACTION_ENDALL {
            self.shortest = 1;
            self.eof_action = EOF_ACTION_ENDALL;
        }
    }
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

/// `av_image_copy_plane` over slices (rows of `bytewidth` bytes).
fn copy_plane(
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    bytewidth: usize,
    height: usize,
) {
    for y in 0..height {
        let d0 = y * dst_linesize;
        let s0 = y * src_linesize;
        if d0 + bytewidth > dst.len() || s0 + bytewidth > src.len() {
            return;
        }
        dst[d0..d0 + bytewidth].copy_from_slice(&src[s0..s0 + bytewidth]);
    }
}

/// C `av_clip`.
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// C `printf("%f", v)` for f64: six decimals, `inf`/`nan` spelled like glibc.
fn c_fmt_f64(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v == f64::INFINITY {
        "inf".to_string()
    } else if v == f64::NEG_INFINITY {
        "-inf".to_string()
    } else {
        format!("{v:.6}")
    }
}

/// C `printf("%f", v)` for f32.
fn c_fmt_f32(v: f32) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v == f32::INFINITY {
        "inf".to_string()
    } else if v == f32::NEG_INFINITY {
        "-inf".to_string()
    } else {
        format!("{v:.6}")
    }
}

// =============================================================== threshold

/// 8-bit members of `vf_threshold.c`'s `pix_fmts[]`.
pub const THRESHOLD_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_threshold.c` - threshold the first video stream using three other
/// video streams (`default`, `threshold`, `min`, `max` inputs).
pub struct ThresholdFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `planes` bitmask (default 15).
    pub planes: i32,
    /// Framesync options.
    pub fs: FrameSyncOpts,
    nb_planes: usize,
    width: [i32; 4],
    height: [i32; 4],
    /// Sample depth of the configured format.
    pub depth: i32,
    bpc: i32,
    format: i32,
    w: i32,
    h: i32,
    /// Pending `threshold`/`min`/`max` frames (index 1..3).
    secondary: [Option<AVFrame>; 3],
    configured: bool,
}

impl ThresholdFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("threshold", MEDIA_VIDEO),
                FilterPad::new("min", MEDIA_VIDEO),
                FilterPad::new("max", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 15,
            fs: FrameSyncOpts::default(),
            nb_planes: 0,
            width: [0; 4],
            height: [0; 4],
            depth: 0,
            bpc: 0,
            format: -1,
            w: 0,
            h: 0,
            secondary: [None, None, None],
            configured: false,
        });
        walk_opts(args, &["planes"], |k, v| {
            if s.fs.set(k, v)? {
                return Ok(());
            }
            match k {
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input` on the first input.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, THRESHOLD_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.width[1] = ceil_rshift(w, d.log2_chroma_w);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.height[1] = ceil_rshift(h, d.log2_chroma_h);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.depth = d.comp[0].depth;
        self.bpc = if self.depth == 8 { 1 } else { 2 };
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// Queue the `threshold` input frame.
    pub fn set_threshold(&mut self, frame: AVFrame) {
        self.secondary[0] = Some(frame);
    }

    /// Queue the `min` input frame.
    pub fn set_min(&mut self, frame: AVFrame) {
        self.secondary[1] = Some(frame);
    }

    /// Queue the `max` input frame.
    pub fn set_max(&mut self, frame: AVFrame) {
        self.secondary[2] = Some(frame);
    }
}

impl FilterInstance for ThresholdFilter {
    fn name(&self) -> &str {
        "threshold"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)?;
        self.fs.normalize();
        Ok(())
    }

    /// `process_frame` + `filter_slice` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let threshold = self.secondary[0].take().ok_or(EAGAIN)?;
        let min = self.secondary[1].take().ok_or(EAGAIN)?;
        let max = self.secondary[2].take().ok_or(EAGAIN)?;
        if threshold.width != self.w
            || threshold.height != self.h
            || min.width != self.w
            || min.height != self.h
            || max.width != self.w
            || max.height != self.h
        {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        for p in 0..self.nb_planes {
            let h = self.height[p].max(0) as usize;
            let w = self.width[p].max(0) as usize;
            let il = r#in.linesize[p].max(0) as usize;
            let tl = threshold.linesize[p].max(0) as usize;
            let fl = min.linesize[p].max(0) as usize;
            let sl = max.linesize[p].max(0) as usize;
            let ol = out.linesize[p].max(0) as usize;
            if (1i32 << p) & self.planes == 0 {
                copy_plane(
                    out.plane_mut(p),
                    ol,
                    r#in.plane(p),
                    il,
                    w * self.bpc as usize,
                    h,
                );
                continue;
            }
            let ip = r#in.plane(p);
            let tp = threshold.plane(p);
            let fp = min.plane(p);
            let sp = max.plane(p);
            let op = out.plane_mut(p);
            for y in 0..h {
                let i0 = y * il;
                let t0 = y * tl;
                let f0 = y * fl;
                let s0 = y * sl;
                let o0 = y * ol;
                if i0 + w > ip.len()
                    || t0 + w > tp.len()
                    || f0 + w > fp.len()
                    || s0 + w > sp.len()
                    || o0 + w > op.len()
                {
                    break;
                }
                for x in 0..w {
                    op[o0 + x] = if ip[i0 + x] <= tp[t0 + x] {
                        fp[f0 + x]
                    } else {
                        sp[s0 + x]
                    };
                }
            }
        }
        out.pts = r#in.pts;
        Ok(out)
    }
}

// ============================================================== super2xsai

/// `vf_super2xsai.c` - scale the input by 2x using the Super2xSaI pixel art
/// algorithm (formats are all packed RGB, 2/3/4 bytes per pixel).
pub struct Super2xSaiFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    hi_pixel_mask: u32,
    lo_pixel_mask: u32,
    q_hi_pixel_mask: u32,
    q_lo_pixel_mask: u32,
    /// Bytes per pixel.
    pub bpp: i32,
    is_be: bool,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

const SUPER2XSAI_FORMATS: &[&str] = &[
    "rgba", "bgra", "argb", "abgr", "rgb24", "bgr24", "rgb565be", "bgr565be", "rgb555be",
    "bgr555be", "rgb565le", "bgr565le", "rgb555le", "bgr555le",
];

/// `GET_RESULT()`.
fn get_result(a: u32, b: u32, c: u32, d: u32) -> i32 {
    i32::from(a != c || a != d) - i32::from(b != c || b != d)
}

impl Super2xSaiFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hi_pixel_mask: 0,
            lo_pixel_mask: 0,
            q_hi_pixel_mask: 0,
            q_lo_pixel_mask: 0,
            bpp: 4,
            is_be: false,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        // no AVOptions at all
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if !named_in(&d, SUPER2XSAI_FORMATS) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.hi_pixel_mask = 0xFEFE_FEFE;
        self.lo_pixel_mask = 0x0101_0101;
        self.q_hi_pixel_mask = 0xFCFC_FCFC;
        self.q_lo_pixel_mask = 0x0303_0303;
        self.bpp = 4;
        match d.name {
            "rgb24" | "bgr24" => self.bpp = 3,
            "rgb565be" | "bgr565be" => {
                self.is_be = true;
                self.hi_pixel_mask = 0xF7DE_F7DE;
                self.lo_pixel_mask = 0x0821_0821;
                self.q_hi_pixel_mask = 0xE79C_E79C;
                self.q_lo_pixel_mask = 0x1863_1863;
                self.bpp = 2;
            }
            "rgb565le" | "bgr565le" => {
                self.hi_pixel_mask = 0xF7DE_F7DE;
                self.lo_pixel_mask = 0x0821_0821;
                self.q_hi_pixel_mask = 0xE79C_E79C;
                self.q_lo_pixel_mask = 0x1863_1863;
                self.bpp = 2;
            }
            "bgr555be" | "rgb555be" => {
                self.is_be = true;
                self.hi_pixel_mask = 0x7BDE_7BDE;
                self.lo_pixel_mask = 0x0421_0421;
                self.q_hi_pixel_mask = 0x739C_739C;
                self.q_lo_pixel_mask = 0x0C63_0C63;
                self.bpp = 2;
            }
            "bgr555le" | "rgb555le" => {
                self.hi_pixel_mask = 0x7BDE_7BDE;
                self.lo_pixel_mask = 0x0421_0421;
                self.q_hi_pixel_mask = 0x739C_739C;
                self.q_lo_pixel_mask = 0x0C63_0C63;
                self.bpp = 2;
            }
            _ => {}
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `super2xsai` slice with a single job covering every row.
    fn process(&self, r#in: &AVFrame, out: &mut AVFrame) {
        let ls = r#in.linesize[0].max(0) as usize;
        let dls = out.linesize[0].max(0) as usize;
        let bpp = self.bpp as usize;
        let is_be = self.is_be;
        let plane = r#in.plane(0);
        let width = self.w.max(0) as usize;
        let height = self.h.max(0) as usize;

        let read = |row: usize, off: usize| -> u32 {
            let base = row * ls + off * bpp;
            let byte = |i: usize| plane.get(base + i).copied().unwrap_or(0);
            match bpp {
                4 => u32::from_ne_bytes([byte(0), byte(1), byte(2), byte(3)]),
                3 => u32::from(byte(0)) | u32::from(byte(1)) << 8 | u32::from(byte(2)) << 16,
                _ => {
                    if is_be {
                        (u32::from(byte(0)) << 8) | u32::from(byte(1))
                    } else {
                        u32::from(byte(0)) | (u32::from(byte(1)) << 8)
                    }
                }
            }
        };

        let hi = self.hi_pixel_mask;
        let lo = self.lo_pixel_mask;
        let qhi = self.q_hi_pixel_mask;
        let qlo = self.q_lo_pixel_mask;
        let interpolate = |a: u32, b: u32| -> u32 {
            ((a & hi) >> 1) + ((b & hi) >> 1) + (a & b & lo)
        };
        let q_interpolate = |a: u32, b: u32, c: u32, d: u32| -> u32 {
            ((a & qhi) >> 2)
                + ((b & qhi) >> 2)
                + ((c & qhi) >> 2)
                + ((d & qhi) >> 2)
                + ((((a & qlo) + (b & qlo) + (c & qlo) + (d & qlo)) >> 2) & qlo)
        };

        let mut src_row: [usize; 4] =
            [0, 0, 1.min(height.saturating_sub(1)), 2.min(height.saturating_sub(1))];

        let dst = out.plane_mut(0);
        let write = |dst: &mut [u8], row: usize, off: usize, v: u32| {
            let base = row * dls + off;
            match bpp {
                4 => {
                    let bytes = v.to_ne_bytes();
                    for (i, b) in bytes.iter().enumerate() {
                        if base + i < dst.len() {
                            dst[base + i] = *b;
                        }
                    }
                }
                3 => {
                    for i in 0..3 {
                        if base + i < dst.len() {
                            dst[base + i] = (v >> (8 * i)) as u8;
                        }
                    }
                }
                _ => {
                    let bytes = if is_be { v.to_be_bytes() } else { v.to_le_bytes() };
                    for (i, b) in bytes.iter().enumerate() {
                        if base + i < dst.len() {
                            dst[base + i] = *b;
                        }
                    }
                }
            }
        };

        for y in 0..height {
            let mut c = [[0u32; 4]; 4];
            for k in 0..4 {
                c[k][0] = read(src_row[k], 0);
                c[k][1] = c[k][0];
                c[k][2] = read(src_row[k], 1);
                c[k][3] = read(src_row[k], 2);
            }
            for x in 0..width {
                let product1a: u32;
                let product1b: u32;
                let product2a: u32;
                let product2b: u32;

                if c[2][1] == c[1][2] && c[1][1] != c[2][2] {
                    product2b = c[2][1];
                    product1b = product2b;
                } else if c[1][1] == c[2][2] && c[2][1] != c[1][2] {
                    product2b = c[1][1];
                    product1b = product2b;
                } else if c[1][1] == c[2][2] && c[2][1] == c[1][2] {
                    let mut r = 0;
                    r += get_result(c[1][2], c[1][1], c[1][0], c[3][1]);
                    r += get_result(c[1][2], c[1][1], c[2][0], c[0][1]);
                    r += get_result(c[1][2], c[1][1], c[3][2], c[2][3]);
                    r += get_result(c[1][2], c[1][1], c[0][2], c[1][3]);
                    if r > 0 {
                        product1b = c[1][2];
                    } else if r < 0 {
                        product1b = c[1][1];
                    } else {
                        product1b = interpolate(c[1][1], c[1][2]);
                    }
                    product2b = product1b;
                } else {
                    if c[1][2] == c[2][2]
                        && c[2][2] == c[3][1]
                        && c[2][1] != c[3][2]
                        && c[2][2] != c[3][0]
                    {
                        product2b = q_interpolate(c[2][2], c[2][2], c[2][2], c[2][1]);
                    } else if c[1][1] == c[2][1]
                        && c[2][1] == c[3][2]
                        && c[3][1] != c[2][2]
                        && c[2][1] != c[3][3]
                    {
                        product2b = q_interpolate(c[2][1], c[2][1], c[2][1], c[2][2]);
                    } else {
                        product2b = interpolate(c[2][1], c[2][2]);
                    }

                    if c[1][2] == c[2][2]
                        && c[1][2] == c[0][1]
                        && c[1][1] != c[0][2]
                        && c[1][2] != c[0][0]
                    {
                        product1b = q_interpolate(c[1][2], c[1][2], c[1][2], c[1][1]);
                    } else if c[1][1] == c[2][1]
                        && c[1][1] == c[0][2]
                        && c[0][1] != c[1][2]
                        && c[1][1] != c[0][3]
                    {
                        product1b = q_interpolate(c[1][2], c[1][1], c[1][1], c[1][1]);
                    } else {
                        product1b = interpolate(c[1][1], c[1][2]);
                    }
                }

                if c[1][1] == c[2][2]
                    && c[2][1] != c[1][2]
                    && c[1][0] == c[1][1]
                    && c[1][1] != c[3][2]
                {
                    product2a = interpolate(c[2][1], c[1][1]);
                } else if c[1][1] == c[2][0]
                    && c[1][2] == c[1][1]
                    && c[1][0] != c[2][1]
                    && c[1][1] != c[3][0]
                {
                    product2a = interpolate(c[2][1], c[1][1]);
                } else {
                    product2a = c[2][1];
                }

                if c[2][1] == c[1][2]
                    && c[1][1] != c[2][2]
                    && c[2][0] == c[2][1]
                    && c[2][1] != c[0][2]
                {
                    product1a = interpolate(c[2][1], c[1][1]);
                } else if c[1][0] == c[2][1]
                    && c[2][2] == c[2][1]
                    && c[2][0] != c[1][1]
                    && c[2][1] != c[0][0]
                {
                    product1a = interpolate(c[2][1], c[1][1]);
                } else {
                    product1a = c[1][1];
                }

                let drow0 = 2 * y;
                let drow1 = 2 * y + 1;
                match bpp {
                    4 => {
                        write(dst, drow0, x * 8, product1a);
                        write(dst, drow0, x * 8 + 4, product1b);
                        write(dst, drow1, x * 8, product2a);
                        write(dst, drow1, x * 8 + 4, product2b);
                    }
                    3 => {
                        write(dst, drow0, x * 6, product1a);
                        write(dst, drow0, x * 6 + 3, product1b);
                        write(dst, drow1, x * 6, product2a);
                        write(dst, drow1, x * 6 + 3, product2b);
                    }
                    _ => {
                        write(dst, drow0, x * 4, product1a | (product1b << 16));
                        write(dst, drow1, x * 4, product2a | (product2b << 16));
                    }
                }

                for k in 0..4 {
                    c[k][0] = c[k][1];
                    c[k][1] = c[k][2];
                    c[k][2] = c[k][3];
                }

                let advance = if width >= 3 {
                    x < width - 3
                } else {
                    true // C compares unsigned x with a negative int
                };
                if advance {
                    let off = x + 3;
                    c[0][3] = read(src_row[0], off);
                    c[1][3] = read(src_row[1], off);
                    c[2][3] = read(src_row[2], off);
                    c[3][3] = read(src_row[3], off);
                }
            }
            /* We're done with one line, so we shift the source lines up:
             * [3] = [2] after [2] = [3] leaves [3] unchanged, then the
             * pointer advances one row while there is a next line. */
            src_row[0] = src_row[1];
            src_row[1] = src_row[2];
            src_row[2] = src_row[3];
            let advance_row = if height >= 3 {
                y < height - 3
            } else {
                true // C compares unsigned y with a negative int
            };
            if advance_row {
                src_row[3] += 1;
            }
        }
    }
}

impl FilterInstance for Super2xSaiFilter {
    fn name(&self) -> &str {
        "super2xsai"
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

    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, 2 * self.w, 2 * self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        out.width = 2 * self.w;
        out.height = 2 * self.h;
        self.process(&r#in, &mut out);
        Ok(out)
    }
}

// ========================================================= xmedian/tmedian

/// 8-bit members of `vf_xmedian.c`'s `pixel_fmts[]`.
pub const XMEDIAN_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// Shared per-plane state of the xmedian/tmedian family.
struct MedianState {
    linesizes: [i32; 4],
    width: [i32; 4],
    height: [i32; 4],
    nb_planes: usize,
    depth: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MedianState {
    fn new() -> Self {
        Self {
            linesizes: [0; 4],
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            depth: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        }
    }

    /// The format-dependent half of `config_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, XMEDIAN_FORMATS8) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.depth = d.comp[0].depth;
        self.linesizes = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.width[1] = ceil_rshift(w, d.log2_chroma_w);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.height[1] = ceil_rshift(h, d.log2_chroma_h);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }
}

/// `update_index()`: float multiply then truncating conversion (odd input
/// count) or `av_clip` (even input count).
fn median_index(nb_inputs: i32, radius: i32, percentile: f32) -> i32 {
    if nb_inputs & 1 == 1 {
        (radius as f32 * 2.0 * percentile) as i32
    } else {
        av_clip((radius as f32 * 2.0 * percentile) as i32, 1, nb_inputs - 1)
    }
}

/// `median_frames8()` with a single slice job.
#[allow(clippy::too_many_arguments)]
fn median_frames8(
    frames: &[Option<AVFrame>],
    out: &mut AVFrame,
    nb_inputs: usize,
    radius: usize,
    index: usize,
    planes: i32,
    st: &MedianState,
) {
    let mut values = [0u8; 256];
    for p in 0..st.nb_planes {
        let h = st.height[p].max(0) as usize;
        let w = st.width[p].max(0) as usize;
        let dst_ls = out.linesize[p].max(0) as usize;
        if (1i32 << p) & planes == 0 {
            if let Some(f) = frames[radius].as_ref() {
                copy_plane(
                    out.plane_mut(p),
                    dst_ls,
                    f.plane(p),
                    f.linesize[p].max(0) as usize,
                    st.linesizes[p].max(0) as usize,
                    h,
                );
            }
            continue;
        }
        let srcs: Vec<&[u8]> = frames
            .iter()
            .map(|f| f.as_ref().map_or(&[][..], |f| f.plane(p)))
            .collect();
        let line: Vec<usize> = frames
            .iter()
            .map(|f| f.as_ref().map_or(0, |f| f.linesize[p].max(0) as usize))
            .collect();
        let dst = out.plane_mut(p);
        for y in 0..h {
            for x in 0..w {
                for i in 0..nb_inputs {
                    values[i] = srcs[i].get(y * line[i] + x).copied().unwrap_or(0);
                }
                values[..nb_inputs].sort_unstable();
                dst[y * dst_ls + x] = if nb_inputs & 1 == 1 {
                    values[index]
                } else {
                    ((u16::from(values[index]) + u16::from(values[index - 1])) >> 1) as u8
                };
            }
        }
    }
}

/// `vf_xmedian.c` (`xmedian` filter) - pick median pixels from several
/// video inputs.
pub struct XMedianFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `inputs` (default 3).
    pub inputs: i32,
    /// `planes` bitmask (default 15).
    pub planes: i32,
    /// `percentile` (default 0.5).
    pub percentile: f32,
    /// Framesync options.
    pub fs: FrameSyncOpts,
    /// Current median index (`update_index`).
    pub index: i32,
    /// `inputs / 2`.
    pub radius: i32,
    frames: Vec<Option<AVFrame>>,
    last: Vec<Option<AVFrame>>,
    st: MedianState,
}

impl XMedianFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            inputs: 3,
            planes: 15,
            percentile: 0.5,
            fs: FrameSyncOpts::default(),
            index: 0,
            radius: 1,
            frames: Vec::new(),
            last: Vec::new(),
            st: MedianState::new(),
        });
        walk_opts(args, &["inputs", "planes", "percentile"], |k, v| {
            if s.fs.set(k, v)? {
                return Ok(());
            }
            match k {
                "inputs" => s.inputs = parse_int_opt(v, 3.0, 255.0)? as i32,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                "percentile" => s.percentile = parse_float_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.radius = s.inputs / 2;
        s.frames = vec![None; s.inputs as usize];
        s.last = vec![None; s.inputs as usize];
        s.index = median_index(s.inputs, s.radius, s.percentile);
        for i in 0..s.inputs {
            s.in_pads.push(FilterPad::new(&format!("input{i}"), MEDIA_VIDEO));
        }
        Ok(s)
    }

    /// Queue the frame of input `i` (`input0`..`inputN-1`).
    pub fn set_input(&mut self, i: usize, frame: AVFrame) {
        if i < self.frames.len() {
            self.frames[i] = Some(frame);
        }
    }

    fn update_index(&mut self) {
        self.index = median_index(self.inputs, self.radius, self.percentile);
    }
}

impl FilterInstance for XMedianFilter {
    fn name(&self) -> &str {
        "xmedian"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.st.setup(link.format, link.w, link.h)?;
        self.fs.normalize();
        Ok(())
    }

    /// `process_frame` + `median_frames8` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.st.configured {
            return Err(EINVAL);
        }
        self.frames[0] = Some(frame);
        self.update_index();
        let n = self.inputs as usize;
        for i in 1..n {
            if self.frames[i].is_none() {
                if self.fs.repeatlast != 0 && self.last[i].is_some() {
                    self.frames[i] = Some(self.last[i].as_ref().expect("checked").clone_ref());
                } else {
                    return Err(EAGAIN);
                }
            }
        }
        for i in 1..n {
            if let Some(f) = self.frames[i].as_ref() {
                self.last[i] = Some(f.clone_ref());
            }
        }
        if let Some(f) = self.frames[0].as_ref() {
            self.last[0] = Some(f.clone_ref());
        }
        let mut out = alloc_video_frame(self.st.format, self.st.w, self.st.h)?;
        out.pts = self.frames[0].as_ref().map_or(AV_NOPTS_VALUE, |f| f.pts);
        median_frames8(
            &self.frames,
            &mut out,
            n,
            self.radius as usize,
            self.index as usize,
            self.planes,
            &self.st,
        );
        for f in &mut self.frames {
            *f = None;
        }
        Ok(out)
    }
}

/// `vf_xmedian.c` (`tmedian` filter) - pick median pixels from successive
/// frames (sliding window of `radius * 2 + 1` frames).
pub struct TMedianFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `radius` (default 1).
    pub radius: i32,
    /// `planes` bitmask (default 15).
    pub planes: i32,
    /// `percentile` (default 0.5).
    pub percentile: f32,
    /// Framesync options.
    pub fs: FrameSyncOpts,
    /// Current median index.
    pub index: i32,
    /// `radius * 2 + 1`.
    pub nb_inputs: i32,
    frames: Vec<AVFrame>,
    st: MedianState,
}

impl TMedianFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            radius: 1,
            planes: 15,
            percentile: 0.5,
            fs: FrameSyncOpts::default(),
            index: 1,
            nb_inputs: 3,
            frames: Vec::new(),
            st: MedianState::new(),
        });
        walk_opts(args, &["radius", "planes", "percentile"], |k, v| {
            if s.fs.set(k, v)? {
                return Ok(());
            }
            match k {
                "radius" => s.radius = parse_int_opt(v, 1.0, 127.0)? as i32,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                "percentile" => s.percentile = parse_float_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.nb_inputs = s.radius * 2 + 1;
        s.index = median_index(s.nb_inputs, s.radius, s.percentile);
        Ok(s)
    }

    fn update_index(&mut self) {
        self.index = median_index(self.nb_inputs, self.radius, self.percentile);
    }

    /// `tmedian_filter_frame`: buffer the window, then emit one median frame
    /// per input frame.
    fn process(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.st.configured {
            return Err(EINVAL);
        }
        let n = self.nb_inputs as usize;
        if self.frames.len() < n {
            self.frames.push(frame);
            if self.frames.len() < n {
                return Ok(Vec::new());
            }
        } else {
            self.frames.remove(0);
            self.frames.push(frame);
        }
        self.update_index();
        let mut out = alloc_video_frame(self.st.format, self.st.w, self.st.h)?;
        out.pts = self.frames[0].pts;
        let opts: Vec<Option<AVFrame>> = self.frames.iter().map(|f| Some(f.clone_ref())).collect();
        median_frames8(
            &opts,
            &mut out,
            n,
            self.radius as usize,
            self.index as usize,
            self.planes,
            &self.st,
        );
        Ok(vec![out])
    }
}

impl FilterInstance for TMedianFilter {
    fn name(&self) -> &str {
        "tmedian"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.st.setup(link.format, link.w, link.h)?;
        self.fs.normalize();
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.process(frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for TMedianFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.process(frame)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================== vfrdet

/// `vf_vfrdet.c` - variable frame rate detection (metadata-only: every
/// frame passes through unchanged).
pub struct VfrdetFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    prev_pts: i64,
    delta: i64,
    /// Smallest observed frame delta.
    pub min_delta: i64,
    /// Largest observed frame delta.
    pub max_delta: i64,
    /// Sum of deltas seen when the delta changed.
    pub avg_delta: i64,
    /// Number of delta changes.
    pub vfr: u64,
    /// Number of equal deltas.
    pub cfr: u64,
}

impl VfrdetFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            prev_pts: AV_NOPTS_VALUE,
            delta: AV_NOPTS_VALUE,
            min_delta: i64::MAX,
            max_delta: i64::MIN,
            avg_delta: 0,
            vfr: 0,
            cfr: 0,
        }))
    }

    /// The exact message of the C `uninit` `av_log` calls.
    pub fn log_line(&self) -> String {
        let mut line = format!(
            "VFR:{} ({}/{})",
            c_fmt_f32(self.vfr as f32 / (self.vfr + self.cfr) as f32),
            self.vfr,
            self.cfr
        );
        if self.vfr != 0 {
            line.push_str(&format!(
                " min: {} max: {} avg: {}",
                self.min_delta,
                self.max_delta,
                self.avg_delta / self.vfr as i64
            ));
        }
        line
    }
}

impl FilterInstance for VfrdetFilter {
    fn name(&self) -> &str {
        "vfrdet"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, _link: &Link) -> Result<(), i32> {
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if self.prev_pts != AV_NOPTS_VALUE {
            let delta = frame.pts.wrapping_sub(self.prev_pts);
            if self.delta == AV_NOPTS_VALUE {
                self.delta = delta;
                self.min_delta = delta;
                self.max_delta = delta;
            }
            if self.delta != delta {
                self.vfr += 1;
                self.delta = delta;
                self.min_delta = self.min_delta.min(delta);
                self.max_delta = self.max_delta.max(delta);
                self.avg_delta = self.avg_delta.wrapping_add(delta);
            } else {
                self.cfr += 1;
            }
        }
        self.prev_pts = frame.pts;
        Ok(frame)
    }
}

// ==================================================================== ssim

/// 8-bit members of `vf_ssim.c`'s `pix_fmts[]`.
pub const SSIM_FORMATS8: &[&str] = &[
    "gray", "yuv420p", "yuv422p", "yuv444p", "yuv440p", "yuv411p", "yuv410p", "yuvj411p",
    "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p", "gbrp",
];

/// `ssim_4x4xn_8bit`: 4x4 block sums for `width` consecutive blocks.
fn ssim_4x4xn_8bit(
    main: &[u8],
    main_off: usize,
    main_stride: usize,
    r#ref: &[u8],
    ref_off: usize,
    ref_stride: usize,
    sums: &mut [[i32; 4]],
    width: usize,
) {
    let at = |s: &[u8], i: usize| -> i32 { s.get(i).copied().map_or(0, i32::from) };
    for z in 0..width {
        let (mut s1, mut s2, mut ss, mut s12) = (0i32, 0i32, 0i32, 0i32);
        for y in 0..4 {
            for x in 0..4 {
                let a = at(main, main_off + 4 * z + x + y * main_stride);
                let b = at(r#ref, ref_off + 4 * z + x + y * ref_stride);
                s1 = s1.wrapping_add(a);
                s2 = s2.wrapping_add(b);
                ss = ss.wrapping_add(a.wrapping_mul(a));
                ss = ss.wrapping_add(b.wrapping_mul(b));
                s12 = s12.wrapping_add(a.wrapping_mul(b));
            }
        }
        sums[z][0] = s1;
        sums[z][1] = s2;
        sums[z][2] = ss;
        sums[z][3] = s12;
    }
}

/// `ssim_end1` (8-bit): one 8x8 window score.
fn ssim_end1(s1: i32, s2: i32, ss: i32, s12: i32) -> f32 {
    // ssim_c1 = (int)(.01*.01*255*255*64 + .5) = 416
    // ssim_c2 = (int)(.03*.03*255*255*64*63 + .5) = 235963
    const SSIM_C1: i32 = 416;
    const SSIM_C2: i32 = 235963;
    let fs1 = s1;
    let fs2 = s2;
    let fss = ss;
    let fs12 = s12;
    let vars = fss
        .wrapping_mul(64)
        .wrapping_sub(fs1.wrapping_mul(fs1))
        .wrapping_sub(fs2.wrapping_mul(fs2));
    let covar = fs12.wrapping_mul(64).wrapping_sub(fs1.wrapping_mul(fs2));
    (2i32.wrapping_mul(fs1).wrapping_mul(fs2).wrapping_add(SSIM_C1) as f32)
        * (2i32.wrapping_mul(covar).wrapping_add(SSIM_C2) as f32)
        / ((fs1.wrapping_mul(fs1)
            .wrapping_add(fs2.wrapping_mul(fs2))
            .wrapping_add(SSIM_C1) as f32)
            * (vars.wrapping_add(SSIM_C2) as f32))
}

/// `ssim_endn_8bit`: sum of `width` window scores (C passes `width - 1`).
fn ssim_endn_8bit(sum0: &[[i32; 4]], sum1: &[[i32; 4]], width: usize) -> f64 {
    let mut ssim = 0.0f64;
    for i in 0..width {
        ssim += f64::from(ssim_end1(
            sum0[i][0] + sum0[i + 1][0] + sum1[i][0] + sum1[i + 1][0],
            sum0[i][1] + sum0[i + 1][1] + sum1[i][1] + sum1[i + 1][1],
            sum0[i][2] + sum0[i + 1][2] + sum1[i][2] + sum1[i + 1][2],
            sum0[i][3] + sum0[i + 1][3] + sum1[i][3] + sum1[i + 1][3],
        ));
    }
    ssim
}

/// `ssim_db()`.
fn ssim_db(ssim: f64, weight: f64) -> f64 {
    if (weight - ssim).abs() > 1e-9 {
        10.0 * (weight / (weight - ssim)).log10()
    } else {
        f64::INFINITY
    }
}

/// `ff_fill_rgba_map` for RGB formats (component -> plane/byte index).
fn fill_rgba_map(d: &rustmpeg_util::PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        if d.nb_components != plane_count(d) as i32 {
            return Err(EINVAL);
        }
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
        let mut depthb = 0u32;
        for i in 0..d.nb_components.max(0) as usize {
            let db = ((d.comp[i].depth + 7) / 8) as u32;
            if depthb != 0 && depthb != db {
                return Err(-38);
            }
            if d.comp[i].offset as u32 % db != 0 {
                return Err(-38);
            }
            let pos = (d.comp[i].offset as u32 / db) as u8;
            had0 |= pos == 0;
            map[i] = pos;
            depthb = db;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    if map[0] == map[1] || map[1] == map[2] || map[2] == map[0] || map[0] == map[3]
        || map[1] == map[3] || map[2] == map[3]
    {
        return Err(EINVAL);
    }
    Ok(map)
}

/// `set_meta()`: `av_dict_set` with `%f` formatting and an optional
/// component letter appended to the key.
fn set_meta(metadata: &mut Option<rustmpeg_util::AVDictionary>, key: &str, comp: char, d: f64) {
    let value = c_fmt_f64(d);
    let k = if comp != '\0' {
        format!("{key}{comp}")
    } else {
        key.to_string()
    };
    av_dict_set(metadata, Some(&k), Some(&value), 0);
}

/// `vf_ssim.c` - calculate the SSIM between two video streams
/// (metadata-only: the first stream passes through).
pub struct SsimFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `stats_file`/`f` option (per-frame stats output).
    pub stats_file: Option<String>,
    /// Framesync options.
    pub fs: FrameSyncOpts,
    reference: Option<AVFrame>,
    last_reference: Option<AVFrame>,
    nb_components: usize,
    max: i32,
    /// Number of processed frames.
    pub nb_frames: u64,
    ssim: [f64; 4],
    ssim_total: f64,
    comps: [char; 4],
    coefs: [f64; 4],
    rgba_map: [u8; 4],
    is_rgb: bool,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    stats: String,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl SsimFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            stats_file: None,
            fs: FrameSyncOpts::default(),
            reference: None,
            last_reference: None,
            nb_components: 0,
            max: 0,
            nb_frames: 0,
            ssim: [0.0; 4],
            ssim_total: 0.0,
            comps: ['\0'; 4],
            coefs: [0.0; 4],
            rgba_map: [0; 4],
            is_rgb: false,
            planewidth: [0; 4],
            planeheight: [0; 4],
            stats: String::new(),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["stats_file"], |k, v| {
            if s.fs.set(k, v)? {
                return Ok(());
            }
            match k {
                "stats_file" | "f" => s.stats_file = Some(strip_quotes(v)),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Queue the `reference` input frame.
    pub fn set_reference(&mut self, frame: AVFrame) {
        self.reference = Some(frame);
    }

    /// `config_input_ref` (the reference input's link parameters).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, SSIM_FORMATS8) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_components = d.nb_components.max(0) as usize;
        self.is_rgb = fill_rgba_map(&d).is_ok();
        if self.is_rgb {
            self.rgba_map = fill_rgba_map(&d)?;
        }
        self.comps[0] = if self.is_rgb { 'R' } else { 'Y' };
        self.comps[1] = if self.is_rgb { 'G' } else { 'U' };
        self.comps[2] = if self.is_rgb { 'B' } else { 'V' };
        self.comps[3] = 'A';
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        let mut sum = 0i64;
        for i in 0..self.nb_components {
            sum += i64::from(self.planeheight[i]) * i64::from(self.planewidth[i]);
        }
        for i in 0..self.nb_components {
            self.coefs[i] = f64::from(self.planeheight[i]) * f64::from(self.planewidth[i])
                / sum as f64;
        }
        self.max = (1 << d.comp[0].depth) - 1;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `ssim_plane` with a single slice job; returns per-component sums.
    fn ssim_plane(&self, main: &AVFrame, r#ref: &AVFrame) -> [f64; 4] {
        let mut score = [0.0f64; 4];
        for c in 0..self.nb_components {
            let main_data = main.plane(c);
            let ref_data = r#ref.plane(c);
            let main_stride = main.linesize[c].max(0) as usize;
            let ref_stride = r#ref.linesize[c].max(0) as usize;
            let mut width = self.planewidth[c].max(0) as usize;
            let mut height = self.planeheight[c].max(0) as usize;
            let sum_len = (width >> 2) + 3;
            let mut sum_a = vec![[0i32; 4]; sum_len];
            let mut sum_b = vec![[0i32; 4]; sum_len];
            let mut sum0_is_a = true;
            let mut z = 0usize;
            let mut ssim = 0.0f64;
            width >>= 2;
            height >>= 2;
            for y in 1..height {
                while z <= y {
                    sum0_is_a = !sum0_is_a;
                    let s0 = if sum0_is_a { &mut sum_a } else { &mut sum_b };
                    ssim_4x4xn_8bit(
                        main_data,
                        4 * z * main_stride,
                        main_stride,
                        ref_data,
                        4 * z * ref_stride,
                        ref_stride,
                        s0,
                        width,
                    );
                    z += 1;
                }
                let (s0, s1) = if sum0_is_a {
                    (&sum_a, &sum_b)
                } else {
                    (&sum_b, &sum_a)
                };
                ssim += ssim_endn_8bit(s0, s1, width.saturating_sub(1));
            }
            score[c] = ssim;
        }
        score
    }

    /// Append one stats line (upstream `stats_file` format).
    fn emit_stats(&mut self, line: &str) {
        self.stats.push_str(line);
        match &self.stats_file {
            Some(path) if path == "-" => print!("{line}"),
            Some(path) => {
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    use std::io::Write;
                    let _ = f.write_all(line.as_bytes());
                }
            }
            None => {}
        }
    }

    /// The accumulated `stats_file` contents (one line per processed frame).
    pub fn stats_text(&self) -> &str {
        &self.stats
    }

    /// The exact message of the C `uninit` `av_log` call (empty when no
    /// frame was processed, like upstream's `nb_frames > 0` guard).
    pub fn summary(&self) -> String {
        if self.nb_frames == 0 {
            return String::new();
        }
        let n = self.nb_frames as f64;
        let mut buf = String::new();
        for i in 0..self.nb_components {
            let c = if self.is_rgb {
                self.rgba_map[i] as usize
            } else {
                i
            };
            buf.push_str(&format!(
                " {}:{} ({})",
                self.comps[i],
                c_fmt_f64(self.ssim[c] / n),
                c_fmt_f64(ssim_db(self.ssim[c], n))
            ));
        }
        format!(
            "SSIM{buf} All:{} ({})",
            c_fmt_f64(self.ssim_total / n),
            c_fmt_f64(ssim_db(self.ssim_total, n))
        )
    }
}

impl FilterInstance for SsimFilter {
    fn name(&self) -> &str {
        "ssim"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)?;
        self.fs.normalize();
        Ok(())
    }

    /// `do_ssim` + `ssim_plane` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, mut master: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut reference = self.reference.take();
        if reference.is_none() && self.fs.repeatlast != 0 {
            reference = self.last_reference.as_ref().map(AVFrame::clone_ref);
        }
        let Some(r#ref) = reference else {
            // upstream: `if (ctx->is_disabled || !ref) return ff_filter_frame(master)`
            return Ok(master);
        };
        if r#ref.width != self.w || r#ref.height != self.h {
            return Err(EINVAL);
        }
        self.last_reference = Some(r#ref.clone_ref());
        self.nb_frames += 1;

        let c = self.ssim_plane(&master, &r#ref);
        let mut c = c;
        for i in 0..self.nb_components {
            c[i] /= (((self.planewidth[i] >> 2) - 1) * ((self.planeheight[i] >> 2) - 1)) as f64;
        }
        let mut ssimv = 0.0f64;
        for i in 0..self.nb_components {
            ssimv += self.coefs[i] * c[i];
            self.ssim[i] += c[i];
        }
        for i in 0..self.nb_components {
            let cidx = if self.is_rgb {
                self.rgba_map[i] as usize
            } else {
                i
            };
            set_meta(
                &mut master.metadata,
                "lavfi.ssim.",
                self.comps[i],
                c[cidx],
            );
        }
        self.ssim_total += ssimv;
        set_meta(&mut master.metadata, "lavfi.ssim.All", '\0', ssimv);
        set_meta(
            &mut master.metadata,
            "lavfi.ssim.dB",
            '\0',
            ssim_db(ssimv, 1.0),
        );

        // The stats line is always formatted (upstream only does it when
        // stats_file is set); `stats_text()` exposes it for oracle tests.
        {
            let mut line = format!("n:{} ", self.nb_frames);
            for i in 0..self.nb_components {
                let cidx = if self.is_rgb {
                    self.rgba_map[i] as usize
                } else {
                    i
                };
                line.push_str(&format!("{}:{} ", self.comps[i], c_fmt_f64(c[cidx])));
            }
            line.push_str(&format!(
                "All:{} ({})\n",
                c_fmt_f64(ssimv),
                c_fmt_f64(ssim_db(ssimv, 1.0))
            ));
            self.emit_stats(&line);
        }
        Ok(master)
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
        "threshold" => Ok(ThresholdFilter::parse(args)? as Box<dyn FilterInstance>),
        "super2xsai" => Ok(Super2xSaiFilter::parse(args)? as Box<dyn FilterInstance>),
        "xmedian" => Ok(XMedianFilter::parse(args)? as Box<dyn FilterInstance>),
        "tmedian" => Ok(TMedianFilter::parse(args)? as Box<dyn FilterInstance>),
        "vfrdet" => Ok(VfrdetFilter::parse(args)? as Box<dyn FilterInstance>),
        "ssim" => Ok(SsimFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "tmedian" => Ok(TMedianFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.w = 32;
        l.h = 24;
        l.format = fmt;
        l.time_base = rustmpeg_util::AVRational::new(1, 1);
        l
    }

    fn link4(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.w = 4;
        l.h = 4;
        l.format = fmt;
        l.time_base = rustmpeg_util::AVRational::new(1, 1);
        l
    }

    fn gray_frame(w: i32, h: i32, data: &[u8]) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_GRAY8;
        f.linesize[0] = w;
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f
    }

    #[test]
    fn options_and_ranges() {
        assert_eq!(ThresholdFilter::parse("planes=16").err(), Some(EINVAL));
        assert_eq!(ThresholdFilter::parse("planes=5").unwrap().planes, 5);
        assert_eq!(ThresholdFilter::parse("7").unwrap().planes, 7);

        assert_eq!(Super2xSaiFilter::parse("x").err(), Some(EINVAL));
        assert_eq!(Super2xSaiFilter::parse("").unwrap().bpp, 4);

        assert_eq!(XMedianFilter::parse("inputs=2").err(), Some(EINVAL));
        assert_eq!(XMedianFilter::parse("inputs=256").err(), Some(EINVAL));
        assert_eq!(XMedianFilter::parse("percentile=2").err(), Some(EINVAL));
        let xm = XMedianFilter::parse("inputs=5:percentile=0.5").unwrap();
        assert_eq!(xm.radius, 2);
        assert_eq!(xm.index, 2);
        let xm = XMedianFilter::parse("inputs=4:percentile=0.9").unwrap();
        assert_eq!(xm.index, 3);
        let xm = XMedianFilter::parse("4:15:0.5").unwrap();
        assert_eq!(xm.inputs, 4);

        assert_eq!(TMedianFilter::parse("radius=0").err(), Some(EINVAL));
        assert_eq!(TMedianFilter::parse("radius=128").err(), Some(EINVAL));
        let tm = TMedianFilter::parse("radius=3:percentile=1").unwrap();
        assert_eq!(tm.nb_inputs, 7);
        assert_eq!(tm.index, 6);

        assert_eq!(VfrdetFilter::parse("x").err(), Some(EINVAL));

        assert_eq!(SsimFilter::parse("f=stats.txt").unwrap().stats_file.as_deref(), Some("stats.txt"));

        // framesync options
        let f = ThresholdFilter::parse("shortest=on:repeatlast=n:eof_action=pass:ts_sync_mode=nearest")
            .unwrap();
        assert_eq!(f.fs.shortest, 1);
        assert_eq!(f.fs.repeatlast, 0);
        assert_eq!(f.fs.eof_action, EOF_ACTION_PASS);
        assert_eq!(f.fs.ts_sync_mode, TS_NEAREST);
        assert_eq!(ThresholdFilter::parse("shortest=1.5").err(), Some(EINVAL));
        assert_eq!(ThresholdFilter::parse("eof_action=3").err(), Some(EINVAL));
        assert_eq!(ThresholdFilter::parse("ts_sync_mode=2").err(), Some(EINVAL));
        assert_eq!(ThresholdFilter::parse("shortest=2").err(), Some(EINVAL));
    }

    #[test]
    fn vfrdet_stats() {
        let mut f = VfrdetFilter::parse("").unwrap();
        let mk = |pts: i64| {
            let mut fr = AVFrame::new();
            fr.pts = pts;
            fr
        };
        for pts in [0, 1, 2, 7, 8, 9] {
            let _ = f.filter_frame(&Link::new(MEDIA_VIDEO), mk(pts)).unwrap();
        }
        assert_eq!(f.vfr, 2);
        assert_eq!(f.cfr, 3);
        assert_eq!(f.min_delta, 1);
        assert_eq!(f.max_delta, 5);
        assert_eq!(f.avg_delta, 6);
        assert_eq!(f.log_line(), "VFR:0.400000 (2/3) min: 1 max: 5 avg: 3");
    }

    #[test]
    fn formats() {
        for name in THRESHOLD_FORMATS8 {
            assert!(av_pix_fmt_from_name(name).is_some(), "{name}");
        }
        for name in XMEDIAN_FORMATS8 {
            assert!(av_pix_fmt_from_name(name).is_some(), "{name}");
        }
        for name in SSIM_FORMATS8 {
            assert!(av_pix_fmt_from_name(name).is_some(), "{name}");
        }
        for name in SUPER2XSAI_FORMATS {
            assert!(av_pix_fmt_from_name(name).is_some(), "{name}");
        }
    }

    #[test]
    fn accepted_formats() {
        for name in THRESHOLD_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = ThresholdFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("threshold {name}: {e}"));
        }
        for name in XMEDIAN_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = XMedianFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("xmedian {name}: {e}"));
            let mut f = TMedianFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("tmedian {name}: {e}"));
        }
        for name in SSIM_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = SsimFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("ssim {name}: {e}"));
        }
        for name in SUPER2XSAI_FORMATS {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = Super2xSaiFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("super2xsai {name}: {e}"));
        }

        // 10-bit formats are rejected by the 8-bit-only filters
        let fmt10 = av_pix_fmt_from_name("yuv420p10le").unwrap();
        let mut f = ThresholdFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(fmt10)), Err(EINVAL));
        let mut f = XMedianFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(fmt10)), Err(EINVAL));
        let mut f = SsimFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(fmt10)), Err(EINVAL));
        for name in ["gray16be", "yuv420p9le", "yuv444p16le"] {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = ThresholdFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)), Err(EINVAL), "threshold {name}");
            let mut f = XMedianFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)), Err(EINVAL), "xmedian {name}");
            let mut f = SsimFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)), Err(EINVAL), "ssim {name}");
        }
        // formats outside the upstream lists
        let mut f = ThresholdFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_RGB24)), Err(EINVAL));
        let mut f = XMedianFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(av_pix_fmt_from_name("nv12").unwrap())), Err(EINVAL));
        let mut f = SsimFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_RGB24)), Err(EINVAL));
        // super2xsai only takes its packed RGB list
        let mut f = Super2xSaiFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_YUV420P)), Err(EINVAL));
    }

    #[test]
    fn threshold_logic() {
        let mut f = ThresholdFilter::parse("").unwrap();
        f.configure(&link4(AV_PIX_FMT_GRAY8)).unwrap();
        let mut out = {
            f.set_threshold(gray_frame(4, 4, &[5; 16]));
            f.set_min(gray_frame(4, 4, &[1; 16]));
            f.set_max(gray_frame(4, 4, &[2; 16]));
            f.filter_frame(&link4(AV_PIX_FMT_GRAY8), gray_frame(4, 4, &[10; 16]))
                .unwrap()
        };
        assert_eq!(out.plane(0), &[2u8; 16]);

        f.set_threshold(gray_frame(4, 4, &[10; 16]));
        f.set_min(gray_frame(4, 4, &[1; 16]));
        f.set_max(gray_frame(4, 4, &[2; 16]));
        out = f
            .filter_frame(&link4(AV_PIX_FMT_GRAY8), gray_frame(4, 4, &[10; 16]))
            .unwrap();
        assert_eq!(out.plane(0), &[1u8; 16]);

        // planes=0 copies the first input untouched
        let mut f = ThresholdFilter::parse("planes=0").unwrap();
        f.configure(&link4(AV_PIX_FMT_GRAY8)).unwrap();
        f.set_threshold(gray_frame(4, 4, &[5; 16]));
        f.set_min(gray_frame(4, 4, &[1; 16]));
        f.set_max(gray_frame(4, 4, &[2; 16]));
        let out = f
            .filter_frame(&link4(AV_PIX_FMT_GRAY8), gray_frame(4, 4, &[7; 16]))
            .unwrap();
        assert_eq!(out.plane(0), &[7u8; 16]);

        // missing secondary frame waits (framesync EXT_STOP)
        let mut f = ThresholdFilter::parse("").unwrap();
        f.configure(&link4(AV_PIX_FMT_GRAY8)).unwrap();
        assert_eq!(
            f.filter_frame(&link4(AV_PIX_FMT_GRAY8), gray_frame(4, 4, &[7; 16]))
                .err(),
            Some(EAGAIN)
        );
    }

    #[test]
    fn median_logic() {
        // xmedian with planes=0 copies the middle frame (radius = inputs/2)
        let mut f = XMedianFilter::parse("inputs=3:planes=0").unwrap();
        f.configure(&link4(AV_PIX_FMT_GRAY8)).unwrap();
        f.set_input(1, gray_frame(4, 4, &[9; 16]));
        f.set_input(2, gray_frame(4, 4, &[8; 16]));
        let out = f
            .filter_frame(&link4(AV_PIX_FMT_GRAY8), gray_frame(4, 4, &[7; 16]))
            .unwrap();
        assert_eq!(out.plane(0), &[9u8; 16]);

        // tmedian sliding window over five 1x1 frames, radius 1
        let mut l1 = Link::new(MEDIA_VIDEO);
        l1.w = 1;
        l1.h = 1;
        l1.format = AV_PIX_FMT_GRAY8;
        l1.time_base = rustmpeg_util::AVRational::new(1, 1);
        let mut f = TMedianFilter::parse("radius=1").unwrap();
        f.configure(&l1).unwrap();
        let mut outs = Vec::new();
        for v in 0u8..5 {
            let mut fr = gray_frame(1, 1, &[v]);
            fr.pts = i64::from(v);
            outs.extend(f.push_frame(&l1, fr).unwrap());
        }
        assert_eq!(outs.len(), 3);
        assert_eq!(outs[0].plane(0), &[1u8]);
        assert_eq!(outs[1].plane(0), &[2u8]);
        assert_eq!(outs[2].plane(0), &[3u8]);
        // pts of the oldest frame in the window
        assert_eq!(outs[0].pts, 0);
        assert_eq!(outs[2].pts, 2);
        assert!(f.flush(&l1).unwrap().is_empty());
    }

    #[test]
    fn ssim_without_reference() {
        let mut f = SsimFilter::parse("").unwrap();
        f.configure(&link4(AV_PIX_FMT_YUV420P)).unwrap();
        let frame = gray_frame(4, 4, &[0; 16]);
        let out = f.filter_frame(&link4(AV_PIX_FMT_YUV420P), frame).unwrap();
        assert_eq!(f.nb_frames, 0);
        assert_eq!(out.metadata, None);
        assert_eq!(f.summary(), "");
        assert_eq!(f.stats_text(), "");
    }

    #[test]
    fn factory_names() {
        for spec in [
            "threshold",
            "threshold=planes=1",
            "super2xsai",
            "xmedian=inputs=5",
            "tmedian=radius=2",
            "vfrdet",
            "ssim",
            "ssim=f=out.txt",
        ] {
            assert!(create_filter(spec).is_ok(), "{spec}");
        }
        assert!(create_filter("nope").is_err());
        assert!(create_stream_filter("tmedian").is_ok());
        assert!(create_stream_filter("ssim").is_err());
    }

    #[test]
    fn framesync_normalisation() {
        let mut o = FrameSyncOpts::default();
        o.normalize();
        assert_eq!(o.eof_action, EOF_ACTION_REPEAT);
        assert_eq!(o.repeatlast, 1);

        let mut o = FrameSyncOpts {
            eof_action: EOF_ACTION_PASS,
            ..FrameSyncOpts::default()
        };
        o.normalize();
        assert_eq!(o.repeatlast, 0);
        assert_eq!(o.eof_action, EOF_ACTION_PASS);

        let mut o = FrameSyncOpts {
            shortest: 1,
            ..FrameSyncOpts::default()
        };
        o.normalize();
        assert_eq!(o.eof_action, EOF_ACTION_ENDALL);
    }
}

