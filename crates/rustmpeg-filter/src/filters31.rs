//! Filter batch 31: extractplanes/alphaextract, blackdetect, kerndeint,
//! delogo and tiltandshift (wave-87).
//!
//! Clean-room ports of `libavfilter/vf_extractplanes.c`,
//! `libavfilter/vf_blackdetect.c` (with `vf_blackdetect.h`),
//! `libavfilter/vf_kerndeint.c`, `libavfilter/vf_delogo.c` and
//! `libavfilter/vf_tiltandshift.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`extractplanes`/`alphaextract`,
//! `blackdetect`, `kerndeint`, `delogo`, `tiltandshift`). All are
//! deterministic, single-input 8-bit filters (blackdetect is metadata-only).
//!
//! Rejected candidates from the wave pool: `vf_waveform.c`,
//! `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`, `vf_find_rect.c`,
//! `vf_tonemap.c`, `vf_ciescope.c` and `vf_datascope.c` (same reasons as the
//! earlier batches); `vf_pp.c` (libpostproc dependency); `vf_exposure.c`
//! and `vf_grayworld.c` (float-only: GBRPF32/GBRPF32 inputs);
//! `vf_hsvkey.c` (float trigonometry in the hot loop - libm differences
//! would make byte-exact comparison fragile); `vf_hqx.c` (RGB32-only
//! magnification with a 64 MiB RGB->YUV table and a very large
//! interpolation body); `vf_sab.c` (needs the swscale Gaussian vector and
//! point-scaling internals). There is no `vf_alphaextract.c` upstream:
//! `alphaextract` is defined inside `vf_extractplanes.c` and is ported here
//! together with it.
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `extractplanes`:
//!   - `planes` (flags, default `y`=0x10, range 1..0xff, unit `flags`):
//!     `y`=0x10, `u`=0x20, `v`=0x40, `r`=0x01, `g`=0x02, `b`=0x04, `a`=0x08.
//!   - `alphaextract` uses the same context with `requested_planes = a` and
//!     a single output (`map[0] = 3`).
//! * `blackdetect`:
//!   - `d`/`black_min_duration` (double, default 2, range 0..DBL_MAX).
//!   - `picture_black_ratio_th`/`pic_th` (double, default .98, range 0..1).
//!   - `pixel_black_th`/`pix_th` (double, default .10, range 0..1).
//!   - `alpha` (bool, default 0, range 0..1).
//! * `kerndeint`:
//!   - `thresh` (int, default 10, range 0..255).
//!   - `map` (bool, default 0), `order` (bool, default 0),
//!     `sharp` (bool, default 0), `twoway` (bool, default 0).
//! * `delogo`:
//!   - `x`, `y`, `w`, `h` (string expressions, default `-1`; `-1` means
//!     "was not set" and is rejected).
//!   - `show` (bool, default 0).
//! * `tiltandshift`:
//!   - `tilt` (int, default 1, range 0..1, unit `tilt`).
//!   - `start` (int, default `none`=0, range 0..3, unit `start`):
//!     `none`=0, `frame`=1, `black`=2.
//!   - `end` (int, default `none`=0, range 0..3, unit `end`):
//!     `none`=0, `frame`=1, `black`=2.
//!   - `hold` (int, default 0, range 0..INT_MAX).
//!   - `pad` (int, default 0, range 0..INT_MAX).
//!
//! # Pixel formats
//!
//! * `extractplanes`/`alphaextract`: the 8-bit members of the upstream
//!   input list (`EIGHTBIT_FORMATS`): every planar 8-bit YUV/YUVA/GRAY
//!   format, `ya8`, the packed RGB 8-bit formats and `gbrp`/`gbrap`.
//!   Output is `gray8` (one per requested plane).
//! * `blackdetect`: the 8-bit members of `yuv_formats[]` (or
//!   `yuva_formats[]` with `alpha=1`): `gray8 yuv410p yuv411p yuv420p
//!   yuv422p yuv440p yuv444p nv12 nv21` plus the YUVJ variants and
//!   `yuva420p yuva422p yuva444p`.
//! * `kerndeint`: `yuv420p yuyv422 argb 0rgb abgr 0bgr rgba rgb0 bgra bgr0`
//!   (8-bit packed/planar only).
//! * `delogo`: `yuv444p yuv422p yuv420p yuv411p yuv410p yuv440p yuva420p
//!   gray8`.
//! * `tiltandshift`: `yuv420p yuv422p yuv444p yuv410p yuvj420p yuvj422p
//!   yuvj444p yuvj440p`.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `extractplanes`' 9/10/12/14/16-bit and float inputs/outputs (the C
//!   picks the output depth from the input) and `blackdetect`'s
//!   `count_pixels16_c` (9..16-bit). The blackdetect x86/riscv SIMD counters
//!   are not ported either (the oracle runs `-cpuflags 0`, i.e. the scalar
//!   reference). `delogo` and `tiltandshift` are 8-bit by nature upstream.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates and timeline
//!   `is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * `extractplanes` is a dynamic-output (V->N) filter. The
//!   [`StreamFilter`] path returns every output frame; the single-frame
//!   [`FilterInstance`] path can only carry the first output of each input
//!   frame and is therefore lossy for N > 1 (documented at the impl).
//! * `extractplanes`' output links are `gray8` at the input plane geometry
//!   (chroma halves for planes 1/2). The `alphaextract` variant forces the
//!   output color range to JPEG for the alpha plane. For `ya8`
//!   (`AV_PIX_FMT_GRAY8A`) with `planes=a` the C maps the request to
//!   component 3 of a 2-byte pixel (an upstream quirk); the port reads the
//!   same index, returning 0 past the plane (FFmpeg buffers are
//!   zero-padded).
//! * `blackdetect` is metadata-only (`AVFILTER_FLAG_METADATA_ONLY`): the
//!   frame is forwarded untouched. Detected intervals are recorded in
//!   [`BlackDetectFilter::events`] and the per-frame ratios in
//!   [`BlackDetectFilter::ratios`]; the `lavfi.black_start`/`black_end`
//!   metadata entries are written to the frame dictionary like the C.
//!   [`BlackEvent::log_line`] reproduces the INFO log strings via the
//!   literal `av_ts_make_time_string2` port (including its trailing-trim
//!   quirk).
//! * `kerndeint` keeps the previous input frame in its temporary plane
//!   buffers exactly like the C (`av_image_alloc(..., 16)` alignment is
//!   reproduced: width aligned to 16 before computing the temporary
//!   linesizes). `h < 4 << vsub` is rejected at configure time.
//! * `delogo` uses the crate-wide `libavutil/eval.c` port
//!   ([`rustmpeg_util::av_expr_parse`]) for the `x`/`y`/`w`/`h` expressions
//!   with the C `var_names` (`x y w h n t`). The C processes only
//!   `desc->nb_components` planes. In direct (writable) mode the C reads and
//!   writes the same buffer; the port keeps a private working copy of the
//!   plane and replays the exact in-place read/write order before copying
//!   the result back. The ffmpeg CLI hands delogo a shared (non-writable)
//!   frame, so the oracle covers the out-of-place path; the in-place path is
//!   tested as well (it agrees on the oracle content, verified by compiling
//!   the upstream function standalone).
//! * `tiltandshift` buffers whole frames (a FIFO); the [`StreamFilter`]
//!   path is the exact-mirror interface. The input link's frame rate is not
//!   part of this crate's [`Link`], so the output frame rate is not
//!   modelled. The link color range (used for the black padding value of
//!   YUVJ/JPEG frames) is not part of [`Link`] either; it is exposed as the
//!   public [`TiltandshiftFilter::color_range`] field (default
//!   unspecified). `av_image_copy` semantics (1-column copy with chroma
//!   height halving) are reproduced literally.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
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
    clippy::suboptimal_flops,
    clippy::manual_div_ceil,
    clippy::manual_midpoint,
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
    clippy::field_reassign_with_default
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVExpr, AVFrame, AVRational, av_clip, av_dict_set, av_expr_eval, av_expr_parse,
    av_frame_copy_props, av_get_padded_bits_per_pixel, av_image_fill_linesizes,
    av_pix_fmt_count_planes, av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_JPEG: i32 = 2;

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

/// `AV_OPT_TYPE_DOUBLE` value parsing (range checked as a double).
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_BOOL`: the C accepts the usual boolean spellings plus a
/// numeric expression, range 0..1.
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t {
        "true" | "yes" | "on" => return Ok(true),
        "false" | "no" | "off" => return Ok(false),
        _ => {}
    }
    Ok(parse_int_opt(t, 0.0, 1.0)? != 0)
}

/// `AV_OPT_TYPE_INT` with a named-constant unit.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// One numeric term of an `AV_OPT_TYPE_FLAGS` value (decimal or 0x hex).
fn parse_flag_number(tok: &str) -> Result<i64, i32> {
    let t = tok.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i64::from_str_radix(hex, 16).map_err(|_| EINVAL);
    }
    let v = t.parse::<f64>().map_err(|_| EINVAL)?;
    Ok(v as i64)
}

/// `AV_OPT_TYPE_FLAGS` value: `name+name+...` or a number, range checked.
fn parse_flags(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let mut acc: i64 = 0;
    for tok in t.trim().split('+') {
        let tok = tok.trim();
        if tok.is_empty() {
            return Err(EINVAL);
        }
        if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            acc |= *v;
        } else {
            acc |= parse_flag_number(tok)?;
        }
    }
    let v = acc as f64;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(acc)
}

/// Walk `args` segment by segment with the shorthand rules of
/// `avfilter.c:process_options`.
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

fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

fn is_alpha_plane(d: &rustmpeg_util::PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_count(d: &rustmpeg_util::PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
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

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

fn copy_plane(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, row: usize, h: usize) {
    for y in 0..h {
        let so = y * sls;
        let do_ = y * dls;
        let n = row
            .min(src.len().saturating_sub(so))
            .min(dst.len().saturating_sub(do_));
        if n == 0 {
            break;
        }
        dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
    }
}

/// One row copy with explicit source/destination offsets.
fn copy_row(dst: &mut [u8], do_: usize, src: &[u8], so: usize, n: usize) {
    let n = n
        .min(src.len().saturating_sub(so))
        .min(dst.len().saturating_sub(do_));
    if n > 0 {
        dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
    }
}

/// `ff_fill_rgba_map` for RGB formats (component -> byte/plane index).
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
    Ok(map)
}

// ========================================================= extractplanes
//
// `vf_extractplanes.c`: split the planes of one input frame into one gray8
// output per requested plane. `alphaextract` is the same context with a
// single alpha output.

const PLANE_R: i64 = 0x01;
const PLANE_G: i64 = 0x02;
const PLANE_B: i64 = 0x04;
const PLANE_A: i64 = 0x08;
const PLANE_Y: i64 = 0x10;
const PLANE_U: i64 = 0x20;
const PLANE_V: i64 = 0x40;

const EXTRACT_NAMES: &[(&str, i64)] = &[
    ("y", PLANE_Y),
    ("u", PLANE_U),
    ("v", PLANE_V),
    ("r", PLANE_R),
    ("g", PLANE_G),
    ("b", PLANE_B),
    ("a", PLANE_A),
];

/// 8-bit members of `vf_extractplanes.c`'s input list (`EIGHTBIT_FORMATS`).
pub const EXTRACTPLANES_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv440p", "yuv420p", "yuva420p", "yuv422p", "yuva422p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuv444p", "yuva444p", "gray", "ya8", "rgb24",
    "bgr24", "rgba", "bgra", "argb", "abgr", "rgb0", "bgr0", "0rgb", "0bgr", "gbrp", "gbrap",
];

/// `vf_extractplanes.c` (`extractplanes`) and its `alphaextract` variant.
pub struct ExtractPlanesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `planes` flags (default `y`).
    pub requested_planes: i64,
    /// Output -> input plane index (`map[]`).
    map: [usize; 4],
    linesize: [i32; 4],
    is_packed: bool,
    /// Bytes per component (8-bit path: 1).
    depth: i32,
    step: i32,
    /// `alphaextract` variant (single alpha output).
    alpha_only: bool,
    out_w: Vec<i32>,
    out_h: Vec<i32>,
    in_w: i32,
    in_h: i32,
    in_format: i32,
    configured: bool,
}

impl ExtractPlanesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: Vec::new(),
            requested_planes: PLANE_Y,
            map: [0; 4],
            linesize: [0; 4],
            is_packed: false,
            depth: 0,
            step: 0,
            alpha_only: false,
            out_w: Vec::new(),
            out_h: Vec::new(),
            in_w: 0,
            in_h: 0,
            in_format: -1,
            configured: false,
        });
        walk_opts(args, &["planes"], |k, v| {
            match k {
                "planes" => {
                    s.requested_planes = parse_flags(v, EXTRACT_NAMES, 1.0, 0xff as f64)?;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.init_outputs();
        Ok(s)
    }

    /// The `alphaextract` filter (`init_alphaextract`): `requested_planes =
    /// a`, one output whose map entry is the alpha plane.
    pub fn parse_alpha(args: &str) -> Result<Box<Self>, i32> {
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: Vec::new(),
            requested_planes: PLANE_A,
            map: [0; 4],
            linesize: [0; 4],
            is_packed: false,
            depth: 0,
            step: 0,
            alpha_only: true,
            out_w: Vec::new(),
            out_h: Vec::new(),
            in_w: 0,
            in_h: 0,
            in_format: -1,
            configured: false,
        });
        s.map[0] = 3;
        s.out_pads.push(FilterPad::new("default", MEDIA_VIDEO));
        s.out_w.push(0);
        s.out_h.push(0);
        Ok(s)
    }

    /// `init`: one output pad `out%d` per set bit of
    /// `(requested & 0xf) | (requested >> 4)`.
    fn init_outputs(&mut self) {
        let planes = (self.requested_planes & 0xf) | (self.requested_planes >> 4);
        for i in 0..4 {
            if planes & (1 << i) == 0 {
                continue;
            }
            let n = self.out_pads.len();
            self.map[n] = i as usize;
            self.out_pads
                .push(FilterPad::new(&format!("out{n}"), MEDIA_VIDEO));
            self.out_w.push(0);
            self.out_h.push(0);
        }
    }

    /// Number of outputs created by `init`.
    #[must_use]
    pub fn nb_outputs(&self) -> usize {
        self.out_pads.len()
    }

    /// Input plane index feeding output `o` after `config_input`'s RGB
    /// remap.
    #[must_use]
    pub fn plane_of_output(&self, o: usize) -> usize {
        self.map[o]
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, EXTRACTPLANES_FORMATS8) {
            return Err(EINVAL);
        }
        // Only the 8-bit template instantiation is ported.
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        let plane_avail = (if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            PLANE_R | PLANE_G | PLANE_B
        } else {
            PLANE_Y
                | if desc.nb_components > 2 {
                    PLANE_U | PLANE_V
                } else {
                    0
                }
        }) | if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            PLANE_A
        } else {
            0
        };
        if self.requested_planes & !plane_avail != 0 {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.depth = desc.comp[0].depth >> 3;
        self.step = av_get_padded_bits_per_pixel(in_link.format) >> 3;
        self.is_packed = desc.flags & AV_PIX_FMT_FLAG_PLANAR == 0 && desc.nb_components > 1;
        if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            let rgba_map = fill_rgba_map(&desc)?;
            for i in 0..4 {
                self.map[i] = rgba_map[self.map[i]] as usize;
            }
        }
        self.in_w = in_link.w;
        self.in_h = in_link.h;
        self.in_format = in_link.format;
        // `config_output` for every output.
        for o in 0..self.out_pads.len() {
            let idx = self.map[o];
            if idx == 1 || idx == 2 {
                self.out_w[o] = ceil_rshift(in_link.w, desc.log2_chroma_w);
                self.out_h[o] = ceil_rshift(in_link.h, desc.log2_chroma_h);
            } else {
                self.out_w[o] = in_link.w;
                self.out_h[o] = in_link.h;
            }
        }
        self.configured = true;
        Ok(())
    }

    /// Output geometry of pad `o` (after `configure_input`).
    #[must_use]
    pub fn output_size(&self, o: usize) -> (i32, i32) {
        (self.out_w[o], self.out_h[o])
    }

    /// `extract_from_packed` (8-bit case): gather component `comp` of every
    /// packed pixel.
    fn extract_from_packed(
        dst: &mut [u8],
        dst_linesize: usize,
        src: &[u8],
        src_linesize: usize,
        width: usize,
        height: usize,
        step: usize,
        comp: usize,
    ) {
        for y in 0..height {
            let so = y * src_linesize;
            let do_ = y * dst_linesize;
            for x in 0..width {
                // The C can read one byte past a packed pixel (ya8 with
                // planes=a maps to component 3 of a 2-byte pixel). Beyond the
                // plane FFmpeg's buffers are zero-padded; return 0 there.
                dst[do_ + x] = src.get(so + x * step + comp).copied().unwrap_or(0);
            }
        }
    }

    /// `extract_plane`: one gray8 frame per output pad.
    pub fn filter_all(&mut self, frame: &AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut outs = Vec::with_capacity(self.out_pads.len());
        for o in 0..self.out_pads.len() {
            let idx = self.map[o];
            let (w, h) = (self.out_w[o], self.out_h[o]);
            let mut out = alloc_video_frame(AV_PIX_FMT_GRAY8, w, h)?;
            av_frame_copy_props(&mut out, frame);
            if idx == 3 {
                out.color_range = AVCOL_RANGE_JPEG;
            }
            let dls = out.linesize[0].max(0) as usize;
            if self.is_packed {
                Self::extract_from_packed(
                    out.plane_mut(0),
                    dls,
                    frame.plane(0),
                    frame.linesize[0].max(0) as usize,
                    w.max(0) as usize,
                    h.max(0) as usize,
                    self.step.max(1) as usize,
                    idx,
                );
            } else {
                copy_plane(
                    out.plane_mut(0),
                    dls,
                    frame.plane(idx),
                    frame.linesize[idx].max(0) as usize,
                    self.linesize[idx].max(0) as usize,
                    h.max(0) as usize,
                );
            }
            outs.push(out);
        }
        Ok(outs)
    }
}

impl FilterInstance for ExtractPlanesFilter {
    fn name(&self) -> &str {
        if self.alpha_only {
            "alphaextract"
        } else {
            "extractplanes"
        }
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_PIX_FMT_GRAY8]
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    /// The graph path is single-output: only the first extracted plane is
    /// returned. Use [`StreamFilter::push_frame`] for every output.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = self.filter_all(&frame)?;
        if outs.is_empty() {
            return Err(EAGAIN);
        }
        Ok(outs.remove(0))
    }
}

impl StreamFilter for ExtractPlanesFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.filter_all(&frame)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================ blackdetect
//
// `vf_blackdetect.c` + the C reference `count_pixels8_c` from
// `vf_blackdetect.h`: metadata-only detection of (almost) black frame
// intervals. The frame is forwarded untouched.

/// 8-bit members of `yuv_formats[]` in `vf_blackdetect.c`.
pub const BLACKDETECT_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "nv12", "nv21",
    "yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p", "yuva420p", "yuva422p", "yuva444p",
];

/// 8-bit members of `yuva_formats[]` (the `alpha=1` format list).
pub const BLACKDETECT_ALPHA_FORMATS8: &[&str] = &["yuva420p", "yuva422p", "yuva444p"];

/// `AVCOL_RANGE_JPEG`-listed formats (`yuvj_formats[]`).
const YUVJ_FORMATS: &[&str] = &["yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p"];

/// One detected black interval (start/end in input time-base ticks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlackEvent {
    pub start: i64,
    pub end: i64,
}

impl BlackEvent {
    #[must_use]
    pub fn duration(&self) -> i64 {
        self.end.wrapping_sub(self.start)
    }

    /// The exact upstream INFO log line
    /// (`black_start:%s black_end:%s black_duration:%s`).
    #[must_use]
    pub fn log_line(&self, tb: AVRational) -> String {
        format!(
            "black_start:{} black_end:{} black_duration:{}",
            ts_time_string(self.start, tb),
            ts_time_string(self.end, tb),
            ts_time_string(self.duration(), tb)
        )
    }
}

/// `av_ts_make_time_string2` (libavutil/timestamp.c), including the
/// upstream trailing-trim quirk (`buf[0]` instead of `buf[last]`) and the
/// 32-byte `snprintf` cap.
#[must_use]
pub fn ts_time_string(ts: i64, tb: AVRational) -> String {
    if ts == rustmpeg_util::AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = av_q2d(tb) * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        (-log + 5.0) as i32
    } else {
        6
    };
    let mut buf: Vec<u8> = format!("{:.*}", precision.max(0) as usize, val).into_bytes();
    buf.truncate(31);
    let mut last = buf.len().saturating_sub(1);
    while last > 0 && buf[last] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last] != b'f' && (buf[last] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    String::from_utf8_lossy(&buf[..=last]).into_owned()
}

/// `av_q2d`: rational to double.
#[must_use]
pub fn av_q2d(a: AVRational) -> f64 {
    a.num as f64 / a.den as f64
}

/// `vf_blackdetect.c` - detect black intervals (metadata-only).
pub struct BlackDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `d` / `black_min_duration` (default 2).
    pub black_min_duration_time: f64,
    /// `pic_th` / `picture_black_ratio_th` (default .98).
    pub picture_black_ratio_th: f64,
    /// `pix_th` / `pixel_black_th` (default .10).
    pub pixel_black_th: f64,
    /// `alpha` (default 0).
    pub alpha: bool,
    time_base: AVRational,
    black_min_duration: i64,
    black_start: i64,
    black_end: i64,
    last_picref_pts: i64,
    black_started: bool,
    nb_black_pixels: u32,
    depth: i32,
    /// Logged black intervals, in order.
    pub events: Vec<BlackEvent>,
    /// Per-frame `picture_black_ratio` values (DEBUG log).
    pub ratios: Vec<f64>,
    /// Input frames seen so far (`inl->frame_count_out`).
    pub frame_count: i64,
    configured: bool,
}

impl BlackDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            black_min_duration_time: 2.0,
            picture_black_ratio_th: 0.98,
            pixel_black_th: 0.10,
            alpha: false,
            time_base: AVRational::new(0, 1),
            black_min_duration: 0,
            black_start: 0,
            black_end: 0,
            last_picref_pts: 0,
            black_started: false,
            nb_black_pixels: 0,
            depth: 0,
            events: Vec::new(),
            ratios: Vec::new(),
            frame_count: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["d", "picture_black_ratio_th", "pixel_black_th", "alpha"],
            |k, v| {
                match k {
                    "d" | "black_min_duration" => {
                        s.black_min_duration_time = parse_double_opt(v, 0.0, f64::MAX)?;
                    }
                    "picture_black_ratio_th" | "pic_th" => {
                        s.picture_black_ratio_th = parse_double_opt(v, 0.0, 1.0)?;
                    }
                    "pixel_black_th" | "pix_th" => {
                        s.pixel_black_th = parse_double_opt(v, 0.0, 1.0)?;
                    }
                    "alpha" => s.alpha = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        let list = if self.alpha {
            BLACKDETECT_ALPHA_FORMATS8
        } else {
            BLACKDETECT_FORMATS8
        };
        if !named_in(&desc, list) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.depth = desc.comp[0].depth;
        self.time_base = in_link.time_base;
        // int64_t assignment truncates toward zero.
        self.black_min_duration = (self.black_min_duration_time / av_q2d(self.time_base)) as i64;
        self.black_started = false;
        self.nb_black_pixels = 0;
        self.configured = true;
        Ok(())
    }

    /// `check_black_end`: log an interval at least `black_min_duration` long.
    fn check_black_end(&mut self) {
        if self.black_end.wrapping_sub(self.black_start) >= self.black_min_duration {
            self.events.push(BlackEvent {
                start: self.black_start,
                end: self.black_end,
            });
        }
    }

    /// `count_pixels8_c` over one plane.
    fn count_pixels8(
        src: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        threshold: u32,
    ) -> u32 {
        let mut counter: u32 = 0;
        for y in 0..height {
            let row = y * stride;
            for x in 0..width {
                if row + x < src.len() && u32::from(src[row + x]) <= threshold {
                    counter = counter.wrapping_add(1);
                }
            }
        }
        counter
    }

    /// The effective per-pixel threshold (`pixel_black_th_i`).
    #[must_use]
    pub fn pixel_black_th_i(&self, frame: &AVFrame) -> u32 {
        let max = (1i32 << self.depth) - 1;
        let factor = 1i32 << (self.depth - 8);
        let full = frame.color_range == AVCOL_RANGE_JPEG
            || av_pix_fmt_desc_get(frame.format).is_some_and(|d| YUVJ_FORMATS.contains(&d.name))
            || self.alpha;
        if full {
            (self.pixel_black_th * f64::from(max)) as u32
        } else {
            (f64::from(16 * factor) + self.pixel_black_th * f64::from(235 - 16) * f64::from(factor))
                as u32
        }
    }
}

impl FilterInstance for BlackDetectFilter {
    fn name(&self) -> &str {
        "blackdetect"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    /// `filter_frame`: count black pixels, update the interval state and
    /// forward the frame unchanged.
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let plane = if self.alpha { 3 } else { 0 };
        let threshold = self.pixel_black_th_i(&frame);
        let count = Self::count_pixels8(
            frame.plane(plane),
            frame.linesize[plane].max(0) as usize,
            frame.width.max(0) as usize,
            frame.height.max(0) as usize,
            threshold,
        );
        self.nb_black_pixels = self.nb_black_pixels.wrapping_add(count);
        let ratio =
            f64::from(self.nb_black_pixels) / (f64::from(frame.width) * f64::from(frame.height));
        self.ratios.push(ratio);
        if ratio >= self.picture_black_ratio_th {
            if !self.black_started {
                self.black_started = true;
                self.black_start = frame.pts;
                let v = ts_time_string(self.black_start, self.time_base);
                av_dict_set(&mut frame.metadata, Some("lavfi.black_start"), Some(&v), 0);
            }
        } else if self.black_started {
            self.black_started = false;
            self.black_end = frame.pts;
            self.check_black_end();
            let v = ts_time_string(self.black_end, self.time_base);
            av_dict_set(&mut frame.metadata, Some("lavfi.black_end"), Some(&v), 0);
        }
        self.last_picref_pts = frame.pts;
        self.nb_black_pixels = 0;
        self.frame_count += 1;
        Ok(frame)
    }
}

impl StreamFilter for BlackDetectFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    /// `uninit`: close a still-open interval at the last frame's pts.
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.black_started {
            self.black_started = false;
            self.black_end = self.last_picref_pts;
            self.check_black_end();
        }
        Ok(Vec::new())
    }
}

// ============================================================== kerndeint
//
// `vf_kerndeint.c`: kernel deinterlacer (MPlayer lineage). The C keeps the
// previous input frame in `tmp_data` with `av_image_alloc(..., 16)`
// aligned linesizes; the port reproduces that alignment.

/// `pix_fmts[]` of `vf_kerndeint.c` (all 8-bit).
pub const KERNDEINT_FORMATS8: &[&str] = &[
    "yuv420p", "yuyv422", "argb", "0rgb", "abgr", "0bgr", "rgba", "rgb0", "bgra", "bgr0",
];

/// `vf_kerndeint.c` - apply kernel deinterlacing.
pub struct KerndeintFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `thresh` (0..255, default 10).
    pub thresh: i32,
    /// `map` (default 0).
    pub map: bool,
    /// `order` (default 0).
    pub order: bool,
    /// `sharp` (default 0).
    pub sharp: bool,
    /// `twoway` (default 0).
    pub twoway: bool,
    frame: i32,
    vsub: i32,
    is_packed_rgb: bool,
    tmp_data: [Vec<u8>; 4],
    tmp_linesize: [i32; 4],
    tmp_bwidth: [i32; 4],
    nb_planes: usize,
    configured: bool,
}

impl KerndeintFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            thresh: 10,
            map: false,
            order: false,
            sharp: false,
            twoway: false,
            frame: 0,
            vsub: 0,
            is_packed_rgb: false,
            tmp_data: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            tmp_linesize: [0; 4],
            tmp_bwidth: [0; 4],
            nb_planes: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["thresh", "map", "order", "sharp", "twoway"],
            |k, v| {
                match k {
                    "thresh" => s.thresh = parse_int_opt(v, 0.0, 255.0)? as i32,
                    "map" => s.map = parse_bool_opt(v)?,
                    "order" => s.order = parse_bool_opt(v)?,
                    "sharp" => s.sharp = parse_bool_opt(v)?,
                    "twoway" => s.twoway = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_props`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, KERNDEINT_FORMATS8) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        self.is_packed_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
        self.vsub = desc.log2_chroma_h;
        if ceil_rshift(in_link.h, self.vsub) < 4 {
            return Err(EINVAL);
        }
        // av_image_alloc(..., align = 16): width aligned before linesizes.
        let aligned_w = (in_link.w + 15) & !15;
        self.tmp_linesize =
            av_image_fill_linesizes(in_link.format, aligned_w).map_err(|_| EINVAL)?;
        self.tmp_bwidth = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        for p in 0..self.nb_planes {
            let ph = if p == 1 || p == 2 {
                ceil_rshift(in_link.h, self.vsub)
            } else {
                in_link.h
            };
            let size = self.tmp_linesize[p].max(0) as usize * ph.max(0) as usize;
            self.tmp_data[p] = vec![0u8; size];
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for KerndeintFilter {
    fn name(&self) -> &str {
        "kerndeint"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let w = frame.width;
        let h_in = frame.height;
        let format = frame.format;
        let mut out = alloc_video_frame(format, w, h_in)?;
        av_frame_copy_props(&mut out, &frame);
        out.flags &= !frame_flag::INTERLACED;

        let n = self.frame;
        self.frame = self.frame.wrapping_add(1);
        let thresh = self.thresh;
        let order = i32::from(self.order);
        let map = self.map;
        let sharp = self.sharp;
        let twoway = self.twoway;
        let is_packed_rgb = self.is_packed_rgb;
        let vsub = self.vsub;

        for plane in 0..4 {
            if !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                break;
            }
            let h = if plane == 0 {
                h_in
            } else {
                ceil_rshift(h_in, vsub)
            } as usize;
            let bwidth = self.tmp_bwidth[plane].max(0) as usize;
            let sls = frame.linesize[plane].max(0) as usize;
            let dls = out.linesize[plane].max(0) as usize;
            let pls = self.tmp_linesize[plane].max(0) as usize;
            if h < 4 || bwidth == 0 {
                continue;
            }

            let src = frame.plane(plane);
            let dst = out.plane_mut(plane);
            let tmp = &mut self.tmp_data[plane];

            // Keep one field: dst rows (1-order), (3-order), ... get the
            // matching source rows.
            let mut sp: usize = (1 - order) as usize * sls;
            let mut dp: usize = (1 - order) as usize * dls;
            let mut y = 0usize;
            while y < h {
                copy_row(dst, dp, src, sp, bwidth);
                sp += 2 * sls;
                dp += 2 * dls;
                y += 2;
            }
            // Copy through the lines that will be missed below.
            copy_row(
                dst,
                order as usize * dls,
                src,
                (1 - order) as usize * sls,
                bwidth,
            );
            copy_row(
                dst,
                (2 + order) as usize * dls,
                src,
                (3 - order) as usize * sls,
                bwidth,
            );
            copy_row(
                dst,
                (h as i32 - 2 + order) as usize * dls,
                src,
                (h as i32 - 1 - order) as usize * sls,
                bwidth,
            );
            copy_row(
                dst,
                (h as i32 - 4 + order) as usize * dls,
                src,
                (h as i32 - 3 - order) as usize * sls,
                bwidth,
            );

            // Previous field (from the temporary buffer) and current field
            // pointers, all stepped by two lines per iteration.
            let mut prvp = (4 + order) as usize * pls;
            let mut prvpp = prvp as isize - pls as isize;
            let mut prvppp = prvp as isize - 2 * pls as isize;
            let mut prvp4p = prvp as isize - 4 * pls as isize;
            let mut prvpn = prvp + pls;
            let mut prvpnn = prvp + 2 * pls;
            let mut prvp4n = prvp + 4 * pls;

            let mut srcp = (4 + order) as usize * sls;
            let mut srcpp = srcp as isize - sls as isize;
            let mut srcppp = srcp as isize - 2 * sls as isize;
            let mut srcp3p = srcp as isize - 3 * sls as isize;
            let mut srcp4p = srcp as isize - 4 * sls as isize;
            let mut srcpn = srcp + sls;
            let mut srcpnn = srcp + 2 * sls;
            let mut srcp3n = srcp + 3 * sls;
            let mut srcp4n = srcp + 4 * sls;

            let mut dstp = (4 + order) as usize * dls;

            let y_start = 5 - (1 - order);
            let y_end = h as i32 - 5 - (1 - order);
            let mut y = y_start;
            while y <= y_end {
                let mut x = 0usize;
                while x < bwidth {
                    let s = |base: isize| src[(base + x as isize) as usize];
                    let t = |base: isize| tmp[(base + x as isize) as usize];
                    let cond = thresh == 0
                        || n == 0
                        || (i32::from(t(prvp as isize)) - i32::from(s(srcp as isize))).abs()
                            > thresh
                        || (i32::from(t(prvpp)) - i32::from(s(srcpp))).abs() > thresh
                        || (i32::from(t(prvpn as isize)) - i32::from(s(srcpn as isize))).abs()
                            > thresh;
                    let xx = dstp + x;
                    if cond {
                        if map {
                            let g = x & !3;
                            if is_packed_rgb {
                                let base = dstp + g;
                                for k in 0..4 {
                                    if base + k < dst.len() {
                                        dst[base + k] = 0xff;
                                    }
                                }
                                x = g + 3;
                            } else if format == AV_PIX_FMT_YUYV422 {
                                let base = dstp + g;
                                let bytes = 0xeb80eb80u32.to_be_bytes();
                                for k in 0..4 {
                                    if base + k < dst.len() {
                                        dst[base + k] = bytes[k];
                                    }
                                }
                                x = g + 3;
                            } else {
                                dst[xx] = if plane == 0 { 235 } else { 128 };
                            }
                        } else {
                            let (hi, lo) = if is_packed_rgb {
                                (255, 0)
                            } else if format == AV_PIX_FMT_YUYV422 {
                                (if x & 1 != 0 { 240 } else { 235 }, 16)
                            } else {
                                (if plane == 0 { 235 } else { 240 }, 16)
                            };
                            if sharp {
                                let valf = if twoway {
                                    0.526
                                        * f64::from(
                                            i32::from(s(srcpp)) + i32::from(s(srcpn as isize)),
                                        )
                                        + 0.170
                                            * f64::from(
                                                i32::from(s(srcp as isize))
                                                    + i32::from(t(prvp as isize)),
                                            )
                                        - 0.116
                                            * f64::from(
                                                i32::from(s(srcppp))
                                                    + i32::from(s(srcpnn as isize))
                                                    + i32::from(t(prvppp))
                                                    + i32::from(t(prvpnn as isize)),
                                            )
                                        - 0.026
                                            * f64::from(
                                                i32::from(s(srcp3p))
                                                    + i32::from(s(srcp3n as isize)),
                                            )
                                        + 0.031
                                            * f64::from(
                                                i32::from(s(srcp4p))
                                                    + i32::from(s(srcp4n as isize))
                                                    + i32::from(t(prvp4p))
                                                    + i32::from(t(prvp4n as isize)),
                                            )
                                } else {
                                    // Upstream quirk: prvp4p is used twice.
                                    0.526
                                        * f64::from(
                                            i32::from(s(srcpp)) + i32::from(s(srcpn as isize)),
                                        )
                                        + 0.170 * f64::from(i32::from(t(prvp as isize)))
                                        - 0.116
                                            * f64::from(
                                                i32::from(t(prvppp))
                                                    + i32::from(t(prvpnn as isize)),
                                            )
                                        - 0.026
                                            * f64::from(
                                                i32::from(s(srcp3p))
                                                    + i32::from(s(srcp3n as isize)),
                                            )
                                        + 0.031
                                            * f64::from(i32::from(t(prvp4p)) + i32::from(t(prvp4p)))
                                };
                                dst[xx] = av_clip(valf as i32, lo, hi) as u8;
                            } else {
                                let val = if twoway {
                                    (8 * (i32::from(s(srcpp)) + i32::from(s(srcpn as isize)))
                                        + 2 * (i32::from(s(srcp as isize))
                                            + i32::from(t(prvp as isize)))
                                        - i32::from(s(srcppp))
                                        - i32::from(s(srcpnn as isize))
                                        - i32::from(t(prvppp))
                                        - i32::from(t(prvpnn as isize)))
                                        >> 4
                                } else {
                                    (8 * (i32::from(s(srcpp)) + i32::from(s(srcpn as isize)))
                                        + 2 * i32::from(t(prvp as isize))
                                        - i32::from(t(prvppp))
                                        - i32::from(t(prvpnn as isize)))
                                        >> 4
                                };
                                dst[xx] = av_clip(val, lo, hi) as u8;
                            }
                        }
                    } else {
                        dst[xx] = s(srcp as isize);
                    }
                    x += 1;
                }
                prvp += 2 * pls;
                prvpp += 2 * pls as isize;
                prvppp += 2 * pls as isize;
                prvpn += 2 * pls;
                prvpnn += 2 * pls;
                prvp4p += 2 * pls as isize;
                prvp4n += 2 * pls;
                srcp += 2 * sls;
                srcpp += 2 * sls as isize;
                srcppp += 2 * sls as isize;
                srcp3p += 2 * sls as isize;
                srcp4p += 2 * sls as isize;
                srcpn += 2 * sls;
                srcpnn += 2 * sls;
                srcp3n += 2 * sls;
                srcp4n += 2 * sls;
                dstp += 2 * dls;
                y += 2;
            }

            // Remember this input frame for the next one.
            copy_plane(tmp, pls, src, sls, bwidth, h);
        }
        Ok(out)
    }
}

// ================================================================= delogo
//
// `vf_delogo.c`: interpolate a rectangular logo region from its border.

/// `var_names[]` of `vf_delogo.c`.
const DELOGO_VAR_NAMES: &[&str] = &["x", "y", "w", "h", "n", "t"];

/// `pix_fmts[]` of `vf_delogo.c` (all 8-bit).
pub const DELOGO_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuva420p", "gray",
];

/// `vf_delogo.c` - remove a logo from the input.
pub struct DelogoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `x` expression (default `-1`: unset).
    pub x_expr: String,
    /// `y` expression (default `-1`: unset).
    pub y_expr: String,
    /// `w` expression (default `-1`: unset).
    pub w_expr: String,
    /// `h` expression (default `-1`: unset).
    pub h_expr: String,
    /// `show` (default 0).
    pub show: bool,
    x_pexpr: Option<AVExpr>,
    y_pexpr: Option<AVExpr>,
    w_pexpr: Option<AVExpr>,
    h_pexpr: Option<AVExpr>,
    var_values: [f64; 6],
    /// Current (per-frame evaluated, then band-expanded) rectangle.
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    band: i32,
    in_w: i32,
    in_h: i32,
    in_tb: AVRational,
    /// Input frames seen so far (`inl->frame_count_out`, the `n` variable).
    pub frame_count: i64,
    configured: bool,
}

impl DelogoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            x_expr: "-1".to_string(),
            y_expr: "-1".to_string(),
            w_expr: "-1".to_string(),
            h_expr: "-1".to_string(),
            show: false,
            x_pexpr: None,
            y_pexpr: None,
            w_pexpr: None,
            h_pexpr: None,
            var_values: [0.0; 6],
            x: -1,
            y: -1,
            w: -1,
            h: -1,
            band: 1,
            in_w: 0,
            in_h: 0,
            in_tb: AVRational::new(0, 1),
            frame_count: 0,
            configured: false,
        });
        walk_opts(args, &["x", "y", "w", "h", "show"], |k, v| {
            match k {
                "x" => s.x_expr = strip_quotes(v),
                "y" => s.y_expr = strip_quotes(v),
                "w" => s.w_expr = strip_quotes(v),
                "h" => s.h_expr = strip_quotes(v),
                "show" => s.show = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.init()?;
        Ok(s)
    }

    fn eval_expr(e: &mut AVExpr, values: &[f64]) -> f64 {
        let mut opaque = ();
        av_expr_eval(e, values, &mut opaque)
    }

    /// `init`: parse the four expressions, evaluate them with zeroed
    /// variables and reject the `-1` "unset" default.
    fn init(&mut self) -> Result<(), i32> {
        self.x_pexpr = Some(av_expr_parse(
            &self.x_expr,
            DELOGO_VAR_NAMES,
            &[],
            &[],
            &[],
            &[],
        )?);
        self.y_pexpr = Some(av_expr_parse(
            &self.y_expr,
            DELOGO_VAR_NAMES,
            &[],
            &[],
            &[],
            &[],
        )?);
        self.w_pexpr = Some(av_expr_parse(
            &self.w_expr,
            DELOGO_VAR_NAMES,
            &[],
            &[],
            &[],
            &[],
        )?);
        self.h_pexpr = Some(av_expr_parse(
            &self.h_expr,
            DELOGO_VAR_NAMES,
            &[],
            &[],
            &[],
            &[],
        )?);
        let vals = self.var_values;
        self.x = Self::eval_expr(self.x_pexpr.as_mut().unwrap(), &vals) as i32;
        self.y = Self::eval_expr(self.y_pexpr.as_mut().unwrap(), &vals) as i32;
        self.w = Self::eval_expr(self.w_pexpr.as_mut().unwrap(), &vals) as i32;
        self.h = Self::eval_expr(self.h_pexpr.as_mut().unwrap(), &vals) as i32;
        if self.x == -1 || self.y == -1 || self.w == -1 || self.h == -1 {
            return Err(EINVAL);
        }
        self.band = 1;
        self.w += self.band * 2;
        self.h += self.band * 2;
        self.x -= self.band;
        self.y -= self.band;
        Ok(())
    }

    /// `config_input`: the logo area must fit in the frame.
    pub fn check_input(&self) -> Result<(), i32> {
        if self.x + (self.band - 1) < 0
            || self.x + self.w - (self.band * 2 - 2) > self.in_w
            || self.y + (self.band - 1) < 0
            || self.y + self.h - (self.band * 2 - 2) > self.in_h
        {
            return Err(EINVAL);
        }
        Ok(())
    }

    /// `config_input` (format list + area check).
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, DELOGO_FORMATS8) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.in_w = in_link.w;
        self.in_h = in_link.h;
        self.in_tb = in_link.time_base;
        self.check_input()?;
        self.configured = true;
        Ok(())
    }

    /// `apply_delogo`. `dst` is the destination plane (initialized to a copy
    /// of the source when `direct`); `src` is the untouched input plane.
    /// Reads go to `dst` when `direct` (the C aliases both pointers) and to
    /// `src` otherwise.
    #[allow(clippy::too_many_arguments)]
    fn apply_delogo(
        dst: &mut [u8],
        dst_linesize: usize,
        src: &[u8],
        src_linesize: usize,
        direct: bool,
        w: i32,
        h: i32,
        sar: AVRational,
        logo_x: i32,
        logo_y: i32,
        logo_w: i32,
        logo_h: i32,
        band: u32,
        show: bool,
    ) {
        // Reads see the in-place buffer in direct mode, the source otherwise.
        #[inline]
        fn dget(dst: &[u8], src: &[u8], direct: bool, i: usize) -> u8 {
            if direct { dst[i] } else { src[i] }
        }

        let xclipl = (-logo_x).max(0);
        let xclipr = (logo_x + logo_w - w).max(0);
        let yclipt = (-logo_y).max(0);
        let yclipb = (logo_y + logo_h - h).max(0);

        let logo_x1 = logo_x + xclipl;
        let logo_x2 = logo_x + logo_w - xclipr - 1;
        let logo_y1 = logo_y + yclipt;
        let logo_y2 = logo_y + logo_h - yclipb - 1;

        if !direct {
            copy_plane(
                dst,
                dst_linesize,
                src,
                src_linesize,
                w.max(0) as usize,
                h.max(0) as usize,
            );
        }
        let mut dst_row = (logo_y1 + 1) as usize * dst_linesize;
        for y in logo_y1 + 1..logo_y2 {
            let tl_row = logo_y1 as usize * src_linesize + logo_x1 as usize;
            let bl_row = logo_y2 as usize * src_linesize + logo_x1 as usize;
            let ly_row = y as usize * src_linesize + logo_x1 as usize;
            let ry_row = y as usize * src_linesize + logo_x2 as usize;
            let left_sample = u32::from(dget(dst, src, direct, ly_row))
                + u32::from(dget(dst, src, direct, ly_row - src_linesize))
                + u32::from(dget(dst, src, direct, ly_row + src_linesize));
            let right_sample = u32::from(dget(dst, src, direct, ry_row))
                + u32::from(dget(dst, src, direct, ry_row - src_linesize))
                + u32::from(dget(dst, src, direct, ry_row + src_linesize));
            for x in logo_x1 + 1..logo_x2 {
                let xdst = dst_row + x as usize;
                if show
                    && (y == logo_y1 + 1
                        || y == logo_y2 - 1
                        || x == logo_x1 + 1
                        || x == logo_x2 - 1)
                {
                    dst[xdst] = 0;
                    continue;
                }
                let xoff = (x - logo_x1) as usize;
                let wl = (logo_x2 - x) as u64
                    * (y - logo_y1) as u64
                    * (logo_y2 - y) as u64
                    * sar.den as u64;
                let wr = (x - logo_x1) as u64
                    * (y - logo_y1) as u64
                    * (logo_y2 - y) as u64
                    * sar.den as u64;
                let wt = (x - logo_x1) as u64
                    * (logo_x2 - x) as u64
                    * (logo_y2 - y) as u64
                    * sar.num as u64;
                let wb = (x - logo_x1) as u64
                    * (logo_x2 - x) as u64
                    * (y - logo_y1) as u64
                    * sar.num as u64;
                let tl = u32::from(dget(dst, src, direct, tl_row + xoff))
                    + u32::from(dget(dst, src, direct, tl_row + xoff - 1))
                    + u32::from(dget(dst, src, direct, tl_row + xoff + 1));
                let bl = u32::from(dget(dst, src, direct, bl_row + xoff))
                    + u32::from(dget(dst, src, direct, bl_row + xoff - 1))
                    + u32::from(dget(dst, src, direct, bl_row + xoff + 1));
                let interp = (u64::from(left_sample))
                    .wrapping_mul(wl)
                    .wrapping_add((u64::from(right_sample)).wrapping_mul(wr))
                    .wrapping_add((u64::from(tl)).wrapping_mul(wt))
                    .wrapping_add((u64::from(bl)).wrapping_mul(wb));
                let weight = wl
                    .wrapping_add(wr)
                    .wrapping_add(wt)
                    .wrapping_add(wb)
                    .wrapping_mul(3);
                let interp = interp.wrapping_add(weight >> 1) / weight;

                if y >= logo_y + band as i32
                    && y < logo_y + logo_h - band as i32
                    && x >= logo_x + band as i32
                    && x < logo_x + logo_w - band as i32
                {
                    dst[xdst] = interp as u8;
                } else {
                    let mut dist: u32 = 0;
                    if x < logo_x + band as i32 {
                        dist = dist.max((logo_x - x + band as i32) as u32);
                    } else if x >= logo_x + logo_w - band as i32 {
                        dist = dist.max((x - (logo_x + logo_w - 1 - band as i32)) as u32);
                    }
                    if y < logo_y + band as i32 {
                        dist = dist.max((logo_y - y + band as i32) as u32);
                    } else if y >= logo_y + logo_h - band as i32 {
                        dist = dist.max((y - (logo_y + logo_h - 1 - band as i32)) as u32);
                    }
                    let xsrc = dget(dst, src, direct, y as usize * src_linesize + x as usize);
                    let a = u64::from(u32::from(xsrc).wrapping_mul(dist));
                    // C unsigned arithmetic: band - dist wraps.
                    let b = interp.wrapping_mul(u64::from(band.wrapping_sub(dist)));
                    dst[xdst] = (a.wrapping_add(b) / u64::from(band)) as u8;
                }
            }
            dst_row += dst_linesize;
        }
    }
}

impl FilterInstance for DelogoFilter {
    fn name(&self) -> &str {
        "delogo"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // Per-frame expression evaluation (`n` = input frame count, `t` in
        // seconds from pts).
        self.var_values[4] = self.frame_count as f64;
        self.var_values[5] = if frame.pts == rustmpeg_util::AV_NOPTS_VALUE {
            f64::NAN
        } else {
            frame.pts as f64 * av_q2d(self.in_tb)
        };
        let vals = self.var_values;
        let nx = Self::eval_expr(self.x_pexpr.as_mut().unwrap(), &vals) as i32;
        let ny = Self::eval_expr(self.y_pexpr.as_mut().unwrap(), &vals) as i32;
        let nw = Self::eval_expr(self.w_pexpr.as_mut().unwrap(), &vals) as i32;
        let nh = Self::eval_expr(self.h_pexpr.as_mut().unwrap(), &vals) as i32;
        self.x = nx;
        self.y = ny;
        self.w = nw;
        self.h = nh;

        // Auto-set the area inside the frame (warn-and-clamp path).
        if self.x + (self.band - 1) <= 0 {
            self.x = 1 + self.band;
        }
        if self.y + (self.band - 1) <= 0 {
            self.y = 1 + self.band;
        }
        if self.x + self.w - (self.band * 2 - 2) > self.in_w {
            self.w = self.in_w - self.x - (self.band * 2 - 2);
        }
        if self.y + self.h - (self.band * 2 - 2) > self.in_h {
            self.h = self.in_h - self.y - (self.band * 2 - 2);
        }
        self.check_input()?;

        self.w += self.band * 2;
        self.h += self.band * 2;
        self.x -= self.band;
        self.y -= self.band;

        let direct = frame.is_writable();
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(EINVAL)?;
        let nb_planes = desc.nb_components.max(0) as usize;
        let src_linesizes = frame.linesize;
        let srcs: Vec<Vec<u8>> = (0..nb_planes).map(|p| frame.plane(p).to_vec()).collect();

        let mut out = if direct {
            frame
        } else {
            let mut o = alloc_video_frame(frame.format, frame.width, frame.height)?;
            av_frame_copy_props(&mut o, &frame);
            o
        };

        let mut sar = out.sample_aspect_ratio;
        if sar.num == 0 {
            sar.num = 1;
            sar.den = 1;
        }

        let hsub0 = desc.log2_chroma_w;
        let vsub0 = desc.log2_chroma_h;
        for plane in 0..nb_planes {
            let hsub = if plane == 1 || plane == 2 { hsub0 } else { 0 };
            let vsub = if plane == 1 || plane == 2 { vsub0 } else { 0 };
            let pw = ceil_rshift(out.width, hsub);
            let ph = ceil_rshift(out.height, vsub);
            let dls = out.linesize[plane].max(0) as usize;
            let sls = src_linesizes[plane].max(0) as usize;
            let mut work = if direct {
                srcs[plane].clone()
            } else {
                vec![0u8; dls * ph.max(0) as usize]
            };
            Self::apply_delogo(
                &mut work,
                dls,
                &srcs[plane],
                sls,
                direct,
                pw,
                ph,
                sar,
                self.x >> hsub,
                self.y >> vsub,
                // Up and left borders were rounded down; inject the lost
                // bits into width/height to avoid error accumulation.
                ceil_rshift(self.w + (self.x & ((1 << hsub) - 1)), hsub),
                ceil_rshift(self.h + (self.y & ((1 << vsub) - 1)), vsub),
                (self.band >> hsub.min(vsub)) as u32,
                self.show,
            );
            let dst = out.plane_mut(plane);
            for row in 0..ph.max(0) as usize {
                let d = row * dls;
                let n = dls
                    .min(dst.len().saturating_sub(d))
                    .min(work.len().saturating_sub(d));
                if n == 0 {
                    break;
                }
                dst[d..d + n].copy_from_slice(&work[d..d + n]);
            }
        }
        self.frame_count += 1;
        Ok(out)
    }
}

impl StreamFilter for DelogoFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =========================================================== tiltandshift
//
// `vf_tiltandshift.c`: simple time/space inverter. Whole frames are queued
// in a FIFO and one column per output frame is taken from successive
// queued frames (or held).

/// `pix_fmts[]` of `vf_tiltandshift.c` (all 8-bit planar).
pub const TILTANDSHIFT_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuv410p", "yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p",
];

pub const TILT_NONE: i32 = 0;
pub const TILT_FRAME: i32 = 1;
pub const TILT_BLACK: i32 = 2;

/// `yuvj_formats` for the black padding value.
const TILT_YUVJ: &[&str] = &["yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p"];

/// `vf_tiltandshift.c` - generate a tilt-and-shift'd video.
pub struct TiltandshiftFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `tilt` (0..1, default 1).
    pub tilt: i32,
    /// `start` action (0 = none, 1 = frame, 2 = black).
    pub start: i32,
    /// `end` action (0 = none, 1 = frame, 2 = black).
    pub end: i32,
    /// `hold` columns at the start.
    pub hold: i32,
    /// `pad` columns at the end.
    pub pad: i32,
    /// Input link color range (not part of [`Link`]; affects the black
    /// padding value for YUVJ/JPEG input).
    pub color_range: i32,
    eof_recv: bool,
    fifo: std::collections::VecDeque<AVFrame>,
    prev: Option<AVFrame>,
    black_buffers: [Vec<u8>; 4],
    black_linesizes: [i32; 4],
    desc: Option<&'static rustmpeg_util::PixDesc>,
    nb_planes: usize,
    w: i32,
    h: i32,
    format: i32,
    configured: bool,
}

impl TiltandshiftFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("in", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("out", MEDIA_VIDEO)],
            tilt: 1,
            start: TILT_NONE,
            end: TILT_NONE,
            hold: 0,
            pad: 0,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            eof_recv: false,
            fifo: std::collections::VecDeque::new(),
            prev: None,
            black_buffers: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            black_linesizes: [0; 4],
            desc: None,
            nb_planes: 0,
            w: 0,
            h: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["tilt", "start", "end", "hold", "pad"], |k, v| {
            match k {
                "tilt" => s.tilt = parse_int_opt(v, 0.0, 1.0)? as i32,
                "start" => {
                    s.start =
                        parse_int_named(v, &[("none", 0), ("frame", 1), ("black", 2)], 0.0, 3.0)?
                            as i32;
                }
                "end" => {
                    s.end =
                        parse_int_named(v, &[("none", 0), ("frame", 1), ("black", 2)], 0.0, 3.0)?
                            as i32;
                }
                "hold" => s.hold = parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32,
                "pad" => s.pad = parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_props`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, TILTANDSHIFT_FORMATS8) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.w = in_link.w;
        self.h = in_link.h;
        self.format = in_link.format;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        if self.start != TILT_NONE && self.hold == 0 {
            self.hold = self.w;
        }
        if self.start == TILT_BLACK || self.end != TILT_FRAME {
            let mut black_data = [0x10u8, 0x80, 0x80, 0x10];
            if TILT_YUVJ.contains(&desc.name) || self.color_range == AVCOL_RANGE_JPEG {
                black_data[0] = 0;
                black_data[3] = 0;
            }
            self.black_linesizes =
                av_image_fill_linesizes(in_link.format, 1).map_err(|_| EINVAL)?;
            for i in 0..(desc.nb_components.max(0) as usize).min(4) {
                let rows = if i == 0 {
                    self.h
                } else {
                    ceil_rshift(self.h, desc.log2_chroma_h)
                };
                let n = rows.max(0) as usize * self.black_linesizes[i].max(0) as usize;
                self.black_buffers[i] = vec![black_data[i]; n];
            }
        }
        self.desc = Some(desc);
        self.configured = true;
        Ok(())
    }

    /// `copy_column`: `av_image_copy(..., width = 1, height = h)` with the
    /// column offsets `ncol` (destination) and `tilt ? ncol : 0` (source).
    fn copy_column(
        &self,
        dst: &mut AVFrame,
        src_planes: &[&[u8]],
        src_linesizes: &[i32],
        ncol: i32,
        tilt: i32,
    ) {
        let desc = self.desc.expect("configured");
        for plane in 0..self.nb_planes {
            let doff = if plane == 0 {
                ncol
            } else {
                ncol >> desc.log2_chroma_w
            }
            .max(0) as usize;
            let soff = if tilt == 0 { 0 } else { doff };
            let rows = if plane == 0 {
                self.h
            } else {
                ceil_rshift(self.h, desc.log2_chroma_h)
            }
            .max(0) as usize;
            let dls = dst.linesize[plane].max(0) as usize;
            let sls = src_linesizes[plane].max(0) as usize;
            let s = src_planes[plane];
            let d = dst.plane_mut(plane);
            for r in 0..rows {
                let si = soff + r * sls;
                let di = doff + r * dls;
                if si < s.len() && di < d.len() {
                    d[di] = s[si];
                }
            }
        }
    }

    /// `output_frame`: build one output frame from the head of the FIFO.
    fn output_frame(&mut self) -> Result<AVFrame, i32> {
        let mut dst = alloc_video_frame(self.format, self.w, self.h)?;
        let mut ncol: i32 = 0;
        if self.start == TILT_BLACK {
            let black0 = std::mem::take(&mut self.black_buffers[0]);
            let black1 = std::mem::take(&mut self.black_buffers[1]);
            let black2 = std::mem::take(&mut self.black_buffers[2]);
            let planes = [black0.as_slice(), black1.as_slice(), black2.as_slice()];
            let ls = self.black_linesizes;
            while ncol < self.hold.min(self.w) {
                self.copy_column(&mut dst, &planes, &ls, ncol, 0);
                ncol += 1;
            }
            self.black_buffers[0] = black0;
            self.black_buffers[1] = black1;
            self.black_buffers[2] = black2;
        }
        let nb_buffered = self.fifo.len() as i32;
        let mut in_idx = 0usize;
        while ncol < nb_buffered {
            let src = self.fifo[in_idx].clone_ref();
            let planes = [src.plane(0), src.plane(1), src.plane(2), src.plane(3)];
            let ls = src.linesize;
            self.copy_column(&mut dst, &planes, &ls, ncol, self.tilt);
            self.prev = Some(src);
            if self.hold <= ncol {
                in_idx += 1;
            }
            ncol += 1;
        }
        if self.end == TILT_FRAME {
            let prev = self.prev.clone().ok_or(EINVAL)?;
            let planes = [prev.plane(0), prev.plane(1), prev.plane(2), prev.plane(3)];
            let ls = prev.linesize;
            while ncol < self.w {
                self.copy_column(&mut dst, &planes, &ls, ncol, 1);
                ncol += 1;
            }
        } else {
            let black0 = std::mem::take(&mut self.black_buffers[0]);
            let black1 = std::mem::take(&mut self.black_buffers[1]);
            let black2 = std::mem::take(&mut self.black_buffers[2]);
            let planes = [black0.as_slice(), black1.as_slice(), black2.as_slice()];
            let ls = self.black_linesizes;
            while ncol < self.w {
                self.copy_column(&mut dst, &planes, &ls, ncol, 0);
                ncol += 1;
            }
            self.black_buffers[0] = black0;
            self.black_buffers[1] = black1;
            self.black_buffers[2] = black2;
        }
        let head = self.fifo.pop_front().ok_or(EINVAL)?;
        av_frame_copy_props(&mut dst, &head);
        self.hold -= 1;
        Ok(dst)
    }

    /// Frames buffered in the FIFO.
    #[must_use]
    pub fn buffered(&self) -> usize {
        self.fifo.len()
    }
}

impl FilterInstance for TiltandshiftFilter {
    fn name(&self) -> &str {
        "tiltandshift"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_input(in_link)
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_frame(link, frame)?;
        if out.is_empty() {
            return Err(EAGAIN);
        }
        Ok(out.remove(0))
    }
}

impl StreamFilter for TiltandshiftFilter {
    /// `filter_frame`: queue the frame and emit once the FIFO is full
    /// enough (`w - pad` frames).
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.fifo.push_back(frame);
        if !self.eof_recv && (self.fifo.len() as i32) < self.w - self.pad {
            return Ok(Vec::new());
        }
        Ok(vec![self.output_frame()?])
    }

    /// EOF: drain the FIFO (`request_frame`'s `while (av_fifo_can_read)`
    /// loop).
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        self.eof_recv = true;
        let mut out = Vec::new();
        while !self.fifo.is_empty() {
            out.push(self.output_frame()?);
        }
        Ok(out)
    }
}
