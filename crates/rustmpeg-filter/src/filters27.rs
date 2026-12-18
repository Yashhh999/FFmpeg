//! Filter batch 27: swaprect, pixelize, cas, chromanr and amplify
//! (wave-80).
//!
//! Clean-room ports of `libavfilter/vf_swaprect.c`,
//! `libavfilter/vf_pixelize.c`, `libavfilter/vf_cas.c`,
//! `libavfilter/vf_chromanr.c` and `libavfilter/vf_amplify.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`swaprect`, `pixelize`, `cas`,
//! `chromanr`, `amplify`). All are deterministic, have 8-bit sample paths
//! and are single-input (amplify is temporal: one input, a sliding window of
//! frames). Rejected candidates from the wave pool: `vf_tonemap.c` (only
//! `GBRPF32`/`GBRAPF32`, no 8-bit path), `vf_vmafmotion.c` (needs libvmaf),
//! `vf_find_rect.c` (loads an image file, metadata-only), `vf_vectorscope.c`
//! and `vf_waveform.c` (need the full `ff_draw_*` graticule machinery plus
//! the CGA font tables), `vf_signature.c` (hash backends and temporal frame
//! selection), `vf_deshake.c` (motion estimation), `vf_tpad.c` (duration
//! options need the link frame rate, which this crate's `Link` does not
//! carry), `vf_huesaturation.c` (matrix goes through `sinf`/`cosf` and
//! `lrintf`; libm results are not guaranteed bit-identical across C
//! runtimes) and `vf_guided.c`/`vf_morpho.c`/`vf_scroll.c`/`vf_vibrance.c`/
//! `vf_edgedetect.c` (already ported in filters26).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `swaprect`:
//!   - `w` (string, default `"w/2"`, runtime option) - rectangle width
//!     expression.
//!   - `h` (string, default `"h/2"`) - rectangle height expression.
//!   - `x1`/`y1` (string, defaults `"w/2"`/`"h/2"`) - first rectangle.
//!   - `x2`/`y2` (string, defaults `"0"`/`"0"`) - second rectangle.
//!   - Positional: `w h x1 y1 x2 y2`.
//!   - Expression variables: `w`, `h`, `a`, `n`, `t`, `sar`, `dar`
//!     (`n` = input frame index, `t` = pts in seconds).
//! * `pixelize`:
//!   - `width`/`w` (int, default 16, range 1..1024) - block width.
//!   - `height`/`h` (int, default 16, range 1..1024) - block height.
//!   - `mode`/`m` (int, default `avg` = 0, range 0..2, unit `mode`):
//!     `avg`=0, `min`=1, `max`=2.
//!   - `planes`/`p` (flags, default 15, range 0..15).
//!   - Positional: `width height mode planes`.
//! * `cas`:
//!   - `strength` (float, default 0, range 0..1, runtime option).
//!   - `planes` (flags, default 7, range 0..15, runtime option).
//!   - Positional: `strength planes`.
//! * `chromanr`:
//!   - `thres` (float, default 30, range 1..200, runtime option) - combined
//!     y+u+v threshold.
//!   - `sizew`/`sizeh` (int, defaults 5, range 1..100) - patch size.
//!   - `stepw`/`steph` (int, defaults 1, range 1..50) - patch step.
//!   - `threy`/`threu`/`threv` (float, defaults 200, range 1..200).
//!   - `distance` (int, default `manhattan` = 0, range 0..1, unit
//!     `distance`): `manhattan`=0, `euclidean`=1.
//!   - Positional: `thres sizew sizeh stepw steph threy threu threv
//!     distance`.
//! * `amplify`:
//!   - `radius` (int, default 2, range 1..63) - sliding window half size.
//!   - `factor` (float, default 2, range 0..65535, runtime option).
//!   - `threshold` (float, default 10, range 0..65535, runtime option).
//!   - `tolerance` (float, default 0, range 0..65535, runtime option).
//!   - `low`/`high` (float, defaults 65535, range 0..65535, runtime
//!     option) - amplification limits.
//!   - `planes` (flags, default 7, range 0..15, runtime option).
//!   - Positional: `radius factor threshold tolerance low high planes`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `swaprect`: every format except PAL, HWACCEL and BITSTREAM ones (the
//!   port accepts the 8-bit, non-big-endian members of that set; `pixsteps`
//!   come from the descriptor's `max_step` exactly like
//!   `av_image_fill_max_pixsteps`).
//! * `pixelize`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p
//!   yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p
//!   yuva444p gbrap` (the 8-bit members of its `pix_fmts[]`).
//! * `cas`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p
//!   yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p yuva444p
//!   gbrap` (the 8-bit members of its `pix_fmts[]`).
//! * `chromanr`: `yuv420p yuv422p yuv440p yuv411p yuv444p yuva420p
//!   yuva422p yuva444p yuvj444p yuvj440p yuvj422p yuvj420p yuvj411p` (the
//!   8-bit members of its `pix_fmts[]`).
//! * `amplify`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p
//!   yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p
//!   yuva444p gbrap` (the 8-bit members of its `pix_fmts[]`).
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. The skipped paths are
//!   `pixelize_avg16/min16/max16`, `cas_slice16`, the `uint16_t`/`int64_t`
//!   `chromanr` function variants, `amplify`'s `uint16_t` and `float`
//!   template instantiations, and the 9..16-bit/GRAYF32 members of the
//!   `pix_fmts[]` lists. Formats whose sample depth is above 8 are rejected
//!   at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates and timeline
//!   `is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * `swaprect` evaluates its six expressions once per frame with
//!   `av_expr_parse_and_eval`, exactly like upstream (so `random()` state
//!   restarts every frame). The link sample aspect ratio is not part of this
//!   crate's `Link`: `sar` defaults to 1, which is what the rawvideo oracle
//!   negotiates. The rectangle swap uses the upstream row-wise
//!   temp/memmove/temp order, so overlapping rectangles are byte-exact.
//!   `av_assert0` checks on the chroma geometry are reported as
//!   `AVERROR(EINVAL)` instead of aborting.
//! * `pixelize` recomputes the per-plane block sizes in `filter_frame`
//!   (`block_w[0]` is rounded down to a multiple of the chroma subsampling,
//!   a literal upstream quirk).
//! * `cas` follows the C float expression order (`sqrtf`, `av_clipf`,
//!   truncating float-to-int conversion); `av_clipf` keeps its C NaN
//!   behaviour (`FFMAX`/`FFMIN` ternaries).
//! * `chromanr` copies luma and alpha verbatim and filters only the chroma
//!   planes with the upstream patch search; the `_e` variants are selected
//!   when any of `threy`/`threu`/`threv` is below 200, exactly like
//!   upstream.
//! * `amplify` is temporal: it buffers `radius * 2 + 1` frames and then
//!   emits one frame per new input (the output properties come from the
//!   oldest buffered frame, the reference pixels from the middle one). The
//!   tail of the window is dropped at EOF, exactly like upstream's
//!   `filter_frame`-only implementation. `fminf`/`copysignf` keep their C
//!   semantics and `lrintf` is round-half-to-even.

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
use rustmpeg_util::eval::av_expr_parse_and_eval;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_frame_copy_props, av_image_fill_linesizes,
    av_pix_fmt_count_planes, av_pix_fmt_desc_get,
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

/// `AV_OPT_TYPE_INT` with a named-constant unit.
fn parse_int_named(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((_, v)) = names.iter().find(|(n, _)| *n == t) {
        return Ok(*v);
    }
    parse_int_opt(t, min, max)
}

/// `AV_OPT_TYPE_FLAGS` value parsing (`set_string_number`): `+`/`-` prefixed
/// names or numbers OR/AND-NOT into the accumulator; range-checked per step.
fn parse_flags_opt(s: &str, names: &[(&str, i64)], min: i64, max: i64) -> Result<i64, i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let mut acc: i64 = 0;
    let mut rest = text;
    while !rest.is_empty() {
        let bytes = rest.as_bytes();
        let cmd = bytes[0];
        let cmd = if cmd == b'+' || cmd == b'-' {
            rest = &rest[1..];
            Some(cmd as char)
        } else {
            None
        };
        let end = rest.find(['+', '-']).unwrap_or(rest.len());
        let tok = &rest[..end];
        let val = if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            *v
        } else {
            parse_int_opt(tok, min as f64, max as f64)?
        };
        match cmd {
            Some('+') => acc |= val,
            Some('-') => acc &= !val,
            _ => acc = val,
        }
        if acc < min || acc > max {
            return Err(EINVAL);
        }
        rest = &rest[end..];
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

/// `av_clip_uint8_c` (the negation wraps like the two's-complement C).
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((a.wrapping_neg() >> 31) & 0xFF) as u8
    } else {
        a as u8
    }
}

/// `av_clipf_c` = `FFMIN(FFMAX(a, amin), amax)` with C ternary NaN
/// semantics.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let t = if a > amin { a } else { amin };
    if t < amax { t } else { amax }
}

/// x86 `cvttss2si`: truncation toward zero, INT_MIN for NaN/out-of-range.
fn cvt_f32_i32(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0f32 || v < -2147483648.0f32 {
        i32::MIN
    } else {
        v as i32
    }
}

/// C `fminf` (`(x < y) ? x : y`).
fn fminf_c(x: f32, y: f32) -> f32 {
    if x < y { x } else { y }
}

/// `av_q2d`.
fn av_q2d(r: AVRational) -> f64 {
    r.num as f64 / r.den as f64
}

// ================================================================ swaprect

const VAR_NAMES: [&str; 7] = ["w", "h", "a", "n", "t", "sar", "dar"];
const VAR_W: usize = 0;
const VAR_H: usize = 1;
const VAR_A: usize = 2;
const VAR_N: usize = 3;
const VAR_T: usize = 4;
const VAR_SAR: usize = 5;
const VAR_DAR: usize = 6;

fn trunc_double_to_int(value: f64) -> Result<i32, i32> {
    if !value.is_finite() {
        return Err(EINVAL);
    }
    let value = value.trunc();
    if value < f64::from(i32::MIN) || value > f64::from(i32::MAX) {
        return Err(EINVAL);
    }
    Ok(value as i32)
}

/// `vf_swaprect.c` - swap two rectangular objects inside a frame.
pub struct SwapRectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `w` expression.
    pub w_expr: String,
    /// `h` expression.
    pub h_expr: String,
    /// `x1` expression.
    pub x1_expr: String,
    /// `y1` expression.
    pub y1_expr: String,
    /// `x2` expression.
    pub x2_expr: String,
    /// `y2` expression.
    pub y2_expr: String,
    pixsteps: [i32; 4],
    nb_planes: usize,
    format: i32,
    w: i32,
    h: i32,
    frame_count: i64,
    configured: bool,
}

impl SwapRectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w_expr: "w/2".to_string(),
            h_expr: "h/2".to_string(),
            x1_expr: "w/2".to_string(),
            y1_expr: "h/2".to_string(),
            x2_expr: "0".to_string(),
            y2_expr: "0".to_string(),
            pixsteps: [0; 4],
            nb_planes: 0,
            format: -1,
            w: 0,
            h: 0,
            frame_count: 0,
            configured: false,
        });
        walk_opts(args, &["w", "h", "x1", "y1", "x2", "y2"], |k, v| {
            match k {
                "w" => s.w_expr = strip_quotes(v),
                "h" => s.h_expr = strip_quotes(v),
                "x1" => s.x1_expr = strip_quotes(v),
                "y1" => s.y1_expr = strip_quotes(v),
                "x2" => s.x2_expr = strip_quotes(v),
                "y2" => s.y2_expr = strip_quotes(v),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        // query_formats(): reject PAL, hwaccel and bitstream formats.
        if d.flags & (AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM)
            != 0
        {
            return Err(EINVAL);
        }
        // av_image_fill_max_pixsteps()
        self.pixsteps = d.max_step;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn eval(&self, expr: &str, values: &[f64]) -> Result<f64, i32> {
        av_expr_parse_and_eval(expr, &VAR_NAMES, values, &[], &[], &[], &[], &mut ())
    }
}

impl FilterInstance for SwapRectFilter {
    fn name(&self) -> &str {
        "swaprect"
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

    /// `filter_frame` with a single slice job.
    fn filter_frame(&mut self, link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let in_w = self.w;
        let in_h = self.h;
        let mut var_values = [0f64; 7];
        var_values[VAR_W] = f64::from(in_w);
        var_values[VAR_H] = f64::from(in_h);
        var_values[VAR_A] = f64::from(in_w as f32 / in_h as f32);
        // The link sample aspect ratio is not modelled: rawvideo negotiates
        // an unset SAR, which upstream evaluates as 1.
        var_values[VAR_SAR] = 1.0;
        var_values[VAR_DAR] = var_values[VAR_A] * var_values[VAR_SAR];
        var_values[VAR_N] = self.frame_count as f64;
        var_values[VAR_T] = if r#in.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            r#in.pts as f64 * av_q2d(link.time_base)
        };

        let dw = self.eval(&self.w_expr, &var_values)?;
        let dh = self.eval(&self.h_expr, &var_values)?;
        let dx1 = self.eval(&self.x1_expr, &var_values)?;
        let dy1 = self.eval(&self.y1_expr, &var_values)?;
        let dx2 = self.eval(&self.x2_expr, &var_values)?;
        let dy2 = self.eval(&self.y2_expr, &var_values)?;

        let mut w = trunc_double_to_int(dw)?;
        let mut h = trunc_double_to_int(dh)?;
        let mut x1 = [trunc_double_to_int(dx1)?, 0, 0, 0];
        let mut y1 = [trunc_double_to_int(dy1)?, 0, 0, 0];
        let mut x2 = [trunc_double_to_int(dx2)?, 0, 0, 0];
        let mut y2 = [trunc_double_to_int(dy2)?, 0, 0, 0];

        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }

        x1[0] = av_clip(x1[0], 0, in_w - 1);
        y1[0] = av_clip(y1[0], 0, in_h - 1);
        x2[0] = av_clip(x2[0], 0, in_w - 1);
        y2[0] = av_clip(y2[0], 0, in_h - 1);

        let d = av_pix_fmt_desc_get(self.format).ok_or(EINVAL)?;

        let mut ah = [0i32; 4];
        let mut aw = [0i32; 4];
        ah[1] = ceil_rshift(h, d.log2_chroma_h);
        ah[2] = ah[1];
        ah[0] = h;
        ah[3] = h;
        aw[1] = ceil_rshift(w, d.log2_chroma_w);
        aw[2] = aw[1];
        aw[0] = w;
        aw[3] = w;
        w = w.min(in_w - x1[0]).min(in_w - x2[0]);
        h = h.min(in_h - y1[0]).min(in_h - y2[0]);

        let mut ph = [0i32; 4];
        let mut pw = [0i32; 4];
        ph[1] = ceil_rshift(h, d.log2_chroma_h);
        ph[2] = ph[1];
        ph[0] = h;
        ph[3] = h;
        pw[1] = ceil_rshift(w, d.log2_chroma_w);
        pw[2] = pw[1];
        pw[0] = w;
        pw[3] = w;

        let mut lh = [0i32; 4];
        let mut lw = [0i32; 4];
        lh[1] = ceil_rshift(in_h, d.log2_chroma_h);
        lh[2] = lh[1];
        lh[0] = in_h;
        lh[3] = in_h;
        lw[1] = ceil_rshift(in_w, d.log2_chroma_w);
        lw[2] = lw[1];
        lw[0] = in_w;
        lw[3] = in_w;

        x1[1] = x1[0] >> d.log2_chroma_w;
        x1[2] = x1[1];
        x1[3] = x1[0];
        y1[1] = y1[0] >> d.log2_chroma_h;
        y1[2] = y1[1];
        y1[3] = y1[0];
        x2[1] = x2[0] >> d.log2_chroma_w;
        x2[2] = x2[1];
        x2[3] = x2[0];
        y2[1] = y2[0] >> d.log2_chroma_h;
        y2[2] = y2[1];
        y2[3] = y2[0];
        // av_assert0() in the C; report it as an error instead of aborting.
        if x1[1].max(x2[1]) + pw[1] > lw[1] || y1[1].max(y2[1]) + ph[1] > lh[1] {
            return Err(EINVAL);
        }

        let mut out = alloc_video_frame(self.format, in_w, in_h)?;
        av_frame_copy_props(&mut out, &r#in);
        // The C works in place; copying first is pixel-identical.
        let linesizes = av_image_fill_linesizes(self.format, in_w).map_err(|_| EINVAL)?;
        for p in 0..plane_count(&d) {
            let (_, plane_h) = plane_dims(&d, in_w, in_h, p);
            let ols = out.linesize[p].max(0) as usize;
            copy_plane(
                out.plane_mut(p),
                ols,
                r#in.plane(p),
                r#in.linesize[p].max(0) as usize,
                linesizes[p].max(0) as usize,
                plane_h,
            );
        }

        for p in 0..self.nb_planes {
            if ph[p] != ah[p] || pw[p] != aw[p] {
                continue;
            }
            let step = self.pixsteps[p].max(0) as usize;
            let ls = out.linesize[p].max(0) as usize;
            let plane = out.plane_mut(p);
            for y in 0..ph[p].max(0) as usize {
                let src_off = (y1[p].max(0) as usize + y) * ls + x1[p].max(0) as usize * step;
                let dst_off = (y2[p].max(0) as usize + y) * ls + x2[p].max(0) as usize * step;
                let n = pw[p].max(0) as usize * step;
                if src_off + n > plane.len() || dst_off + n > plane.len() {
                    return Err(EINVAL);
                }
                let temp = plane[src_off..src_off + n].to_vec();
                // memmove(src, dst, n): snapshot dst first, then write it.
                let moved = plane[dst_off..dst_off + n].to_vec();
                plane[src_off..src_off + n].copy_from_slice(&moved);
                plane[dst_off..dst_off + n].copy_from_slice(&temp);
            }
        }

        self.frame_count += 1;
        Ok(out)
    }
}

impl StreamFilter for SwapRectFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================= pixelize

const PIXELIZE_AVG: i32 = 0;
const PIXELIZE_MIN: i32 = 1;
const PIXELIZE_MAX: i32 = 2;

/// 8-bit members of `vf_pixelize.c`'s `pix_fmts[]`.
pub const PIXELIZE_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `vf_pixelize.c` - replace every block with its average, minimum or
/// maximum.
pub struct PixelizeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `width` (block width, default 16).
    pub block_w: i32,
    /// `height` (block height, default 16).
    pub block_h: i32,
    /// `mode` (`avg` = 0, `min` = 1, `max` = 2).
    pub mode: i32,
    /// `planes` bitmask.
    pub planes: i32,
    nb_planes: usize,
    depth: i32,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    log2_chroma_w: i32,
    log2_chroma_h: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl PixelizeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            block_w: 16,
            block_h: 16,
            mode: PIXELIZE_AVG,
            planes: 15,
            nb_planes: 0,
            depth: 8,
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            log2_chroma_w: 0,
            log2_chroma_h: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["width", "height", "mode", "planes"], |k, v| {
            match k {
                "width" | "w" => s.block_w = parse_int_opt(v, 1.0, 1024.0)? as i32,
                "height" | "h" => s.block_h = parse_int_opt(v, 1.0, 1024.0)? as i32,
                "mode" | "m" => {
                    s.mode =
                        parse_int_named(v, &[("avg", 0), ("min", 1), ("max", 2)], 0.0, 2.0)? as i32;
                }
                "planes" | "p" => s.planes = parse_flags_opt(v, &[], 0, 15)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, PIXELIZE_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.depth = d.comp[0].depth;
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.log2_chroma_w = d.log2_chroma_w;
        self.log2_chroma_h = d.log2_chroma_h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }
}

fn pixelize_avg8(
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    w: usize,
    h: usize,
) {
    let mut sum: u32 = 0;
    for y in 0..h {
        for x in 0..w {
            sum += u32::from(src.get(src_off + y * src_ls + x).copied().unwrap_or(0));
        }
    }
    let fill = (sum / (w * h) as u32) as u8;
    for y in 0..h {
        for x in 0..w {
            let i = dst_off + y * dst_ls + x;
            if i < dst.len() {
                dst[i] = fill;
            }
        }
    }
}

fn pixelize_min8(
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    w: usize,
    h: usize,
) {
    let mut fill = src.get(src_off).copied().unwrap_or(0);
    for y in 0..h {
        for x in 0..w {
            fill = fill.min(src.get(src_off + y * src_ls + x).copied().unwrap_or(0));
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = dst_off + y * dst_ls + x;
            if i < dst.len() {
                dst[i] = fill;
            }
        }
    }
}

fn pixelize_max8(
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    w: usize,
    h: usize,
) {
    let mut fill = src.get(src_off).copied().unwrap_or(0);
    for y in 0..h {
        for x in 0..w {
            fill = fill.max(src.get(src_off + y * src_ls + x).copied().unwrap_or(0));
        }
    }
    for y in 0..h {
        for x in 0..w {
            let i = dst_off + y * dst_ls + x;
            if i < dst.len() {
                dst[i] = fill;
            }
        }
    }
}

impl FilterInstance for PixelizeFilter {
    fn name(&self) -> &str {
        "pixelize"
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

    /// `filter_frame` + `pixelize_slice` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut block_w = [0i32; 4];
        let mut block_h = [0i32; 4];
        block_w[1] = (self.block_w >> self.log2_chroma_w).max(1);
        block_w[2] = block_w[1];
        block_w[0] = block_w[1] << self.log2_chroma_w;
        block_w[3] = block_w[0];
        block_h[1] = (self.block_h >> self.log2_chroma_h).max(1);
        block_h[2] = block_h[1];
        block_h[0] = block_h[1] << self.log2_chroma_h;
        block_h[3] = block_h[0];
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);

        for p in 0..self.nb_planes {
            let wh = self.planeheight[p].max(0) as usize;
            let h = (wh + block_h[p].max(1) as usize - 1) / block_h[p].max(1) as usize;
            let w = (self.planewidth[p].max(0) as usize + block_w[p].max(1) as usize - 1)
                / block_w[p].max(1) as usize;
            let in_ls = r#in.linesize[p].max(0) as usize;
            let out_ls = out.linesize[p].max(0) as usize;
            if (1i32 << p) & self.planes == 0 {
                let src = r#in.plane(p);
                let dst = out.plane_mut(p);
                copy_plane(
                    dst,
                    out_ls,
                    src,
                    in_ls,
                    self.linesize[p].max(0) as usize,
                    wh,
                );
                continue;
            }
            let src = r#in.plane(p).to_vec();
            let dst = out.plane_mut(p);
            for by in 0..h {
                let bh = (block_h[p].max(1) as usize).min(wh - by * block_h[p].max(1) as usize);
                for bx in 0..w {
                    let bw = (block_w[p].max(1) as usize)
                        .min(self.planewidth[p].max(0) as usize - bx * block_w[p].max(1) as usize);
                    let src_off =
                        by * block_h[p].max(1) as usize * in_ls + bx * block_w[p].max(1) as usize;
                    let dst_off =
                        by * block_h[p].max(1) as usize * out_ls + bx * block_w[p].max(1) as usize;
                    match self.mode {
                        PIXELIZE_MIN => {
                            pixelize_min8(&src, src_off, in_ls, dst, dst_off, out_ls, bw, bh);
                        }
                        PIXELIZE_MAX => {
                            pixelize_max8(&src, src_off, in_ls, dst, dst_off, out_ls, bw, bh);
                        }
                        _ => {
                            pixelize_avg8(&src, src_off, in_ls, dst, dst_off, out_ls, bw, bh);
                        }
                    }
                }
            }
        }
        out.pts = r#in.pts;
        Ok(out)
    }
}

impl StreamFilter for PixelizeFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ====================================================================== cas

/// 8-bit members of `vf_cas.c`'s `pix_fmts[]`.
pub const CAS_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `vf_cas.c` - contrast adaptive sharpen.
pub struct CasFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `strength` (default 0).
    pub strength: f32,
    /// `planes` bitmask (default 7).
    pub planes: i32,
    nb_planes: usize,
    depth: i32,
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl CasFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            strength: 0.0,
            planes: 7,
            nb_planes: 0,
            depth: 8,
            planeheight: [0; 4],
            planewidth: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["strength", "planes"], |k, v| {
            match k {
                "strength" => s.strength = parse_float_opt(v, 0.0, 1.0)?,
                "planes" => s.planes = parse_flags_opt(v, &[], 0, 15)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, CAS_FORMATS8) {
            return Err(EINVAL);
        }
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.depth = d.comp[0].depth;
        self.nb_planes = d.nb_components.max(0) as usize;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for CasFilter {
    fn name(&self) -> &str {
        "cas"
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

    /// `cas_slice8` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // const float strength = -lerpf(16.f, 4.01f, s->strength);
        let strength = -(16.0f32 + (4.01f32 - 16.0f32) * self.strength);
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        for p in 0..self.nb_planes {
            let w = self.planewidth[p].max(0) as usize;
            let hgt = self.planeheight[p].max(0) as usize;
            let in_ls = r#in.linesize[p].max(0) as usize;
            let out_ls = out.linesize[p].max(0) as usize;
            if (1i32 << p) & self.planes == 0 {
                copy_plane(out.plane_mut(p), out_ls, r#in.plane(p), in_ls, w, hgt);
                continue;
            }
            let src = r#in.plane(p).to_vec();
            let dst = out.plane_mut(p);
            let w1 = w as isize - 1;
            let h1 = hgt as isize - 1;
            for y in 0..hgt {
                let y0 = (y as isize - 1).max(0) as usize;
                let y1 = ((y as isize + 1).min(h1)).max(0) as usize;
                for x in 0..w {
                    let x0 = (x as isize - 1).max(0) as usize;
                    let x1 = ((x as isize + 1).min(w1)).max(0) as usize;
                    let at = |yy: usize, xx: usize| -> i32 {
                        src.get(yy * in_ls + xx).copied().unwrap_or(0) as i32
                    };
                    let (a, b, c) = (at(y0, x0), at(y0, x), at(y0, x1));
                    let (d, e, f) = (at(y, x0), at(y, x), at(y, x1));
                    let (g, h, i) = (at(y1, x0), at(y1, x), at(y1, x1));

                    // mn = FFMIN3(FFMIN3(d,e,f), b, h) + FFMIN3(FFMIN3(mn,a,c), g, i)
                    let mn1 = d.min(e).min(f).min(b).min(h);
                    let mn2 = mn1.min(a).min(c).min(g).min(i);
                    let mn = mn1 + mn2;
                    let mx1 = d.max(e).max(f).max(b).max(h);
                    let mx2 = mx1.max(a).max(c).max(g).max(i);
                    let mx = mx1 + mx2;

                    let amp = av_clipf((mn.min(511 - mx)) as f32 / mx as f32, 0.0, 1.0).sqrt();
                    let weight = amp / strength;
                    let val =
                        ((b + d + f + h) as f32 * weight + e as f32) / (1.0f32 + 4.0f32 * weight);
                    let di = y * out_ls + x;
                    if di < dst.len() {
                        dst[di] = av_clip_uint8(cvt_f32_i32(val));
                    }
                }
            }
        }
        Ok(out)
    }
}

impl StreamFilter for CasFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================= chromanr

const DISTANCE_MANHATTAN: i32 = 0;
const DISTANCE_EUCLIDEAN: i32 = 1;

/// 8-bit members of `vf_chromanr.c`'s `pix_fmts[]`.
pub const CHROMANR_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv440p", "yuv411p", "yuv444p", "yuva420p", "yuva422p", "yuva444p",
    "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p",
];

/// `vf_chromanr.c` - reduce chrominance noise by averaging similar chroma
/// samples in a neighbourhood.
pub struct ChromaNRFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `thres` (default 30).
    pub threshold: f32,
    /// `threy` (default 200).
    pub threshold_y: f32,
    /// `threu` (default 200).
    pub threshold_u: f32,
    /// `threv` (default 200).
    pub threshold_v: f32,
    /// `distance` (`manhattan` = 0, `euclidean` = 1).
    pub distance: i32,
    /// `sizew` (default 5).
    pub sizew: i32,
    /// `sizeh` (default 5).
    pub sizeh: i32,
    /// `stepw` (default 1).
    pub stepw: i32,
    /// `steph` (default 1).
    pub steph: i32,
    thres: i32,
    thres_y: i32,
    thres_u: i32,
    thres_v: i32,
    nb_planes: usize,
    depth: i32,
    chroma_w: i32,
    chroma_h: i32,
    linesize: [i32; 4],
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl ChromaNRFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 30.0,
            threshold_y: 200.0,
            threshold_u: 200.0,
            threshold_v: 200.0,
            distance: DISTANCE_MANHATTAN,
            sizew: 5,
            sizeh: 5,
            stepw: 1,
            steph: 1,
            thres: 0,
            thres_y: 0,
            thres_u: 0,
            thres_v: 0,
            nb_planes: 0,
            depth: 8,
            chroma_w: 1,
            chroma_h: 1,
            linesize: [0; 4],
            planeheight: [0; 4],
            planewidth: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "thres", "sizew", "sizeh", "stepw", "steph", "threy", "threu", "threv", "distance",
            ],
            |k, v| {
                match k {
                    "thres" => s.threshold = parse_float_opt(v, 1.0, 200.0)?,
                    "sizew" => s.sizew = parse_int_opt(v, 1.0, 100.0)? as i32,
                    "sizeh" => s.sizeh = parse_int_opt(v, 1.0, 100.0)? as i32,
                    "stepw" => s.stepw = parse_int_opt(v, 1.0, 50.0)? as i32,
                    "steph" => s.steph = parse_int_opt(v, 1.0, 50.0)? as i32,
                    "threy" => s.threshold_y = parse_float_opt(v, 1.0, 200.0)?,
                    "threu" => s.threshold_u = parse_float_opt(v, 1.0, 200.0)?,
                    "threv" => s.threshold_v = parse_float_opt(v, 1.0, 200.0)?,
                    "distance" => {
                        s.distance =
                            parse_int_named(v, &[("manhattan", 0), ("euclidean", 1)], 0.0, 1.0)?
                                as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, CHROMANR_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = d.nb_components.max(0) as usize;
        self.depth = d.comp[0].depth;
        self.chroma_w = 1 << d.log2_chroma_w;
        self.chroma_h = 1 << d.log2_chroma_h;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn distance_value(&self, x: i32, y: i32, z: i32) -> f32 {
        if self.distance == DISTANCE_EUCLIDEAN {
            ((x * x + y * y + z * z) as f32).sqrt()
        } else {
            (x + y + z) as f32
        }
    }
}

impl FilterInstance for ChromaNRFilter {
    fn name(&self) -> &str {
        "chromanr"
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

    /// `filter_frame` + one full-height slice job.
    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let shift = 1i32 << (self.depth - 8);
        self.thres = (self.threshold * shift as f32) as i32;
        self.thres_y = (self.threshold_y * shift as f32) as i32;
        self.thres_u = (self.threshold_u * shift as f32) as i32;
        self.thres_v = (self.threshold_v * shift as f32) as i32;
        let extra =
            self.threshold_y < 200.0 || self.threshold_u < 200.0 || self.threshold_v < 200.0;

        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);

        // Luma (and alpha) are copied verbatim.
        let luma_h = self.planeheight[0].max(0) as usize;
        let ols0 = out.linesize[0].max(0) as usize;
        copy_plane(
            out.plane_mut(0),
            ols0,
            r#in.plane(0),
            r#in.linesize[0].max(0) as usize,
            self.linesize[0].max(0) as usize,
            luma_h,
        );
        if self.nb_planes == 4 {
            let ols3 = out.linesize[3].max(0) as usize;
            copy_plane(
                out.plane_mut(3),
                ols3,
                r#in.plane(3),
                r#in.linesize[3].max(0) as usize,
                self.linesize[3].max(0) as usize,
                luma_h,
            );
        }

        let ch = self.planeheight[1].max(0) as usize;
        let cw = self.planewidth[1].max(0) as usize;
        if ch == 0 || cw == 0 {
            return Ok(out);
        }
        let yls = r#in.linesize[0].max(0) as usize;
        let uls = r#in.linesize[1].max(0) as usize;
        let vls = r#in.linesize[2].max(0) as usize;
        let ouls = out.linesize[1].max(0) as usize;
        let ovls = out.linesize[2].max(0) as usize;
        let chroma_w = self.chroma_w.max(1) as usize;
        let chroma_h = self.chroma_h.max(1) as usize;
        let sizew = self.sizew.max(0) as usize;
        let sizeh = self.sizeh.max(0) as usize;
        let stepw = self.stepw.max(1) as usize;
        let steph = self.steph.max(1) as usize;
        let thres = self.thres as f32;
        let (thres_y, thres_u, thres_v) = (self.thres_y, self.thres_u, self.thres_v);
        let src_y = r#in.plane(0).to_vec();
        let src_u = r#in.plane(1).to_vec();
        let src_v = r#in.plane(2).to_vec();
        let mut dst_u = out.plane(1).to_vec();
        let mut dst_v = out.plane(2).to_vec();

        for y in 0..ch {
            let yystart = y.saturating_sub(sizeh);
            let yystop = (ch - 1).min(y + sizeh);
            for x in 0..cw {
                let xxstart = x.saturating_sub(sizew);
                let xxstop = (cw - 1).min(x + sizew);
                let cy = src_y
                    .get(y * chroma_h * yls + x * chroma_w)
                    .copied()
                    .unwrap_or(0) as i32;
                let cu = src_u.get(y * uls + x).copied().unwrap_or(0) as i32;
                let cv = src_v.get(y * vls + x).copied().unwrap_or(0) as i32;
                let mut su = cu;
                let mut sv = cv;
                let mut cn = 1i32;
                for yy in (yystart..=yystop).step_by(steph) {
                    for xx in (xxstart..=xxstop).step_by(stepw) {
                        let fy = src_y
                            .get(yy * chroma_h * yls + xx * chroma_w)
                            .copied()
                            .unwrap_or(0) as i32;
                        let fu = src_u.get(yy * uls + xx).copied().unwrap_or(0) as i32;
                        let fv = src_v.get(yy * vls + xx).copied().unwrap_or(0) as i32;
                        let cyy = (cy - fy).abs();
                        let cuu = (cu - fu).abs();
                        let cvv = (cv - fv).abs();
                        let dist = self.distance_value(cyy, cuu, cvv);
                        let take = if extra {
                            dist < thres && cuu < thres_u && cvv < thres_v && cyy < thres_y
                        } else {
                            dist < thres
                        };
                        if take {
                            su += fu;
                            sv += fv;
                            cn += 1;
                        }
                    }
                }
                let ui = y * ouls + x;
                let vi = y * ovls + x;
                if ui < dst_u.len() {
                    dst_u[ui] = ((su + (cn >> 1)) / cn) as u8;
                }
                if vi < dst_v.len() {
                    dst_v[vi] = ((sv + (cn >> 1)) / cn) as u8;
                }
            }
        }
        out.plane_mut(1).copy_from_slice(&dst_u);
        out.plane_mut(2).copy_from_slice(&dst_v);
        Ok(out)
    }
}

impl StreamFilter for ChromaNRFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================== amplify

/// 8-bit members of `vf_amplify.c`'s `pix_fmts[]`.
pub const AMPLIFY_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `vf_amplify.c` - amplify the difference between a frame and the average
/// of its temporal neighbourhood.
pub struct AmplifyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `radius` (default 2).
    pub radius: i32,
    /// `factor` (default 2).
    pub factor: f32,
    /// `threshold` (default 10).
    pub threshold: f32,
    /// `tolerance` (default 0).
    pub tolerance: f32,
    /// `low` (default 65535).
    pub llimit: f32,
    /// `high` (default 65535).
    pub hlimit: f32,
    /// `planes` bitmask (default 7).
    pub planes: i32,
    nb_inputs: usize,
    frames: Vec<AVFrame>,
    nb_planes: usize,
    depth: i32,
    linesize: [i32; 4],
    height: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl AmplifyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            radius: 2,
            factor: 2.0,
            threshold: 10.0,
            tolerance: 0.0,
            llimit: 65535.0,
            hlimit: 65535.0,
            planes: 7,
            nb_inputs: 5,
            frames: Vec::new(),
            nb_planes: 0,
            depth: 8,
            linesize: [0; 4],
            height: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "radius",
                "factor",
                "threshold",
                "tolerance",
                "low",
                "high",
                "planes",
            ],
            |k, v| {
                match k {
                    "radius" => s.radius = parse_int_opt(v, 1.0, 63.0)? as i32,
                    "factor" => s.factor = parse_float_opt(v, 0.0, 65535.0)?,
                    "threshold" => s.threshold = parse_float_opt(v, 0.0, 65535.0)?,
                    "tolerance" => s.tolerance = parse_float_opt(v, 0.0, 65535.0)?,
                    "low" => s.llimit = parse_float_opt(v, 0.0, 65535.0)?,
                    "high" => s.hlimit = parse_float_opt(v, 0.0, 65535.0)?,
                    "planes" => s.planes = parse_flags_opt(v, &[], 0, 15)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.nb_inputs = (s.radius * 2 + 1) as usize;
        Ok(s)
    }

    /// `config_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, AMPLIFY_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.depth = d.comp[0].depth;
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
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

    /// `amplify_frame` for the 8-bit instantiation, one job.
    fn amplify(&self, out: &mut AVFrame) {
        let limit = [self.llimit as i32, self.hlimit as i32];
        let scale = 1.0f32 / self.nb_inputs as f32;
        let threshold = self.threshold;
        let tolerance = self.tolerance;
        let factor = self.factor;
        let center = self.radius as usize;
        for p in 0..self.nb_planes {
            let h = self.height[p].max(0) as usize;
            let row = self.linesize[p].max(0) as usize;
            let ols = out.linesize[p].max(0) as usize;
            if (1i32 << p) & self.planes == 0 {
                let src = self.frames[center].plane(p).to_vec();
                let dst = out.plane_mut(p);
                copy_plane(dst, ols, &src, row, row, h);
                continue;
            }
            let dst = out.plane_mut(p);
            for y in 0..h {
                for x in 0..row {
                    let src = self.frames[center]
                        .plane(p)
                        .get(y * row + x)
                        .copied()
                        .unwrap_or(0) as i32;
                    let mut sum = 0i32;
                    for f in &self.frames {
                        sum += f.plane(p).get(y * row + x).copied().unwrap_or(0) as i32;
                    }
                    let avg = sum as f32 * scale;
                    let diff = src as f32 - avg;
                    let abs_diff = diff.abs();
                    if abs_diff < threshold && abs_diff > tolerance {
                        let lim = limit[usize::from(diff >= 0.0)] as f32;
                        let amp = fminf_c(abs_diff * factor, lim).copysign(diff);
                        let di = y * ols + x;
                        if di < dst.len() {
                            dst[di] = av_clip_uint8((src as f32 + amp).round_ties_even() as i32);
                        }
                    } else {
                        let di = y * ols + x;
                        if di < dst.len() {
                            dst[di] = src as u8;
                        }
                    }
                }
            }
        }
    }
}

impl FilterInstance for AmplifyFilter {
    fn name(&self) -> &str {
        "amplify"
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

    /// `filter_frame`: buffer the window, then emit one amplified frame.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // Not enough frames to fill the window: no output yet.
        if self.frames.len() < self.nb_inputs {
            self.frames.push(frame);
            return Err(EAGAIN);
        }
        self.frames.remove(0);
        self.frames.push(frame);
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &self.frames[0]);
        self.amplify(&mut out);
        Ok(out)
    }
}

impl StreamFilter for AmplifyFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.frames.len() < self.nb_inputs {
            self.frames.push(frame);
            return Ok(Vec::new());
        }
        self.frames.remove(0);
        self.frames.push(frame);
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &self.frames[0]);
        self.amplify(&mut out);
        Ok(vec![out])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // Upstream drops the remaining window: filter_frame has no EOF path.
        Ok(Vec::new())
    }
}
