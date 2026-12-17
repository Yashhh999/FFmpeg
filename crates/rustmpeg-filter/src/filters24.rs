//! Filter batch 24: maskedthreshold, phase, pseudocolor, selectivecolor and
//! weave/doubleweave (wave-76).
//!
//! Clean-room ports of `libavfilter/vf_maskedthreshold.c`,
//! `libavfilter/vf_phase.c` (with `libavfilter/phase_template.c`),
//! `libavfilter/vf_pseudocolor.c`, `libavfilter/vf_selectivecolor.c` and
//! `libavfilter/vf_weave.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING, and the system ffmpeg 9.1 on PATH exposes all five filters
//! (`maskedthreshold`, `phase`, `pseudocolor`, `selectivecolor`, `weave`,
//! plus `doubleweave`). All five are deterministic and have 8-bit paths.
//! `vf_sab.c` (also listed as a candidate) was rejected: its blur runs
//! through libswscale's Gaussian vector/scaler internals (`sws_getGaussianVec`
//! + `sws_scale` with a custom filter), which this crate does not provide.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `maskedthreshold` (two inputs `source`/`reference`, framesync `sync=1`):
//!   - `threshold` (int, default 1, range 0..UINT16_MAX) - comparison
//!     threshold.
//!   - `planes` (int, default 0xF, range 0..0xF) - bitmask of processed
//!     planes; other planes are copied from `reference`.
//!   - `mode` (int, default `abs` = 0, range 0..1, unit `mode`): `abs`=0,
//!     `diff`=1.
//!   - Positional: `threshold planes mode`.
//! * `phase`:
//!   - `mode` (int, default `A` = 8, range 0..8, unit `mode`): `p`=0
//!     progressive, `t`=1 top first, `b`=2 bottom first, `T`=3 top first
//!     analyze, `B`=4 bottom first analyze, `u`=5 analyze, `U`=6 full
//!     analyze, `a`=7 auto, `A`=8 auto analyze.
//!   - Positional: `mode`.
//! * `pseudocolor`:
//!   - `c0`..`c3` (string expressions, defaults `val`) - per-component
//!     expressions using the variables `w h val ymin umin vmin amin ymax
//!     umax vmax amax`.
//!   - `index`/`i` (int, default 0, range 0..3) - component used as the LUT
//!     index.
//!   - `preset`/`p` (int, default `none` = -1, range -1..20, unit `preset`):
//!     `none`, `magma`, `inferno`, `plasma`, `viridis`, `turbo`, `cividis`,
//!     `range1`, `range2`, `shadows`, `highlights`, `solar`, `nominal`,
//!     `preferred`, `total`, `spectral`, `cool`, `heat`, `fiery`, `blues`,
//!     `green`, `helix`.
//!   - `opacity` (float, default 1, range 0..1).
//!   - Positional: `c0 c1 c2 c3 index preset opacity`.
//! * `selectivecolor`:
//!   - `correction_method` (int, default `absolute` = 0, range 0..1, unit
//!     `correction_method`): `absolute`=0, `relative`=1.
//!   - `reds`, `yellows`, `greens`, `cyans`, `blues`, `magentas`, `whites`,
//!     `neutrals`, `blacks` (strings, default NULL) - `"C M Y K"` adjustment
//!     quadruples in [-1;1] (`sscanf("%f %f %f %f")`).
//!   - `psfile` (string, default NULL) - Photoshop selective-color file
//!     (big-endian int16: version, correction method, 4 unused CMYK values,
//!     then 9 ranges x 4 values / 100).
//!   - Positional: `correction_method reds yellows greens cyans blues
//!     magentas whites neutrals blacks psfile`.
//! * `weave` / `doubleweave`:
//!   - `first_field` (int, default `top` = 0, range 0..1, unit `field`):
//!     `top`/`t`=0, `bottom`/`b`=1.
//!   - Positional: `first_field`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `maskedthreshold`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p
//!   yuva422p yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p
//!   yuv410p gbrp gbrap gray` (the 8-bit members of its `pix_fmts[]`; the
//!   9..16-bit members are rejected).
//! * `phase`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p
//!   yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p yuva444p
//!   gbrap` (the 8-bit members of its `pix_fmts[]`).
//! * `pseudocolor`: `gray yuv420p yuva420p yuv422p yuva422p yuv444p gbrp
//!   yuva444p gbrap` (the 8-bit members of its `pix_fmts[]`).
//! * `selectivecolor`: `rgb24 bgr24 rgba bgra argb abgr 0rgb 0bgr rgb0 bgr0`
//!   (the 8-bit members of its `pix_fmts[]`; rgb48/bgr48/rgba64/bgra64 are
//!   rejected).
//! * `weave`/`doubleweave`: every format without the PALETTE or HWACCEL
//!   flags; the row copies are bytewise, so the same code covers every depth
//!   (only 8-bit is oracle-tested).
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. The skipped template paths are
//!   `phase_template.c` at DEPTH 9/10/12/14/16 (the accumulator becomes
//!   `int64_t`), `pseudocolor`'s `_16*` filter variants (9..16-bit LUT
//!   indexing), `maskedthreshold`'s `threshold16_*`, and
//!   `selectivecolor`'s `selective_color_*_16` variants. Formats whose
//!   sample depth is above 8 are rejected at configure time by
//!   `maskedthreshold`, `phase`, `pseudocolor` and `selectivecolor`;
//!   `weave` has no depth-specific code (bytewise plane copies).
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates (pseudocolor,
//!   maskedthreshold) and timeline `is_disabled` handling are not modelled
//!   by this crate's filter API: options apply at configure time. The
//!   `maskedthreshold` disabled path (clone of `source`) is therefore not
//!   implemented.
//! * `maskedthreshold` pairs `source`/`reference` frames by index (what the
//!   framesync `sync = 1` test does for equal-rate inputs). The reference
//!   frame is supplied through [`MaskedThresholdFilter::set_reference`].
//! * `phase` keeps one previous frame and analyses plane 0 only, exactly
//!   like upstream. `AUTO`/`AUTO_ANALYZE` read the input frame's
//!   `AV_FRAME_FLAG_INTERLACED`/`AV_FRAME_FLAG_TOP_FIELD_FIRST` flags; the
//!   8-bit analysis accumulator is a C `int`, so the sums wrap like C
//!   (`wrapping_*`).
//! * `pseudocolor` evaluates the `c0..c3` expressions through
//!   `rustmpeg_util::eval` (`av_expr_parse`/`av_expr_eval`) for all 65536
//!   LUT entries, like upstream (only the first 256 are reachable at 8-bit).
//!   Polynomial preset curves use `f64::powf` for C `pow()`; the curve
//!   `sin`/`cos` calls map to the same libm.
//! * `selectivecolor`'s option strings are parsed with `av_strtod`
//!   (`sscanf("%f %f %f %f")` prefix semantics); `lrintf` maps to
//!   `f32::round_ties_even`. `psfile` is read at configure time. The
//!   frame-writable `direct` path and the copy path produce identical
//!   pixels, so the port always works on an owned copy with `direct`
//!   semantics.
//! * `weave`/`doubleweave` keep one previous frame; plain `weave` outputs
//!   one frame per input pair, `doubleweave` one per input after the first.
//!   The half-frame odd-height `compensation` row drop is ported literally.
//!   `first_frame` delays are modelled with `AVERROR(EAGAIN)` on the
//!   single-frame path and with [`StreamFilter`] on the stream path.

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
    clippy::never_loop
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::eval::{av_expr_eval, av_expr_parse, av_strtod};
use rustmpeg_util::frame_flag;
use rustmpeg_util::mathematics::AvRounding;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_clip_uint8, av_frame_copy_props, av_image_fill_linesizes,
    av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale_rnd,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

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

/// `av_clipf` (NaN passes through, like the C comparisons).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clipd`.
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// =================================================================== weave

/// `vf_weave.c` - weave input video fields into frames (the `doubleweave`
/// variant is enabled through [`WeaveFilter::double_weave`]).
pub struct WeaveFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `first_field` (`top`/`t` = 0, `bottom`/`b` = 1).
    pub first_field: i32,
    /// Set for the `doubleweave` filter (upstream checks the filter name).
    pub double_weave: bool,
    nb_planes: usize,
    planeheight: [i32; 4],
    outheight: [i32; 4],
    linesize: [i32; 4],
    prev: Option<AVFrame>,
    /// `frame_count_out` of the input link *before* the current frame.
    frame_count: i64,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl WeaveFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_named(args, false)
    }

    pub fn parse_named(args: &str, double_weave: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            first_field: 0,
            double_weave,
            nb_planes: 0,
            planeheight: [0; 4],
            outheight: [0; 4],
            linesize: [0; 4],
            prev: None,
            frame_count: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["first_field"], |k, v| {
            match k {
                "first_field" => {
                    s.first_field = parse_int_named(
                        v,
                        &[("top", 0), ("t", 0), ("bottom", 1), ("b", 1)],
                        0.0,
                        1.0,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_props_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if d.flags & (AV_PIX_FMT_FLAG_PALETTE | AV_PIX_FMT_FLAG_HWACCEL) != 0 {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.outheight[1] = ceil_rshift(2 * h, d.log2_chroma_h);
        self.outheight[2] = self.outheight[1];
        self.outheight[0] = 2 * h;
        self.outheight[3] = 2 * h;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `weave_slice` with a single slice job.
    fn weave_frame(&mut self, r#in: &AVFrame) -> Result<AVFrame, i32> {
        let mut out = alloc_video_frame(self.format, self.w, 2 * self.h)?;
        av_frame_copy_props(&mut out, r#in);
        let prev = self.prev.as_ref().ok_or(EINVAL)?;
        let weave = self.double_weave && (self.frame_count & 1) == 0;
        let field1 = if weave {
            self.first_field
        } else {
            1 - self.first_field
        };
        let field2 = if weave {
            1 - self.first_field
        } else {
            self.first_field
        };
        for i in 0..self.nb_planes {
            let height = self.planeheight[i];
            let start = 0i32;
            let end = height;
            let compensation = i32::from(2 * end > self.outheight[i]);
            let out_ls = out.linesize[i].max(0) as usize;
            let in_ls = r#in.linesize[i].max(0) as usize;
            let prev_ls = prev.linesize[i].max(0) as usize;
            let bytewidth = self.linesize[i].max(0) as usize;
            let rows1 = (end - start - compensation * field1).max(0) as usize;
            let dst_off = out_ls * field1 as usize + out_ls * start as usize * 2;
            {
                let plen = out.plane(i).len();
                let dst = &mut out.plane_mut(i)[dst_off.min(plen)..];
                copy_plane(dst, out_ls * 2, r#in.plane(i), in_ls, bytewidth, rows1);
            }
            let rows2 = (end - start - compensation * field2).max(0) as usize;
            let dst_off = out_ls * field2 as usize + out_ls * start as usize * 2;
            {
                let plen = out.plane(i).len();
                let dst = &mut out.plane_mut(i)[dst_off.min(plen)..];
                copy_plane(dst, out_ls * 2, prev.plane(i), prev_ls, bytewidth, rows2);
            }
        }
        out.pts = if self.double_weave {
            prev.pts
        } else {
            r#in.pts / 2
        };
        out.flags |= frame_flag::INTERLACED;
        if self.first_field != 0 {
            out.flags &= !frame_flag::TOP_FIELD_FIRST;
        } else {
            out.flags |= frame_flag::TOP_FIELD_FIRST;
        }
        Ok(out)
    }
}

impl FilterInstance for WeaveFilter {
    fn name(&self) -> &str {
        "weave"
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
        if !self.configured {
            return Err(EINVAL);
        }
        if self.prev.is_none() {
            self.prev = Some(frame);
            self.frame_count += 1;
            return Err(EAGAIN);
        }
        let out = self.weave_frame(&frame)?;
        if self.double_weave {
            self.prev = Some(frame);
        } else {
            self.prev = None;
        }
        self.frame_count += 1;
        Ok(out)
    }
}

impl StreamFilter for WeaveFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        match self.filter_frame(link, frame) {
            Ok(f) => Ok(vec![f]),
            Err(EAGAIN) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =================================================================== phase

const PHASE_PROGRESSIVE: i32 = 0;
const PHASE_TOP_FIRST: i32 = 1;
const PHASE_BOTTOM_FIRST: i32 = 2;
const PHASE_TOP_FIRST_ANALYZE: i32 = 3;
const PHASE_BOTTOM_FIRST_ANALYZE: i32 = 4;
const PHASE_ANALYZE: i32 = 5;
const PHASE_FULL_ANALYZE: i32 = 6;
const PHASE_AUTO: i32 = 7;
const PHASE_AUTO_ANALYZE: i32 = 8;

const PHASE_MODE_NAMES: &[(&str, i64)] = &[
    ("p", 0),
    ("t", 1),
    ("b", 2),
    ("T", 3),
    ("B", 4),
    ("u", 5),
    ("U", 6),
    ("a", 7),
    ("A", 8),
];

/// 8-bit members of `vf_phase.c`'s `pix_fmts[]`.
const PHASE_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `vf_phase.c` - shift fields by one frame based on a detected phase.
pub struct PhaseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (`PhaseMode`).
    pub mode: i32,
    prev: Option<AVFrame>,
    nb_planes: usize,
    planeheight: [i32; 4],
    linesize: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl PhaseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: PHASE_AUTO_ANALYZE,
            prev: None,
            nb_planes: 0,
            planeheight: [0; 4],
            linesize: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["mode"], |k, v| {
            match k {
                "mode" => s.mode = parse_int_named(v, PHASE_MODE_NAMES, 0.0, 8.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// One `DIFF()` of `phase_template.c` (8-bit `int` accumulator).
    fn diff(a: &[u8], a0: i64, as_: i64, b: &[u8], b0: i64, bs: i64) -> i32 {
        let get = |s: &[u8], i: i64| -> i32 {
            if i >= 0 {
                s.get(i as usize).copied().map_or(0, i32::from)
            } else {
                0
            }
        };
        let t =
            (get(a, a0) - get(b, b0 + bs)).wrapping_mul(4) + get(a, a0 + as_ * 2) - get(b, b0 - bs);
        t.wrapping_mul(t)
    }

    /// `analyze_plane_8()` from `phase_template.c`.
    ///
    /// The `65536.0` initialisers for `mode <= BOTTOM_FIRST` are kept from
    /// the C template even though the mode selection below only reads them
    /// in the analysis branch (C leaves them dead too).
    #[allow(unused_assignments)]
    fn analyze_plane(&self, ctx_mode: i32, old: &AVFrame, new: &AVFrame) -> i32 {
        let mut mode = ctx_mode;
        if mode == PHASE_AUTO {
            mode = if new.flags & frame_flag::INTERLACED != 0 {
                if new.flags & frame_flag::TOP_FIELD_FIRST != 0 {
                    PHASE_TOP_FIRST
                } else {
                    PHASE_BOTTOM_FIRST
                }
            } else {
                PHASE_PROGRESSIVE
            };
        } else if mode == PHASE_AUTO_ANALYZE {
            mode = if new.flags & frame_flag::INTERLACED != 0 {
                if new.flags & frame_flag::TOP_FIELD_FIRST != 0 {
                    PHASE_TOP_FIRST_ANALYZE
                } else {
                    PHASE_BOTTOM_FIRST_ANALYZE
                }
            } else {
                PHASE_FULL_ANALYZE
            };
        }

        let mut bdiff: f64;
        let mut pdiff: f64;
        let mut tdiff: f64;
        if mode <= PHASE_BOTTOM_FIRST {
            bdiff = 65536.0;
            pdiff = 65536.0;
            tdiff = 65536.0;
        } else {
            let factor = 1.0 / (25.0 * f64::from(1 << 0) * f64::from(1 << 0));
            let ns = i64::from(new.linesize[0]);
            let os = i64::from(old.linesize[0]);
            let n = new.plane(0);
            let o = old.plane(0);
            let h = new.height;
            let w = new.width;
            let mut bdif: i32;
            let mut tdif: i32;
            let mut pdif: i32;
            let mut top = 0i32;
            let end = i64::from(h - 2) * ns;
            let mut nptr = ns;
            let mut optr = os;
            bdiff = 0.0;
            pdiff = 0.0;
            tdiff = 0.0;
            while nptr < end {
                pdif = 0;
                tdif = 0;
                bdif = 0;
                match mode {
                    PHASE_TOP_FIRST_ANALYZE => {
                        if top != 0 {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                tdif = tdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                            }
                        } else {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                tdif = tdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        }
                    }
                    PHASE_BOTTOM_FIRST_ANALYZE => {
                        if top != 0 {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                bdif = bdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        } else {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                bdif = bdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                            }
                        }
                    }
                    PHASE_ANALYZE => {
                        if top != 0 {
                            for i in 0..w {
                                tdif = tdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                                bdif = bdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        } else {
                            for i in 0..w {
                                bdif = bdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                                tdif = tdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        }
                    }
                    PHASE_FULL_ANALYZE => {
                        if top != 0 {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                tdif = tdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                                bdif = bdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        } else {
                            for i in 0..w {
                                pdif = pdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                                bdif = bdif.wrapping_add(Self::diff(
                                    n,
                                    nptr + i as i64,
                                    ns,
                                    o,
                                    optr + i as i64,
                                    os,
                                ));
                                tdif = tdif.wrapping_add(Self::diff(
                                    o,
                                    optr + i as i64,
                                    os,
                                    n,
                                    nptr + i as i64,
                                    ns,
                                ));
                            }
                        }
                    }
                    _ => return PHASE_PROGRESSIVE,
                }
                pdiff += f64::from(pdif);
                tdiff += f64::from(tdif);
                bdiff += f64::from(bdif);
                // the C inner loop advances nptr/optr once per pixel; fold
                // that into the row advance (nptr += w; nptr += ns - w).
                nptr += ns;
                optr += os;
                top ^= 1;
            }

            let scale = 1.0 / f64::from(w.wrapping_mul(h - 3)) * factor;
            pdiff *= scale;
            tdiff *= scale;
            bdiff *= scale;

            if mode == PHASE_TOP_FIRST_ANALYZE {
                bdiff = 65536.0;
            } else if mode == PHASE_BOTTOM_FIRST_ANALYZE {
                tdiff = 65536.0;
            } else if mode == PHASE_ANALYZE {
                pdiff = 65536.0;
            }

            if bdiff < pdiff && bdiff < tdiff {
                mode = PHASE_BOTTOM_FIRST;
            } else if tdiff < pdiff && tdiff < bdiff {
                mode = PHASE_TOP_FIRST;
            } else {
                mode = PHASE_PROGRESSIVE;
            }
        }

        mode
    }
}

impl FilterInstance for PhaseFilter {
    fn name(&self) -> &str {
        "phase"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, PHASE_FORMATS8) {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &frame);
        let first = self.prev.is_none();
        let mode = if first {
            PHASE_PROGRESSIVE
        } else {
            let prev = self.prev.as_ref().ok_or(EINVAL)?;
            self.analyze_plane(self.mode, prev, &frame)
        };
        let prev: &AVFrame = self.prev.as_ref().unwrap_or(&frame);
        for plane in 0..self.nb_planes {
            let src = frame.plane(plane);
            let old = prev.plane(plane);
            let src_ls = frame.linesize[plane].max(0) as usize;
            let old_ls = prev.linesize[plane].max(0) as usize;
            let dst_ls = out.linesize[plane].max(0) as usize;
            let len = self.linesize[plane].max(0) as usize;
            let rows = self.planeheight[plane].max(0) as usize;
            let dst = out.plane_mut(plane);
            let mut top = 1i32;
            for y in 0..rows {
                let take_old = mode
                    == if top != 0 {
                        PHASE_BOTTOM_FIRST
                    } else {
                        PHASE_TOP_FIRST
                    };
                let s = if take_old { old } else { src };
                let s_ls = if take_old { old_ls } else { src_ls };
                let s0 = y * s_ls;
                let d0 = y * dst_ls;
                if d0 + len <= dst.len() && s0 + len <= s.len() {
                    dst[d0..d0 + len].copy_from_slice(&s[s0..s0 + len]);
                }
                top ^= 1;
            }
        }
        self.prev = Some(frame);
        Ok(out)
    }
}

// ======================================================== maskedthreshold

/// 8-bit members of `vf_maskedthreshold.c`'s `pix_fmts[]`.
const MASKEDTHRESHOLD_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

const MODE_NAMES_ABS_DIFF: &[(&str, i64)] = &[("abs", 0), ("diff", 1)];

/// `threshold8_diff()`.
fn threshold8_diff(src: &[u8], reference: &[u8], dst: &mut [u8], threshold: i32, w: usize) {
    for x in 0..w {
        let r = i32::from(reference[x]);
        let s = i32::from(src[x]);
        dst[x] = if r - s <= threshold {
            (r - threshold).max(0) as u8
        } else {
            src[x]
        };
    }
}

/// `threshold8_abs()`.
fn threshold8_abs(src: &[u8], reference: &[u8], dst: &mut [u8], threshold: i32, w: usize) {
    for x in 0..w {
        let r = i32::from(reference[x]);
        let s = i32::from(src[x]);
        dst[x] = if (s - r).abs() <= threshold {
            src[x]
        } else {
            reference[x]
        };
    }
}

/// `vf_maskedthreshold.c` - pick pixels comparing the absolute difference of
/// two streams with a threshold (inputs `source` and `reference`).
pub struct MaskedThresholdFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold` (default 1).
    pub threshold: i32,
    /// `planes` bitmask (default 0xF).
    pub planes: i32,
    /// `mode` (`abs` = 0, `diff` = 1).
    pub mode: i32,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    nb_planes: usize,
    /// Sample depth of the configured format.
    pub depth: i32,
    reference: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MaskedThresholdFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("source", MEDIA_VIDEO),
                FilterPad::new("reference", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 1,
            planes: 0xF,
            mode: 0,
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            depth: 0,
            reference: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["threshold", "planes", "mode"], |k, v| {
            match k {
                "threshold" => {
                    s.threshold = parse_int_opt(v, 0.0, f64::from(u16::MAX))? as i32;
                }
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                "mode" => s.mode = parse_int_named(v, MODE_NAMES_ABS_DIFF, 0.0, 1.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input` on the `source` link.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, MASKEDTHRESHOLD_FORMATS8) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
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

    /// Store the `reference` input frame for the next [`Self::filter_frame`]
    /// call (the framesync `sync = 1` pairing).
    pub fn set_reference(&mut self, frame: AVFrame) {
        self.reference = Some(frame);
    }

    /// `config_output`'s dimension check between the two inputs.
    fn check_reference(&self, reference: &AVFrame) -> Result<(), i32> {
        if reference.width != self.w || reference.height != self.h {
            return Err(EINVAL);
        }
        Ok(())
    }
}

impl FilterInstance for MaskedThresholdFilter {
    fn name(&self) -> &str {
        "maskedthreshold"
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

    /// `process_frame` + `threshold_slice` with a single slice job; the
    /// reference frame comes from [`Self::set_reference`].
    fn filter_frame(&mut self, _link: &Link, src: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let reference = self.reference.take().ok_or(EINVAL)?;
        self.check_reference(&reference)?;
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &src);
        for p in 0..self.nb_planes {
            let h = self.planeheight[p].max(0) as usize;
            let src_ls = src.linesize[p].max(0) as usize;
            let ref_ls = reference.linesize[p].max(0) as usize;
            let dst_ls = out.linesize[p].max(0) as usize;
            if (1i32 << p) & self.planes == 0 {
                let bytewidth = self.linesize[p].max(0) as usize;
                copy_plane(
                    out.plane_mut(p),
                    dst_ls,
                    reference.plane(p),
                    ref_ls,
                    bytewidth,
                    h,
                );
                continue;
            }
            let w = self.planewidth[p].max(0) as usize;
            let s_plane = src.plane(p);
            let r_plane = reference.plane(p);
            let d_plane = out.plane_mut(p);
            for y in 0..h {
                let s0 = y * src_ls;
                let r0 = y * ref_ls;
                let d0 = y * dst_ls;
                if s0 + w > s_plane.len() || r0 + w > r_plane.len() || d0 + w > d_plane.len() {
                    break;
                }
                if self.mode != 0 {
                    threshold8_diff(
                        &s_plane[s0..],
                        &r_plane[r0..],
                        &mut d_plane[d0..],
                        self.threshold,
                        w,
                    );
                } else {
                    threshold8_abs(
                        &s_plane[s0..],
                        &r_plane[r0..],
                        &mut d_plane[d0..],
                        self.threshold,
                        w,
                    );
                }
            }
        }
        out.pts = src.pts;
        Ok(out)
    }
}

// ======================================================== selectivecolor

const R: usize = 0;
const G: usize = 1;
const B: usize = 2;

const RANGE_REDS: usize = 0;
const RANGE_YELLOWS: usize = 1;
const RANGE_GREENS: usize = 2;
const RANGE_CYANS: usize = 3;
const RANGE_BLUES: usize = 4;
const RANGE_MAGENTAS: usize = 5;
const RANGE_WHITES: usize = 6;
const RANGE_NEUTRALS: usize = 7;
const RANGE_BLACKS: usize = 8;
const NB_RANGES: usize = 9;

const CORRECTION_METHOD_ABSOLUTE: i32 = 0;
const CORRECTION_METHOD_RELATIVE: i32 = 1;

const SELECTIVECOLOR_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0",
];

const CORRECTION_METHOD_NAMES: &[(&str, i64)] = &[("absolute", 0), ("relative", 1)];

#[derive(Clone, Copy, PartialEq, Eq)]
enum RangeScale {
    Rgb,
    Cmy,
    Whites8,
    Neutrals8,
    Blacks8,
}

struct ProcessRange {
    range_id: usize,
    mask: u32,
    get_scale: RangeScale,
}

/// `mid_pred()` from libavcodec/mathops.h (median of three).
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if b > a {
        if c > b {
            b
        } else if c > a {
            c
        } else {
            a
        }
    } else if c > b {
        if c > a { a } else { c }
    } else {
        b
    }
}

/// `get_rgb_scale()`.
fn get_rgb_scale(r: i32, g: i32, b: i32, _min_val: i32, max_val: i32) -> i32 {
    max_val - mid_pred(r, g, b)
}

/// `get_cmy_scale()`.
fn get_cmy_scale(r: i32, g: i32, b: i32, min_val: i32, _max_val: i32) -> i32 {
    mid_pred(r, g, b) - min_val
}

/// `get_neutrals_scale8()`.
fn get_neutrals_scale8(_r: i32, _g: i32, _b: i32, min_val: i32, max_val: i32) -> i32 {
    ((255 * 2 - ((max_val << 1) - 255).abs() - ((min_val << 1) - 255).abs()) + 1) >> 1
}

/// `get_whites_scale8()`.
fn get_whites_scale8(_r: i32, _g: i32, _b: i32, min_val: i32, _max_val: i32) -> i32 {
    (min_val << 1) - 255
}

/// `get_blacks_scale8()`.
fn get_blacks_scale8(_r: i32, _g: i32, _b: i32, _min_val: i32, max_val: i32) -> i32 {
    255 - (max_val << 1)
}

/// `comp_adjust()` (8-bit).
fn comp_adjust(scale: i32, value: f32, adjust: f32, k: f32, correction_method: i32) -> i32 {
    let min = -value;
    let max = 1.0f32 - value;
    let mut res = (-1.0f32 - adjust) * k - adjust;
    if correction_method == CORRECTION_METHOD_RELATIVE {
        res *= max;
    }
    // lrintf: round to nearest, ties to even (default rounding mode).
    (av_clipf(res, min, max) * scale as f32).round_ties_even() as i32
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
    if map[0] == map[1]
        || map[1] == map[2]
        || map[2] == map[0]
        || map[0] == map[3]
        || map[1] == map[3]
        || map[2] == map[3]
    {
        return Err(EINVAL);
    }
    Ok(map)
}

/// `sscanf(str, "%f %f %f %f", ...)` prefix semantics (via `av_strtod`).
fn sscanf_floats(s: &str, dst: &mut [f32; 4]) {
    let mut rest = s;
    for slot in dst.iter_mut() {
        rest = rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
        if rest.is_empty() {
            break;
        }
        let mut consumed = 0usize;
        let v = av_strtod(rest, Some(&mut consumed));
        if consumed == 0 {
            break;
        }
        *slot = v as f32;
        rest = &rest[consumed..];
    }
}

/// `vf_selectivecolor.c` - apply CMYK adjustments to specific color ranges.
pub struct SelectiveColorFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `correction_method` (`absolute` = 0, `relative` = 1).
    pub correction_method: i32,
    /// Raw string values of the nine range options (AVOption storage).
    pub opt_cmyk_adjust: [Option<String>; NB_RANGES],
    /// Parsed adjustments.
    pub cmyk_adjust: [[f32; 4]; NB_RANGES],
    process_ranges: Vec<ProcessRange>,
    /// `psfile` option.
    pub psfile: Option<String>,
    rgba_map: [u8; 4],
    is_16bit: bool,
    step: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl SelectiveColorFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            correction_method: CORRECTION_METHOD_ABSOLUTE,
            opt_cmyk_adjust: Default::default(),
            cmyk_adjust: [[0.0; 4]; NB_RANGES],
            process_ranges: Vec::new(),
            psfile: None,
            rgba_map: [0, 1, 2, 3],
            is_16bit: false,
            step: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "correction_method",
                "reds",
                "yellows",
                "greens",
                "cyans",
                "blues",
                "magentas",
                "whites",
                "neutrals",
                "blacks",
                "psfile",
            ],
            |k, v| {
                match k {
                    "correction_method" => {
                        s.correction_method =
                            parse_int_named(v, CORRECTION_METHOD_NAMES, 0.0, 1.0)? as i32;
                    }
                    "reds" => s.opt_cmyk_adjust[RANGE_REDS] = Some(strip_quotes(v)),
                    "yellows" => s.opt_cmyk_adjust[RANGE_YELLOWS] = Some(strip_quotes(v)),
                    "greens" => s.opt_cmyk_adjust[RANGE_GREENS] = Some(strip_quotes(v)),
                    "cyans" => s.opt_cmyk_adjust[RANGE_CYANS] = Some(strip_quotes(v)),
                    "blues" => s.opt_cmyk_adjust[RANGE_BLUES] = Some(strip_quotes(v)),
                    "magentas" => s.opt_cmyk_adjust[RANGE_MAGENTAS] = Some(strip_quotes(v)),
                    "whites" => s.opt_cmyk_adjust[RANGE_WHITES] = Some(strip_quotes(v)),
                    "neutrals" => s.opt_cmyk_adjust[RANGE_NEUTRALS] = Some(strip_quotes(v)),
                    "blacks" => s.opt_cmyk_adjust[RANGE_BLACKS] = Some(strip_quotes(v)),
                    "psfile" => s.psfile = Some(strip_quotes(v)),
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `register_range()`.
    fn register_range(&mut self, range_id: usize) -> Result<(), i32> {
        let cmyk = self.cmyk_adjust[range_id];
        if cmyk[0] != 0.0 || cmyk[1] != 0.0 || cmyk[2] != 0.0 || cmyk[3] != 0.0 {
            if cmyk.iter().any(|v| *v < -1.0 || *v > 1.0) {
                return Err(EINVAL);
            }
            let mask = 1u32 << range_id;
            let get_scale =
                if mask & ((1 << RANGE_REDS) | (1 << RANGE_GREENS) | (1 << RANGE_BLUES)) != 0 {
                    RangeScale::Rgb
                } else if mask & ((1 << RANGE_CYANS) | (1 << RANGE_MAGENTAS) | (1 << RANGE_YELLOWS))
                    != 0
                {
                    RangeScale::Cmy
                } else if mask & (1 << RANGE_WHITES) != 0 {
                    RangeScale::Whites8
                } else if mask & (1 << RANGE_NEUTRALS) != 0 {
                    RangeScale::Neutrals8
                } else {
                    RangeScale::Blacks8
                };
            self.process_ranges.push(ProcessRange {
                range_id,
                mask,
                get_scale,
            });
        }
        Ok(())
    }

    /// `parse_psfile()`.
    fn parse_psfile(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut buf = data;
        let read16 = |buf: &mut &[u8]| -> Result<i16, i32> {
            if buf.len() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let v = i16::from_be_bytes([buf[0], buf[1]]);
            *buf = &buf[2..];
            Ok(v)
        };
        let version = read16(&mut buf)?;
        if version != 1 {
            // upstream logs a warning only
        }
        self.correction_method = i32::from(read16(&mut buf)?);
        if self.correction_method as usize >= 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..4 {
            let _ = read16(&mut buf)?;
        }
        for i in 0..NB_RANGES {
            for k in 0..4 {
                let val = read16(&mut buf)?;
                self.cmyk_adjust[i][k] = f32::from(val) / 100.0;
            }
            self.register_range(i)?;
        }
        Ok(())
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, SELECTIVECOLOR_FORMATS8) {
            return Err(EINVAL);
        }
        self.is_16bit = d.comp[0].depth > 8;
        self.step =
            rustmpeg_util::av_get_padded_bits_per_pixel(format) >> (3 + i32::from(self.is_16bit));
        self.rgba_map = fill_rgba_map(&d)?;
        self.process_ranges.clear();
        if let Some(path) = self.psfile.clone() {
            let data = std::fs::read(&path).map_err(|_| EINVAL)?;
            self.parse_psfile(&data)?;
        } else {
            for i in 0..NB_RANGES {
                if let Some(text) = self.opt_cmyk_adjust[i].clone() {
                    let mut cmyk = self.cmyk_adjust[i];
                    sscanf_floats(&text, &mut cmyk);
                    self.cmyk_adjust[i] = cmyk;
                    self.register_range(i)?;
                }
            }
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// One row of the `selective_color_8()` template (direct/write path:
    /// source and destination are the same buffer, exactly like upstream
    /// when the frame is writable).
    fn process_row(&self, buf: &mut [u8], width: usize, step: usize) {
        let roffset = self.rgba_map[R] as usize;
        let goffset = self.rgba_map[G] as usize;
        let boffset = self.rgba_map[B] as usize;
        let mid = 128;
        let max = 255;
        let scale = 1.0f32 / max as f32;
        let mut x = 0usize;
        while x < width * step {
            let r = i32::from(buf[x + roffset]);
            let g = i32::from(buf[x + goffset]);
            let b = i32::from(buf[x + boffset]);
            let min_color = r.min(g).min(b);
            let max_color = r.max(g).max(b);
            let is_white = r > mid && g > mid && b > mid;
            let is_neutral = (r != 0 || g != 0 || b != 0) && (r != max || g != max || b != max);
            let is_black = r < mid && g < mid && b < mid;
            let range_flag: u32 = (u32::from(r == max_color) << RANGE_REDS)
                | (u32::from(r == min_color) << RANGE_CYANS)
                | (u32::from(g == max_color) << RANGE_GREENS)
                | (u32::from(g == min_color) << RANGE_MAGENTAS)
                | (u32::from(b == max_color) << RANGE_BLUES)
                | (u32::from(b == min_color) << RANGE_YELLOWS)
                | (u32::from(is_white) << RANGE_WHITES)
                | (u32::from(is_neutral) << RANGE_NEUTRALS)
                | (u32::from(is_black) << RANGE_BLACKS);
            let rnorm = r as f32 * scale;
            let gnorm = g as f32 * scale;
            let bnorm = b as f32 * scale;
            let mut adjust_r = 0i32;
            let mut adjust_g = 0i32;
            let mut adjust_b = 0i32;
            for pr in &self.process_ranges {
                if range_flag & pr.mask != 0 {
                    let sc = match pr.get_scale {
                        RangeScale::Rgb => get_rgb_scale(r, g, b, min_color, max_color),
                        RangeScale::Cmy => get_cmy_scale(r, g, b, min_color, max_color),
                        RangeScale::Whites8 => get_whites_scale8(r, g, b, min_color, max_color),
                        RangeScale::Neutrals8 => get_neutrals_scale8(r, g, b, min_color, max_color),
                        RangeScale::Blacks8 => get_blacks_scale8(r, g, b, min_color, max_color),
                    };
                    if sc > 0 {
                        let cmyk = self.cmyk_adjust[pr.range_id];
                        adjust_r +=
                            comp_adjust(sc, rnorm, cmyk[0], cmyk[3], self.correction_method);
                        adjust_g +=
                            comp_adjust(sc, gnorm, cmyk[1], cmyk[3], self.correction_method);
                        adjust_b +=
                            comp_adjust(sc, bnorm, cmyk[2], cmyk[3], self.correction_method);
                    }
                }
            }
            // direct path: only write when something changed
            if adjust_r != 0 || adjust_g != 0 || adjust_b != 0 {
                buf[x + roffset] = av_clip_uint8(r + adjust_r);
                buf[x + goffset] = av_clip_uint8(g + adjust_g);
                buf[x + boffset] = av_clip_uint8(b + adjust_b);
            }
            x += step;
        }
    }
}

impl FilterInstance for SelectiveColorFilter {
    fn name(&self) -> &str {
        "selectivecolor"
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
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = frame.clone_ref();
        out.make_writable();
        let step = self.step.max(1) as usize;
        let w = self.w.max(0) as usize;
        let h = self.h.max(0) as usize;
        let ls = out.linesize[0].max(0) as usize;
        let plane = out.plane_mut(0);
        for y in 0..h {
            let row = y * ls;
            if row + w * step > plane.len() {
                break;
            }
            self.process_row(&mut plane[row..row + w * step], w, step);
        }
        Ok(out)
    }
}

// ============================================================= pseudocolor

const PC_MAGMA: usize = 0;
const PC_INFERNO: usize = 1;
const PC_PLASMA: usize = 2;
const PC_VIRIDIS: usize = 3;
const PC_TURBO: usize = 4;
const PC_CIVIDIS: usize = 5;
const PC_SOLAR: usize = 6;
const PC_SPECTRAL: usize = 7;
const PC_COOL: usize = 8;
const PC_HEAT: usize = 9;
const PC_FIERY: usize = 10;
const PC_BLUES: usize = 11;
const PC_GREEN: usize = 12;
const PC_HELIX: usize = 13;

const PRESET_MAGMA: usize = 0;
const PRESET_INFERNO: usize = 1;
const PRESET_PLASMA: usize = 2;
const PRESET_VIRIDIS: usize = 3;
const PRESET_TURBO: usize = 4;
const PRESET_CIVIDIS: usize = 5;
const PRESET_RANGE1: usize = 6;
const PRESET_RANGE2: usize = 7;
const PRESET_SHADOWS: usize = 8;
const PRESET_HIGHLIGHTS: usize = 9;
const PRESET_SOLAR: usize = 10;
const PRESET_NOMINAL: usize = 11;
const PRESET_PREFERRED: usize = 12;
const PRESET_TOTAL: usize = 13;
const PRESET_SPECTRAL: usize = 14;
const PRESET_COOL: usize = 15;
const PRESET_HEAT: usize = 16;
const PRESET_FIERY: usize = 17;
const PRESET_BLUES: usize = 18;
const PRESET_GREEN: usize = 19;
const PRESET_HELIX: usize = 20;

const PSEUDOCOLOR_FORMATS8: &[&str] = &[
    "gray", "yuv420p", "yuva420p", "yuv422p", "yuva422p", "yuv444p", "gbrp", "yuva444p", "gbrap",
];

const PRESET_NAMES: &[(&str, i64)] = &[
    ("none", -1),
    ("magma", 0),
    ("inferno", 1),
    ("plasma", 2),
    ("viridis", 3),
    ("turbo", 4),
    ("cividis", 5),
    ("range1", 6),
    ("range2", 7),
    ("shadows", 8),
    ("highlights", 9),
    ("solar", 10),
    ("nominal", 11),
    ("preferred", 12),
    ("total", 13),
    ("spectral", 14),
    ("cool", 15),
    ("heat", 16),
    ("fiery", 17),
    ("blues", 18),
    ("green", 19),
    ("helix", 20),
];

const PC_VAR_NAMES: &[&str] = &[
    "w", "h", "val", "ymin", "umin", "vmin", "amin", "ymax", "umax", "vmax", "amax",
];
const VAR_W: usize = 0;
const VAR_H: usize = 1;
const VAR_VAL: usize = 2;
const VAR_YMIN: usize = 3;
const VAR_UMIN: usize = 4;
const VAR_VMIN: usize = 5;
const VAR_AMIN: usize = 6;
const VAR_YMAX: usize = 7;
const VAR_UMAX: usize = 8;
const VAR_VMAX: usize = 9;
const VAR_AMAX: usize = 10;
const VAR_VARS_NB: usize = 11;

/// LUT entries per component (`256 * 256` in upstream, all evaluated).
const PC_LUT_SIZE: usize = 256 * 256;

#[derive(Clone, Copy)]
enum CurveFun {
    Limit,
    Solar,
    CoolU,
    CoolV,
    HeatU,
    HeatV,
    FieryU,
    FieryV,
    HelixU,
    HelixV,
}

#[derive(Clone, Copy)]
struct Curve {
    coef: [[f64; 8]; 3],
    offset: [f64; 3],
    fun: [CurveFun; 3],
    yuv: bool,
}

#[derive(Clone, Copy)]
struct Fill {
    fill: [f32; 4],
}

#[derive(Clone, Copy)]
struct Range {
    start: AVRational,
    end: AVRational,
}

struct PresetData {
    ranges: Vec<Range>,
    curve: Option<Curve>,
    fills: Vec<Fill>,
}

const fn range(n0: i32, d0: i32, n1: i32, d1: i32) -> Range {
    Range {
        start: AVRational { num: n0, den: d0 },
        end: AVRational { num: n1, den: d1 },
    }
}

/// The `curves[]` table of vf_pseudocolor.c.
fn pc_curve(id: usize) -> Curve {
    match id {
        PC_MAGMA => Curve {
            coef: [
                [
                    -7.5631093e-16,
                    7.4289183e-13,
                    -2.8525484e-10,
                    5.4446085e-08,
                    -5.5596238e-06,
                    3.0569325e-04,
                    -2.3137421e-03,
                    1.2152095e-02,
                ],
                [
                    1.3217636e-15,
                    -1.2214648e-12,
                    4.4319712e-10,
                    -8.0197993e-08,
                    7.6598370e-06,
                    -3.6523704e-04,
                    8.4836670e-03,
                    -2.5536888e-02,
                ],
                [
                    -1.1446568e-15,
                    1.0013446e-12,
                    -3.5651575e-10,
                    6.6775016e-08,
                    -6.7120346e-06,
                    2.7346619e-04,
                    4.7969657e-03,
                    1.1971441e-02,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_INFERNO => Curve {
            coef: [
                [
                    -3.9848859e-18,
                    9.4821649e-14,
                    -6.7371977e-11,
                    1.8469937e-08,
                    -2.5359307e-06,
                    1.7959053e-04,
                    3.9782564e-04,
                    2.8845935e-04,
                ],
                [
                    6.8408539e-16,
                    -6.5499979e-13,
                    2.4562526e-10,
                    -4.5989298e-08,
                    4.5723324e-06,
                    -2.2111913e-04,
                    5.2023164e-03,
                    -1.1226064e-02,
                ],
                [
                    -2.9921470e-15,
                    2.5864165e-12,
                    -8.7403799e-10,
                    1.4713388e-07,
                    -1.2701505e-05,
                    4.5159935e-04,
                    3.1087989e-03,
                    1.9122831e-02,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_PLASMA => Curve {
            coef: [
                [
                    3.6196089e-16,
                    -3.3623041e-13,
                    1.2324010e-10,
                    -2.2769060e-08,
                    2.2297792e-06,
                    -1.2567829e-04,
                    9.9791629e-03,
                    5.7247918e-02,
                ],
                [
                    5.0262888e-16,
                    -5.3193896e-13,
                    2.2451715e-10,
                    -4.7529623e-08,
                    5.1374873e-06,
                    -2.3260136e-04,
                    3.1502825e-03,
                    1.5362491e-02,
                ],
                [
                    -1.7782261e-16,
                    2.2487839e-13,
                    -1.0610236e-10,
                    2.4112644e-08,
                    -2.6331623e-06,
                    8.9499751e-05,
                    2.1386328e-03,
                    5.3824268e-01,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_VIRIDIS => Curve {
            coef: [
                [
                    9.4850045e-16,
                    -8.6629383e-13,
                    3.0310944e-10,
                    -5.1340396e-08,
                    4.6024275e-06,
                    -2.2744239e-04,
                    4.5559993e-03,
                    2.5662350e-01,
                ],
                [
                    9.6461041e-17,
                    -6.9209477e-14,
                    1.7625397e-11,
                    -2.0229773e-09,
                    1.4900110e-07,
                    -1.9315187e-05,
                    5.8967339e-03,
                    3.9544827e-03,
                ],
                [
                    5.1785449e-16,
                    -3.6663004e-13,
                    1.0249990e-10,
                    -1.5431998e-08,
                    1.5007941e-06,
                    -1.2001502e-04,
                    7.6951526e-03,
                    3.2292815e-01,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_TURBO => Curve {
            coef: [
                [
                    -4.3683890e-15,
                    3.7020347e-12,
                    -1.1712592e-09,
                    1.6401790e-07,
                    -8.6842919e-06,
                    -1.8542465e-06,
                    8.4485325e-03,
                    1.6267077e-01,
                ],
                [
                    -4.0011069e-16,
                    2.7861423e-13,
                    -6.3388921e-11,
                    5.8872238e-09,
                    -5.4466522e-07,
                    1.8037114e-05,
                    1.0599869e-02,
                    7.6914696e-02,
                ],
                [
                    -2.8242609e-15,
                    2.9234108e-12,
                    -1.1726546e-09,
                    2.2552115e-07,
                    -2.0059387e-05,
                    5.0595552e-04,
                    1.7714932e-02,
                    2.7271836e-01,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_CIVIDIS => Curve {
            coef: [
                [
                    -9.5484131e-16,
                    9.6988184e-13,
                    -4.0058766e-10,
                    8.5743924e-08,
                    -9.9644797e-06,
                    5.9197908e-04,
                    -1.0361579e-02,
                    3.3164429e-02,
                ],
                [
                    1.2731941e-17,
                    -9.4238449e-15,
                    2.2808841e-12,
                    -1.1548296e-10,
                    -2.3888913e-08,
                    3.8986680e-06,
                    2.5879330e-03,
                    1.2769733e-01,
                ],
                [
                    4.6004608e-16,
                    -5.0686849e-13,
                    2.2753449e-10,
                    -5.3074099e-08,
                    6.7196096e-06,
                    -4.4120020e-04,
                    1.3435551e-02,
                    2.8293355e-01,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_SOLAR => Curve {
            coef: [
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.000001983938313,
                    -0.0007618323,
                    0.2,
                    -std::f64::consts::FRAC_PI_2,
                ],
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.000001983938313,
                    -0.0007618323,
                    0.2,
                    -std::f64::consts::FRAC_PI_2,
                ],
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.000001983938313,
                    -0.0007618323,
                    0.2,
                    -std::f64::consts::FRAC_PI_2,
                ],
            ],
            offset: [0.0, -9.0, 9.0],
            fun: [CurveFun::Solar, CurveFun::Solar, CurveFun::Solar],
            yuv: false,
        },
        PC_SPECTRAL => Curve {
            coef: [
                [
                    -1.6820e-15,
                    1.4982e-12,
                    -5.0442e-10,
                    8.0490e-08,
                    -6.1903e-06,
                    1.5821e-04,
                    6.4359e-03,
                    6.2887e-01,
                ],
                [
                    1.2526e-15,
                    -1.2203e-12,
                    4.7013e-10,
                    -8.9360e-08,
                    8.3839e-06,
                    -3.6642e-04,
                    1.4784e-02,
                    -9.8075e-03,
                ],
                [
                    1.4755e-15,
                    -1.6765e-12,
                    7.3188e-10,
                    -1.5522e-07,
                    1.6406e-05,
                    -7.7883e-04,
                    1.4502e-02,
                    2.1597e-01,
                ],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::Limit, CurveFun::Limit, CurveFun::Limit],
            yuv: false,
        },
        PC_COOL => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::CoolU, CurveFun::Limit, CurveFun::CoolV],
            yuv: true,
        },
        PC_HEAT => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::HeatU, CurveFun::Limit, CurveFun::HeatV],
            yuv: true,
        },
        PC_FIERY => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::FieryU, CurveFun::Limit, CurveFun::FieryV],
            yuv: true,
        },
        PC_BLUES => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::FieryV, CurveFun::Limit, CurveFun::FieryU],
            yuv: true,
        },
        PC_GREEN => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::FieryV, CurveFun::Limit, CurveFun::FieryV],
            yuv: true,
        },
        PC_HELIX => Curve {
            coef: [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 256.0, 0.0],
            ],
            offset: [0.0, 0.0, 0.0],
            fun: [CurveFun::HelixU, CurveFun::Limit, CurveFun::HelixV],
            yuv: true,
        },
        _ => unreachable_preset(),
    }
}

fn unreachable_preset() -> Curve {
    Curve {
        coef: [[0.0; 8]; 3],
        offset: [0.0; 3],
        fun: [CurveFun::Limit; 3],
        yuv: false,
    }
}

/// `presets[]` of vf_pseudocolor.c (ranges, curve id, fills).
fn pc_preset(p: usize) -> PresetData {
    let full = vec![range(0, 1, 1, 1)];
    let spec1_range = vec![
        range(0, 1, 16, 256),
        range(16, 256, 236, 256),
        range(236, 256, 256, 256),
    ];
    let spec2_range = vec![
        range(0, 1, 16, 256),
        range(16, 256, 22, 256),
        range(22, 256, 226, 256),
        range(226, 256, 236, 256),
        range(236, 256, 256, 256),
    ];
    let nominal_range = vec![
        range(0, 1, 4096, 65536),
        range(4096, 65536, 60161, 65536),
        range(60161, 65536, 1, 1),
    ];
    let preferred_range = vec![
        range(0, 1, 1280, 65536),
        range(1280, 65536, 62977, 65536),
        range(62977, 65536, 1, 1),
    ];
    let total_range = vec![
        range(0, 1, 256, 65536),
        range(256, 65536, 65280, 65536),
        range(65280, 65536, 1, 1),
    ];
    let shadows_range = vec![range(0, 1, 32, 256), range(32, 256, 256, 256)];
    let highlights_range = vec![
        range(0, 1, 214, 256),
        range(214, 256, 224, 256),
        range(224, 256, 256, 256),
    ];

    let spec1_fills = vec![
        Fill {
            fill: [0.5, 0.0, 0.5, 1.0],
        },
        Fill {
            fill: [-1.0, -1.0, -1.0, 1.0],
        },
        Fill {
            fill: [1.0, 0.0, 0.0, 1.0],
        },
    ];
    let spec2_fills = vec![
        Fill {
            fill: [0.5, 0.0, 0.5, 1.0],
        },
        Fill {
            fill: [0.0, 1.0, 1.0, 1.0],
        },
        Fill {
            fill: [-1.0, -1.0, -1.0, 1.0],
        },
        Fill {
            fill: [1.0, 1.0, 0.0, 1.0],
        },
        Fill {
            fill: [1.0, 0.0, 0.0, 1.0],
        },
    ];
    let shadows_fills = vec![
        Fill {
            fill: [0.8, 0.4, 0.8, 1.0],
        },
        Fill {
            fill: [-1.0, -1.0, -1.0, 1.0],
        },
    ];
    let highlights_fills = vec![
        Fill {
            fill: [-1.0, -1.0, -1.0, 1.0],
        },
        Fill {
            fill: [1.0, 0.3, 0.6, 1.0],
        },
        Fill {
            fill: [1.0, 0.2, 0.5, 1.0],
        },
    ];

    match p {
        PRESET_MAGMA => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_MAGMA)),
            fills: vec![],
        },
        PRESET_INFERNO => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_INFERNO)),
            fills: vec![],
        },
        PRESET_PLASMA => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_PLASMA)),
            fills: vec![],
        },
        PRESET_VIRIDIS => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_VIRIDIS)),
            fills: vec![],
        },
        PRESET_TURBO => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_TURBO)),
            fills: vec![],
        },
        PRESET_CIVIDIS => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_CIVIDIS)),
            fills: vec![],
        },
        PRESET_RANGE1 => PresetData {
            ranges: spec1_range,
            curve: None,
            fills: spec1_fills,
        },
        PRESET_RANGE2 => PresetData {
            ranges: spec2_range,
            curve: None,
            fills: spec2_fills,
        },
        PRESET_SHADOWS => PresetData {
            ranges: shadows_range,
            curve: None,
            fills: shadows_fills,
        },
        PRESET_HIGHLIGHTS => PresetData {
            ranges: highlights_range,
            curve: None,
            fills: highlights_fills,
        },
        PRESET_SOLAR => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_SOLAR)),
            fills: vec![],
        },
        PRESET_NOMINAL => PresetData {
            ranges: nominal_range,
            curve: None,
            fills: spec1_fills,
        },
        PRESET_PREFERRED => PresetData {
            ranges: preferred_range,
            curve: None,
            fills: spec1_fills,
        },
        PRESET_TOTAL => PresetData {
            ranges: total_range,
            curve: None,
            fills: spec1_fills,
        },
        PRESET_SPECTRAL => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_SPECTRAL)),
            fills: vec![],
        },
        PRESET_COOL => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_COOL)),
            fills: vec![],
        },
        PRESET_HEAT => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_HEAT)),
            fills: vec![],
        },
        PRESET_FIERY => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_FIERY)),
            fills: vec![],
        },
        PRESET_BLUES => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_BLUES)),
            fills: vec![],
        },
        PRESET_GREEN => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_GREEN)),
            fills: vec![],
        },
        PRESET_HELIX => PresetData {
            ranges: full,
            curve: Some(pc_curve(PC_HELIX)),
            fills: vec![],
        },
        _ => PresetData {
            ranges: vec![],
            curve: None,
            fills: vec![],
        },
    }
}

fn pc_curve_fun(fun: CurveFun, x: f64) -> f64 {
    let pi = std::f64::consts::PI;
    match fun {
        CurveFun::Limit => av_clipd(x, 0.0, 1.0),
        CurveFun::Solar => 0.5 * x.sin() + 0.5,
        CurveFun::CoolU => 0.25 * (2.0 * x * pi - pi).sin() + 0.5,
        CurveFun::CoolV => 0.25 * (2.0 * x * pi).sin() + 0.5,
        CurveFun::HeatU => 0.25 * (2.0 * x * pi + pi).cos() + 0.75,
        CurveFun::HeatV => 0.25 * (2.0 * x * pi).sin() + 0.5,
        CurveFun::FieryU => 0.75 - 0.25 * (2.0 * x * pi).cos(),
        CurveFun::FieryV => 0.25 + 0.25 * (2.0 * x * pi).cos(),
        CurveFun::HelixU => 0.5 + 0.15 * (5.0 * x * pi + pi).sin(),
        CurveFun::HelixV => 0.5 + 0.15 * (6.0 * x * pi + std::f64::consts::FRAC_PI_2).cos(),
    }
}

/// `poly_eval()` - `pow(x, i)` maps to `f64::powf(i as f64)`.
fn poly_eval(poly: &[f64; 8], x: f64, fun: CurveFun) -> f64 {
    let mut res = 0.0;
    for i in 0..8 {
        res += x.powf(i as f64) * poly[7 - i];
    }
    pc_curve_fun(fun, res)
}

const fn rgb_to_y(r: f64, g: f64, b: f64) -> f64 {
    (0.21260 * 219.0 / 255.0) * r + (0.71520 * 219.0 / 255.0) * g + (0.07220 * 219.0 / 255.0) * b
}

const fn rgb_to_u(r: f64, g: f64, b: f64, max: f64) -> f64 {
    -(0.11457 * 224.0 / 255.0) * r - (0.38543 * 224.0 / 255.0) * g
        + (0.50000 * 224.0 / 255.0) * b
        + max * 0.5
}

const fn rgb_to_v(r: f64, g: f64, b: f64, max: f64) -> f64 {
    (0.50000 * 224.0 / 255.0) * r - (0.45415 * 224.0 / 255.0) * g - (0.04585 * 224.0 / 255.0) * b
        + max * 0.5
}

const WR: f64 = 0.2126;
const WB: f64 = 0.0722;
const WG: f64 = 1.0 - WR - WB;
const UMAX: f64 = 0.436;
const VMAX: f64 = 0.615;

fn yuv_to_r(y: f64, _u: f64, v: f64, max: f64) -> f64 {
    (y + v * (1.0 - WR) / VMAX) * max
}

fn yuv_to_g(y: f64, u: f64, v: f64, max: f64) -> f64 {
    (y - (u * WB * (1.0 - WB) / (UMAX * WG)) - (v * WR * (1.0 - WR) / (VMAX * WG))) * max
}

fn yuv_to_b(y: f64, u: f64, _v: f64, max: f64) -> f64 {
    (y + u * (1.0 - WB) / UMAX) * max
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PcFilter {
    Normal,
    F11,
    F11d,
    F10,
    F10d,
}

fn pc_lerpf(v0: f32, v1: f32, f: f32) -> f32 {
    v0 + (v1 - v0) * f
}

#[allow(clippy::too_many_arguments)]
fn pc_apply(
    max: i32,
    width: usize,
    height: usize,
    index: &[u8],
    src: &[u8],
    dst: &mut [u8],
    ilinesize: usize,
    slinesize: usize,
    dlinesize: usize,
    lut: &[f32],
    opacity: f32,
    kind: PcFilter,
) {
    let at = |s: &[u8], i: usize| -> u8 { s.get(i).copied().unwrap_or(0) };
    for y in 0..height {
        for x in 0..width {
            let idx = match kind {
                PcFilter::Normal => at(index, y * ilinesize + x),
                PcFilter::F11 => at(index, (y << 1) * ilinesize + (x << 1)),
                PcFilter::F11d => at(index, (y >> 1) * ilinesize + (x >> 1)),
                PcFilter::F10 => at(index, y * ilinesize + (x << 1)),
                PcFilter::F10d => at(index, y * ilinesize + (x >> 1)),
            };
            let v = lut[idx as usize] as i32;
            let s = at(src, y * slinesize + x);
            let d = y * dlinesize + x;
            if d < dst.len() {
                if v >= 0 && v <= max {
                    dst[d] = pc_lerpf(f32::from(s), v as f32, opacity) as u8;
                } else {
                    dst[d] = s;
                }
            }
        }
    }
}

/// `vf_pseudocolor.c` - make pseudocolored video frames.
pub struct PseudoColorFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `c0`..`c3` expression strings.
    pub comp_expr_str: [String; 4],
    /// `index`/`i`.
    pub index: i32,
    /// `preset`/`p`.
    pub preset: i32,
    /// `opacity`.
    pub opacity: f32,
    max: i32,
    nb_planes: usize,
    linesize: [i32; 4],
    width: [i32; 4],
    height: [i32; 4],
    var_values: [f64; VAR_VARS_NB],
    lut: [Vec<f32>; 4],
    filter: [PcFilter; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl PseudoColorFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            comp_expr_str: [
                "val".to_string(),
                "val".to_string(),
                "val".to_string(),
                "val".to_string(),
            ],
            index: 0,
            preset: -1,
            opacity: 1.0,
            max: 0,
            nb_planes: 0,
            linesize: [0; 4],
            width: [0; 4],
            height: [0; 4],
            var_values: [0.0; VAR_VARS_NB],
            lut: [
                vec![0.0; PC_LUT_SIZE],
                vec![0.0; PC_LUT_SIZE],
                vec![0.0; PC_LUT_SIZE],
                vec![0.0; PC_LUT_SIZE],
            ],
            filter: [PcFilter::Normal; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["c0", "c1", "c2", "c3", "index", "preset", "opacity"],
            |k, v| {
                match k {
                    "c0" => s.comp_expr_str[0] = strip_quotes(v),
                    "c1" => s.comp_expr_str[1] = strip_quotes(v),
                    "c2" => s.comp_expr_str[2] = strip_quotes(v),
                    "c3" => s.comp_expr_str[3] = strip_quotes(v),
                    "index" | "i" => s.index = parse_int_opt(v, 0.0, 3.0)? as i32,
                    "preset" | "p" => {
                        s.preset = parse_int_named(v, PRESET_NAMES, -1.0, 20.0)? as i32;
                    }
                    "opacity" => s.opacity = parse_float_opt(v, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input` (LUT construction included).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, PSEUDOCOLOR_FORMATS8) {
            return Err(EINVAL);
        }
        let rgb = d.flags & AV_PIX_FMT_FLAG_RGB != 0;
        let depth = d.comp[0].depth;
        self.max = (1 << depth) - 1;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        if self.index < 0 || self.index as usize >= self.nb_planes {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| EINVAL)?;
        self.height[1] = ceil_rshift(h, d.log2_chroma_h);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, d.log2_chroma_w);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;

        let shift = 1 << (depth - 8);
        self.var_values[VAR_W] = f64::from(w);
        self.var_values[VAR_H] = f64::from(h);
        self.var_values[VAR_YMIN] = f64::from(16 * shift);
        self.var_values[VAR_UMIN] = f64::from(16 * shift);
        self.var_values[VAR_VMIN] = f64::from(16 * shift);
        self.var_values[VAR_AMIN] = 0.0;
        self.var_values[VAR_YMAX] = f64::from(235 * shift);
        self.var_values[VAR_UMAX] = f64::from(240 * shift);
        self.var_values[VAR_VMAX] = f64::from(240 * shift);
        self.var_values[VAR_AMAX] = f64::from(self.max);

        if self.preset < 0 {
            for color in 0..self.nb_planes {
                let mut expr =
                    av_expr_parse(&self.comp_expr_str[color], PC_VAR_NAMES, &[], &[], &[], &[])?;
                for val in 0..PC_LUT_SIZE {
                    self.var_values[VAR_VAL] = val as f64;
                    let mut opaque = ();
                    let res = av_expr_eval(&mut expr, &self.var_values, &mut opaque);
                    if res.is_nan() {
                        return Err(EINVAL);
                    }
                    self.lut[color][val] = res as f32;
                }
            }
        }

        if self.preset >= 0 {
            let pd = pc_preset(self.preset as usize);
            for seg in 0..pd.ranges.len() {
                let rstart = pd.ranges[seg].start;
                let rend = pd.ranges[seg].end;
                let start = av_rescale_rnd(
                    i64::from(self.max + 1),
                    i64::from(rstart.num),
                    i64::from(rstart.den),
                    AvRounding::Up,
                );
                let end = av_rescale_rnd(
                    i64::from(self.max + 1),
                    i64::from(rend.num),
                    i64::from(rend.den),
                    AvRounding::Up,
                );
                for i in start..end {
                    let i = i as usize;
                    if i >= PC_LUT_SIZE {
                        break;
                    }
                    if let Some(curve) = pd.curve {
                        let lf = i as f64 / f64::from(self.max) * 256.0;
                        let mut g = poly_eval(&curve.coef[1], lf + curve.offset[1], curve.fun[1]);
                        let mut b = poly_eval(&curve.coef[2], lf + curve.offset[2], curve.fun[2]);
                        let mut r = poly_eval(&curve.coef[0], lf + curve.offset[0], curve.fun[0]);
                        if !curve.yuv || !rgb {
                            g *= f64::from(self.max);
                            b *= f64::from(self.max);
                            r *= f64::from(self.max);
                        }
                        if !rgb && !curve.yuv {
                            let y = rgb_to_y(r, g, b);
                            let u = rgb_to_u(r, g, b, f64::from(self.max));
                            let v = rgb_to_v(r, g, b, f64::from(self.max));
                            r = v;
                            g = y;
                            b = u;
                        } else if rgb && curve.yuv {
                            let y = g;
                            let u = b - 0.5;
                            let v = r - 0.5;
                            r = av_clipd(
                                yuv_to_r(y, u, v, f64::from(self.max)),
                                0.0,
                                f64::from(self.max),
                            );
                            g = av_clipd(
                                yuv_to_g(y, u, v, f64::from(self.max)),
                                0.0,
                                f64::from(self.max),
                            );
                            b = av_clipd(
                                yuv_to_b(y, u, v, f64::from(self.max)),
                                0.0,
                                f64::from(self.max),
                            );
                        }
                        self.lut[0][i] = g as f32;
                        self.lut[1][i] = b as f32;
                        self.lut[2][i] = r as f32;
                        self.lut[3][i] = 1.0 * f64::from(self.max) as f32;
                    } else {
                        let fill = pd.fills[seg];
                        let mut g = f64::from(fill.fill[1]);
                        let mut b = f64::from(fill.fill[2]);
                        let mut r = f64::from(fill.fill[0]);
                        let a = f64::from(fill.fill[3]);
                        if g >= 0.0 && b >= 0.0 && r >= 0.0 {
                            g *= f64::from(self.max);
                            b *= f64::from(self.max);
                            r *= f64::from(self.max);
                            if !rgb {
                                let y = rgb_to_y(r, g, b);
                                let u = rgb_to_u(r, g, b, f64::from(self.max));
                                let v = rgb_to_v(r, g, b, f64::from(self.max));
                                r = v;
                                g = y;
                                b = u;
                            }
                        }
                        self.lut[0][i] = g as f32;
                        self.lut[1][i] = b as f32;
                        self.lut[2][i] = r as f32;
                        self.lut[3][i] = (a * f64::from(self.max)) as f32;
                    }
                }
            }
        }

        self.filter = [PcFilter::Normal; 4];
        match format {
            AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUVA444P | AV_PIX_FMT_GBRP | AV_PIX_FMT_GBRAP
            | AV_PIX_FMT_GRAY8 => {
                self.filter = [PcFilter::Normal; 4];
            }
            AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVA420P => match self.index {
                0 | 3 => {
                    self.filter[0] = PcFilter::Normal;
                    self.filter[3] = PcFilter::Normal;
                    self.filter[1] = PcFilter::F11;
                    self.filter[2] = PcFilter::F11;
                }
                1 | 2 => {
                    self.filter[0] = PcFilter::F11d;
                    self.filter[3] = PcFilter::F11d;
                    self.filter[1] = PcFilter::Normal;
                    self.filter[2] = PcFilter::Normal;
                }
                _ => {}
            },
            AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUVA422P => match self.index {
                0 | 3 => {
                    self.filter[0] = PcFilter::Normal;
                    self.filter[3] = PcFilter::Normal;
                    self.filter[1] = PcFilter::F10;
                    self.filter[2] = PcFilter::F10;
                }
                1 | 2 => {
                    self.filter[0] = PcFilter::F10d;
                    self.filter[3] = PcFilter::F10d;
                    self.filter[1] = PcFilter::Normal;
                    self.filter[2] = PcFilter::Normal;
                }
                _ => {}
            },
            _ => {}
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for PseudoColorFilter {
    fn name(&self) -> &str {
        "pseudocolor"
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

    /// `filter_slice` with a single slice job.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &frame);
        for plane in 0..self.nb_planes {
            let width = self.width[plane].max(0) as usize;
            let height = self.height[plane].max(0) as usize;
            let index_plane = self.index as usize;
            let ilinesize = frame.linesize[index_plane].max(0) as usize;
            let slinesize = frame.linesize[plane].max(0) as usize;
            let dlinesize = out.linesize[plane].max(0) as usize;
            pc_apply(
                self.max,
                width,
                height,
                frame.plane(index_plane),
                frame.plane(plane),
                out.plane_mut(plane),
                ilinesize,
                slinesize,
                dlinesize,
                &self.lut[plane],
                self.opacity,
                self.filter[plane],
            );
        }
        Ok(out)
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
        "maskedthreshold" => Ok(MaskedThresholdFilter::parse(args)? as Box<dyn FilterInstance>),
        "phase" => Ok(PhaseFilter::parse(args)? as Box<dyn FilterInstance>),
        "pseudocolor" => Ok(PseudoColorFilter::parse(args)? as Box<dyn FilterInstance>),
        "selectivecolor" => Ok(SelectiveColorFilter::parse(args)? as Box<dyn FilterInstance>),
        "weave" => Ok(WeaveFilter::parse(args)? as Box<dyn FilterInstance>),
        "doubleweave" => Ok(WeaveFilter::parse_named(args, true)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "weave" => Ok(WeaveFilter::parse(args)? as Box<dyn StreamFilter>),
        "doubleweave" => Ok(WeaveFilter::parse_named(args, true)? as Box<dyn StreamFilter>),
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
        l.time_base = AVRational::new(1, 1);
        l
    }

    #[test]
    fn options_and_ranges() {
        assert_eq!(
            MaskedThresholdFilter::parse("threshold=65536").err(),
            Some(EINVAL)
        );
        assert_eq!(
            MaskedThresholdFilter::parse("planes=16").err(),
            Some(EINVAL)
        );
        assert_eq!(
            MaskedThresholdFilter::parse("mode=nope").err(),
            Some(EINVAL)
        );
        let m = MaskedThresholdFilter::parse("7:3:diff").unwrap();
        assert_eq!(m.threshold, 7);
        assert_eq!(m.planes, 3);
        assert_eq!(m.mode, 1);

        assert_eq!(PhaseFilter::parse("mode=9").err(), Some(EINVAL));
        for (name, v) in PHASE_MODE_NAMES {
            assert_eq!(PhaseFilter::parse(name).unwrap().mode, *v as i32);
        }

        assert_eq!(WeaveFilter::parse("first_field=2").err(), Some(EINVAL));
        assert_eq!(
            WeaveFilter::parse("first_field=bottom")
                .unwrap()
                .first_field,
            1
        );
        assert_eq!(WeaveFilter::parse("b").unwrap().first_field, 1);
        assert_eq!(WeaveFilter::parse("t").unwrap().first_field, 0);

        assert_eq!(
            SelectiveColorFilter::parse("correction_method=2").err(),
            Some(EINVAL)
        );
        let sc = SelectiveColorFilter::parse("relative:reds='0.5 0 0 0'").unwrap();
        assert_eq!(sc.correction_method, CORRECTION_METHOD_RELATIVE);
        assert_eq!(sc.opt_cmyk_adjust[RANGE_REDS].as_deref(), Some("0.5 0 0 0"));

        assert_eq!(PseudoColorFilter::parse("index=4").err(), Some(EINVAL));
        assert_eq!(PseudoColorFilter::parse("preset=21").err(), Some(EINVAL));
        assert_eq!(PseudoColorFilter::parse("opacity=2").err(), Some(EINVAL));
        let pc = PseudoColorFilter::parse("preset=helix:opacity=0.5").unwrap();
        assert_eq!(pc.preset, PRESET_HELIX as i32);
        assert_eq!(pc.opacity, 0.5);
        let pc = PseudoColorFilter::parse("c0=val:c1=val*2").unwrap();
        assert_eq!(pc.comp_expr_str[1], "val*2");
    }

    #[test]
    fn accepted_formats() {
        for name in MASKEDTHRESHOLD_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = MaskedThresholdFilter::parse("").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "maskedthreshold {name}");
        }
        for name in PHASE_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = PhaseFilter::parse("").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "phase {name}");
        }
        for name in PSEUDOCOLOR_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = PseudoColorFilter::parse("preset=magma").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "pseudocolor {name}");
        }
        for name in SELECTIVECOLOR_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap_or_else(|| panic!("unknown {name}"));
            let mut f = SelectiveColorFilter::parse("reds='1 0 0 0'").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "selectivecolor {name}");
        }
        for name in ["yuv420p", "rgb24", "gray", "yuva420p", "nv12"] {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = WeaveFilter::parse("").unwrap();
            assert!(f.configure(&link(fmt)).is_ok(), "weave {name}");
        }
        // 8-bit only filters reject 10-bit input.
        for fmt in [AV_PIX_FMT_YUV420P10LE] {
            let mut f = MaskedThresholdFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)).unwrap_err(), EINVAL);
            let mut f = PhaseFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)).unwrap_err(), EINVAL);
            let mut f = PseudoColorFilter::parse("preset=magma").unwrap();
            assert_eq!(f.configure(&link(fmt)).unwrap_err(), EINVAL);
            let mut f = SelectiveColorFilter::parse("").unwrap();
            assert_eq!(f.configure(&link(fmt)).unwrap_err(), EINVAL);
        }
        // pseudocolor rejects an index past the plane count.
        let mut f = PseudoColorFilter::parse("index=1").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_GRAY8)).unwrap_err(), EINVAL);
        // selectivecolor accepts RGB formats only.
        let mut f = SelectiveColorFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap_err(), EINVAL);
        // weave rejects palette formats.
        let mut f = WeaveFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_PAL8)).unwrap_err(), EINVAL);
    }

    #[test]
    fn selectivecolor_option_parsing() {
        let mut f = SelectiveColorFilter::parse("reds='1 0 0 0'").unwrap();
        f.configure(&link(AV_PIX_FMT_RGB24)).unwrap();
        assert_eq!(f.cmyk_adjust[RANGE_REDS], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(f.process_ranges.len(), 1);
        assert!(matches!(f.process_ranges[0].get_scale, RangeScale::Rgb));

        // partial sscanf: only the first value is set
        let mut f = SelectiveColorFilter::parse("whites='0.5'").unwrap();
        f.configure(&link(AV_PIX_FMT_RGB24)).unwrap();
        assert_eq!(f.cmyk_adjust[RANGE_WHITES], [0.5, 0.0, 0.0, 0.0]);
        assert!(matches!(f.process_ranges[0].get_scale, RangeScale::Whites8));

        // out-of-range adjustment
        let mut f = SelectiveColorFilter::parse("reds='2 0 0 0'").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_RGB24)).unwrap_err(), EINVAL);

        // all-zero adjustments are not registered
        let mut f = SelectiveColorFilter::parse("reds='0 0 0 0'").unwrap();
        f.configure(&link(AV_PIX_FMT_RGB24)).unwrap();
        assert!(f.process_ranges.is_empty());
    }

    #[test]
    fn mid_pred_median() {
        for (a, b, c) in [(1, 2, 3), (3, 2, 1), (2, 3, 1), (5, 5, 1), (1, 5, 5)] {
            let mut v = [a, b, c];
            v.sort_unstable();
            assert_eq!(mid_pred(a, b, c), v[1]);
        }
    }

    #[test]
    fn registration() {
        for spec in [
            "maskedthreshold=threshold=5",
            "phase=mode=u",
            "pseudocolor=preset=magma",
            "selectivecolor=reds='1 0 0 0'",
            "weave=first_field=1",
            "doubleweave",
        ] {
            assert!(create_filter(spec).is_ok(), "{spec}");
        }
        assert!(create_stream_filter("weave").is_ok());
        assert!(create_stream_filter("doubleweave").is_ok());
        assert!(create_stream_filter("phase").is_err());
        assert!(create_filter("nope").is_err());
    }
}
