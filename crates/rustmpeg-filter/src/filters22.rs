//! Filter batch 22: atadenoise, bbox, bitplanenoise, blackframe and yadif
//! (wave-73).
//!
//! Clean-room ports of `libavfilter/vf_atadenoise.c`,
//! `libavfilter/vf_bbox.c` (with `libavfilter/bbox.c`),
//! `libavfilter/vf_bitplanenoise.c`, `libavfilter/vf_blackframe.c` and
//! `libavfilter/vf_yadif.c` (with `libavfilter/yadif_common.c`) against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING, and the system ffmpeg 9.1 on PATH exposes all five filters
//! (`atadenoise`, `bbox`, `bitplanenoise`, `blackframe`, `yadif`), so every
//! port has a live oracle. `vf_colorconstancy.c` (also suggested) is not
//! built into the oracle binary, so it was not selected. The five chosen
//! filters are deterministic scalar filters: three transform pixels
//! (`atadenoise`, `bitplanenoise` with `filter=1`, `yadif`) and two are
//! metadata-only detection filters whose frames pass through unchanged
//! (`bbox`, `blackframe`; their computed values are compared against the
//! oracle's own log lines).
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `atadenoise`:
//!   - `0a`/`1a`/`2a`/`3a` (float, default 0.02, range 0..0.3) - threshold A
//!     per plane.
//!   - `0b`/`1b`/`2b`/`3b` (float, default 0.04, range 0..5.0) - threshold B
//!     per plane.
//!   - `s` (int, default 9, range 5..129) - how many frames to use; an even
//!     value is rounded up to the next odd one (`size |= 1`).
//!   - `p` (flags, default 7, range 0..15) - plane bitmask.
//!   - `a` (int, default `p` = 0, range 0..1, unit `a`): `p` = parallel,
//!     `s` = serial (the help strings read "parallel"/"serial").
//!   - `0s`/`1s`/`2s`/`3s` (float, default INT16_MAX, range 0..INT16_MAX) -
//!     sigma per plane (selects the weighted row filter when below the
//!     default).
//!   - Positional: `0a 0b 1a 1b 2a 2b 3a 3b s p a 0s 1s 2s 3s`.
//! * `bbox`:
//!   - `min_val` (int, default 16, range 0..UINT16_MAX) - minimum luminance
//!     value for the bounding box.
//!   - Positional: `min_val`.
//! * `bitplanenoise`:
//!   - `bitplane` (int, default 1, range 1..16) - bit plane used for the
//!     noise measurement.
//!   - `filter` (bool, default 0, range 0..1) - show noisy pixels.
//!   - Positional: `bitplane filter`.
//! * `blackframe`:
//!   - `amount` (int, default 98, range 0..100) - percentage of pixels that
//!     must be below the threshold for the frame to count as black.
//!   - `threshold`/`thresh` (int, default 32, range 0..255) - pixel value
//!     below which a pixel is black. Both names write the same field.
//!   - Positional: `amount threshold thresh`.
//! * `yadif`:
//!   - `mode` (int, default `send_frame` = 0, range 0..3, unit `mode`):
//!     `send_frame`=0, `send_field`=1, `send_frame_nospatial`=2,
//!     `send_field_nospatial`=3.
//!   - `parity` (int, default `auto` = -1, range -1..1, unit `parity`):
//!     `tff`=0, `bff`=1, `auto`=-1.
//!   - `deint` (int, default `all` = 0, range 0..1, unit `deint`):
//!     `all`=0, `interlaced`=1.
//!   - Positional: `mode parity deint`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `atadenoise`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p
//!   yuvj420p yuvj422p yuvj440p yuvj444p yuvj411p gbrp yuva420p yuva422p
//!   yuva444p gbrap` (the 8-bit members of its `pix_fmts[]`; every 9..16-bit
//!   member is rejected, see limits).
//! * `bbox`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p
//!   yuvj422p yuvj440p yuvj444p yuvj411p yuva420p yuva422p yuva444p` (the
//!   8-bit members; all high-bit-depth members are rejected).
//! * `bitplanenoise`: `yuv444p yuv422p yuv420p yuv411p yuv440p yuvj422p
//!   yuvj444p yuvj420p yuvj411p yuvj440p gbrp gray` (the 8-bit members).
//! * `blackframe`: `yuv410p yuv420p gray nv12 nv21 yuv444p yuv422p yuv411p`
//!   (the whole upstream list is 8-bit, so nothing is skipped).
//! * `yadif`: `yuv420p yuv422p yuv444p yuv410p yuv411p yuv440p gray yuvj420p
//!   yuvj422p yuvj444p yuvj440p yuva420p yuva422p yuva444p gbrp gbrap` (the
//!   8-bit members; `gray16` and every 9..16-bit member are rejected).
//!
//! # Port notes / limits
//!
//! * All five filters implement their 8-bit paths only. The skipped template
//!   paths are: the `uint16_t` row variants of atadenoise
//!   (`filter_row16*`, `fweight_row16*`), `bbox_16` in bbox.c, the
//!   `uint16_t` branch of bitplanenoise, the 16-bit yadif line/edge
//!   functions (`filter_line_c_16bit`, `filter_edges_16bit`). Formats whose
//!   sample depth is above 8 are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates are not modelled by
//!   this crate's filter API: options apply at configure time.
//! * `atadenoise` buffers `s` frames in an `FFBufQueue` exactly like the C
//!   (including the `mid` cloned copies of the first frame and the
//!   `request_frame` drain at EOF). The 16-bit DSP selection is replaced by
//!   a depth check. `lrintf` is ported as `f32::round_ties_even`.
//! * `bbox` only inspects plane 0 (`ff_calculate_bounding_box`), like the C.
//!   The computed box is exposed as public fields and written to
//!   `AVFrame.metadata` under the upstream `lavfi.bbox.*` keys. When no
//!   pixel is above `min_val`, `has_bbox` stays false and no metadata is
//!   written (upstream also computes `w`/`h` from the uninitialised box but
//!   never uses them).
//! * `bitplanenoise` writes `lavfi.bitplanenoise.<plane>.<bitplane>` metadata
//!   (C `%f`, six decimals) and exposes the decoded values in `noise`.
//!   Widths below 2 are rejected at configure time: the upstream trailing
//!   edge check would read frame padding there, and this crate's frames are
//!   not padded.
//! * `blackframe` counts plane-0 pixels below `threshold`, computes
//!   `pblack = nblack * 100 / (w*h)` with unsigned arithmetic and writes
//!   `lavfi.blackframe.pblack` when the frame is black. `pblack` and
//!   `last_keyframe` are exposed as public fields; `av_get_picture_type_char`
//!   logging has no sink in this crate.
//! * `yadif` is a multi-output filter (field modes emit two frames per
//!   input) and buffers `prev`/`cur`/`next`; the exact behaviour is exposed
//!   through [`StreamFilter`]. The single-frame [`FilterInstance`] path
//!   returns the first output and `AVERROR(EAGAIN)` when the C filter would
//!   emit nothing. The upstream `request_frame` EOF drain (process the
//!   cloned last frame with `pts = next*2 - cur`) is ported as
//!   [`StreamFilter::flush`]. `AVFilterLink.frame_rate` and the CC FIFO
//!   (`ff_ccfifo_*`) are not modelled: [`YadifFilter`] exposes a public
//!   `frame_rate` field for bookkeeping and closed captions have no pixel
//!   effect. `fixstride` reallocates with tight linesizes (upstream uses
//!   the default aligned allocator); the active pixels are identical.
//! * Timeline support (`AVFILTER_FLAG_SUPPORT_TIMELINE_*`,
//!   `ctx->is_disabled`) and dynamic frame parameters are not modelled by
//!   this crate's filter API.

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
    clippy::assert_is_empty,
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
    clippy::upper_case_acronyms,
    clippy::field_reassign_with_default,
    clippy::while_immutable_condition,
    clippy::never_loop,
    clippy::ptr_arg
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AV_NOPTS_VALUE};
use rustmpeg_util::frame_flag;
use rustmpeg_util::opt::{av_dict_set, av_dict_set_int};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_desc_get, av_reduce, AVFrame,
    AVRational, PixDesc,
};
use std::collections::VecDeque;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

const AV_FRAME_FLAG_INTERLACED: i32 = frame_flag::INTERLACED;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = frame_flag::TOP_FIELD_FIRST;
const AV_FRAME_FLAG_KEY: i32 = frame_flag::KEY;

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

/// `AV_OPT_TYPE_BOOL` value parsing (`0`/`1`, with the `true`/`false` names).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Ok(parse_int_opt(t, 0.0, 1.0)? != 0),
    }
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

/// Walk `args` segment by segment with the exact shorthand rules of
/// `avfilter.c:process_options`: a bare segment takes the next positional
/// name; once an explicit `key=value` segment is seen all remaining
/// shorthand is rejected.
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

fn is_alpha_plane(d: &PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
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

/// Number of distinct data planes.
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

/// `AV_CEIL_RSHIFT` for the positive dimensions used here.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// Bytes needed to address a `w x h` region with stride `ls`.
fn plane_need(ls: usize, w: usize, h: usize) -> usize {
    if h == 0 {
        0
    } else {
        (h - 1) * ls + w
    }
}

/// Validated read-only view of one frame plane: data and stride.
fn plane_view(f: &AVFrame, p: usize, w: usize, h: usize) -> Result<(&[u8], usize), i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let ls = if ls_raw == 0 { w } else { ls_raw as usize };
    if ls < w || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    if data.len() < plane_need(ls, w, h) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((data, ls))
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
        f.buf[p] = Some(rustmpeg_util::AVBuffer::from_bytes(&vec![0u8; size]));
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
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// Format ids of a name list (descriptors known to this crate only).
fn format_ids(names: &[&str]) -> Vec<i32> {
    names
        .iter()
        .filter_map(|n| av_pix_fmt_from_name(n))
        .collect()
}

// ========================================================= bitplanenoise

/// 8-bit members of `vf_bitplanenoise.c`'s `pixfmts[]`.
const BPN_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv440p", "yuvj422p", "yuvj444p", "yuvj420p",
    "yuvj411p", "yuvj440p", "gbrp", "gray",
];

/// `vf_bitplanenoise.c` - measure bit plane noise (and optionally mark the
/// noisy pixels).
pub struct BitPlaneNoiseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `bitplane` (1..16, default 1).
    pub bitplane: i32,
    /// `filter` (bool, default false): write the noisy-pixel mask.
    pub filter: bool,
    nb_planes: usize,
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    depth: i32,
    /// Last frame's decoded `lavfi.bitplanenoise.*` values per plane.
    pub noise: [f64; 4],
    configured: bool,
}

impl BitPlaneNoiseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            bitplane: 1,
            filter: false,
            nb_planes: 0,
            planeheight: [0; 4],
            planewidth: [0; 4],
            depth: 0,
            noise: [0.0; 4],
            configured: false,
        });
        walk_opts(args, &["bitplane", "filter"], |key, val| {
            match key {
                "bitplane" => s.bitplane = parse_int_opt(val, 1.0, 16.0)? as i32,
                "filter" => s.filter = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, BPN_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if link.w < 2 || link.h < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        // desc->nb_components (not the plane count: nv12-style formats are
        // not in the list anyway).
        self.nb_planes = desc.nb_components.max(0) as usize;
        self.planeheight[1] = ceil_rshift(link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.depth = desc.comp[0].depth;
        self.configured = true;
        Ok(())
    }

    /// One `CHECK_BIT` step: the current sample is "noisy" when at least two
    /// of the three neighbours share its masked bit value. `base` is the
    /// row's byte offset inside `val`, so neighbour offsets may be negative.
    fn check_bit(
        val: &[u8],
        base: usize,
        dst: Option<&mut [u8]>,
        x: usize,
        a: isize,
        b: isize,
        c: isize,
        mask: u8,
        factor: u8,
    ) -> u32 {
        let center = val[base + x] & mask;
        let at = |off: isize| val[(base as isize + x as isize + off) as usize] & mask;
        let eq = u32::from(at(a) == center)
            + u32::from(at(b) == center)
            + u32::from(at(c) == center);
        let bit = u32::from(eq > 1);
        if let Some(dst) = dst {
            dst[x] = factor * bit as u8;
        }
        bit
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let mut out = if self.filter {
            alloc_video_frame(frame.format, frame.width, frame.height)?
        } else {
            frame.clone()
        };
        let mask = 1u8 << (self.bitplane - 1);
        let factor = ((1u32 << self.depth) - 1) as u8;
        for plane in 0..self.nb_planes {
            let w = self.planewidth[plane].max(0) as usize;
            let h = self.planeheight[plane].max(0) as usize;
            let linesize = if self.planeheight[plane] > 1 {
                frame.linesize[plane]
            } else {
                0
            };
            if linesize < 0 || w == 0 || h == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let linesize = linesize as isize;
            let dlinesize = out.linesize[plane].max(0) as usize;
            let val = frame.plane(plane);
            if val.len() < plane_need(linesize.max(0) as usize, w, h) {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut stats_plane = 0f32;
            // The destination plane is borrowed per row below; only the
            // filter=1 mode writes it.
            let mut dst_plane: Option<&mut [u8]> = if self.filter {
                Some(out.plane_mut(plane))
            } else {
                None
            };
            for y in 0..h.saturating_sub(1) {
                let base = y * linesize as usize;
                let dst_row = dst_plane
                    .as_deref_mut()
                    .map(|d| &mut d[y * dlinesize..][..w]);
                let mut dst_row = dst_row;
                stats_plane += Self::check_bit(
                    val,
                    base,
                    dst_row.as_deref_mut(),
                    0,
                    1,
                    1 + linesize,
                    linesize,
                    mask,
                    factor,
                ) as f32;
                for x in 1..w.saturating_sub(1) {
                    stats_plane += Self::check_bit(
                        val,
                        base,
                        dst_row.as_deref_mut(),
                        x,
                        -1,
                        1,
                        linesize,
                        mask,
                        factor,
                    ) as f32;
                }
                if w >= 2 {
                    stats_plane += Self::check_bit(
                        val,
                        base,
                        dst_row.as_deref_mut(),
                        w - 1,
                        -1,
                        -1 + linesize,
                        linesize,
                        mask,
                        factor,
                    ) as f32;
                }
            }
            // Last row: mirror the neighbours upwards.
            let y = h - 1;
            let base = y * linesize as usize;
            let dst_row = dst_plane
                .as_deref_mut()
                .map(|d| &mut d[y * dlinesize..][..w]);
            let mut dst_row = dst_row;
            stats_plane += Self::check_bit(
                val,
                base,
                dst_row.as_deref_mut(),
                0,
                1,
                1 - linesize,
                -linesize,
                mask,
                factor,
            ) as f32;
            for x in 1..w.saturating_sub(1) {
                stats_plane += Self::check_bit(
                    val,
                    base,
                    dst_row.as_deref_mut(),
                    x,
                    -1,
                    1,
                    -linesize,
                    mask,
                    factor,
                ) as f32;
            }
            if w >= 2 {
                stats_plane += Self::check_bit(
                    val,
                    base,
                    dst_row.as_deref_mut(),
                    w - 1,
                    -1,
                    -1 - linesize,
                    -linesize,
                    mask,
                    factor,
                ) as f32;
            }
            let frac = stats_plane / (w * h) as f32;
            let value = 1.0f64 - 2.0f64 * (f64::from(frac) - 0.5).abs();
            self.noise[plane] = value;
            let key = format!("lavfi.bitplanenoise.{plane}.{}", self.bitplane);
            av_dict_set(
                &mut out.metadata,
                Some(&key),
                Some(&format!("{value:.6}")),
                0,
            );
        }
        Ok(out)
    }
}

impl FilterInstance for BitPlaneNoiseFilter {
    fn name(&self) -> &str {
        "bitplanenoise"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(BPN_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.process(&frame)
    }
}

impl StreamFilter for BitPlaneNoiseFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================== bbox

/// 8-bit members of `vf_bbox.c`'s `pix_fmts[]`.
const BBOX_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
];

/// `FFBoundingBox` of `bbox.h`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FfBoundingBox {
    pub x1: i32,
    pub x2: i32,
    pub y1: i32,
    pub y2: i32,
}

/// `bbox_8()` of `bbox.c`: the 8-bit bounding-box scan of one plane.
pub fn bbox_8(
    bbox: &mut FfBoundingBox,
    data: &[u8],
    linesize: usize,
    w: usize,
    h: usize,
    min_val: i32,
) -> bool {
    if w == 0 || h == 0 || data.len() < plane_need(linesize, w, h) {
        return false;
    }
    let bright = |x: usize, y: usize| i32::from(data[y * linesize + x]) > min_val;
    // left bound
    let mut start_x = 0usize;
    'outl: while start_x < w {
        for y in 0..h {
            if bright(start_x, y) {
                break 'outl;
            }
        }
        start_x += 1;
    }
    if start_x == w {
        return false;
    }
    // right bound
    let mut end_x = w - 1;
    'outr: while end_x >= start_x {
        for y in 0..h {
            if bright(end_x, y) {
                break 'outr;
            }
        }
        if end_x == 0 {
            break;
        }
        end_x -= 1;
    }
    // top bound
    let mut start_y = 0usize;
    'outt: while start_y < h {
        for x in 0..w {
            if bright(x, start_y) {
                break 'outt;
            }
        }
        start_y += 1;
    }
    // bottom bound
    let mut end_y = h - 1;
    'outb: while end_y >= start_y {
        for x in 0..w {
            if bright(x, end_y) {
                break 'outb;
            }
        }
        if end_y == 0 {
            break;
        }
        end_y -= 1;
    }
    bbox.x1 = start_x as i32;
    bbox.y1 = start_y as i32;
    bbox.x2 = end_x as i32;
    bbox.y2 = end_y as i32;
    true
}

/// `vf_bbox.c` - compute the bounding box of the non-black area of each
/// frame (plane 0 only), attach it as metadata and pass the frame through.
pub struct BBoxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `min_val` (0..UINT16_MAX, default 16).
    pub min_val: i32,
    depth: i32,
    /// Whether the last frame contained a pixel above `min_val`.
    pub has_bbox: bool,
    pub x1: i32,
    pub x2: i32,
    pub y1: i32,
    pub y2: i32,
    pub w: i32,
    pub h: i32,
    configured: bool,
}

impl BBoxFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            min_val: 16,
            depth: 0,
            has_bbox: false,
            x1: 0,
            x2: 0,
            y1: 0,
            y2: 0,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["min_val"], |key, val| {
            match key {
                "min_val" => s.min_val = parse_int_opt(val, 0.0, 65535.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, BBOX_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.depth = desc.comp[0].depth;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for BBoxFilter {
    fn name(&self) -> &str {
        "bbox"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(BBOX_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        let (data, linesize) = plane_view(&frame, 0, w, h)?;
        let mut bx = FfBoundingBox::default();
        let has = bbox_8(&mut bx, data, linesize, w, h, self.min_val);
        self.has_bbox = has;
        if has {
            self.x1 = bx.x1;
            self.x2 = bx.x2;
            self.y1 = bx.y1;
            self.y2 = bx.y2;
            self.w = bx.x2 - bx.x1 + 1;
            self.h = bx.y2 - bx.y1 + 1;
            let meta = &mut frame.metadata;
            av_dict_set_int(meta, Some("lavfi.bbox.x1"), i64::from(bx.x1), 0);
            av_dict_set_int(meta, Some("lavfi.bbox.x2"), i64::from(bx.x2), 0);
            av_dict_set_int(meta, Some("lavfi.bbox.y1"), i64::from(bx.y1), 0);
            av_dict_set_int(meta, Some("lavfi.bbox.y2"), i64::from(bx.y2), 0);
            av_dict_set_int(meta, Some("lavfi.bbox.w"), i64::from(self.w), 0);
            av_dict_set_int(meta, Some("lavfi.bbox.h"), i64::from(self.h), 0);
        }
        Ok(frame)
    }
}

impl StreamFilter for BBoxFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================ blackframe

/// The exact (all 8-bit) `pix_fmts[]` list of `vf_blackframe.c`.
const BLACKFRAME_FORMATS: &[&str] = &[
    "yuv410p", "yuv420p", "gray", "nv12", "nv21", "yuv444p", "yuv422p", "yuv411p",
];

/// `vf_blackframe.c` - detect (almost) black frames.
pub struct BlackFrameFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `amount` (0..100, default 98).
    pub amount: i32,
    /// `threshold`/`thresh` (0..255, default 32).
    pub threshold: i32,
    /// Frame counter (`s->frame`, unsigned in the C).
    pub frame: u32,
    /// Frame number of the last received key frame.
    pub last_keyframe: u32,
    /// Percentage of black pixels of the last frame.
    pub pblack: u32,
    /// Whether the last frame passed the `amount` test.
    pub black: bool,
    configured: bool,
}

impl BlackFrameFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            amount: 98,
            threshold: 32,
            frame: 0,
            last_keyframe: 0,
            pblack: 0,
            black: false,
            configured: false,
        });
        walk_opts(args, &["amount", "threshold", "thresh"], |key, val| {
            match key {
                "amount" => s.amount = parse_int_opt(val, 0.0, 100.0)? as i32,
                "threshold" | "thresh" => {
                    s.threshold = parse_int_opt(val, 0.0, 255.0)? as i32
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, BLACKFRAME_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for BlackFrameFilter {
    fn name(&self) -> &str {
        "blackframe"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(BLACKFRAME_FORMATS)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        let (data, linesize) = plane_view(&frame, 0, w, h)?;
        // blackframe_slice(): count plane-0 samples below bthresh.
        let mut nblack: u32 = 0;
        let thresh = self.threshold;
        for y in 0..h {
            let row = &data[y * linesize..];
            for x in 0..w {
                nblack = nblack.wrapping_add(u32::from(i32::from(row[x]) < thresh));
            }
        }
        if frame.flags & AV_FRAME_FLAG_KEY != 0 {
            self.last_keyframe = self.frame;
        }
        let area = (w as u32).wrapping_mul(h as u32);
        let pblack = if area == 0 {
            0
        } else {
            nblack.wrapping_mul(100) / area
        };
        self.pblack = pblack;
        self.black = pblack >= self.amount as u32;
        if self.black {
            av_dict_set(
                &mut frame.metadata,
                Some("lavfi.blackframe.pblack"),
                Some(&pblack.to_string()),
                0,
            );
        }
        self.frame = self.frame.wrapping_add(1);
        Ok(frame)
    }
}

impl StreamFilter for BlackFrameFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =========================================================== atadenoise

/// `FF_BUFQUEUE_SIZE` of `vf_atadenoise.c`.
pub const ATADENOISE_SIZE_MAX: usize = 129;
const SIZE: usize = ATADENOISE_SIZE_MAX;

/// `PARALLEL`/`SERIAL` of `atadenoise.h`.
pub const ATADENOISE_PARALLEL: i32 = 0;
pub const ATADENOISE_SERIAL: i32 = 1;

/// 8-bit members of `vf_atadenoise.c`'s `pixel_fmts[]`.
const ATADENOISE_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

const INT16_MAX_F: f32 = 32767.0;

/// `filter_row8()`: unweighted average over the run of neighbours whose
/// cumulative difference stays below the thresholds.
fn ata_filter_row8(src: &[u8], dst: &mut [u8], srcf: &[&[u8]], w: usize, mid: usize, size: usize, thra: i32, thrb: i32) {
    let thra = thra as u32;
    let thrb = thrb as u32;
    for x in 0..w {
        let srcx = i32::from(src[x]);
        let mut lsumdiff = 0u32;
        let mut rsumdiff = 0u32;
        let mut sum = srcx as u32;
        let (mut l, mut r) = (0u32, 0u32);
        let mut j = mid as isize - 1;
        let mut i = mid + 1;
        while j >= 0 && i < size {
            let srcjx = i32::from(srcf[j as usize][x]);
            let ldiff = srcx.wrapping_sub(srcjx).unsigned_abs();
            lsumdiff = lsumdiff.wrapping_add(ldiff);
            if ldiff > thra || lsumdiff > thrb {
                break;
            }
            l += 1;
            sum = sum.wrapping_add(srcjx as u32);
            let srcix = i32::from(srcf[i][x]);
            let rdiff = srcx.wrapping_sub(srcix).unsigned_abs();
            rsumdiff = rsumdiff.wrapping_add(rdiff);
            if rdiff > thra || rsumdiff > thrb {
                break;
            }
            r += 1;
            sum = sum.wrapping_add(srcix as u32);
            j -= 1;
            i += 1;
        }
        dst[x] = (sum.wrapping_add((r + l + 1) >> 1) / (r + l + 1)) as u8;
    }
}

/// `filter_row8_serial()`.
fn ata_filter_row8_serial(src: &[u8], dst: &mut [u8], srcf: &[&[u8]], w: usize, mid: usize, size: usize, thra: i32, thrb: i32) {
    let thra = thra as u32;
    let thrb = thrb as u32;
    for x in 0..w {
        let srcx = i32::from(src[x]);
        let mut lsumdiff = 0u32;
        let mut rsumdiff = 0u32;
        let mut sum = srcx as u32;
        let (mut l, mut r) = (0u32, 0u32);
        for j in (0..mid).rev() {
            let srcjx = i32::from(srcf[j][x]);
            let ldiff = srcx.wrapping_sub(srcjx).unsigned_abs();
            lsumdiff = lsumdiff.wrapping_add(ldiff);
            if ldiff > thra || lsumdiff > thrb {
                break;
            }
            l += 1;
            sum = sum.wrapping_add(srcjx as u32);
        }
        for i in mid + 1..size {
            let srcix = i32::from(srcf[i][x]);
            let rdiff = srcx.wrapping_sub(srcix).unsigned_abs();
            rsumdiff = rsumdiff.wrapping_add(rdiff);
            if rdiff > thra || rsumdiff > thrb {
                break;
            }
            r += 1;
            sum = sum.wrapping_add(srcix as u32);
        }
        dst[x] = (sum.wrapping_add((r + l + 1) >> 1) / (r + l + 1)) as u8;
    }
}

/// `fweight_row8()`: Gaussian-weighted average with `lrintf`.
fn ata_fweight_row8(
    src: &[u8],
    dst: &mut [u8],
    srcf: &[&[u8]],
    w: usize,
    mid: usize,
    size: usize,
    thra: i32,
    thrb: i32,
    weights: &[f32],
) {
    let thra = thra as u32;
    let thrb = thrb as u32;
    for x in 0..w {
        let srcx = i32::from(src[x]);
        let mut lsumdiff = 0u32;
        let mut rsumdiff = 0u32;
        let mut sum = srcx as f32;
        let mut wsum = 1.0f32;
        let mut j = mid as isize - 1;
        let mut i = mid + 1;
        while j >= 0 && i < size {
            let jj = j as usize;
            let srcjx = i32::from(srcf[jj][x]);
            let ldiff = srcx.wrapping_sub(srcjx).unsigned_abs();
            lsumdiff = lsumdiff.wrapping_add(ldiff);
            if ldiff > thra || lsumdiff > thrb {
                break;
            }
            sum += srcjx as f32 * weights[jj];
            wsum += weights[jj];
            let srcix = i32::from(srcf[i][x]);
            let rdiff = srcx.wrapping_sub(srcix).unsigned_abs();
            rsumdiff = rsumdiff.wrapping_add(rdiff);
            if rdiff > thra || rsumdiff > thrb {
                break;
            }
            sum += srcix as f32 * weights[i];
            wsum += weights[i];
            j -= 1;
            i += 1;
        }
        dst[x] = (sum / wsum).round_ties_even() as u8;
    }
}

/// `fweight_row8_serial()`.
fn ata_fweight_row8_serial(
    src: &[u8],
    dst: &mut [u8],
    srcf: &[&[u8]],
    w: usize,
    mid: usize,
    size: usize,
    thra: i32,
    thrb: i32,
    weights: &[f32],
) {
    let thra = thra as u32;
    let thrb = thrb as u32;
    for x in 0..w {
        let srcx = i32::from(src[x]);
        let mut lsumdiff = 0u32;
        let mut rsumdiff = 0u32;
        let mut sum = srcx as f32;
        let mut wsum = 1.0f32;
        for j in (0..mid).rev() {
            let srcjx = i32::from(srcf[j][x]);
            let ldiff = srcx.wrapping_sub(srcjx).unsigned_abs();
            lsumdiff = lsumdiff.wrapping_add(ldiff);
            if ldiff > thra || lsumdiff > thrb {
                break;
            }
            sum += srcjx as f32 * weights[j];
            wsum += weights[j];
        }
        for i in mid + 1..size {
            let srcix = i32::from(srcf[i][x]);
            let rdiff = srcx.wrapping_sub(srcix).unsigned_abs();
            rsumdiff = rsumdiff.wrapping_add(rdiff);
            if rdiff > thra || rsumdiff > thrb {
                break;
            }
            sum += srcix as f32 * weights[i];
            wsum += weights[i];
        }
        dst[x] = (sum / wsum).round_ties_even() as u8;
    }
}

/// `vf_atadenoise.c` - adaptive temporal averaging denoiser.
pub struct AtaDenoiseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Threshold A per plane (`0a`..`3a`, default 0.02).
    pub fthra: [f32; 4],
    /// Threshold B per plane (`0b`..`3b`, default 0.04).
    pub fthrb: [f32; 4],
    /// Sigma per plane (`0s`..`3s`, default INT16_MAX).
    pub sigma: [f32; 4],
    /// `a` (0 = parallel, 1 = serial).
    pub algorithm: i32,
    /// `p` plane bitmask (default 7).
    pub planes: i32,
    /// `s` number of frames (default 9, forced odd).
    pub size: i32,
    pub mid: i32,
    pub radius: i32,
    thra: [i32; 4],
    thrb: [i32; 4],
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    linesizes: [i32; 4],
    weights: [[f32; SIZE]; 4],
    q: VecDeque<AVFrame>,
    available: i32,
    configured: bool,
}

impl AtaDenoiseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            fthra: [0.02; 4],
            fthrb: [0.04; 4],
            sigma: [INT16_MAX_F; 4],
            algorithm: ATADENOISE_PARALLEL,
            planes: 7,
            size: 9,
            mid: 0,
            radius: 0,
            thra: [0; 4],
            thrb: [0; 4],
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            linesizes: [0; 4],
            weights: [[0.0; SIZE]; 4],
            q: VecDeque::new(),
            available: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "0a", "0b", "1a", "1b", "2a", "2b", "3a", "3b", "s", "p", "a", "0s", "1s", "2s",
                "3s",
            ],
            |key, val| {
                match key {
                    "0a" => s.fthra[0] = parse_float_opt(val, 0.0, 0.3)?,
                    "1a" => s.fthra[1] = parse_float_opt(val, 0.0, 0.3)?,
                    "2a" => s.fthra[2] = parse_float_opt(val, 0.0, 0.3)?,
                    "3a" => s.fthra[3] = parse_float_opt(val, 0.0, 0.3)?,
                    "0b" => s.fthrb[0] = parse_float_opt(val, 0.0, 5.0)?,
                    "1b" => s.fthrb[1] = parse_float_opt(val, 0.0, 5.0)?,
                    "2b" => s.fthrb[2] = parse_float_opt(val, 0.0, 5.0)?,
                    "3b" => s.fthrb[3] = parse_float_opt(val, 0.0, 5.0)?,
                    "s" => s.size = parse_int_opt(val, 5.0, SIZE as f64)? as i32,
                    "p" => s.planes = parse_flags_opt(val, &[], 0, 15)? as i32,
                    "a" => {
                        s.algorithm = parse_int_named(
                            val,
                            &[("parallel", 0), ("p", 0), ("serial", 1), ("s", 1)],
                            0.0,
                            1.0,
                        )? as i32
                    }
                    "0s" => s.sigma[0] = parse_float_opt(val, 0.0, INT16_MAX_F as f64)?,
                    "1s" => s.sigma[1] = parse_float_opt(val, 0.0, INT16_MAX_F as f64)?,
                    "2s" => s.sigma[2] = parse_float_opt(val, 0.0, INT16_MAX_F as f64)?,
                    "3s" => s.sigma[3] = parse_float_opt(val, 0.0, INT16_MAX_F as f64)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): force an odd window size.
        if s.size & 1 == 0 {
            s.size |= 1;
        }
        s.radius = s.size / 2;
        s.mid = s.radius;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, ATADENOISE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        let depth = desc.comp[0].depth;
        self.nb_planes = desc.nb_components.max(0) as usize;
        self.planeheight[1] = ceil_rshift(link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.linesizes = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        for p in 0..self.nb_planes {
            let sigma = self.radius as f32 * self.sigma[p];
            // C: float * int -> float, minus int -> float, truncated to int.
            self.thra[p] = (self.fthra[p] * (1 << depth) as f32 - 1.0) as i32;
            self.thrb[p] = (self.fthrb[p] * (1 << depth) as f32 - 1.0) as i32;
            self.weights[p] = [0.0; SIZE];
            self.weights[p][self.radius as usize] = 1.0;
            for n in 1..=self.radius as usize {
                // The C argument is a double expression converted to float
                // for expf(); keep the exact double arithmetic.
                let arg = (-0.5f64 * (n as f64 + 1.0) * (n as f64 + 1.0)
                    / f64::from(sigma * sigma)) as f32;
                let v = arg.exp();
                self.weights[p][self.radius as usize + n] = v;
                self.weights[p][self.radius as usize - n] = v;
            }
        }
        self.configured = true;
        Ok(())
    }

    /// `filter_slice()` for one output frame; one job spans every row.
    fn process(&mut self, link: &Link) -> Result<AVFrame, i32> {
        if !self.configured || self.q.len() < self.size as usize {
            return Err(EINVAL);
        }
        let size = self.size as usize;
        let mid = self.mid as usize;
        let in_frame = self.q.get(mid).ok_or(EINVAL)?.clone();
        let mut out = alloc_video_frame(in_frame.format, link.w, link.h)?;
        for p in 0..self.nb_planes {
            let w = self.planewidth[p].max(0) as usize;
            let h = self.planeheight[p].max(0) as usize;
            let thra = self.thra[p];
            let thrb = self.thrb[p];
            let weights = self.weights[p];
            let sigma_default = self.sigma[p] == INT16_MAX_F;
            let serial = self.algorithm == ATADENOISE_SERIAL;
            if (1 << p) & self.planes == 0 {
                // av_image_copy_plane() with the active linesize.
                let active = self.linesizes[p].max(0) as usize;
                let src_ls = in_frame.linesize[p];
                let dst_ls = out.linesize[p];
                if src_ls < 0 || dst_ls < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let src = in_frame.plane(p);
                let dst = out.plane_mut(p);
                for y in 0..h {
                    let so = y * src_ls as usize;
                    let dofs = y * dst_ls as usize;
                    dst[dofs..dofs + active].copy_from_slice(&src[so..so + active]);
                }
                continue;
            }
            let src_plane = in_frame.plane(p);
            let src_ls = in_frame.linesize[p];
            if src_ls < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let src_ls = src_ls as usize;
            let dst_ls = out.linesize[p].max(0) as usize;
            let dst_plane = out.plane_mut(p);
            let mut srcf: Vec<&[u8]> = Vec::with_capacity(size);
            for y in 0..h {
                srcf.clear();
                for i in 0..size {
                    let f = &self.q[i];
                    let ls = f.linesize[p];
                    if ls < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let row = y * ls as usize;
                    let plane = f.plane(p);
                    if row + w > plane.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    srcf.push(&plane[row..]);
                }
                let src_row = &src_plane[y * src_ls..];
                let dst_row = &mut dst_plane[y * dst_ls..][..w];
                match (sigma_default, serial) {
                    (true, false) => ata_filter_row8(
                        src_row, dst_row, &srcf, w, mid, size, thra, thrb,
                    ),
                    (true, true) => ata_filter_row8_serial(
                        src_row, dst_row, &srcf, w, mid, size, thra, thrb,
                    ),
                    (false, false) => ata_fweight_row8(
                        src_row, dst_row, &srcf, w, mid, size, thra, thrb, &weights,
                    ),
                    (false, true) => ata_fweight_row8_serial(
                        src_row, dst_row, &srcf, w, mid, size, thra, thrb, &weights,
                    ),
                }
            }
        }
        av_frame_copy_props(&mut out, &in_frame);
        Ok(out)
    }

    /// `filter_frame()`: fill the queue, then slide it.
    fn push_internal(&mut self, link: &Link, buf: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let size = self.size as usize;
        let mid = self.mid as usize;
        if self.q.len() != size {
            if self.q.len() < mid {
                for _ in 0..mid {
                    self.q.push_back(buf.clone());
                }
            }
            if self.q.len() < size {
                self.q.push_back(buf);
                self.available += 1;
            }
            return Ok(Vec::new());
        }
        let out = self.process(link)?;
        self.q.pop_front();
        self.q.push_back(buf);
        Ok(vec![out])
    }
}

impl FilterInstance for AtaDenoiseFilter {
    fn name(&self) -> &str {
        "atadenoise"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(ATADENOISE_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.push_internal(link, frame)?.into_iter().next() {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for AtaDenoiseFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.push_internal(link, frame)
    }

    /// `request_frame()` at EOF: re-filter the tail of the queue.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        while self.available > 0 {
            let idx = self.available as usize;
            let buf = self.q.get(idx).ok_or(EINVAL)?.clone();
            out.extend(self.push_internal(link, buf)?);
            self.available -= 1;
        }
        Ok(out)
    }
}

// ================================================================= yadif

/// `YADIF_FIELD_*` of `yadif.h`.
pub const YADIF_FIELD_BACK_END: i32 = -1;
pub const YADIF_FIELD_END: i32 = 0;
pub const YADIF_FIELD_NORMAL: i32 = 1;

/// 8-bit members of `vf_yadif.c`'s `pix_fmts[]`.
const YADIF_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuv410p", "yuv411p", "yuv440p", "gray", "yuvj420p",
    "yuvj422p", "yuvj444p", "yuvj440p", "yuva420p", "yuva422p", "yuva444p", "gbrp", "gbrap",
];

/// `MAX_ALIGN` of `vf_yadif.c`.
const MAX_ALIGN: isize = 8;

fn yadif_check(
    cur: &[u8],
    pos: isize,
    mrefs: isize,
    prefs: isize,
    j: isize,
    spatial_score: &mut i32,
    spatial_pred: &mut i32,
) -> bool {
    let at = |off: isize| i32::from(cur[(pos + off) as usize]);
    let score = (at(mrefs - 1 + j) - at(prefs - 1 - j)).abs()
        + (at(mrefs + j) - at(prefs - j)).abs()
        + (at(mrefs + 1 + j) - at(prefs + 1 - j)).abs();
    if score < *spatial_score {
        *spatial_score = score;
        *spatial_pred = (at(mrefs + j) + at(prefs - j)) >> 1;
        true
    } else {
        false
    }
}

/// The `FILTER(start, end, is_not_edge)` macro of `vf_yadif.c` (8-bit).
///
/// `ptr_start` is the absolute byte index of the C loop pointer at `i == 0`
/// (row base plus any pointer offset the macro was entered with); `dst_start`
/// is the matching output index; `count` is the number of loop iterations.
fn yadif_filter_range(
    dst: &mut [u8],
    dst_start: usize,
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    prev2: &[u8],
    next2: &[u8],
    ptr_start: usize,
    count: usize,
    prefs: isize,
    mrefs: isize,
    mode: i32,
    is_not_edge: bool,
) {
    for i in 0..count {
        let pos = (ptr_start + i) as isize;
        let at = |s: &[u8], off: isize| i32::from(s[(pos + off) as usize]);
        let c = at(cur, mrefs);
        let d = (i32::from(prev2[ptr_start + i]) + i32::from(next2[ptr_start + i])) >> 1;
        let e = at(cur, prefs);
        let temporal_diff0 =
            (i32::from(prev2[ptr_start + i]) - i32::from(next2[ptr_start + i])).abs();
        let temporal_diff1 = ((at(prev, mrefs) - c).abs() + (at(prev, prefs) - e).abs()) >> 1;
        let temporal_diff2 = ((at(next, mrefs) - c).abs() + (at(next, prefs) - e).abs()) >> 1;
        let mut diff = (temporal_diff0 >> 1).max(temporal_diff1).max(temporal_diff2);
        let mut spatial_pred = (c + e) >> 1;

        if is_not_edge {
            let mut spatial_score = (at(cur, mrefs - 1) - at(cur, prefs - 1)).abs()
                + (c - e).abs()
                + (at(cur, mrefs + 1) - at(cur, prefs + 1)).abs()
                - 1;
            if yadif_check(
                cur,
                pos,
                mrefs,
                prefs,
                -1,
                &mut spatial_score,
                &mut spatial_pred,
            ) {
                yadif_check(
                    cur,
                    pos,
                    mrefs,
                    prefs,
                    -2,
                    &mut spatial_score,
                    &mut spatial_pred,
                );
            }
            if yadif_check(
                cur,
                pos,
                mrefs,
                prefs,
                1,
                &mut spatial_score,
                &mut spatial_pred,
            ) {
                yadif_check(
                    cur,
                    pos,
                    mrefs,
                    prefs,
                    2,
                    &mut spatial_score,
                    &mut spatial_pred,
                );
            }
        }

        if mode & 2 == 0 {
            let b = (at(prev2, 2 * mrefs) + at(next2, 2 * mrefs)) >> 1;
            let f = (at(prev2, 2 * prefs) + at(next2, 2 * prefs)) >> 1;
            let max = (d - e).max(d - c).max((b - c).min(f - e));
            let min = (d - e).min(d - c).min((b - c).max(f - e));
            diff = diff.max(min).max(-max);
        }

        if spatial_pred > d + diff {
            spatial_pred = d + diff;
        } else if spatial_pred < d - diff {
            spatial_pred = d - diff;
        }

        dst[dst_start + i] = spatial_pred as u8;
    }
}

/// `filter_line_c()` (8-bit). `src_base`/`dst_base` are the row byte offsets.
fn yadif_filter_line(
    dst: &mut [u8],
    dst_base: usize,
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    src_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    parity: bool,
    mode: i32,
) {
    let (prev2, next2) = if parity { (prev, cur) } else { (cur, next) };
    let edge = 3 + MAX_ALIGN as usize - 1;
    let count = w.saturating_sub(edge);
    yadif_filter_range(
        dst,
        dst_base + 3,
        prev,
        cur,
        next,
        prev2,
        next2,
        src_base + 3,
        count,
        prefs,
        mrefs,
        mode,
        true,
    );
}

/// `filter_edges()` (8-bit).
fn yadif_filter_edges(
    dst: &mut [u8],
    dst_base: usize,
    prev: &[u8],
    cur: &[u8],
    next: &[u8],
    src_base: usize,
    w: usize,
    prefs: isize,
    mrefs: isize,
    parity: bool,
    mode: i32,
) {
    let (prev2, next2) = if parity { (prev, cur) } else { (cur, next) };
    let edge = MAX_ALIGN as usize - 1;
    let mut offset = w.saturating_sub(edge).max(3);
    yadif_filter_range(
        dst,
        dst_base,
        prev,
        cur,
        next,
        prev2,
        next2,
        src_base,
        w.min(3),
        prefs,
        mrefs,
        mode,
        false,
    );
    yadif_filter_range(
        dst,
        dst_base + offset,
        prev,
        cur,
        next,
        prev2,
        next2,
        src_base + offset,
        w.saturating_sub(3).saturating_sub(offset),
        prefs,
        mrefs,
        mode,
        true,
    );
    offset = offset.max(w.saturating_sub(3));
    yadif_filter_range(
        dst,
        dst_base + offset,
        prev,
        cur,
        next,
        prev2,
        next2,
        src_base + offset,
        w.saturating_sub(offset),
        prefs,
        mrefs,
        mode,
        false,
    );
}

/// `checkstride()` of `yadif_common.c`.
fn yadif_checkstride(f: &AVFrame, g: &AVFrame, nb_components: usize) -> bool {
    for i in 0..nb_components {
        if f.linesize[i] != g.linesize[i] {
            return true;
        }
    }
    false
}

/// `fixstride()`: reallocate with tight linesizes and copy the active
/// pixels (upstream reallocates with the default aligned allocator).
fn yadif_fixstride(f: &mut AVFrame) -> Result<(), i32> {
    let mut dst = alloc_video_frame(f.format, f.width, f.height)?;
    av_frame_copy_props(&mut dst, f);
    let desc = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
    let active = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    for p in 0..plane_count(&desc) {
        let (_, ph) = plane_dims(&desc, f.width, f.height, p);
        let src_ls = f.linesize[p];
        let dst_ls = dst.linesize[p];
        if src_ls < 0 || dst_ls < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let n = active[p].max(0) as usize;
        let src = f.plane(p);
        let d = dst.plane_mut(p);
        for y in 0..ph {
            d[y * dst_ls as usize..y * dst_ls as usize + n]
                .copy_from_slice(&src[y * src_ls as usize..y * src_ls as usize + n]);
        }
    }
    *f = dst;
    Ok(())
}

/// `vf_yadif.c` - deinterlace the input image (8-bit paths).
pub struct YadifFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (0..3, default `send_frame`).
    pub mode: i32,
    /// `parity` (-1..1, default `auto`).
    pub parity: i32,
    /// `deint` (0..1, default `all`).
    pub deint: i32,
    /// Input frame rate (`AVFilterLink.frame_rate`, absent from [`Link`]).
    pub frame_rate: AVRational,
    prev: Option<AVFrame>,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
    out: Option<AVFrame>,
    frame_pending: bool,
    eof: bool,
    pts_multiplier: i32,
    current_field: i32,
    format: i32,
    configured: bool,
}

impl YadifFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            parity: -1,
            deint: 0,
            frame_rate: AVRational::new(0, 1),
            prev: None,
            cur: None,
            next: None,
            out: None,
            frame_pending: false,
            eof: false,
            pts_multiplier: 1,
            current_field: YADIF_FIELD_NORMAL,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["mode", "parity", "deint"], |key, val| {
            match key {
                "mode" => {
                    s.mode = parse_int_named(
                        val,
                        &[
                            ("send_frame", 0),
                            ("send_field", 1),
                            ("send_frame_nospatial", 2),
                            ("send_field_nospatial", 3),
                        ],
                        0.0,
                        3.0,
                    )? as i32;
                }
                "parity" => {
                    s.parity = parse_int_named(
                        val,
                        &[("tff", 0), ("bff", 1), ("auto", -1)],
                        -1.0,
                        1.0,
                    )? as i32;
                }
                "deint" => {
                    s.deint = parse_int_named(
                        val,
                        &[("all", 0), ("interlaced", 1)],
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

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, YADIF_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if link.w < 3 || link.h < 3 {
            return Err(EINVAL);
        }
        // av_reduce(&tb.num, &tb.den, tb.num, tb.den*2, INT_MAX)
        let (_, _, exact) = av_reduce(
            i64::from(link.time_base.num),
            i64::from(link.time_base.den) * 2,
            i64::from(i32::MAX),
        );
        self.pts_multiplier = if exact != 0 { 2 } else { 1 };
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    /// `filter_slice()`: one job spans every row.
    fn filter_frame_pixels(&self, dst: &mut AVFrame, parity: i32, tff: i32) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let cur_frame = self.cur.as_ref().ok_or(EINVAL)?;
        let prev_frame = self.prev.as_ref().ok_or(EINVAL)?;
        let next_frame = self.next.as_ref().ok_or(EINVAL)?;
        for plane in 0..desc.nb_components.max(0) as usize {
            let (w, h) = if plane == 1 || plane == 2 {
                (
                    ceil_rshift(dst.width, desc.log2_chroma_w) as usize,
                    ceil_rshift(dst.height, desc.log2_chroma_h) as usize,
                )
            } else {
                (dst.width.max(0) as usize, dst.height.max(0) as usize)
            };
            let refs = cur_frame.linesize[plane];
            if refs < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let refs = refs as isize;
            let dst_ls = dst.linesize[plane].max(0) as usize;
            let prev_plane = prev_frame.plane(plane);
            let cur_plane = cur_frame.plane(plane);
            let next_plane = next_frame.plane(plane);
            let dst_plane = dst.plane_mut(plane);
            for y in 0..h {
                if ((y as i32) ^ parity) & 1 != 0 {
                    let src_base = y * refs as usize;
                    let dst_base = y * dst_ls;
                    let mode = if y == 1 || y + 2 == h { 2 } else { self.mode };
                    let mrefs = if y > 0 { -refs } else { refs };
                    let prefs = if y + 1 < h { refs } else { -refs };
                    let dst_row = &mut dst_plane[dst_base..];
                    yadif_filter_line(
                        dst_row,
                        0,
                        &prev_plane,
                        &cur_plane,
                        &next_plane,
                        src_base,
                        w,
                        prefs,
                        mrefs,
                        (parity ^ tff) != 0,
                        mode,
                    );
                    yadif_filter_edges(
                        dst_row,
                        0,
                        &prev_plane,
                        &cur_plane,
                        &next_plane,
                        src_base,
                        w,
                        prefs,
                        mrefs,
                        (parity ^ tff) != 0,
                        mode,
                    );
                } else {
                    let ls = refs as usize;
                    let n = w;
                    dst_plane[y * dst_ls..y * dst_ls + n]
                        .copy_from_slice(&cur_plane[y * ls..y * ls + n]);
                }
            }
        }
        Ok(())
    }

    /// `return_frame()`: emit one frame. Returns at most one frame.
    fn return_frame(&mut self, link: &Link, is_second: bool) -> Result<AVFrame, i32> {
        let cur = self.cur.as_ref().ok_or(EINVAL)?;
        let tff = if self.parity == -1 {
            if cur.flags & AV_FRAME_FLAG_INTERLACED != 0 {
                i32::from(cur.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0)
            } else {
                1
            }
        } else {
            self.parity ^ 1
        };
        if is_second {
            let mut o = alloc_video_frame(self.format, link.w, link.h)?;
            av_frame_copy_props(&mut o, cur);
            o.flags &= !AV_FRAME_FLAG_INTERLACED;
            if self.current_field == YADIF_FIELD_BACK_END {
                self.current_field = YADIF_FIELD_END;
            }
            self.out = Some(o);
        }
        let mut o = self.out.take().ok_or(EINVAL)?;
        self.filter_frame_pixels(&mut o, tff ^ i32::from(!is_second), tff)?;
        if is_second {
            let cur_pts = self.cur.as_ref().ok_or(EINVAL)?.pts;
            let next_pts = self.next.as_ref().ok_or(EINVAL)?.pts;
            if next_pts != AV_NOPTS_VALUE && cur_pts != AV_NOPTS_VALUE {
                o.pts = cur_pts.wrapping_add(next_pts);
                if self.pts_multiplier == 1 {
                    o.pts >>= 1;
                    o.duration >>= 1;
                }
            } else {
                o.pts = AV_NOPTS_VALUE;
            }
        }
        self.frame_pending = (self.mode & 1) != 0 && !is_second;
        Ok(o)
    }

    /// `ff_yadif_filter_frame()`: may emit up to two frames.
    fn feed(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        if self.frame_pending {
            out.push(self.return_frame(link, true)?);
        }

        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = Some(frame);

        if self.cur.is_none() {
            self.cur = self.next.clone();
            self.current_field = YADIF_FIELD_END;
        }

        let nb_components = av_pix_fmt_desc_get(self.format)
            .map(|d| d.nb_components.max(0) as usize)
            .ok_or(AVERROR_INVALIDDATA)?;
        if yadif_checkstride(
            self.next.as_ref().ok_or(EINVAL)?,
            self.cur.as_ref().ok_or(EINVAL)?,
            nb_components,
        ) {
            yadif_fixstride(self.next.as_mut().ok_or(EINVAL)?)?;
        }
        if yadif_checkstride(
            self.next.as_ref().ok_or(EINVAL)?,
            self.cur.as_ref().ok_or(EINVAL)?,
            nb_components,
        ) {
            yadif_fixstride(self.cur.as_mut().ok_or(EINVAL)?)?;
        }
        if let Some(prev) = self.prev.as_mut() {
            if yadif_checkstride(
                self.next.as_ref().ok_or(EINVAL)?,
                prev,
                nb_components,
            ) {
                yadif_fixstride(prev)?;
            }
        }
        {
            let next = self.next.as_ref().ok_or(EINVAL)?;
            let cur = self.cur.as_ref().ok_or(EINVAL)?;
            let bad_prev = match &self.prev {
                Some(p) => yadif_checkstride(next, p, nb_components),
                None => false,
            };
            if yadif_checkstride(next, cur, nb_components) || bad_prev {
                return Err(-1);
            }
        }

        if self.prev.is_none() {
            return Ok(out);
        }

        let deint_passthrough = (self.deint != 0
            && self.cur.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0)
            || (self.deint != 0
                && self.prev.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0
                && self.prev.as_ref().ok_or(EINVAL)?.repeat_pict != 0)
            || (self.deint != 0
                && self.next.as_ref().ok_or(EINVAL)?.flags & AV_FRAME_FLAG_INTERLACED == 0
                && self.next.as_ref().ok_or(EINVAL)?.repeat_pict != 0);
        if deint_passthrough {
            let mut o = self.cur.clone().ok_or(EINVAL)?;
            self.prev = None;
            if o.pts != AV_NOPTS_VALUE {
                o.pts *= i64::from(self.pts_multiplier);
            }
            o.duration *= i64::from(self.pts_multiplier);
            out.push(o);
            return Ok(out);
        }

        let mut o = alloc_video_frame(self.format, link.w, link.h)?;
        av_frame_copy_props(&mut o, self.cur.as_ref().ok_or(EINVAL)?);
        o.flags &= !AV_FRAME_FLAG_INTERLACED;
        if o.pts != AV_NOPTS_VALUE {
            o.pts *= i64::from(self.pts_multiplier);
        }
        if self.mode & 1 == 0 {
            o.duration *= i64::from(self.pts_multiplier);
        } else if self.pts_multiplier == 1 {
            o.duration >>= 1;
        }
        self.out = Some(o);
        out.push(self.return_frame(link, false)?);
        Ok(out)
    }
}

impl FilterInstance for YadifFilter {
    fn name(&self) -> &str {
        "yadif"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(YADIF_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.feed(link, frame)?.into_iter().next() {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for YadifFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.feed(link, frame)
    }

    /// `ff_yadif_request_frame()` drain.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        loop {
            if self.frame_pending {
                out.push(self.return_frame(link, true)?);
                continue;
            }
            if self.eof {
                break;
            }
            if self.cur.is_none() {
                self.eof = true;
                break;
            }
            let mut next = self.next.clone().ok_or(EINVAL)?;
            self.current_field = YADIF_FIELD_BACK_END;
            next.pts = next
                .pts
                .wrapping_mul(2)
                .wrapping_sub(self.cur.as_ref().ok_or(EINVAL)?.pts);
            out.extend(self.feed(link, next)?);
            self.eof = true;
        }
        Ok(out)
    }
}

// ================================================================= factory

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
        "atadenoise" => Ok(AtaDenoiseFilter::parse(args)? as Box<dyn FilterInstance>),
        "bbox" => Ok(BBoxFilter::parse(args)? as Box<dyn FilterInstance>),
        "bitplanenoise" => Ok(BitPlaneNoiseFilter::parse(args)? as Box<dyn FilterInstance>),
        "blackframe" => Ok(BlackFrameFilter::parse(args)? as Box<dyn FilterInstance>),
        "yadif" => Ok(YadifFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "atadenoise" => Ok(AtaDenoiseFilter::parse(args)? as Box<dyn StreamFilter>),
        "bbox" => Ok(BBoxFilter::parse(args)? as Box<dyn StreamFilter>),
        "bitplanenoise" => Ok(BitPlaneNoiseFilter::parse(args)? as Box<dyn StreamFilter>),
        "blackframe" => Ok(BlackFrameFilter::parse(args)? as Box<dyn StreamFilter>),
        "yadif" => Ok(YadifFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vlink(fmt: i32, w: i32, h: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = fmt;
        l.w = w;
        l.h = h;
        l.time_base = AVRational::new(1, 1);
        l
    }

    #[test]
    fn bitplanenoise_options() {
        let f = BitPlaneNoiseFilter::parse("").unwrap();
        assert_eq!((f.bitplane, f.filter), (1, false));
        let f = BitPlaneNoiseFilter::parse("4:1").unwrap();
        assert_eq!((f.bitplane, f.filter), (4, true));
        assert!(BitPlaneNoiseFilter::parse("0").is_err());
        assert!(BitPlaneNoiseFilter::parse("17").is_err());
        assert!(BitPlaneNoiseFilter::parse("filter=2").is_err());
        let mut f = BitPlaneNoiseFilter::parse("").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 48)).is_ok());
        let mut f = BitPlaneNoiseFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_YUV420P10LE, 64, 48))
                .unwrap_err(),
            EINVAL
        );
        let mut f = BitPlaneNoiseFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
    }

    #[test]
    fn bbox_options() {
        let f = BBoxFilter::parse("").unwrap();
        assert_eq!(f.min_val, 16);
        assert_eq!(BBoxFilter::parse("0").unwrap().min_val, 0);
        assert_eq!(BBoxFilter::parse("65535").unwrap().min_val, 65535);
        assert!(BBoxFilter::parse("65536").is_err());
        assert!(BBoxFilter::parse("-1").is_err());
        // bbox_8 on a known 4x3 pattern.
        let data = [
            0, 0, 0, 0, //
            0, 9, 9, 0, //
            0, 0, 0, 7,
        ];
        let mut bx = FfBoundingBox::default();
        assert!(bbox_8(&mut bx, &data, 4, 4, 3, 5));
        assert_eq!(
            bx,
            FfBoundingBox {
                x1: 1,
                x2: 3,
                y1: 1,
                y2: 2
            }
        );
        let mut bx = FfBoundingBox::default();
        assert!(!bbox_8(&mut bx, &[0; 12], 4, 4, 3, 5));
    }

    #[test]
    fn blackframe_options() {
        let f = BlackFrameFilter::parse("").unwrap();
        assert_eq!((f.amount, f.threshold), (98, 32));
        let f = BlackFrameFilter::parse("50:10").unwrap();
        assert_eq!((f.amount, f.threshold), (50, 10));
        let f = BlackFrameFilter::parse("thresh=20").unwrap();
        assert_eq!(f.threshold, 20);
        assert!(BlackFrameFilter::parse("101").is_err());
        assert!(BlackFrameFilter::parse("amount=0:threshold=256").is_err());
        let mut f = BlackFrameFilter::parse("").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_NV12, 64, 48)).is_ok());
        let mut f = BlackFrameFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
    }

    #[test]
    fn atadenoise_options() {
        let f = AtaDenoiseFilter::parse("").unwrap();
        assert_eq!((f.size, f.mid, f.radius), (9, 4, 4));
        assert_eq!(f.planes, 7);
        assert_eq!(f.algorithm, ATADENOISE_PARALLEL);
        // even sizes are rounded up to the next odd value.
        assert_eq!(AtaDenoiseFilter::parse("s=6").unwrap().size, 7);
        assert_eq!(AtaDenoiseFilter::parse("s=5").unwrap().size, 5);
        assert_eq!(AtaDenoiseFilter::parse("s=129").unwrap().size, 129);
        assert!(AtaDenoiseFilter::parse("s=4").is_err());
        assert!(AtaDenoiseFilter::parse("s=130").is_err());
        assert_eq!(AtaDenoiseFilter::parse("a=serial").unwrap().algorithm, 1);
        assert_eq!(AtaDenoiseFilter::parse("a=s").unwrap().algorithm, 1);
        assert_eq!(AtaDenoiseFilter::parse("a=p").unwrap().algorithm, 0);
        assert!(AtaDenoiseFilter::parse("a=nope").is_err());
        assert_eq!(AtaDenoiseFilter::parse("p=3").unwrap().planes, 3);
        assert!(AtaDenoiseFilter::parse("p=16").is_err());
        assert!(AtaDenoiseFilter::parse("0a=0.5").is_err());
        assert!(AtaDenoiseFilter::parse("0b=6").is_err());
        let mut f = AtaDenoiseFilter::parse("").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 48)).is_ok());
        let mut f = AtaDenoiseFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_YUV420P10LE, 64, 48))
                .unwrap_err(),
            EINVAL
        );
    }

    #[test]
    fn yadif_options() {
        let f = YadifFilter::parse("").unwrap();
        assert_eq!((f.mode, f.parity, f.deint), (0, -1, 0));
        let f = YadifFilter::parse("send_field:bff:interlaced").unwrap();
        assert_eq!((f.mode, f.parity, f.deint), (1, 1, 1));
        assert!(YadifFilter::parse("4").is_err());
        assert!(YadifFilter::parse("mode=nope").is_err());
        assert!(YadifFilter::parse("parity=2").is_err());
        let mut f = YadifFilter::parse("").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 48)).is_ok());
        // time_base 1/1 can be doubled exactly -> pts multiplier 2.
        assert_eq!(f.pts_multiplier, 2);
        let mut f = YadifFilter::parse("").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_YUV420P, 2, 48)).unwrap_err(),
            EINVAL
        );
    }
}
