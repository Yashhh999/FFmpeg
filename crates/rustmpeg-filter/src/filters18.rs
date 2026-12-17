//! Filter batch 18: normalize, ocr, pad, overlay and premultiply
//! (wave-69).
//!
//! Clean-room ports of `libavfilter/vf_normalize.c`,
//! `libavfilter/vf_ocr.c`, `libavfilter/vf_pad.c`,
//! `libavfilter/vf_overlay.c` (+ `vf_overlay.h`) and
//! `libavfilter/vf_premultiply.c`, against FFmpeg `release/9.1`, with the
//! draw helpers of `libavfilter/drawutils.c` (`ff_fill_rgba_map`,
//! `ff_draw_color`, `ff_fill_rectangle`, `ff_copy_rectangle2`,
//! `ff_draw_round_to_sub`) and the `ff_fill_rgb2yuv_table` matrix from
//! `libavfilter/colorspace.c` inlined for `pad`.
//!
//! All five files exist as filters in `release/9.1`; no substitution was
//! needed. `ocr` requires libtesseract, which the oracle build does not
//! enable, so it has no oracle fixture (see limits below).
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `normalize`:
//!   - `blackpt` (color, default `black`) - output colour of the darkest
//!     input colour.
//!   - `whitept` (color, default `white`) - output colour of the brightest
//!     input colour.
//!   - `smoothing` (int, default 0, range 0..INT_MAX/8) - temporal smoothing
//!     frames; `history_len = smoothing + 1`.
//!   - `independence` (float, default 1.0, range 0..1) - independent vs
//!     linked channel normalization ratio.
//!   - `strength` (float, default 1.0, range 0..1).
//!   - Positional: `blackpt whitept smoothing independence strength`.
//! * `ocr`:
//!   - `datapath` (string, default NULL) - tesseract data path.
//!   - `language` (string, default `eng`).
//!   - `whitelist` (string, default the C whitelist of digits, ASCII
//!     letters, punctuation and space).
//!   - `blacklist` (string, default empty).
//!   - Positional: `datapath language whitelist blacklist`.
//! * `pad`:
//!   - `width`/`w` (string, default `iw`), `height`/`h` (default `ih`),
//!     `x` (default `0`), `y` (default `0`) - expressions with variables
//!     `in_w/iw in_h/ih out_w/ow out_h/oh x y a sar dar hsub vsub`.
//!   - `color` (color, default `black`) - padded area colour.
//!   - `eval` (int, default `init` = 0, range 0..1, unit `eval`:
//!     `init`=0, `frame`=1).
//!   - `aspect` (rational, default 0) - pad to fit an aspect instead of a
//!     resolution (needs a known input SAR, see limits).
//!   - Positional: `width height x y color eval aspect` (the `w`/`h`
//!     aliases share their AVOption offset and are skipped by the
//!     shorthand, exactly like `avfilter.c`'s `process_options`).
//! * `overlay`:
//!   - `x` (string, default `0`), `y` (string, default `0`) - expressions
//!     with variables `main_w/W main_h/H overlay_w/w overlay_h/h hsub vsub
//!     x y n t`.
//!   - `eof_action` (int, default `repeat` = 0, range 0..2, unit
//!     `eof_action`: `repeat`=0, `endall`=1, `pass`=2) - framesync policy,
//!     not modelled by the paired-frame API (see limits).
//!   - `eval` (int, default `frame` = 1, range 0..1, unit `eval`:
//!     `init`=0, `frame`=1).
//!   - `shortest` (bool, default 0), `repeatlast` (bool, default 1) -
//!     framesync policies, see limits.
//!   - `format` (int, default `yuv420` = 0, range 0..8, unit `format`:
//!     `yuv420`=0 `yuv420p10`=1 `yuv422`=2 `yuv422p10`=3 `yuv444`=4
//!     `yuv444p10`=5 `rgb`=6 `gbrp`=7 `auto`=8).
//!   - `alpha` (int, default `auto` = 0, range 0..2, unit `alpha_mode`:
//!     `auto`/`unknown`=0, `straight`=1, `premultiplied`=2) - constrains the
//!     overlay input alpha mode.
//!   - Positional: `x y eof_action eval shortest format repeatlast alpha`.
//! * `premultiply` / `unpremultiply` / `premultiply_dynamic`:
//!   - `planes` (int, default 0xF, range 0..0xF) - which planes are
//!     (un)premultiplied (plane 3 is always copied).
//!   - `inplace` (bool, default 0) - use plane 3 of the same frame as alpha
//!     and return a single-input filter.
//!   - Positional: `planes inplace`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `normalize`: packed RGB `rgb24 bgr24 argb rgba abgr bgra 0rgb rgb0 0bgr
//!   bgr0` plus planar `gbrp gbrap`; the 16-bit members (`rgb48 bgr48 rgba64
//!   bgra64 gbrp9/10/12/14/16 gbrap10/12/16`) are rejected here.
//! * `ocr`: `gray yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p
//!   yuvj422p yuvj440p yuvj444p yuvj411p yuva444p yuva422p yuva420p`.
//! * `pad`: every format `ff_draw_init` accepts, i.e. any non-big-endian
//!   format whose flags are a subset of {PLANAR, RGB, ALPHA} with byte
//!   component depth (8..16 upstream; this port accepts the 8-bit ones,
//!   e.g. `gray rgb24 bgr24 rgba bgra argb abgr yuv420p yuv422p yuv444p
//!   yuvj420p nv12 nv21 gbrp gbrap yuva420p ...`).
//! * `overlay` (per `format` family, main then overlay):
//!   - `yuv420`: `yuv420p yuvj420p yuva420p nv12 nv21` + `yuva420p`;
//!   - `yuv422`: `yuv422p yuvj422p yuva422p` + `yuva422p`;
//!   - `yuv444`: `yuv444p yuvj444p yuva444p` + `yuva444p`;
//!   - `rgb`: `argb rgba abgr bgra rgb24 bgr24` + `argb rgba abgr bgra`;
//!   - `gbrp`: `gbrp gbrap` + `gbrap`;
//!   - `auto`: both inputs one of `yuva420p yuva422p yuva444p argb abgr
//!     rgba bgra gbrap` (the 8-bit members of `alpha_pix_fmts`).
//!   - The 10-bit families (`yuv420p10 yuv422p10 yuv444p10` and
//!     `yuva*P10`) are rejected here.
//! * `premultiply` (non-inplace, both inputs): `yuv444p yuvj444p gbrp gray`
//!   (plus higher-depth and `gbrpf32`, rejected); with `inplace=1`:
//!   `yuva444p gbrap` (plus higher-depth and `gbrapf32`, rejected).
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian): normalize's
//!   `find_min_max_16`/`process_16`/`*_planar_16`, overlay's
//!   `blend_plane_16_10bits`/`alpha_composite_16_10bits` and the P10 format
//!   families, pad's 9..16-bit draw paths, and premultiply's 16-bit/float
//!   kernels are rejected at configure time.
//! * `ocr`'s recognition engine is libtesseract: the `AVOption` table, the
//!   accepted pixel formats and the metadata-only frame pass-through are
//!   ported, but no OCR engine is embedded (tesseract is an external C
//!   library and the oracle build does not enable it, so the filter is not
//!   even present there). `lavfi.ocr.text`/`lavfi.ocr.confidence` metadata is
//!   not produced and `AVFrame` in this crate carries no metadata; document
//!   the filter as a format/option-checked pass-through.
//! * `pad`'s `x`/`y`/`w`/`h` expressions use the shared `av_expr` port
//!   (`filters6::Expr`). The input SAR is not part of [`Link`], so
//!   [`PadFilter`] carries a public `sar: AVRational` field (default `0/1`,
//!   unknown), mirroring the `-vf setsar=...` upstream input; with an
//!   unknown SAR and a non-zero `aspect`, upstream divides by `0/1` and ends
//!   up with `w == 0` (EINVAL) - ported literally. Its `color_range` and
//!   `alpha_mode` fields model the input link's `AVCOL_RANGE_*` /
//!   `AVALPHA_MODE_*` tags (default unspecified; the rawvideo demuxer tags
//!   `gray` frames as full range, which changes the padding colour).
//! * `pad` writes bars/rectangles on the active area of tightly packed
//!   planes (linesize == active width). Upstream works on aligned buffers;
//!   the visible rawvideo bytes are identical. Writes outside the active
//!   plane (only reachable with odd input dimensions, where the C relies on
//!   buffer padding) are clipped here as a memory-safety guard.
//! * `overlay`'s two inputs are exposed through
//!   [`OverlayFilter::filter_pair`] (main, overlay) and the single-input
//!   [`FilterInstance::filter_frame`] uses the overlay frame stored by
//!   [`OverlayFilter::set_overlay`]. Framesync scheduling options
//!   (`eof_action`, `shortest`, `repeatlast`) are parsed and kept but the
//!   paired-frame API pairs inputs by index; `n`/`t` are driven by the main
//!   frame's `pts`/`time_base` and a per-filter frame counter.
//! * `overlay`'s alpha modes are not part of [`AVFrame`] or [`Link`]:
//!   [`OverlayFilter`] carries public `main_alpha_mode`/`overlay_alpha_mode`
//!   fields (AVALPHA_MODE_* values, default `UNSPECIFIED`), the `alpha`
//!   option overrides the overlay one exactly like upstream's format
//!   negotiation. The `alpha` option's "auto"/"unknown" both map to
//!   `UNSPECIFIED`.
//! * `overlay`'s `blend_row` function pointers are x86 SIMD init hooks
//!   (`ff_overlay_init_x86`), not ported: the oracle runs with
//!   `-cpuflags 0`, i.e. the scalar C reference. Slice threading collapses
//!   to one job (`-filter_threads 1`).
//! * `overlay`'s `x`/`y` are `(int)` casts of doubles; for non-finite
//!   values C is undefined behaviour while Rust saturates. NaN is handled
//!   exactly (`INT_MAX`); the difference only shows for `+-inf`.
//! * `premultiply`'s colour range is not part of [`AVFrame`]:
//!   [`PreMultiplyFilter`] carries a public `color_range` field
//!   (`AVCOL_RANGE_*`, default `AVCOL_RANGE_UNSPECIFIED`) modelling the
//!   frame tag (`setparams=range=...` upstream), plus a public `alpha_mode`
//!   field for the framesync/dynamic alpha tag.
//! * `premultiply`/`unpremultiply` are framesync two-input filters;
//!   [`PreMultiplyFilter::filter_pair`] (base, alpha) pairs by index and
//!   [`PreMultiplyFilter::filter_frame`] uses the stored second frame
//!   ([`PreMultiplyFilter::set_alpha`]) or, with `inplace=1`, plane 3 of the
//!   frame itself.
//! * Runtime option updates (`process_command` in overlay/normalize) are not
//!   modelled by this crate's filter API; options are applied at configure
//!   time.
//! * `normalize`'s `filter_frame` in-place fast path (`av_frame_is_writable`)
//!   is an ownership optimization only: the LUT is applied pixel by pixel,
//!   so the resulting bytes are identical whether or not a copy is made.
//!   This port always produces a new frame.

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
    clippy::assert_is_empty,
    clippy::approx_constant,
    clippy::nonminimal_bool
)]

use crate::filters15::StreamFilter;
use crate::filters2::parse_color;
use crate::filters6::Expr;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_d2q, av_div_q, av_image_fill_linesizes,
    av_get_padded_bits_per_pixel, av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale,
    AVBuffer, AVFrame, AVRational, PixDesc,
};

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;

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

/// `AV_OPT_TYPE_BOOL` value parsing.
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t {
        "true" | "yes" | "on" => Ok(true),
        "false" | "no" | "off" => Ok(false),
        _ => Ok(parse_int_opt(t, 0.0, 1.0)? != 0),
    }
}

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked on the double, stored
/// as float).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_COLOR` value parsing (`av_parse_color`): the color body is
/// parsed by the shared `parse_color`, while the `@alpha` suffix keeps the
/// C's truncation (`rgba[3] = 255 * norm_alpha`, a double stored into a
/// uint8_t) instead of rounding.
fn parse_color_opt(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let (body, alpha) = match text.split_once('@') {
        Some((b, a)) => (b, Some(a.trim())),
        None => (text, None),
    };
    let mut rgba = parse_color(body)?;
    if let Some(a) = alpha {
        let alpha_val: f64 = if let Some(hex) = a.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).map_err(|_| EINVAL)? as f64
        } else {
            let v: f64 = a.parse().map_err(|_| EINVAL)?;
            if v < 0.0 || v > 1.0 { 256.0 } else { 255.0 * v }
        };
        if !(0.0..=255.0).contains(&alpha_val) {
            return Err(EINVAL);
        }
        rgba[3] = alpha_val as u8;
    }
    Ok(rgba)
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

// ------------------------------------------------------------------ math

/// `av_clip_uintp2_c(a, p)`.
fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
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

/// Number of distinct data planes (`av_pix_fmt_count_planes` without the
/// palette special case).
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
    if h == 0 { 0 } else { (h - 1) * ls + w }
}

/// Validated view of one frame plane: data and stride.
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

/// Copy `h` rows of `w` bytes from plane `p` into a tightly packed buffer.
fn tight_plane_w(f: &AVFrame, p: usize, w: usize, h: usize) -> Result<Vec<u8>, i32> {
    let (data, ls) = plane_view(f, p, w, h)?;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        out.extend_from_slice(&data[y * ls..y * ls + w]);
    }
    Ok(out)
}

/// Copy every plane of `f` into tightly packed buffers; returns the planes
/// and their active linesizes. Packed planes keep their full row width.
fn copy_planes(f: &AVFrame, d: &PixDesc) -> Result<(Vec<Vec<u8>>, Vec<i32>), i32> {
    let linesizes = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    let n = plane_count(d);
    let mut planes = Vec::with_capacity(n);
    let mut ls = Vec::with_capacity(n);
    for p in 0..n {
        let (_, ph) = plane_dims(d, f.width, f.height, p);
        planes.push(tight_plane_w(f, p, linesizes[p].max(0) as usize, ph)?);
        ls.push(linesizes[p]);
    }
    Ok((planes, ls))
}

fn make_video_output(
    src: &AVFrame,
    w: i32,
    h: i32,
    planes: Vec<Vec<u8>>,
    linesizes: &[i32],
) -> AVFrame {
    let mut out = AVFrame::new();
    out.width = w;
    out.height = h;
    out.format = src.format;
    out.pts = src.pts;
    out.pkt_duration = src.pkt_duration;
    out.time_base = src.time_base;
    out.flags = src.flags;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.channels = src.channels;
    out.nb_samples = src.nb_samples;
    for (i, buf) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// `av_image_fill_max_pixsteps` (only the steps are needed).
fn fill_max_pixsteps(d: &PixDesc) -> [i32; 4] {
    let mut steps = [0i32; 4];
    for i in 0..4 {
        let c = &d.comp[i];
        let plane = c.plane;
        if plane < 0 || plane >= 4 {
            continue;
        }
        if steps[plane as usize] < c.step {
            steps[plane as usize] = c.step;
        }
    }
    steps
}

/// `fill_map()` of `drawutils.c` (R,G,B,A byte positions within a pixel).
fn fill_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    let mut map = [0u8; 4];
    if d.flags & (AV_PIX_FMT_FLAG_BITSTREAM
        | AV_PIX_FMT_FLAG_HWACCEL
        | AV_PIX_FMT_FLAG_BAYER
        | AV_PIX_FMT_FLAG_XYZ
        | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return Err(EINVAL);
    }
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        let planes = av_pix_fmt_count_planes(d.fmt).map_err(|_| EINVAL)?;
        if d.nb_components != planes {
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
        let mut depthb = 0i32;
        for i in 0..d.nb_components.max(0) as usize {
            let db = (d.comp[i].depth + 7) / 8;
            let pos = d.comp[i].offset / db;
            if depthb != 0 && depthb != db {
                return Err(ENOSYS);
            }
            if d.comp[i].offset % db != 0 {
                return Err(ENOSYS);
            }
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

/// `ff_fill_rgba_map()`.
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    fill_map(d)
}

// ============================================================= normalize

/// 8-bit entries of the `pix_fmts[]` list of `vf_normalize.c`.
const NORMALIZE_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "argb", "rgba", "abgr", "bgra", "0rgb", "rgb0", "0bgr", "bgr0", "gbrp",
    "gbrap",
];

/// Per-extremum, per-channel ring buffer of `NormalizeHistory`.
pub struct NormHistory {
    pub history: Vec<u16>,
    pub history_sum: u64,
}

impl NormHistory {
    fn new(len: usize) -> Self {
        Self { history: vec![0; len], history_sum: 0 }
    }
}

/// Local min/max working set (`NormalizeLocal`).
#[derive(Clone, Copy, Default)]
struct NormLocal {
    in_val: u16,
    smoothed: f32,
    out: f32,
}

/// `vf_normalize.c` normalize (histogram/contrast stretching of RGB video).
pub struct NormalizeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub blackpt: [u8; 4],
    pub whitept: [u8; 4],
    pub smoothing: i32,
    pub independence: f32,
    pub strength: f32,
    pub co: [u8; 4],
    pub depth: i32,
    pub sblackpt: [i32; 4],
    pub swhitept: [i32; 4],
    pub num_components: i32,
    pub step: i32,
    pub history_len: i32,
    pub frame_num: i32,
    pub min: [NormHistory; 3],
    pub max: [NormHistory; 3],
    pub lut: [Vec<u16>; 3],
    planar: bool,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl NormalizeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            blackpt: [0, 0, 0, 255],
            whitept: [255, 255, 255, 255],
            smoothing: 0,
            independence: 1.0,
            strength: 1.0,
            co: [0; 4],
            depth: 8,
            sblackpt: [0; 4],
            swhitept: [0; 4],
            num_components: 0,
            step: 0,
            history_len: 1,
            frame_num: 0,
            min: std::array::from_fn(|_| NormHistory::new(1)),
            max: std::array::from_fn(|_| NormHistory::new(1)),
            lut: std::array::from_fn(|_| vec![0u16; 65536]),
            planar: false,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["blackpt", "whitept", "smoothing", "independence", "strength"],
            |key, val| {
                match key {
                    "blackpt" => s.blackpt = parse_color_opt(val)?,
                    "whitept" => s.whitept = parse_color_opt(val)?,
                    "smoothing" => {
                        s.smoothing = parse_int_opt(val, 0.0, f64::from(i32::MAX / 8))? as i32;
                    }
                    "independence" => s.independence = parse_float_opt(val, 0.0, 1.0)?,
                    "strength" => s.strength = parse_float_opt(val, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, NORMALIZE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.co = fill_rgba_map(&d)?;
        self.depth = 8;
        let scale = 1i32; // 1 << (depth - 8)
        self.num_components = d.nb_components;
        self.step = av_get_padded_bits_per_pixel(format) >> 3;
        if self.step <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.history_len = self.smoothing + 1;
        let len = self.history_len.max(1) as usize;
        for c in 0..3 {
            self.min[c] = NormHistory::new(len);
            self.max[c] = NormHistory::new(len);
        }
        for c in 0..3 {
            self.sblackpt[c] =
                scale * i32::from(self.blackpt[c]) + (i32::from(self.blackpt[c]) & (1 << 0));
            self.swhitept[c] =
                scale * i32::from(self.whitept[c]) + (i32::from(self.whitept[c]) & (1 << 0));
        }
        self.planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `find_min_max` / `find_min_max_planar` (8-bit).
    fn find_min_max(&self, planes: &[Vec<u8>], width: usize, height: usize) -> ([NormLocal; 3], [NormLocal; 3]) {
        let mut min = [NormLocal::default(); 3];
        let mut max = [NormLocal::default(); 3];
        if self.planar {
            min[0].in_val = u16::from(planes[2][0]);
            max[0].in_val = min[0].in_val;
            min[1].in_val = u16::from(planes[0][0]);
            max[1].in_val = min[1].in_val;
            min[2].in_val = u16::from(planes[1][0]);
            max[2].in_val = min[2].in_val;
            for y in 0..height {
                for x in 0..width {
                    let r = u16::from(planes[2][y * width + x]);
                    let g = u16::from(planes[0][y * width + x]);
                    let b = u16::from(planes[1][y * width + x]);
                    min[0].in_val = min[0].in_val.min(r);
                    max[0].in_val = max[0].in_val.max(r);
                    min[1].in_val = min[1].in_val.min(g);
                    max[1].in_val = max[1].in_val.max(g);
                    min[2].in_val = min[2].in_val.min(b);
                    max[2].in_val = max[2].in_val.max(b);
                }
            }
        } else {
            let step = self.step as usize;
            let data = &planes[0];
            for c in 0..3 {
                min[c].in_val = u16::from(data[self.co[c] as usize]);
                max[c].in_val = min[c].in_val;
            }
            for y in 0..height {
                for x in 0..width {
                    let p = y * width * step + x * step;
                    for c in 0..3 {
                        let v = u16::from(data[p + self.co[c] as usize]);
                        min[c].in_val = min[c].in_val.min(v);
                        max[c].in_val = max[c].in_val.max(v);
                    }
                }
            }
        }
        (min, max)
    }

    /// `normalize()`: history update, LUT build and pixel mapping.
    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, NORMALIZE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured || self.format != frame.format || self.w != frame.width || self.h != frame.height {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let width = frame.width as usize;
        let height = frame.height as usize;
        let (mut planes, ls) = copy_planes(frame, &d)?;
        let (mut min, mut max) = self.find_min_max(&planes, width, height);

        // History update: rolling average of the last `history_len` frames.
        let history_idx = (self.frame_num as usize) % (self.history_len as usize);
        let mut num_history_vals = self.frame_num + 1;
        if self.frame_num >= self.history_len {
            for c in 0..3 {
                self.min[c].history_sum -= u64::from(self.min[c].history[history_idx]);
                self.max[c].history_sum -= u64::from(self.max[c].history[history_idx]);
            }
            num_history_vals = self.history_len;
        }
        for c in 0..3 {
            self.min[c].history[history_idx] = min[c].in_val;
            self.min[c].history_sum += u64::from(min[c].in_val);
            min[c].smoothed = self.min[c].history_sum as f32 / num_history_vals as f32;
            self.max[c].history[history_idx] = max[c].in_val;
            self.max[c].history_sum += u64::from(max[c].in_val);
            max[c].smoothed = self.max[c].history_sum as f32 / num_history_vals as f32;
        }

        let fmin3 = |a: f32, b: f32, c: f32| if a > b { if b > c { c } else { b } } else if a > c { c } else { a };
        let fmax3 = |a: f32, b: f32, c: f32| if a < b { if b < c { c } else { b } } else if a < c { c } else { a };
        let rgb_min_smoothed = fmin3(min[0].smoothed, min[1].smoothed, min[2].smoothed);
        let rgb_max_smoothed = fmax3(max[0].smoothed, max[1].smoothed, max[2].smoothed);

        for c in 0..3 {
            min[c].smoothed = (min[c].smoothed * self.independence)
                + (rgb_min_smoothed * (1.0f32 - self.independence));
            max[c].smoothed = (max[c].smoothed * self.independence)
                + (rgb_max_smoothed * (1.0f32 - self.independence));

            min[c].out = (self.sblackpt[c] as f32 * self.strength)
                + (f32::from(min[c].in_val) * (1.0f32 - self.strength));
            max[c].out = (self.swhitept[c] as f32 * self.strength)
                + (f32::from(max[c].in_val) * (1.0f32 - self.strength));

            if min[c].smoothed == max[c].smoothed {
                let mut in_val = min[c].in_val;
                while in_val <= max[c].in_val {
                    self.lut[c][in_val as usize] = min[c].out as u16;
                    in_val += 1;
                }
            } else {
                let scale = (max[c].out - min[c].out) / (max[c].smoothed - min[c].smoothed);
                let mut in_val = min[c].in_val;
                while in_val <= max[c].in_val {
                    let out_val = (f32::from(in_val) - min[c].smoothed) * scale + min[c].out + 0.5f32;
                    let out_val = av_clip_uintp2(out_val as i32, self.depth);
                    self.lut[c][in_val as usize] = out_val as u16;
                    in_val += 1;
                }
            }
        }

        // Apply the LUTs.
        if self.planar {
            for y in 0..height {
                for x in 0..width {
                    planes[2][y * width + x] = self.lut[0][planes[2][y * width + x] as usize] as u8;
                    planes[0][y * width + x] = self.lut[1][planes[0][y * width + x] as usize] as u8;
                    planes[1][y * width + x] = self.lut[2][planes[1][y * width + x] as usize] as u8;
                }
            }
            if self.num_components == 4 {
                // alpha plane stays as-is (outap[x] = inap[x]).
            }
        } else {
            let step = self.step as usize;
            for y in 0..height {
                for x in 0..width {
                    let p = y * width * step + x * step;
                    for c in 0..3 {
                        let idx = planes[0][p + self.co[c] as usize] as usize;
                        planes[0][p + self.co[c] as usize] = self.lut[c][idx] as u8;
                    }
                    // alpha copied as-is when num_components == 4.
                }
            }
        }

        self.frame_num += 1;
        Ok(make_video_output(frame, frame.width, frame.height, planes, &ls))
    }
}

impl FilterInstance for NormalizeFilter {
    fn name(&self) -> &str {
        "normalize"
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
        self.process(&frame)
    }
}

impl StreamFilter for NormalizeFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ==================================================================== ocr

/// Default `whitelist` of `vf_ocr.c`.
pub const OCR_WHITELIST_DEFAULT: &str =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.:;,-+_!?\"'[]{}()<>|/\\=*&%$#@!~ ";

/// `pix_fmts[]` of `vf_ocr.c` (all 8-bit).
const OCR_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuva444p", "yuva422p", "yuva420p",
];

/// `vf_ocr.c` ocr: the options and pixel formats are ported; the tesseract
/// engine is an external C library and is not embedded (see module docs).
pub struct OcrFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub datapath: Option<String>,
    pub language: String,
    pub whitelist: String,
    pub blacklist: String,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl OcrFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            datapath: None,
            language: "eng".to_string(),
            whitelist: OCR_WHITELIST_DEFAULT.to_string(),
            blacklist: String::new(),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["datapath", "language", "whitelist", "blacklist"], |key, val| {
            match key {
                "datapath" => s.datapath = Some(strip_quotes(val)),
                "language" => s.language = strip_quotes(val),
                "whitelist" => s.whitelist = strip_quotes(val),
                "blacklist" => s.blacklist = strip_quotes(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, OCR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `filter_frame`: tesseract reads the luma plane and the frame is
    /// passed through unchanged (metadata aside).
    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, OCR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured || self.format != frame.format || self.w != frame.width || self.h != frame.height {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        Ok(frame.clone_ref())
    }
}

impl FilterInstance for OcrFilter {
    fn name(&self) -> &str {
        "ocr"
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
        self.process(&frame)
    }
}

impl StreamFilter for OcrFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ==================================================================== pad

/// `AVCOL_RANGE_*` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;

/// `AVAlphaMode` (libavutil/pixfmt.h).
pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
pub const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
pub const AVALPHA_MODE_STRAIGHT: i32 = 2;

/// `var_names[]` of `vf_pad.c`.
const PAD_NAMES: &[&str] = &[
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "x", "y", "a", "sar", "dar",
    "hsub", "vsub",
];

/// `FFDrawContext` subset for 8-bit pixel formats.
#[derive(Clone)]
struct DrawCtx {
    format: i32,
    nb_planes: usize,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    hsub_max: i32,
    vsub_max: i32,
    range: i32,
    rgb2yuv: [[f64; 3]; 3],
}

/// `FFDrawColor` (8-bit: one byte per component).
#[derive(Clone, Copy)]
struct DrawColor {
    comp: [[u8; 8]; 4],
}

/// `ff_matrix_mul_3x3_vec`.
fn matrix_mul_3x3_vec(vec: &[f64; 3], mat: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut dst = [0f64; 3];
    for m in 0..3 {
        dst[m] = vec[0] * mat[m][0] + vec[1] * mat[m][1] + vec[2] * mat[m][2];
    }
    dst
}

/// `ff_fill_rgb2yuv_table` of `libavfilter/colorspace.c`.
fn fill_rgb2yuv_table(coeffs: (f64, f64, f64), m: &mut [[f64; 3]; 3]) {
    let (cr, cg, cb) = coeffs;
    if cr == 0.25 && cg == 0.5 && cb == 0.25 {
        *m = [[0.25, 0.5, 0.25], [-0.25, 0.5, -0.25], [0.5, 0.0, -0.5]];
        return;
    } else if cr == 1.0 && cg == 1.0 && cb == 1.0 {
        *m = [[0.0, 1.0, 0.0], [0.0, -0.5, 0.5], [0.5, -0.5, 0.0]];
        return;
    }
    m[0] = [cr, cg, cb];
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    m[1] = [bscale * cr, bscale * cg, 0.5];
    m[2] = [0.5, rscale * cg, rscale * cb];
}

/// `ff_draw_init2` for the 8-bit formats this port supports.
fn draw_init(format: i32, range_in: i32, alpha: i32) -> Result<DrawCtx, i32> {
    let desc = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
    if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(ENOSYS);
    }
    if desc.flags
        & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA)
        != 0
    {
        return Err(ENOSYS);
    }
    let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
    let mut range = range_in;
    if range == AVCOL_RANGE_UNSPECIFIED {
        range = if matches!(
            desc.name,
            "yuvj420p" | "yuvj422p" | "yuvj444p" | "yuvj411p" | "yuvj440p"
        ) || is_rgb
        {
            AVCOL_RANGE_JPEG
        } else {
            AVCOL_RANGE_MPEG
        };
    }
    if range != AVCOL_RANGE_JPEG && range != AVCOL_RANGE_MPEG {
        return Err(EINVAL);
    }
    let _ = alpha;
    let mut pixelstep = [0i32; 4];
    let mut nb_planes = 0usize;
    let mut depthb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        let c = &desc.comp[i];
        if !(8..=16).contains(&c.depth) {
            return Err(ENOSYS);
        }
        // Documented 8-bit limit: 9..16-bit draw paths are not ported.
        if c.depth != 8 {
            return Err(ENOSYS);
        }
        if c.plane < 0 || c.plane >= 4 {
            return Err(ENOSYS);
        }
        if c.shift != 0 && ((c.shift + c.depth) & 7) != 0 {
            return Err(ENOSYS);
        }
        let db = (c.depth + 7) / 8;
        if depthb != 0 && depthb != db {
            return Err(ENOSYS);
        }
        depthb = db;
        if db * (c.offset + 1) > 16 {
            return Err(ENOSYS);
        }
        if c.offset % db != 0 {
            return Err(ENOSYS);
        }
        if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
            return Err(ENOSYS);
        }
        pixelstep[c.plane as usize] = c.step;
        if pixelstep[c.plane as usize] >= 8 {
            return Err(ENOSYS);
        }
        nb_planes = nb_planes.max(c.plane as usize + 1);
    }
    let mut rgb2yuv = [[0f64; 3]; 3];
    if !is_rgb {
        // AVCOL_SPC_SMPTE170M is the default for non-RGB formats.
        fill_rgb2yuv_table((0.299, 0.587, 0.114), &mut rgb2yuv);
    }
    let mut hsub = [0i32; 4];
    let mut vsub = [0i32; 4];
    hsub[1] = desc.log2_chroma_w;
    hsub[2] = desc.log2_chroma_w;
    vsub[1] = desc.log2_chroma_h;
    vsub[2] = desc.log2_chroma_h;
    Ok(DrawCtx {
        format,
        nb_planes,
        pixelstep,
        hsub,
        vsub,
        hsub_max: desc.log2_chroma_w,
        vsub_max: desc.log2_chroma_h,
        range,
        rgb2yuv,
    })
}

/// `ff_draw_color`.
fn draw_color(draw: &DrawCtx, rgba: [u8; 4], alpha_mode: i32) -> DrawColor {
    let Some(desc) = av_pix_fmt_desc_get(draw.format) else {
        return DrawColor { comp: [[0; 8]; 4] };
    };
    let mut rgbad = [0f64; 4];
    for i in 0..4 {
        rgbad[i] = f64::from(rgba[i]) / 255.0;
    }
    if alpha_mode == AVALPHA_MODE_PREMULTIPLIED {
        for i in 0..3 {
            rgbad[i] *= rgbad[3];
        }
    }
    let mut yuvad = [0f64; 4];
    if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        yuvad[..3].copy_from_slice(&rgbad[..3]);
    } else {
        let v = matrix_mul_3x3_vec(&[rgbad[0], rgbad[1], rgbad[2]], &draw.rgb2yuv);
        yuvad[..3].copy_from_slice(&v);
    }
    yuvad[3] = rgbad[3];
    for i in 0..3 {
        let chroma = desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && i > 0;
        if draw.range == AVCOL_RANGE_MPEG {
            yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
            yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
        } else if chroma {
            yuvad[i] += 0.5;
        }
    }
    if desc.nb_components <= 2 {
        yuvad[1] = yuvad[3];
    }
    let mut color = DrawColor { comp: [[0u8; 8]; 4] };
    for i in 0..desc.nb_components.max(0) as usize {
        let depth = desc.comp[i].depth;
        let shift = desc.comp[i].shift;
        let val = (yuvad[i] * f64::from((1i32 << (depth + shift)) - 1) + 0.5) as u32;
        let plane = desc.comp[i].plane as usize;
        let off = desc.comp[i].offset as usize;
        color.comp[plane][off] = val as u8;
    }
    color
}

/// Plane dimensions of a tightly packed frame (active area).
fn plane_area(desc: &PixDesc, w: i32, h: i32) -> Vec<(usize, usize)> {
    let n = plane_count(desc);
    let mut v = Vec::with_capacity(n);
    for p in 0..n {
        v.push(plane_dims(desc, w, h, p));
    }
    v
}

/// `ff_fill_rectangle` on tight planes, clipped to the active area.
fn fill_rectangle(
    draw: &DrawCtx,
    color: &DrawColor,
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    dst_dims: &[(usize, usize)],
    dst_x: i32,
    dst_y: i32,
    w: i32,
    h: i32,
) {
    for plane in 0..draw.nb_planes {
        let hsub = draw.hsub[plane];
        let vsub = draw.vsub[plane];
        let step = draw.pixelstep[plane].max(0) as usize;
        let px = (dst_x >> hsub) * draw.pixelstep[plane];
        let py = dst_y >> vsub;
        let wp = ceil_rshift(w, hsub);
        let hp = ceil_rshift(h, vsub);
        if hp == 0 {
            return;
        }
        let (_, ph) = dst_dims[plane];
        let ls = dst_ls[plane].max(0) as usize;
        for yy in 0..hp {
            let row = py + yy;
            if row < 0 || row as usize >= ph {
                continue;
            }
            for xx in 0..wp {
                let col = px + xx * draw.pixelstep[plane];
                if col < 0 {
                    continue;
                }
                let col = col as usize;
                if col + step > ls {
                    break;
                }
                dst[plane][row as usize * ls + col..row as usize * ls + col + step]
                    .copy_from_slice(&color.comp[plane][..step]);
            }
        }
    }
}

/// `ff_copy_rectangle2` on tight planes, clipped to the active area.
fn copy_rectangle2(
    draw: &DrawCtx,
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    dst_dims: &[(usize, usize)],
    src: &[Vec<u8>],
    src_ls: &[i32],
    src_dims: &[(usize, usize)],
    dst_x: i32,
    dst_y: i32,
    src_x: i32,
    src_y: i32,
    w: i32,
    h: i32,
) {
    for plane in 0..draw.nb_planes {
        let hsub = draw.hsub[plane];
        let vsub = draw.vsub[plane];
        let step = draw.pixelstep[plane].max(0) as usize;
        let sx = (src_x >> hsub) * draw.pixelstep[plane];
        let sy = src_y >> vsub;
        let dx = (dst_x >> hsub) * draw.pixelstep[plane];
        let dy = dst_y >> vsub;
        let wp = ceil_rshift(w, hsub) as usize * step;
        let hp = ceil_rshift(h, vsub);
        let dls = dst_ls[plane].max(0) as usize;
        let sls = src_ls[plane].max(0) as usize;
        let (_, dph) = dst_dims[plane];
        let (_, sph) = src_dims[plane];
        for yy in 0..hp {
            let drow = dy + yy;
            let srow = sy + yy;
            if drow < 0 || srow < 0 || drow as usize >= dph || srow as usize >= sph {
                continue;
            }
            let d0 = drow as usize * dls + dx.max(0) as usize;
            let s0 = srow as usize * sls + sx.max(0) as usize;
            let n = wp
                .min(dls.saturating_sub(dx.max(0) as usize))
                .min(sls.saturating_sub(sx.max(0) as usize));
            if n == 0 {
                continue;
            }
            dst[plane][d0..d0 + n].copy_from_slice(&src[plane][s0..s0 + n]);
        }
    }
}

/// `ff_draw_round_to_sub`.
fn draw_round_to_sub(draw: &DrawCtx, sub_dir: i32, round_dir: i32, value: i32) -> i32 {
    let shift = if sub_dir != 0 { draw.vsub_max } else { draw.hsub_max };
    if shift == 0 {
        return value;
    }
    let mut value = value;
    if round_dir >= 0 {
        value += if round_dir != 0 { (1 << shift) - 1 } else { 1 << (shift - 1) };
    }
    (value >> shift) << shift
}

/// `AV_OPT_TYPE_RATIONAL` string parsing (`set_string_number`): `num/den`
/// first, otherwise a double via `av_d2q(value, INT_MAX)`.
fn parse_rational_opt(s: &str) -> Result<AVRational, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some((n, d)) = t.split_once(['/', ':']) {
        if !n.trim().is_empty() && !d.trim().is_empty() {
            if let (Ok(num), Ok(den)) = (n.trim().parse::<i32>(), d.trim().parse::<i32>()) {
                return Ok(AVRational::new(num, den));
            }
        }
    }
    let v: f64 = t.parse().map_err(|_| EINVAL)?;
    Ok(av_d2q(v, i32::MAX))
}

/// `vf_pad.c` pad.
pub struct PadFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w_expr: String,
    pub h_expr: String,
    pub x_expr: String,
    pub y_expr: String,
    pub color: [u8; 4],
    pub eval_mode: i32,
    pub aspect: AVRational,
    /// Input sample aspect ratio (`AVFilterLink.sample_aspect_ratio`).
    pub sar: AVRational,
    /// Input colour range (`AVFilterLink.color_range`).
    pub color_range: i32,
    /// Input alpha mode (`AVFilterLink.alpha_mode`).
    pub alpha_mode: i32,
    pub out_w: i32,
    pub out_h: i32,
    pub x: i32,
    pub y: i32,
    pub in_w: i32,
    pub in_h: i32,
    pub inlink_w: i32,
    pub inlink_h: i32,
    draw: Option<DrawCtx>,
    draw_color: DrawColor,
    format: i32,
    configured: bool,
}

impl PadFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w_expr: "iw".to_string(),
            h_expr: "ih".to_string(),
            x_expr: "0".to_string(),
            y_expr: "0".to_string(),
            color: [0, 0, 0, 255],
            eval_mode: 0,
            aspect: AVRational::new(0, 1),
            sar: AVRational::new(0, 1),
            color_range: AVCOL_RANGE_UNSPECIFIED,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            out_w: 0,
            out_h: 0,
            x: 0,
            y: 0,
            in_w: 0,
            in_h: 0,
            inlink_w: 0,
            inlink_h: 0,
            draw: None,
            draw_color: DrawColor { comp: [[0; 8]; 4] },
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["width", "height", "x", "y", "color", "eval", "aspect"],
            |key, val| {
                match key {
                    "width" | "w" => s.w_expr = strip_quotes(val),
                    "height" | "h" => s.h_expr = strip_quotes(val),
                    "x" => s.x_expr = strip_quotes(val),
                    "y" => s.y_expr = strip_quotes(val),
                    "color" => s.color = parse_color_opt(val)?,
                    "eval" => {
                        s.eval_mode = parse_int_named(
                            val,
                            &[("init", 0), ("frame", 1)],
                            0.0,
                            1.0,
                        )? as i32;
                    }
                    "aspect" => s.aspect = parse_rational_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// Dimensions of the padded output (valid after configure/process).
    pub fn dims(&self) -> (i32, i32) {
        (self.out_w, self.out_h)
    }

    fn eval(&self, expr: &str, vars: &mut [f64; 15]) -> Option<f64> {
        let mut e = Expr::parse(expr, PAD_NAMES).ok()?;
        Some(e.eval(vars))
    }

    /// `config_input` (+ `config_output` for the output size).
    fn config(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let draw = draw_init(format, self.color_range, self.alpha_mode)?;
        let color = draw_color(&draw, self.color, self.alpha_mode);

        let mut vars = [0f64; 15];
        vars[0] = w as f64;
        vars[1] = w as f64;
        vars[2] = h as f64;
        vars[3] = h as f64;
        vars[4] = f64::NAN;
        vars[5] = f64::NAN;
        vars[6] = f64::NAN;
        vars[7] = f64::NAN;
        vars[10] = w as f64 / h as f64;
        vars[11] = if self.sar.num != 0 {
            self.sar.num as f64 / self.sar.den as f64
        } else {
            1.0
        };
        vars[12] = vars[10] * vars[11];
        vars[13] = f64::from(1 << draw.hsub_max);
        vars[14] = f64::from(1 << draw.vsub_max);

        // evaluate width and height
        let res = self.eval(&self.w_expr, &mut vars).unwrap_or(0.0);
        vars[4] = res;
        vars[5] = res;
        let res = self.eval(&self.h_expr, &mut vars).ok_or(EINVAL)?;
        let mut oh = res as i32;
        vars[6] = res;
        vars[7] = res;
        if oh == 0 {
            vars[6] = h as f64;
            vars[7] = h as f64;
            oh = h;
        }

        // evaluate the width again, it may depend on the height
        let res = self.eval(&self.w_expr, &mut vars).ok_or(EINVAL)?;
        let mut ow = res as i32;
        vars[4] = res;
        vars[5] = res;
        if ow == 0 {
            vars[4] = w as f64;
            vars[5] = w as f64;
            ow = w;
        }

        let mut adjusted_aspect = self.aspect;
        if adjusted_aspect.num != 0 && adjusted_aspect.den != 0 {
            adjusted_aspect = av_div_q(adjusted_aspect, self.sar);
            if i64::from(oh) < av_rescale(i64::from(ow), i64::from(adjusted_aspect.den), i64::from(adjusted_aspect.num)) {
                oh = av_rescale(i64::from(ow), i64::from(adjusted_aspect.den), i64::from(adjusted_aspect.num)) as i32;
                vars[6] = oh as f64;
                vars[7] = oh as f64;
            } else {
                ow = av_rescale(i64::from(oh), i64::from(adjusted_aspect.num), i64::from(adjusted_aspect.den)) as i32;
                vars[4] = ow as f64;
                vars[5] = ow as f64;
            }
        }

        // evaluate x and y
        let res = self.eval(&self.x_expr, &mut vars).unwrap_or(0.0);
        vars[8] = res;
        let res = self.eval(&self.y_expr, &mut vars).ok_or(EINVAL)?;
        vars[9] = res;
        let mut y = vars[9] as i32;
        // evaluate x again, it may depend on y
        let res = self.eval(&self.x_expr, &mut vars).ok_or(EINVAL)?;
        vars[8] = res;
        let mut x = vars[8] as i32;

        if x < 0 || i64::from(x) + i64::from(w) > i64::from(ow) {
            x = ((i64::from(ow) - i64::from(w)) / 2) as i32;
        }
        if y < 0 || i64::from(y) + i64::from(h) > i64::from(oh) {
            y = ((i64::from(oh) - i64::from(h)) / 2) as i32;
        }

        ow = draw_round_to_sub(&draw, 0, -1, ow);
        oh = draw_round_to_sub(&draw, 1, -1, oh);
        if ow < w || oh < h {
            return Err(EINVAL);
        }
        x = draw_round_to_sub(&draw, 0, -1, x);
        y = draw_round_to_sub(&draw, 1, -1, y);
        let in_w = draw_round_to_sub(&draw, 0, -1, w);
        let in_h = draw_round_to_sub(&draw, 1, -1, h);

        self.inlink_w = w;
        self.inlink_h = h;
        if x < 0
            || y < 0
            || ow <= 0
            || oh <= 0
            || (x as u32).wrapping_add(w as u32) > ow as u32
            || (y as u32).wrapping_add(h as u32) > oh as u32
        {
            return Err(EINVAL);
        }

        self.out_w = ow;
        self.out_h = oh;
        self.x = x;
        self.y = y;
        self.in_w = in_w;
        self.in_h = in_h;
        self.draw = Some(draw);
        self.draw_color = color;
        self.format = format;
        self.configured = true;
        Ok(())
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if self.eval_mode == 1
            && self.configured
            && (frame.width != self.inlink_w || frame.height != self.inlink_h || frame.format != self.format)
        {
            self.config(frame.format, frame.width, frame.height)?;
        }
        if !self.configured || self.format != frame.format {
            self.config(frame.format, frame.width, frame.height)?;
        }
        let draw = self.draw.clone().ok_or(EINVAL)?;
        let linesizes = av_image_fill_linesizes(frame.format, self.out_w)
            .map_err(|_| AVERROR_INVALIDDATA)?;
        let out_dims = plane_area(&d, self.out_w, self.out_h);
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(out_dims.len());
        for p in 0..out_dims.len() {
            planes.push(vec![0u8; linesizes[p].max(0) as usize * out_dims[p].1]);
        }
        let color = self.draw_color;
        let out_ls: Vec<i32> = linesizes.to_vec();
        let (in_planes, in_ls) = copy_planes(frame, &d)?;
        let in_dims = plane_area(&d, frame.width, frame.height);

        // top bar
        if self.y != 0 {
            fill_rectangle(&draw, &color, &mut planes, &out_ls, &out_dims, 0, 0, self.out_w, self.y);
        }
        // bottom bar
        if self.out_h > self.y + self.in_h {
            fill_rectangle(
                &draw,
                &color,
                &mut planes,
                &out_ls,
                &out_dims,
                0,
                self.y + self.in_h,
                self.out_w,
                self.out_h - self.y - self.in_h,
            );
        }
        // left border
        fill_rectangle(&draw, &color, &mut planes, &out_ls, &out_dims, 0, self.y, self.x, frame.height);
        // input
        copy_rectangle2(
            &draw,
            &mut planes,
            &out_ls,
            &out_dims,
            &in_planes,
            &in_ls,
            &in_dims,
            self.x,
            self.y,
            0,
            0,
            frame.width,
            frame.height,
        );
        // right border
        fill_rectangle(
            &draw,
            &color,
            &mut planes,
            &out_ls,
            &out_dims,
            self.x + self.in_w,
            self.y,
            self.out_w - self.x - self.in_w,
            frame.height,
        );

        Ok(make_video_output(frame, self.out_w, self.out_h, planes, &out_ls))
    }
}

impl FilterInstance for PadFilter {
    fn name(&self) -> &str {
        "pad"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.config(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

impl StreamFilter for PadFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================ overlay

pub const OVERLAY_FORMAT_YUV420: i32 = 0;
pub const OVERLAY_FORMAT_YUV420P10: i32 = 1;
pub const OVERLAY_FORMAT_YUV422: i32 = 2;
pub const OVERLAY_FORMAT_YUV422P10: i32 = 3;
pub const OVERLAY_FORMAT_YUV444: i32 = 4;
pub const OVERLAY_FORMAT_YUV444P10: i32 = 5;
pub const OVERLAY_FORMAT_RGB: i32 = 6;
pub const OVERLAY_FORMAT_GBRP: i32 = 7;
pub const OVERLAY_FORMAT_AUTO: i32 = 8;
pub const OVERLAY_FORMAT_NB: i32 = 9;

pub const EVAL_MODE_INIT: i32 = 0;
pub const EVAL_MODE_FRAME: i32 = 1;
pub const EVAL_MODE_NB: i32 = 2;

pub const EOF_ACTION_REPEAT: i32 = 0;
pub const EOF_ACTION_ENDALL: i32 = 1;
pub const EOF_ACTION_PASS: i32 = 2;

/// `var_names[]` of `vf_overlay.c`.
const OVERLAY_NAMES: &[&str] = &[
    "main_w", "W", "main_h", "H", "overlay_w", "w", "overlay_h", "h", "hsub", "vsub", "x", "y",
    "n", "t",
];

const VAR_MAIN_W: usize = 0;
const VAR_MW: usize = 1;
const VAR_MAIN_H: usize = 2;
const VAR_MH: usize = 3;
const VAR_OVERLAY_W: usize = 4;
const VAR_OW: usize = 5;
const VAR_OVERLAY_H: usize = 6;
const VAR_OH: usize = 7;
const VAR_HSUB: usize = 8;
const VAR_VSUB: usize = 9;
const VAR_X: usize = 10;
const VAR_Y: usize = 11;
const VAR_N: usize = 12;
const VAR_T: usize = 13;
const VAR_VARS_NB: usize = 14;

/// `alpha_pix_fmts[]` of `vf_overlay.c` (8-bit members).
const OVERLAY_ALPHA_FORMATS8: &[&str] = &[
    "yuva420p", "yuva422p", "yuva444p", "argb", "abgr", "rgba", "bgra", "gbrap",
];

/// `FAST_DIV255` of `vf_overlay.c`.
#[inline]
fn fast_div255(x: i32) -> i32 {
    (((x) + 128) * 257) >> 16
}

/// `UNPREMULTIPLY_ALPHA` of `vf_overlay.c`.
#[inline]
fn unpremultiply_alpha(x: i32, y: i32) -> i32 {
    (((x) << 16) - ((x) << 9) + (x)) / ((((x) + (y)) << 8) - ((x) + (y)) - (y) * (x))
}

/// `normalize_xy()` of `vf_overlay.c`.
fn normalize_xy(d: f64, chroma_sub: i32) -> i32 {
    if d.is_nan() {
        return i32::MAX;
    }
    (d as i32) & !((1 << chroma_sub) - 1)
}

/// Blend plan chosen from the `format` family and the negotiated formats.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BlendPlan {
    /// `blend_slice_yuv*`: planar YUV, luma then chroma.
    Yuv,
    /// `blend_slice_planar_rgb` (gbrp/gbrap).
    PlanarRgb,
    /// `blend_slice_packed_rgb`.
    PackedRgb,
}

/// `vf_overlay.c` overlay.
pub struct OverlayFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub x: i32,
    pub y: i32,
    pub x_expr: String,
    pub y_expr: String,
    pub eof_action: i32,
    pub eval_mode: i32,
    pub shortest: bool,
    pub format: i32,
    pub repeatlast: bool,
    pub alpha_mode: i32,
    /// Main input alpha mode (`AVFilterLink.alpha_mode`).
    pub main_alpha_mode: i32,
    /// Overlay input alpha mode (`AVFilterLink.alpha_mode`).
    pub overlay_alpha_mode: i32,
    pub hsub: i32,
    pub vsub: i32,
    pub main_is_packed_rgb: bool,
    pub main_rgba_map: [u8; 4],
    pub main_has_alpha: bool,
    pub overlay_is_packed_rgb: bool,
    pub overlay_rgba_map: [u8; 4],
    pub overlay_has_alpha: bool,
    pub main_pix_step: [i32; 4],
    pub overlay_pix_step: [i32; 4],
    pub var_values: [f64; VAR_VARS_NB],
    pub frame_count: i64,
    x_pexpr: Option<Expr>,
    y_pexpr: Option<Expr>,
    main_format: i32,
    overlay_format: i32,
    main_w: i32,
    main_h: i32,
    overlay_w: i32,
    overlay_h: i32,
    plan: Option<BlendPlan>,
    aux_overlay: Option<AVFrame>,
    configured: bool,
}

impl OverlayFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("main", MEDIA_VIDEO),
                FilterPad::new("overlay", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            x: 0,
            y: 0,
            x_expr: "0".to_string(),
            y_expr: "0".to_string(),
            eof_action: EOF_ACTION_REPEAT,
            eval_mode: EVAL_MODE_FRAME,
            shortest: false,
            format: OVERLAY_FORMAT_YUV420,
            repeatlast: true,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            main_alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            overlay_alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            hsub: 0,
            vsub: 0,
            main_is_packed_rgb: false,
            main_rgba_map: [0; 4],
            main_has_alpha: false,
            overlay_is_packed_rgb: false,
            overlay_rgba_map: [0; 4],
            overlay_has_alpha: false,
            main_pix_step: [0; 4],
            overlay_pix_step: [0; 4],
            var_values: [0.0; VAR_VARS_NB],
            frame_count: 0,
            x_pexpr: None,
            y_pexpr: None,
            main_format: -1,
            overlay_format: -1,
            main_w: 0,
            main_h: 0,
            overlay_w: 0,
            overlay_h: 0,
            plan: None,
            aux_overlay: None,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "x",
                "y",
                "eof_action",
                "eval",
                "shortest",
                "format",
                "repeatlast",
                "alpha",
            ],
            |key, val| {
                match key {
                    "x" => s.x_expr = strip_quotes(val),
                    "y" => s.y_expr = strip_quotes(val),
                    "eof_action" => {
                        s.eof_action = parse_int_named(
                            val,
                            &[("repeat", 0), ("endall", 1), ("pass", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    "eval" => {
                        s.eval_mode =
                            parse_int_named(val, &[("init", 0), ("frame", 1)], 0.0, 1.0)? as i32;
                    }
                    "shortest" => s.shortest = parse_bool_opt(val)?,
                    "format" => {
                        s.format = parse_int_named(
                            val,
                            &[
                                ("yuv420", 0),
                                ("yuv420p10", 1),
                                ("yuv422", 2),
                                ("yuv422p10", 3),
                                ("yuv444", 4),
                                ("yuv444p10", 5),
                                ("rgb", 6),
                                ("gbrp", 7),
                                ("auto", 8),
                            ],
                            0.0,
                            8.0,
                        )? as i32;
                    }
                    "repeatlast" => s.repeatlast = parse_bool_opt(val)?,
                    "alpha" => {
                        s.alpha_mode = parse_int_named(
                            val,
                            &[("auto", 0), ("unknown", 0), ("premultiplied", 1), ("straight", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// Effective overlay alpha mode: the `alpha` option overrides the link.
    fn overlay_alpha(&self) -> i32 {
        if self.alpha_mode == AVALPHA_MODE_UNSPECIFIED {
            self.overlay_alpha_mode
        } else {
            self.alpha_mode
        }
    }

    fn main_straight(&self) -> bool {
        self.main_has_alpha && self.main_alpha_mode != AVALPHA_MODE_PREMULTIPLIED
    }

    fn overlay_straight(&self) -> bool {
        self.overlay_alpha() != AVALPHA_MODE_PREMULTIPLIED
    }

    /// `query_formats` membership test (8-bit lists only).
    fn formats_ok(&self, main: &PixDesc, ov: &PixDesc) -> bool {
        match self.format {
            OVERLAY_FORMAT_YUV420 => {
                named_in(main, &["yuv420p", "yuvj420p", "yuva420p", "nv12", "nv21"])
                    && ov.name == "yuva420p"
            }
            OVERLAY_FORMAT_YUV422 => {
                named_in(main, &["yuv422p", "yuvj422p", "yuva422p"]) && ov.name == "yuva422p"
            }
            OVERLAY_FORMAT_YUV444 => {
                named_in(main, &["yuv444p", "yuvj444p", "yuva444p"]) && ov.name == "yuva444p"
            }
            OVERLAY_FORMAT_RGB => {
                named_in(main, &["argb", "rgba", "abgr", "bgra", "rgb24", "bgr24"])
                    && named_in(ov, &["argb", "rgba", "abgr", "bgra"])
            }
            OVERLAY_FORMAT_GBRP => named_in(main, &["gbrp", "gbrap"]) && ov.name == "gbrap",
            OVERLAY_FORMAT_AUTO => named_in(main, OVERLAY_ALPHA_FORMATS8) && named_in(ov, OVERLAY_ALPHA_FORMATS8),
            _ => false,
        }
    }

    /// `config_input_main` + `config_input_overlay`.
    fn setup(
        &mut self,
        main_fmt: i32,
        main_w: i32,
        main_h: i32,
        ov_fmt: i32,
        ov_w: i32,
        ov_h: i32,
    ) -> Result<(), i32> {
        let md = av_pix_fmt_desc_get(main_fmt).ok_or(AVERROR_INVALIDDATA)?;
        let od = av_pix_fmt_desc_get(ov_fmt).ok_or(AVERROR_INVALIDDATA)?;
        if !self.formats_ok(&md, &od) {
            return Err(EINVAL);
        }
        check_depth8(&md)?;
        check_depth8(&od)?;
        if main_w <= 0 || main_h <= 0 || ov_w <= 0 || ov_h <= 0 {
            return Err(EINVAL);
        }

        self.main_pix_step = fill_max_pixsteps(&md);
        self.overlay_pix_step = fill_max_pixsteps(&od);
        self.hsub = md.log2_chroma_w;
        self.vsub = md.log2_chroma_h;
        self.main_is_packed_rgb = fill_rgba_map(&md).is_ok();
        self.main_rgba_map = fill_rgba_map(&md).unwrap_or([0; 4]);
        self.main_has_alpha = named_in(&md, OVERLAY_ALPHA_FORMATS8);
        self.overlay_is_packed_rgb = fill_rgba_map(&od).is_ok();
        self.overlay_rgba_map = fill_rgba_map(&od).unwrap_or([0; 4]);
        self.overlay_has_alpha = named_in(&od, OVERLAY_ALPHA_FORMATS8);

        let plan = match self.format {
            OVERLAY_FORMAT_YUV420
            | OVERLAY_FORMAT_YUV422
            | OVERLAY_FORMAT_YUV444 => Some(BlendPlan::Yuv),
            OVERLAY_FORMAT_GBRP => Some(BlendPlan::PlanarRgb),
            OVERLAY_FORMAT_RGB => Some(BlendPlan::PackedRgb),
            OVERLAY_FORMAT_AUTO => match md.name {
                "yuva420p" | "yuva422p" | "yuva444p" => Some(BlendPlan::Yuv),
                "gbrap" => Some(BlendPlan::PlanarRgb),
                "argb" | "rgba" | "bgra" | "abgr" => Some(BlendPlan::PackedRgb),
                _ => None,
            },
            _ => None,
        };
        let plan = plan.ok_or(EINVAL)?;

        self.var_values[VAR_MAIN_W] = f64::from(main_w);
        self.var_values[VAR_MW] = f64::from(main_w);
        self.var_values[VAR_MAIN_H] = f64::from(main_h);
        self.var_values[VAR_MH] = f64::from(main_h);
        self.var_values[VAR_OVERLAY_W] = f64::from(ov_w);
        self.var_values[VAR_OW] = f64::from(ov_w);
        self.var_values[VAR_OVERLAY_H] = f64::from(ov_h);
        self.var_values[VAR_OH] = f64::from(ov_h);
        self.var_values[VAR_HSUB] = f64::from(1 << md.log2_chroma_w);
        self.var_values[VAR_VSUB] = f64::from(1 << md.log2_chroma_h);
        self.var_values[VAR_X] = f64::NAN;
        self.var_values[VAR_Y] = f64::NAN;
        self.var_values[VAR_N] = 0.0;
        self.var_values[VAR_T] = f64::NAN;

        self.x_pexpr = Some(Expr::parse(&self.x_expr, OVERLAY_NAMES).map_err(|_| EINVAL)?);
        self.y_pexpr = Some(Expr::parse(&self.y_expr, OVERLAY_NAMES).map_err(|_| EINVAL)?);

        if self.eval_mode == EVAL_MODE_INIT {
            self.eval_expr();
        }

        self.main_format = main_fmt;
        self.overlay_format = ov_fmt;
        self.main_w = main_w;
        self.main_h = main_h;
        self.overlay_w = ov_w;
        self.overlay_h = ov_h;
        self.plan = Some(plan);
        self.configured = true;
        Ok(())
    }

    /// `eval_expr()`: x, then y, then x again.
    fn eval_expr(&mut self) {
        let mut vals = self.var_values;
        if let Some(e) = &mut self.x_pexpr {
            vals[VAR_X] = e.eval(&vals);
        }
        if let Some(e) = &mut self.y_pexpr {
            vals[VAR_Y] = e.eval(&vals);
        }
        if let Some(e) = &mut self.x_pexpr {
            vals[VAR_X] = e.eval(&vals);
        }
        self.var_values = vals;
        self.x = normalize_xy(self.var_values[VAR_X], self.hsub);
        self.y = normalize_xy(self.var_values[VAR_Y], self.vsub);
    }

    /// Store the overlay frame for the single-input
    /// [`FilterInstance::filter_frame`] entry point.
    pub fn set_overlay(&mut self, frame: AVFrame) {
        self.aux_overlay = Some(frame);
    }

    /// Two-input overlay: blend `overlay` onto `main`.
    pub fn filter_pair(&mut self, main: &AVFrame, overlay: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured
            || self.main_format != main.format
            || self.main_w != main.width
            || self.main_h != main.height
            || self.overlay_format != overlay.format
            || self.overlay_w != overlay.width
            || self.overlay_h != overlay.height
        {
            self.setup(
                main.format,
                main.width,
                main.height,
                overlay.format,
                overlay.width,
                overlay.height,
            )?;
        }
        if self.eval_mode == EVAL_MODE_FRAME {
            self.var_values[VAR_N] = (self.frame_count + 1) as f64;
            self.var_values[VAR_T] = if main.pts == rustmpeg_util::error::AV_NOPTS_VALUE {
                f64::NAN
            } else {
                main.pts as f64 * (main.time_base.num as f64 / main.time_base.den as f64)
            };
            self.var_values[VAR_OVERLAY_W] = f64::from(overlay.width);
            self.var_values[VAR_OW] = f64::from(overlay.width);
            self.var_values[VAR_OVERLAY_H] = f64::from(overlay.height);
            self.var_values[VAR_OH] = f64::from(overlay.height);
            self.var_values[VAR_MAIN_W] = f64::from(main.width);
            self.var_values[VAR_MW] = f64::from(main.width);
            self.var_values[VAR_MAIN_H] = f64::from(main.height);
            self.var_values[VAR_MH] = f64::from(main.height);
            self.eval_expr();
        }
        self.frame_count += 1;

        if self.x >= main.width
            || self.x + overlay.width < 0
            || self.y >= main.height
            || self.y + overlay.height < 0
        {
            return Ok(main.clone_ref());
        }
        self.blend(main, overlay)
    }

    /// `do_blend` + the selected `blend_slice_*` function (single job).
    fn blend(&mut self, main: &AVFrame, overlay: &AVFrame) -> Result<AVFrame, i32> {
        let md = av_pix_fmt_desc_get(main.format).ok_or(AVERROR_INVALIDDATA)?;
        let od = av_pix_fmt_desc_get(overlay.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut dst, dst_ls) = copy_planes(main, &md)?;
        let (src, src_ls) = copy_planes(overlay, &od)?;
        let src_w = overlay.width;
        let src_h = overlay.height;
        let dst_w = main.width;
        let dst_h = main.height;
        let main_straight = self.main_straight();
        let overlay_straight = self.overlay_straight();
        let plan = self.plan.ok_or(EINVAL)?;
        match plan {
            BlendPlan::PackedRgb => {
                let dstep = self.main_pix_step[0];
                let sstep = self.overlay_pix_step[0];
                if dstep <= 0 || sstep <= 0 {
                    return Err(EINVAL);
                }
                blend_slice_packed_rgb(
                    &mut dst,
                    &dst_ls,
                    &src,
                    &src_ls,
                    self.main_has_alpha,
                    self.x,
                    self.y,
                    overlay_straight,
                    main_straight,
                    self.main_rgba_map,
                    self.overlay_rgba_map,
                    dstep,
                    sstep,
                    src_w,
                    src_h,
                    dst_w,
                    dst_h,
                );
            }
            BlendPlan::Yuv | BlendPlan::PlanarRgb => {
                let yuv = plan == BlendPlan::Yuv;
                let (hsub, vsub) = if yuv { (self.hsub, self.vsub) } else { (md.log2_chroma_w, md.log2_chroma_h) };
                // i = overlay component index, dst_plane = main plane of that component.
                let comps: [(usize, i32, i32); 3] = if yuv {
                    [(0, 0, 0), (1, hsub, vsub), (2, hsub, vsub)]
                } else {
                    [(0, 0, 0), (1, hsub, vsub), (2, hsub, vsub)]
                };
                for &(i, hs, vs) in &comps {
                    let ci = if yuv { i } else { [1usize, 2, 0][i] };
                    let dst_plane = md.comp[ci].plane as usize;
                    let dst_offset = md.comp[ci].offset;
                    let dst_step = md.comp[ci].step;
                    blend_plane8(
                        &mut dst,
                        &dst_ls,
                        &src,
                        &src_ls,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                        i,
                        hs,
                        vs,
                        self.x,
                        self.y,
                        main_straight,
                        dst_plane,
                        dst_offset,
                        dst_step,
                        overlay_straight,
                        yuv,
                    );
                }
                if self.main_has_alpha {
                    alpha_composite8(
                        &mut dst,
                        &dst_ls,
                        &src,
                        &src_ls,
                        src_w,
                        src_h,
                        dst_w,
                        dst_h,
                        self.x,
                        self.y,
                        main_straight,
                    );
                }
            }
        }
        Ok(make_video_output(main, main.width, main.height, dst, &dst_ls))
    }
}

/// `blend_plane_8_8bits` (one job).
#[allow(clippy::too_many_arguments)]
fn blend_plane8(
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    src: &[Vec<u8>],
    src_ls: &[i32],
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    i: usize,
    hsub: i32,
    vsub: i32,
    x: i32,
    y: i32,
    main_straight: bool,
    dst_plane: usize,
    dst_offset: i32,
    dst_step: i32,
    overlay_straight: bool,
    yuv: bool,
) {
    let src_wp = ceil_rshift(src_w, hsub);
    let src_hp = ceil_rshift(src_h, vsub);
    let dst_wp = ceil_rshift(dst_w, hsub);
    let dst_hp = ceil_rshift(dst_h, vsub);
    let yp = y >> vsub;
    let xp = x >> hsub;
    let max = 255i32;
    let mid = 128i32;

    let jmin = (-yp).max(0);
    // Upstream quirk: `jmax` is a *length* fed to ff_slice_pos, and the loop
    // runs `jmin .. jmin + jmax` (same for k, which is a direct bound).
    let jlen = (-yp + dst_hp).min(src_hp.min(dst_hp)).min(yp + src_hp);
    let jend = jmin + jlen;
    let kmin = (-xp).max(0);
    let kmax = (-xp + dst_wp).min(src_wp);

    let sp_ls = src_ls[i].max(0) as usize;
    let ap_ls = src_ls[3].max(0) as usize;
    let dp_ls = dst_ls[dst_plane].max(0) as usize;
    let dap_ls = dst_ls.get(3).copied().unwrap_or(0).max(0) as usize;
    let dstep = dst_step.max(1) as usize;
    let off = dst_offset.max(0) as usize;

    for j in jmin..jend {
        let sp_row = j as usize * sp_ls;
        let dp_row = (yp + j) as usize * dp_ls + off;
        let ap_row = ((j << vsub) as usize) * ap_ls;
        let dap_row = (((yp + j) << vsub) as usize) * dap_ls;
        for k in kmin..kmax {
            let s_idx = sp_row + k as usize;
            let a_idx = ap_row + ((k << hsub) as usize);
            let d_idx = dp_row + ((xp + k) as usize) * dstep;
            let da_idx = dap_row + (((xp + k) << hsub) as usize);
            let mut alpha: i32;
            if hsub != 0 && vsub != 0 && j + 1 < src_hp && k + 1 < src_wp {
                let next = a_idx + ap_ls;
                alpha = (i32::from(src[3][a_idx])
                    + i32::from(src[3][next])
                    + i32::from(src[3][a_idx + 1])
                    + i32::from(src[3][next + 1]))
                    >> 2;
            } else if hsub != 0 || vsub != 0 {
                let alpha_h = if hsub != 0 && k + 1 < src_wp {
                    (i32::from(src[3][a_idx]) + i32::from(src[3][a_idx + 1])) >> 1
                } else {
                    i32::from(src[3][a_idx])
                };
                let alpha_v = if vsub != 0 && j + 1 < src_hp {
                    (i32::from(src[3][a_idx]) + i32::from(src[3][a_idx + ap_ls])) >> 1
                } else {
                    i32::from(src[3][a_idx])
                };
                alpha = (alpha_v + alpha_h) >> 1;
            } else {
                alpha = i32::from(src[3][a_idx]);
            }
            if main_straight && alpha != 0 && alpha != max {
                alpha = unpremultiply_alpha(alpha, i32::from(dst[3][da_idx]));
            }
            let dval = i32::from(dst[dst_plane][d_idx]);
            let sval = i32::from(src[i][s_idx]);
            let out = if overlay_straight {
                fast_div255(dval * (255 - alpha) + sval * alpha)
            } else if i != 0 && yuv {
                av_clip(
                    fast_div255((dval - mid) * (max - alpha)) + sval - mid,
                    -mid,
                    mid,
                ) + mid
            } else {
                i32::from(av_clip_uint8(fast_div255(dval * (255 - alpha)) + sval - 16))
            };
            dst[dst_plane][d_idx] = out as u8;
        }
    }
}

/// `alpha_composite_8_8bits` (one job).
#[allow(clippy::too_many_arguments)]
fn alpha_composite8(
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    src: &[Vec<u8>],
    src_ls: &[i32],
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
    x: i32,
    y: i32,
    main_straight: bool,
) {
    let max = 255i32;
    let imin = (-y).max(0);
    let ilen = (-y + dst_h).min(src_h.min(dst_h)).min(y + src_h);
    let iend = imin + ilen;
    let jmin = (-x).max(0);
    let jmax = (-x + dst_w).min(src_w);
    let sa_ls = src_ls[3].max(0) as usize;
    let da_ls = dst_ls[3].max(0) as usize;
    for i in imin..iend {
        let so = i as usize * sa_ls;
        let dof = (y + i) as usize * da_ls;
        for j in jmin..jmax {
            let s = src[3][so + j as usize];
            let didx = dof + (x + j) as usize;
            let mut alpha = s;
            if main_straight && alpha != 0 && alpha != max as u8 {
                alpha = (unpremultiply_alpha(i32::from(alpha), i32::from(dst[3][didx])) % 256) as u8;
            }
            if i32::from(alpha) == max {
                dst[3][didx] = s;
            } else if alpha > 0 {
                let add = fast_div255((max - i32::from(dst[3][didx])) * i32::from(s)) as u8;
                dst[3][didx] = dst[3][didx].wrapping_add(add);
            }
        }
    }
}

/// `blend_slice_packed_rgb` (one job).
#[allow(clippy::too_many_arguments)]
fn blend_slice_packed_rgb(
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    src: &[Vec<u8>],
    src_ls: &[i32],
    main_has_alpha: bool,
    x: i32,
    y: i32,
    overlay_straight: bool,
    main_straight: bool,
    main_rgba_map: [u8; 4],
    overlay_rgba_map: [u8; 4],
    dstep: i32,
    sstep: i32,
    src_w: i32,
    src_h: i32,
    dst_w: i32,
    dst_h: i32,
) {
    const R: usize = 0;
    const G: usize = 1;
    const B: usize = 2;
    const A: usize = 3;
    let dr = main_rgba_map[R] as usize;
    let dg = main_rgba_map[G] as usize;
    let db = main_rgba_map[B] as usize;
    let da = main_rgba_map[A] as usize;
    let sr = overlay_rgba_map[R] as usize;
    let sg = overlay_rgba_map[G] as usize;
    let sb = overlay_rgba_map[B] as usize;
    let sa = overlay_rgba_map[A] as usize;
    let dstep = dstep.max(1) as usize;
    let sstep = sstep.max(1) as usize;

    let i0 = (-y).max(0);
    let ilen = (-y + dst_h).min(src_h.min(dst_h)).min(y + src_h);
    let iend = i0 + ilen;
    let s_ls = src_ls[0].max(0) as usize;
    let d_ls = dst_ls[0].max(0) as usize;
    for i in i0..iend {
        let sp = i as usize * s_ls;
        let dp = (y + i) as usize * d_ls;
        let j0 = (-x).max(0);
        let jmax = (-x + dst_w).min(src_w);
        for j in j0..jmax {
            let s_off = sp + j as usize * sstep;
            let d_off = dp + (x + j) as usize * dstep;
            let mut alpha = src[0][s_off + sa];
            if main_straight && alpha != 0 && alpha != 255 {
                alpha = (unpremultiply_alpha(i32::from(alpha), i32::from(dst[0][d_off + da])) % 256) as u8;
            }
            match alpha {
                0 => {}
                255 => {
                    dst[0][d_off + dr] = src[0][s_off + sr];
                    dst[0][d_off + dg] = src[0][s_off + sg];
                    dst[0][d_off + db] = src[0][s_off + sb];
                }
                _ => {
                    let a = i32::from(alpha);
                    let blend = |d: u8, s: u8| -> u8 {
                        if overlay_straight {
                            fast_div255(i32::from(d) * (255 - a) + i32::from(s) * a) as u8
                        } else {
                            (fast_div255(i32::from(d) * (255 - a)) + i32::from(s)).min(255) as u8
                        }
                    };
                    dst[0][d_off + dr] = blend(dst[0][d_off + dr], src[0][s_off + sr]);
                    dst[0][d_off + dg] = blend(dst[0][d_off + dg], src[0][s_off + sg]);
                    dst[0][d_off + db] = blend(dst[0][d_off + db], src[0][s_off + sb]);
                }
            }
            if main_has_alpha {
                match alpha {
                    0 => {}
                    255 => dst[0][d_off + da] = src[0][s_off + sa],
                    _ => {
                        let add = fast_div255((255 - i32::from(dst[0][d_off + da])) * i32::from(src[0][s_off + sa])) as u8;
                        dst[0][d_off + da] = dst[0][d_off + da].wrapping_add(add);
                    }
                }
            }
        }
    }
}

impl FilterInstance for OverlayFilter {
    fn name(&self) -> &str {
        "overlay"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        // Only the main link is known here; the overlay link is taken from
        // the first overlay frame in `filter_pair`.
        self.main_format = link.format;
        self.main_w = link.w;
        self.main_h = link.h;
        self.configured = false;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.aux_overlay.take() {
            Some(ov) => self.filter_pair(&frame, &ov),
            None => Ok(frame),
        }
    }
}

impl StreamFilter for OverlayFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =========================================================== premultiply

/// Which of the three filters of `vf_premultiply.c` this instance is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PreMultiplyKind {
    Premultiply,
    Unpremultiply,
    /// `premultiply_dynamic`: in-place, direction from the alpha mode.
    Dynamic,
}

impl PreMultiplyKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Premultiply => "premultiply",
            Self::Unpremultiply => "unpremultiply",
            Self::Dynamic => "premultiply_dynamic",
        }
    }
}

/// 8-bit entries of the non-inplace `pix_fmts[]` list of `vf_premultiply.c`.
const PREMULTIPLY_FORMATS8: &[&str] = &["yuv444p", "yuvj444p", "gbrp", "gray"];

/// 8-bit entries of the inplace `pix_fmts[]` list.
const PREMULTIPLY_FORMATS_ALPHA8: &[&str] = &["yuva444p", "gbrap"];

/// One of the per-plane kernels selected in `filter_frame`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PreMulOp {
    None,
    Pm8,
    Pm8Yuv,
    Pm8Offset,
    Upm8,
    Upm8Yuv,
    Upm8Offset,
}

/// `vf_premultiply.c` premultiply / unpremultiply / premultiply_dynamic.
pub struct PreMultiplyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub inplace: bool,
    pub inverse: bool,
    pub dynamic: bool,
    /// Input frame/link alpha mode (`AVFrame.alpha_mode`).
    pub alpha_mode: i32,
    /// Input frame colour range (`AVFrame.color_range`).
    pub color_range: i32,
    pub width: [i32; 4],
    pub height: [i32; 4],
    pub linesize: [i32; 4],
    pub nb_planes: usize,
    pub half: i32,
    pub depth: i32,
    pub offset: i32,
    pub max: i32,
    ops: [PreMulOp; 4],
    kind: PreMultiplyKind,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
    aux_alpha: Option<AVFrame>,
}

impl PreMultiplyFilter {
    pub fn parse(kind: PreMultiplyKind, args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: Vec::new(),
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            inplace: false,
            inverse: kind == PreMultiplyKind::Unpremultiply,
            dynamic: false,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            width: [0; 4],
            height: [0; 4],
            linesize: [0; 4],
            nb_planes: 0,
            half: 128,
            depth: 8,
            offset: 16,
            max: 255,
            ops: [PreMulOp::None; 4],
            kind,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
            aux_alpha: None,
        });
        walk_opts(args, &["planes", "inplace"], |key, val| {
            match key {
                "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                "inplace" => s.inplace = parse_bool_opt(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if kind == PreMultiplyKind::Dynamic {
            // init(): dynamic is forced in-place.
            s.dynamic = true;
            s.inplace = true;
        }
        s.in_pads.push(FilterPad::new("main", MEDIA_VIDEO));
        if !s.inplace {
            s.in_pads.push(FilterPad::new("alpha", MEDIA_VIDEO));
        }
        Ok(s)
    }

    fn formats_ok(&self, d: &PixDesc) -> bool {
        if self.inplace {
            named_in(d, PREMULTIPLY_FORMATS_ALPHA8)
        } else {
            named_in(d, PREMULTIPLY_FORMATS8)
        }
    }

    /// Output alpha mode set by `query_formats`.
    pub fn output_alpha_mode(&self) -> i32 {
        if self.inverse {
            AVALPHA_MODE_STRAIGHT
        } else {
            AVALPHA_MODE_PREMULTIPLIED
        }
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !self.formats_ok(&d) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1] = ceil_rshift(h, vsub);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, hsub);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.depth = 8;
        self.max = (1 << self.depth) - 1;
        self.half = (1 << self.depth) / 2;
        self.offset = 16 << (self.depth - 8);
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// Kernel selection of `filter_frame`'s format switch (8-bit only).
    fn select_ops(&mut self, name: &str) {
        let full = self.color_range == AVCOL_RANGE_JPEG;
        let limited = self.color_range == AVCOL_RANGE_MPEG;
        let mut ops = [PreMulOp::None; 4];
        if self.inverse {
            match name {
                "yuv444p" | "yuva444p" => {
                    ops[0] = if full { PreMulOp::Upm8 } else { PreMulOp::Upm8Offset };
                    ops[1] = PreMulOp::Upm8Yuv;
                    ops[2] = PreMulOp::Upm8Yuv;
                }
                "yuvj444p" => {
                    ops[0] = PreMulOp::Upm8;
                    ops[1] = PreMulOp::Upm8Yuv;
                    ops[2] = PreMulOp::Upm8Yuv;
                }
                "gbrp" | "gbrap" => {
                    let op = if limited { PreMulOp::Upm8Offset } else { PreMulOp::Upm8 };
                    ops[0] = op;
                    ops[1] = op;
                    ops[2] = op;
                }
                "gray" => {
                    ops[0] = if limited { PreMulOp::Upm8Offset } else { PreMulOp::Upm8 };
                }
                _ => {}
            }
        } else {
            match name {
                "yuv444p" | "yuva444p" => {
                    ops[0] = if full { PreMulOp::Pm8 } else { PreMulOp::Pm8Offset };
                    ops[1] = PreMulOp::Pm8Yuv;
                    ops[2] = PreMulOp::Pm8Yuv;
                }
                "yuvj444p" => {
                    ops[0] = PreMulOp::Pm8;
                    ops[1] = PreMulOp::Pm8Yuv;
                    ops[2] = PreMulOp::Pm8Yuv;
                }
                "gbrp" | "gbrap" => {
                    let op = if limited { PreMulOp::Pm8Offset } else { PreMulOp::Pm8 };
                    ops[0] = op;
                    ops[1] = op;
                    ops[2] = op;
                }
                "gray" => {
                    ops[0] = if limited { PreMulOp::Pm8Offset } else { PreMulOp::Pm8 };
                }
                _ => {}
            }
        }
        self.ops = ops;
    }

    /// Store the alpha input for the single-input
    /// [`FilterInstance::filter_frame`] entry point.
    pub fn set_alpha(&mut self, frame: AVFrame) {
        self.aux_alpha = Some(frame);
    }

    /// 8-bit kernel application (`premultiply8*` / `unpremultiply8*`).
    fn apply_op(
        op: PreMulOp,
        m: u8,
        a: u8,
        half: i32,
        shift_or_max: i32,
        offset: i32,
    ) -> u8 {
        let mi = i32::from(m);
        let ai = i32::from(a);
        match op {
            PreMulOp::None => m,
            PreMulOp::Pm8 => (((mi * ai) + half) >> shift_or_max) as u8,
            PreMulOp::Pm8Yuv => ((((mi - half) * ai) >> shift_or_max) + half) as u8,
            PreMulOp::Pm8Offset => {
                (((((mi - offset) * ai) + half) >> shift_or_max) + offset) as u8
            }
            PreMulOp::Upm8 => {
                if ai > 0 && ai < shift_or_max {
                    (mi * 255 / ai).min(255) as u8
                } else {
                    m
                }
            }
            PreMulOp::Upm8Yuv => {
                if ai > 0 && ai < shift_or_max {
                    ((mi - 128) * 255 / ai + 128).min(255) as u8
                } else {
                    m
                }
            }
            PreMulOp::Upm8Offset => {
                if ai > 0 && ai < shift_or_max {
                    (((mi - offset).max(0)) * 255 / ai + offset).min(255) as u8
                } else {
                    m
                }
            }
        }
    }

    /// `filter_frame` (8-bit): returns the processed frame.
    fn process(&mut self, base: &AVFrame, alpha: &AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(base.format).ok_or(AVERROR_INVALIDDATA)?;
        if !self.formats_ok(&d) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if !self.configured || self.format != base.format || self.w != base.width || self.h != base.height {
            self.setup(base.format, base.width, base.height)?;
        }
        if self.dynamic {
            self.inverse = self.alpha_mode == AVALPHA_MODE_PREMULTIPLIED;
        }
        if self.output_alpha_mode() == self.alpha_mode {
            return Ok(base.clone_ref());
        }
        self.select_ops(d.name);

        let (mut base_planes, base_ls) = copy_planes(base, &d)?;
        let alpha_plane = if self.inplace {
            tight_plane_w(alpha, 3, self.linesize[3].max(0) as usize, self.height[3] as usize)?
        } else {
            if alpha.width != base.width || alpha.height != base.height || alpha.format != base.format {
                return Err(EINVAL);
            }
            tight_plane_w(alpha, 0, self.linesize[0].max(0) as usize, self.height[0] as usize)?
        };
        let alpha_ls = if self.inplace {
            self.linesize[3].max(0) as usize
        } else {
            self.linesize[0].max(0) as usize
        };
        let shift_or_max = if self.inverse { self.max } else { self.depth };
        for p in 0..self.nb_planes {
            if (1 << p) & self.planes == 0 || p == 3 {
                continue;
            }
            let op = self.ops[p];
            if op == PreMulOp::None {
                continue;
            }
            let w = self.width[p].max(0) as usize;
            let rows = self.height[p].max(0) as usize;
            let ls = base_ls[p].max(0) as usize;
            for y in 0..rows {
                for x in 0..w {
                    let m = base_planes[p][y * ls + x];
                    let a = alpha_plane[y * alpha_ls + x];
                    base_planes[p][y * ls + x] =
                        Self::apply_op(op, m, a, self.half, shift_or_max, self.offset);
                }
            }
        }
        Ok(make_video_output(base, base.width, base.height, base_planes, &base_ls))
    }

    /// In-place path (`premultiply_dynamic` / `inplace=1`).
    pub fn filter_one(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        let f = frame.clone_ref();
        self.process(&f, &f)
    }

    /// Two-input path (base, alpha), paired by index like framesync.
    pub fn filter_pair(&mut self, base: &AVFrame, alpha: &AVFrame) -> Result<AVFrame, i32> {
        if self.inplace {
            return self.filter_one(base);
        }
        self.process(base, alpha)
    }
}

impl FilterInstance for PreMultiplyFilter {
    fn name(&self) -> &str {
        self.kind.name()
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
        if self.inplace {
            self.filter_one(&frame)
        } else {
            let alpha = self.aux_alpha.take().ok_or(EINVAL)?;
            self.filter_pair(&frame, &alpha)
        }
    }
}

impl StreamFilter for PreMultiplyFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ==================================================================== factory

fn split_spec(spec: &str) -> (&str, &str) {
    match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    }
}

fn create_named(name: &str, args: &str) -> Result<Box<dyn FilterInstance>, i32> {
    match name {
        "normalize" => Ok(NormalizeFilter::parse(args)? as Box<dyn FilterInstance>),
        "ocr" => Ok(OcrFilter::parse(args)? as Box<dyn FilterInstance>),
        "pad" => Ok(PadFilter::parse(args)? as Box<dyn FilterInstance>),
        "overlay" => Ok(OverlayFilter::parse(args)? as Box<dyn FilterInstance>),
        "premultiply" => Ok(
            PreMultiplyFilter::parse(PreMultiplyKind::Premultiply, args)? as Box<dyn FilterInstance>
        ),
        "unpremultiply" => Ok(
            PreMultiplyFilter::parse(PreMultiplyKind::Unpremultiply, args)? as Box<dyn FilterInstance>
        ),
        "premultiply_dynamic" => Ok(
            PreMultiplyFilter::parse(PreMultiplyKind::Dynamic, args)? as Box<dyn FilterInstance>
        ),
        _ => Err(EINVAL),
    }
}

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    create_named(name, args)
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "normalize" => Ok(NormalizeFilter::parse(args)? as Box<dyn StreamFilter>),
        "ocr" => Ok(OcrFilter::parse(args)? as Box<dyn StreamFilter>),
        "pad" => Ok(PadFilter::parse(args)? as Box<dyn StreamFilter>),
        "overlay" => Ok(OverlayFilter::parse(args)? as Box<dyn StreamFilter>),
        "premultiply" => {
            Ok(PreMultiplyFilter::parse(PreMultiplyKind::Premultiply, args)? as Box<dyn StreamFilter>)
        }
        "unpremultiply" => {
            Ok(PreMultiplyFilter::parse(PreMultiplyKind::Unpremultiply, args)? as Box<dyn StreamFilter>)
        }
        "premultiply_dynamic" => {
            Ok(PreMultiplyFilter::parse(PreMultiplyKind::Dynamic, args)? as Box<dyn StreamFilter>)
        }
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link_for(fmt: i32, w: i32, h: i32) -> Link {
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = w;
        link.h = h;
        link.format = fmt;
        link
    }

    #[test]
    fn normalize_options() {
        let f = NormalizeFilter::parse("").unwrap();
        assert_eq!(f.blackpt, [0, 0, 0, 255]);
        assert_eq!(f.whitept, [255, 255, 255, 255]);
        assert_eq!(f.smoothing, 0);
        assert_eq!(f.independence, 1.0);
        assert_eq!(f.strength, 1.0);
        let f = NormalizeFilter::parse("red:blue:2:0.5:0.25").unwrap();
        assert_eq!(f.blackpt, [255, 0, 0, 255]);
        assert_eq!(f.whitept, [0, 0, 255, 255]);
        assert_eq!(f.smoothing, 2);
        assert_eq!(f.independence, 0.5);
        assert_eq!(f.strength, 0.25);
        assert!(NormalizeFilter::parse("smoothing=-1").is_err());
        assert!(NormalizeFilter::parse("strength=1.5").is_err());
        assert!(NormalizeFilter::parse("independence=-0.1").is_err());
        assert!(NormalizeFilter::parse("bogus=1").is_err());
    }

    #[test]
    fn ocr_defaults() {
        let f = OcrFilter::parse("").unwrap();
        assert_eq!(f.language, "eng");
        assert!(f.whitelist.ends_with(' '));
        assert!(f.whitelist.contains('\\'));
        assert_eq!(f.blacklist, "");
        let f = OcrFilter::parse("eng:deu").unwrap();
        assert_eq!(f.datapath.as_deref(), Some("eng"));
        assert_eq!(f.language, "deu");
    }

    #[test]
    fn pad_options_and_dims() {
        let mut f = PadFilter::parse("").unwrap();
        assert_eq!(f.w_expr, "iw");
        assert_eq!(f.h_expr, "ih");
        assert_eq!(f.x_expr, "0");
        assert_eq!(f.y_expr, "0");
        assert_eq!(f.color, [0, 0, 0, 255]);
        assert_eq!(f.eval_mode, 0);
        assert_eq!(f.aspect, AVRational::new(0, 1));
        let link = link_for(AV_PIX_FMT_YUV420P, 64, 48);
        f.configure(&link).unwrap();
        assert_eq!(f.dims(), (64, 48));
        // w/h/x/y aliases and positional order (aliases share offsets).
        let mut g = PadFilter::parse("80:60:8:6:red").unwrap();
        g.configure(&link).unwrap();
        assert_eq!(g.dims(), (80, 60));
        assert_eq!((g.x, g.y), (8, 6));
        assert_eq!(g.color[0], 255);
        let mut g = PadFilter::parse("width=80:height=60").unwrap();
        g.configure(&link).unwrap();
        assert_eq!(g.dims(), (80, 60));
        // x/y are rounded down to the chroma alignment.
        let mut g = PadFilter::parse("w=81:h=61:x=5:y=3").unwrap();
        g.configure(&link).unwrap();
        assert_eq!(g.dims(), (80, 60));
        assert_eq!((g.x, g.y), (4, 2));
        assert!(PadFilter::parse("w=10:h=10").unwrap().configure(&link).is_err());
        assert!(PadFilter::parse("eval=bogus").is_err());
    }

    #[test]
    fn overlay_options() {
        let f = OverlayFilter::parse("").unwrap();
        assert_eq!(f.x_expr, "0");
        assert_eq!(f.y_expr, "0");
        assert_eq!(f.format, OVERLAY_FORMAT_YUV420);
        assert_eq!(f.eval_mode, EVAL_MODE_FRAME);
        assert_eq!(f.eof_action, EOF_ACTION_REPEAT);
        assert!(!f.shortest);
        assert!(f.repeatlast);
        assert_eq!(f.alpha_mode, AVALPHA_MODE_UNSPECIFIED);
        let f = OverlayFilter::parse("x=W-w:y=H-h:format=rgb:eval=init:alpha=straight").unwrap();
        assert_eq!(f.format, OVERLAY_FORMAT_RGB);
        assert_eq!(f.eval_mode, EVAL_MODE_INIT);
        assert_eq!(f.alpha_mode, AVALPHA_MODE_STRAIGHT);
        assert!(OverlayFilter::parse("format=bogus").is_err());
        // x/y expressions are parsed at configure time (like the C's
        // config_input_overlay), not at init.
        assert!(OverlayFilter::parse("x=(").is_ok());
    }

    #[test]
    fn premultiply_options() {
        let f = PreMultiplyFilter::parse(PreMultiplyKind::Premultiply, "").unwrap();
        assert_eq!(f.planes, 0xF);
        assert!(!f.inplace);
        assert!(!f.inverse);
        let f = PreMultiplyFilter::parse(PreMultiplyKind::Unpremultiply, "planes=1:inplace=1").unwrap();
        assert_eq!(f.planes, 1);
        assert!(f.inplace);
        assert!(f.inverse);
        let f = PreMultiplyFilter::parse(PreMultiplyKind::Dynamic, "").unwrap();
        assert!(f.inplace);
        assert!(f.dynamic);
        assert!(PreMultiplyFilter::parse(PreMultiplyKind::Premultiply, "planes=16").is_err());
        assert!(PreMultiplyFilter::parse(PreMultiplyKind::Premultiply, "inplace=2").is_err());
    }

    #[test]
    fn premultiply_dynamic_direction() {
        // premultiply_dynamic picks the direction from the alpha mode: a
        // premultiplied input is unpremultiplied, anything else is
        // premultiplied.
        let link = link_for(AV_PIX_FMT_YUVA444P, 2, 1);
        let mk = || {
            let mut f = AVFrame::new();
            f.width = 2;
            f.height = 1;
            f.format = AV_PIX_FMT_YUVA444P;
            for p in 0..4 {
                f.buf[p] = Some(AVBuffer::from_bytes(&[100u8, 200]));
                f.linesize[p] = 2;
            }
            f.buf[3] = Some(AVBuffer::from_bytes(&[255u8, 128]));
            f
        };
        let mut f = PreMultiplyFilter::parse(PreMultiplyKind::Dynamic, "").unwrap();
        f.configure(&link).unwrap();
        f.alpha_mode = AVALPHA_MODE_UNSPECIFIED;
        let o = f.filter_one(&mk()).unwrap();
        assert!(!f.inverse);
        assert_eq!(o.plane(0)[0], 100); // a=255: (((100-16)*255+128)>>8)+16
        assert_eq!(o.plane(0)[1], 108); // a=128: (((200-16)*128+128)>>8)+16
        let mut f = PreMultiplyFilter::parse(PreMultiplyKind::Dynamic, "").unwrap();
        f.configure(&link).unwrap();
        f.alpha_mode = AVALPHA_MODE_PREMULTIPLIED;
        let o = f.filter_one(&mk()).unwrap();
        assert!(f.inverse);
        assert_eq!(o.plane(0)[0], 100); // a=255: min(100*255/255, 255)
        assert_eq!(o.plane(0)[1], 255); // a=128: min(200*255/128, 255)
    }

    #[test]
    fn factories_dispatch() {        for spec in [
            "normalize",
            "ocr",
            "pad=w=80:h=60",
            "overlay=x=1:y=2",
            "premultiply",
            "unpremultiply",
            "premultiply_dynamic",
        ] {
            assert!(create_filter(spec).is_ok(), "{spec}");
            assert!(create_stream_filter(spec).is_ok(), "{spec}");
        }
        assert!(create_filter("bogus").is_err());
    }

    #[test]
    fn clip_uintp2_matches_c() {
        assert_eq!(av_clip_uintp2(0, 8), 0);
        assert_eq!(av_clip_uintp2(255, 8), 255);
        assert_eq!(av_clip_uintp2(256, 8), 255);
        assert_eq!(av_clip_uintp2(-1, 8), 0);
        assert_eq!(av_clip_uintp2(-300, 8), 0);
        assert_eq!(av_clip_uintp2(1000, 8), 255);
    }
}
