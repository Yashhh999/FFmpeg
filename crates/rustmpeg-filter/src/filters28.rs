//! Filter batch 28: lut2/tlut2, tpad, huesaturation, pp7 and vectorscope
//! (wave-82).
//!
//! Clean-room ports of `libavfilter/vf_lut2.c`, `libavfilter/vf_tpad.c`,
//! `libavfilter/vf_huesaturation.c`, `libavfilter/vf_pp7.c` and
//! `libavfilter/vf_vectorscope.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`lut2`, `tlut2`, `tpad`,
//! `huesaturation`, `pp7`, `vectorscope`). All are deterministic 8-bit
//! filters. Rejected candidates from the wave pool: `vf_tonemap.c` (only
//! `GBRPF32`/`GBRAPF32`, no 8-bit path), `vf_vmafmotion.c` (needs libvmaf),
//! `vf_find_rect.c` (loads an image file, metadata-only), `vf_signature.c`
//! (hash backends plus MPEG-7 lookup state), `vf_deshake.c` (motion
//! estimation over the transform helpers), `vf_waveform.c` (the graticule
//! machinery is several times the size of this whole batch), `vf_derain.c`
//! and `vf_dnn_detect.c` (neural-network backends), `vf_pp.c`
//! (libpostproc dependency) and `vf_quality.c` (not present in release/9.1).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `lut2`/`tlut2`:
//!   - `c0`/`c1`/`c2`/`c3` (string, defaults `"x"`, runtime options) -
//!     per-component expressions over `w h x y bdx bdy`.
//!   - `d` (int, default 0, range 0..16) - output depth (`lut2` only).
//!   - Positional (`lut2`): `c0 c1 c2 c3 d`; (`tlut2`): `c0 c1 c2 c3`.
//! * `tpad`:
//!   - `start` (int, default 0, range 0..INT_MAX) - frames to delay input.
//!   - `stop` (int, default 0, range -1..INT_MAX) - frames to add at end.
//!   - `start_mode`/`stop_mode` (int, default `add`=0, range 0..1, unit
//!     `mode`): `add`=0 solid-color frames, `clone`=1 clone first/last
//!     frame.
//!   - `start_duration`/`stop_duration` (duration, default 0, range
//!     0..INT64_MAX) - multiplied by the link frame rate into frame counts.
//!   - `color` (color, default `black`) - color of added frames.
//!   - Positional: `start stop start_mode stop_mode start_duration
//!     stop_duration color`.
//! * `huesaturation`:
//!   - `hue` (float, default 0, range -180..180).
//!   - `saturation`/`intensity` (float, default 0, range -1..1).
//!   - `colors` (flags, default `all`=0x3F, range 0..0x3F, unit `colors`):
//!     `r`=1 `y`=2 `g`=4 `c`=8 `b`=16 `m`=32 `a`=63.
//!   - `strength` (float, default 1, range 0..100).
//!   - `rw`/`gw`/`bw` (float, defaults .333/.334/.333, range 0..1) -
//!     channel weights.
//!   - `lightness` (bool, default 0).
//!   - Positional: `hue saturation intensity colors strength rw gw bw
//!     lightness`.
//! * `pp7`:
//!   - `qp` (int, default 0, range 0..64) - forced quantizer (0 = take the
//!     per-block QP from frame side data).
//!   - `mode` (int, default `medium`=2, range 0..2, unit `mode`):
//!     `hard`=0, `soft`=1, `medium`=2.
//!   - Positional: `qp mode`.
//! * `vectorscope`:
//!   - `mode`/`m` (int, default `gray`/`tint`=0, range 0..5, unit `mode`):
//!     `gray`=0, `tint`=0, `color`=1, `color2`=2, `color3`=3, `color4`=4,
//!     `color5`=5.
//!   - `x`/`y` (int, default 1/2, range 0..2) - components on the axes.
//!   - `intensity`/`i` (float, default 0.004, range 0..1).
//!   - `envelope`/`e` (int, default `none`=0, range 0..3, unit `envelope`):
//!     `none`, `instant`, `peak`, `peak+instant`.
//!   - `graticule`/`g` (int, default `none`=0, range 0..3, unit
//!     `graticule`): `none`, `green`, `color`, `invert`.
//!   - `opacity`/`o` (float, default 0.75, range 0..1).
//!   - `flags`/`f` (flags, default `name`=4, range 0..7, unit `flags`):
//!     `white`=1, `black`=2, `name`=4.
//!   - `bgopacity`/`b` (float, default 0.3, range 0..1).
//!   - `lthreshold`/`l`, `hthreshold`/`h` (float, defaults 0/1, range 0..1).
//!   - `colorspace`/`c` (int, default `auto`=0, range 0..2, unit
//!     `colorspace`): `auto`, `601`, `709`.
//!   - `tint0`/`t0`, `tint1`/`t1` (float, default 0, range -1..1).
//!   - Positional: `mode x y intensity envelope graticule opacity flags
//!     bgopacity lthreshold hthreshold colorspace tint0 tint1`.
//!
//! # Pixel formats
//!
//! * `lut2`/`tlut2`: the 8-bit members of its `pix_fmts` list (`BIT8_FMTS`):
//!   `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p yuv422p yuva420p
//!   yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p gray gbrp gbrap`.
//!   Note the upstream list omits the 14/16-bit families even though their
//!   macros exist.
//! * `tpad`: without padding-by-drawing every format; with `add` mode the
//!   formats accepted by `ff_draw_init` (8-bit non-BE planar or packed with
//!   one byte per sample in this port).
//! * `huesaturation`: `rgb24 bgr24 rgba bgra abgr argb 0bgr 0rgb rgb0 bgr0
//!   rgb48 bgr48 rgba64 bgra64` (8-bit members ported).
//! * `pp7`: `yuv444p yuv422p yuv420p yuv411p yuv410p yuv440p yuvj444p
//!   yuvj422p yuvj420p yuvj440p gbrp gray8`.
//! * `vectorscope`: with the default `x=1 y=2` (or `x=2 y=1`) the input list
//!   is `in2_pix_fmts` (8-bit members: `yuva420p yuv420p yuvj420p yuva422p
//!   yuv422p yuvj422p yuva444p yuv444p yuvj444p yuv411p yuvj411p yuv440p
//!   yuv410p gbrap gbrp`); other component pairs use `in1_pix_fmts` (8-bit
//!   members: `yuva444p yuv444p yuvj444p gbrap gbrp`). The 9/10/12-bit
//!   members are skipped. Output is `yuva444p`/`yuv444p` for YUV inputs and
//!   `gbrap`/`gbrp` for RGB inputs (alpha kept when the input has it), always
//!   `256x256` for 8-bit input.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `lut2`'s 16-bit LUT/output combinations and the 9/10/12/14/16-bit
//!   pixel-format families (an output depth above 8 is rejected at
//!   configure time); `huesaturation`'s `do_slice_16_*` and the 16-bit
//!   RGB48/RGBA64 formats; `vectorscope`'s `vectorscope16`,
//!   `*_graticule16` and the 9/10/12-bit input formats. `tpad` and `pp7`
//!   have no higher-depth paths upstream (pp7 is 8-bit only; tpad's drawing
//!   path handles up to 16-bit but only 8-bit is ported).
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates and timeline
//!   `is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * `lut2` is a two-input framesync filter upstream; [`Lut2Filter::merge_frames`]
//!   is the literal pair-wise port and `filter_frame` uses the second input
//!   cached by [`Lut2Filter::set_y_frame`]. Framesync's timestamp matching is
//!   reduced to in-order pairing (both inputs in the oracle are the same
//!   rate/length): `before`/`after` are `EXT_STOP`/`EXT_INFINITY` for input
//!   0 and `EXT_STOP`/`EXT_INFINITY` for input 1, i.e. the first input drives
//!   and the second repeats its last frame after EOF. `tlut2` follows the
//!   one-frame delay exactly (the final frame is dropped at EOF).
//! * `tpad`: the padding color is converted through the `ff_draw_color`
//!   matrix (SMPTE170M luma, MPEG range for YUV, JPEG range for RGB and the
//!   `yuvj*` formats). The link frame rate used by `start_duration`/
//!   `stop_duration` and by the padded frames' `duration` is not part of this
//!   crate's `Link`; [`TPadFilter::frame_rate`] defaults to 25/1 and can be
//!   set before configure. The link color range (also not part of `Link`)
//!   is modelled by [`TPadFilter::color_range`]; note the rawvideo path
//!   upstream tags the gray-family formats full-range (`pc`). The EOF
//!   timestamp bookkeeping of `activate` is approximated (the stream API has
//!   no status pts); only padded-frame pts values are affected, never
//!   pixels. `stop=-1` means "pad forever" upstream and is not representable
//!   in a finite push stream: nothing more is emitted for it.
//! * `huesaturation`: the matrix is built with `f32` operations in the
//!   upstream order. `sinf`/`cosf` are the only libm-dependent steps; with
//!   the default `hue=0` they are exactly 0/1 on every libm, and the oracle
//!   covers non-zero hue too.
//! * `pp7`: the per-block QP table (video encoding parameters side data)
//!   is not modelled; with `qp=0` the filter is a passthrough exactly like
//!   upstream when no QP table is present. `dctB_c` is the C reference (the
//!   x86 SIMD variant is disabled by `-cpuflags 0`). The in-place frame
//!   reuse and the aligned allocation for odd dimensions are replaced by
//!   "always allocate a same-size output", which is pixel-identical.
//! * `vectorscope`: the upstream `filter_frame` finishes by moving each
//!   plane pointer to its last row and negating the linesize. The port
//!   reproduces that as an explicit vertical row reversal (same visible
//!   image, positive linesizes, byte-identical rawvideo output). The
//!   graticule drawing uses the upstream CGA font table; graticules are only
//!   drawn for YUV 8-bit inputs, exactly like the upstream function-pointer
//!   selection. `hypot` (color5) is the only non-basic float op in the main
//!   path. The input link `colorspace` metadata selects the graticule
//!   position set (`cs`); frames built by this crate default to
//!   unspecified, i.e. `cs = 1` like the rawvideo oracle.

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
use rustmpeg_util::eval::{AVExpr, av_expr_eval, av_expr_parse};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_frame_copy_props, av_image_fill_linesizes,
    av_pix_fmt_count_planes, av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_MPEG: i32 = 1;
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

/// `AV_OPT_TYPE_COLOR` value parsing: `av_parse_color` with the alpha suffix
/// semantics of the C (`@0.5` -> `255 * 0.5` truncated to 127).
fn parse_color_opt(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    if let Some((body, a)) = text.split_once('@') {
        let mut rgba = crate::filters2::parse_color(body)?;
        let a = a.trim();
        let alpha = if let Some(hex) = a.strip_prefix("0x") {
            u32::from_str_radix(hex, 16).map_err(|_| EINVAL)? as f64
        } else {
            let norm: f64 = a.parse().map_err(|_| EINVAL)?;
            if norm < 0.0 || norm > 1.0 {
                256.0
            } else {
                255.0 * norm
            }
        };
        if !(0.0..=255.0).contains(&alpha) {
            return Err(EINVAL);
        }
        rgba[3] = alpha as u8;
        Ok(rgba)
    } else {
        crate::filters2::parse_color(&text)
    }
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

/// `AV_OPT_TYPE_FLAGS` value parsing (`opt.c:set_string_number`): each
/// `+`/`-`-prefixed operand is evaluated as an expression over the unit's
/// constant names plus `default max min none all`, validated as 32-bit
/// integer flags (the option min/max are *not* enforced for flags) and
/// OR'ed / AND-NOT'ed into the accumulator. `current` is the field value
/// before this `av_opt_set` call.
fn parse_flags_opt(
    s: &str,
    names: &[(&str, i64)],
    default: i64,
    min: i64,
    max: i64,
    current: i64,
) -> Result<i64, i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let mut acc: i64 = current;
    let mut rest = text;
    if rest.is_empty() {
        return Err(EINVAL);
    }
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
        let mut cnames: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
        let mut cvals: Vec<f64> = names.iter().map(|(_, v)| *v as f64).collect();
        cnames.extend_from_slice(&["default", "max", "min", "none", "all"]);
        cvals.extend_from_slice(&[default as f64, max as f64, min as f64, 0.0, -1.0]);
        let d = rustmpeg_util::eval::av_expr_parse_and_eval(
            tok,
            &cnames,
            &cvals,
            &[],
            &[],
            &[],
            &[],
            &mut (),
        )?;
        // write_number()'s FLAGS validation.
        let scaled = (d * 256.0).round_ties_even() as i64;
        if d < -1.5 || d > 4294967295.5 || scaled & 255 != 0 {
            return Err(EINVAL);
        }
        let operand = d.round_ties_even() as i64 as i32 as u32;
        acc = match cmd {
            Some('+') => ((acc as i32 as u32) | operand) as i32 as i64,
            Some('-') => ((acc as i32 as u32) & !operand) as i32 as i64,
            _ => operand as i32 as i64,
        };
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

/// `av_clip_uintp2_c`.
fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (a.wrapping_neg() >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

/// x86 `cvttss2si`: truncation toward zero, INT_MIN for NaN/out-of-range.
fn cvt_f32_i32(v: f32) -> i32 {
    if v.is_nan() || v >= 2147483648.0f32 || v < -2147483648.0f32 {
        i32::MIN
    } else {
        v as i32
    }
}

/// C `lrintf` under the default round-to-nearest-even mode.
fn lrintf(v: f32) -> i64 {
    v.round_ties_even() as i64
}

/// x86 `cvttsd2si`: truncation toward zero, INT_MIN for NaN/out-of-range.
fn cvt_f64_i32(v: f64) -> i32 {
    if v.is_nan() || v >= 2147483648.0f64 || v < -2147483648.0f64 {
        i32::MIN
    } else {
        v as i32
    }
}

// =================================================================== lut2

const LUT_VAR_NAMES: [&str; 6] = ["w", "h", "x", "y", "bdx", "bdy"];
const LUT_VAR_W: usize = 0;
const LUT_VAR_H: usize = 1;
const LUT_VAR_X: usize = 2;
const LUT_VAR_Y: usize = 3;
const LUT_VAR_BDX: usize = 4;
const LUT_VAR_BDY: usize = 5;

/// 8-bit members of `vf_lut2.c`'s `BIT8_FMTS`.
pub const LUT2_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gray", "gbrp", "gbrap",
];

/// `vf_lut2.c` - `lut2` (two inputs) and `tlut2` (two successive frames).
pub struct Lut2Filter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `c0`..`c3` expression strings.
    pub comp_expr_str: [String; 4],
    /// `d` output depth (0 = same as input).
    pub odepth: i32,
    /// `tlut2` mode.
    pub tlut2: bool,
    widthx: [i32; 4],
    heightx: [i32; 4],
    widthy: [i32; 4],
    heighty: [i32; 4],
    width: [i32; 4],
    height: [i32; 4],
    nb_planesx: usize,
    nb_planesy: usize,
    nb_planes: usize,
    depth: i32,
    depthx: i32,
    depthy: i32,
    var_values: [f64; 6],
    lut: [Vec<u16>; 4],
    comp_expr: [Option<AVExpr>; 4],
    w: i32,
    h: i32,
    configured: bool,
    y_frame: Option<AVFrame>,
    prev_frame: Option<AVFrame>,
}

impl Lut2Filter {
    fn parse_common(args: &str, tlut2: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: if tlut2 {
                vec![FilterPad::new("default", MEDIA_VIDEO)]
            } else {
                vec![
                    FilterPad::new("srcx", MEDIA_VIDEO),
                    FilterPad::new("srcy", MEDIA_VIDEO),
                ]
            },
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            comp_expr_str: [
                "x".to_string(),
                "x".to_string(),
                "x".to_string(),
                "x".to_string(),
            ],
            odepth: 0,
            tlut2,
            widthx: [0; 4],
            heightx: [0; 4],
            widthy: [0; 4],
            heighty: [0; 4],
            width: [0; 4],
            height: [0; 4],
            nb_planesx: 0,
            nb_planesy: 0,
            nb_planes: 0,
            depth: 0,
            depthx: 0,
            depthy: 0,
            var_values: [0.0; 6],
            lut: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            comp_expr: [None, None, None, None],
            w: 0,
            h: 0,
            configured: false,
            y_frame: None,
            prev_frame: None,
        });
        let positional: &[&str] = if tlut2 {
            &["c0", "c1", "c2", "c3"]
        } else {
            &["c0", "c1", "c2", "c3", "d"]
        };
        walk_opts(args, positional, |k, v| {
            match k {
                "c0" => s.comp_expr_str[0] = strip_quotes(v),
                "c1" => s.comp_expr_str[1] = strip_quotes(v),
                "c2" => s.comp_expr_str[2] = strip_quotes(v),
                "c3" => s.comp_expr_str[3] = strip_quotes(v),
                "d" if !tlut2 => s.odepth = parse_int_opt(v, 0.0, 16.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        if s.odepth != 0
            && s.odepth != 8
            && s.odepth != 9
            && s.odepth != 10
            && s.odepth != 12
            && s.odepth != 14
            && s.odepth != 16
        {
            return Err(EINVAL);
        }
        Ok(s)
    }

    /// `lut2` filter.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, false)
    }

    /// `tlut2` filter (same C context, temporal variant).
    pub fn parse_tlut2(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_common(args, true)
    }

    /// Store the second input frame for the single-input adapter path.
    pub fn set_y_frame(&mut self, f: AVFrame) {
        self.y_frame = Some(f);
    }

    /// `config_inputx` + `config_inputy` + the LUT half of `config_output`.
    pub fn configure_pair(&mut self, x: &Link, y: &Link) -> Result<(), i32> {
        let dx = av_pix_fmt_desc_get(x.format).ok_or(EINVAL)?;
        let dy = av_pix_fmt_desc_get(y.format).ok_or(EINVAL)?;
        check_depth8(&dx)?;
        check_depth8(&dy)?;
        if !named_in(&dx, LUT2_FORMATS8) || !named_in(&dy, LUT2_FORMATS8) {
            return Err(EINVAL);
        }
        let had_odepth = self.odepth != 0;
        if self.odepth != 0 && self.odepth != 8 {
            // Only 8-bit output is ported (16-bit LUT template skipped).
            return Err(EINVAL);
        }
        let w = x.w;
        let h = x.h;
        if x.w != y.w || x.h != y.h {
            // lut2_config_output: the two input links must have equal size.
            return Err(EINVAL);
        }
        self.nb_planesx = av_pix_fmt_count_planes(x.format).map_err(|_| EINVAL)? as usize;
        self.nb_planesy = av_pix_fmt_count_planes(y.format).map_err(|_| EINVAL)? as usize;
        self.heightx[1] = ceil_rshift(h, dx.log2_chroma_h);
        self.heightx[2] = self.heightx[1];
        self.heightx[0] = h;
        self.heightx[3] = h;
        self.widthx[1] = ceil_rshift(w, dx.log2_chroma_w);
        self.widthx[2] = self.widthx[1];
        self.widthx[0] = w;
        self.widthx[3] = w;
        self.var_values[LUT_VAR_W] = f64::from(w);
        self.var_values[LUT_VAR_H] = f64::from(h);
        self.depthx = dx.comp[0].depth;
        self.var_values[LUT_VAR_BDX] = f64::from(self.depthx);
        self.depthy = dy.comp[0].depth;
        self.var_values[LUT_VAR_BDY] = f64::from(self.depthy);
        self.heighty[1] = ceil_rshift(h, dy.log2_chroma_h);
        self.heighty[2] = self.heighty[1];
        self.heighty[0] = h;
        self.heighty[3] = h;
        self.widthy[1] = ceil_rshift(w, dy.log2_chroma_w);
        self.widthy[2] = self.widthy[1];
        self.widthy[0] = w;
        self.widthy[3] = w;
        self.w = w;
        self.h = h;

        // lut2_config_output checks this before config_output() fills odepth.
        if !had_odepth && x.format != y.format {
            return Err(EINVAL);
        }

        // config_output (video half).
        self.depth = self.depthx + self.depthy;
        self.nb_planes = self.nb_planesx;
        if self.odepth == 0 {
            self.odepth = self.depthx;
        }
        if self.nb_planesx != self.nb_planesy || self.nb_planesx != self.nb_planes {
            return Err(EINVAL);
        }
        if self.widthx[1] != self.widthy[1]
            || self.heightx[1] != self.heighty[1]
            || self.widthx[2] != self.widthy[2]
            || self.heightx[2] != self.heighty[2]
        {
            return Err(EINVAL);
        }
        let od = av_pix_fmt_desc_get(x.format).ok_or(EINVAL)?;
        self.height[1] = ceil_rshift(h, od.log2_chroma_h);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, od.log2_chroma_w);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        if self.widthx[1] != self.width[1]
            || self.heightx[1] != self.height[1]
            || self.widthx[2] != self.width[2]
            || self.heightx[2] != self.height[2]
        {
            return Err(EINVAL);
        }

        // Compute the LUTs (the expression half of config_output).
        for p in 0..self.nb_planes {
            self.lut[p] = vec![0u16; 1usize << self.depth];
            self.comp_expr[p] = Some(
                av_expr_parse(&self.comp_expr_str[p], &LUT_VAR_NAMES, &[], &[], &[], &[])
                    .map_err(|_| EINVAL)?,
            );
            for y in 0..(1i32 << self.depthy) {
                self.var_values[LUT_VAR_Y] = f64::from(y);
                for x in 0..(1i32 << self.depthx) {
                    self.var_values[LUT_VAR_X] = f64::from(x);
                    let e = self.comp_expr[p].as_mut().ok_or(EINVAL)?;
                    let res = av_expr_eval(e, &self.var_values, &mut ());
                    if res.is_nan() {
                        return Err(EINVAL);
                    }
                    // double -> uint16_t: x86 truncates through cvttsd2si
                    // (out-of-range/NaN -> INT_MIN) then keeps the low 16 bits,
                    // which is what the C build does for these UB conversions.
                    self.lut[p][(y << self.depthx) as usize + x as usize] = cvt_f64_i32(res) as u16;
                }
            }
        }
        self.configured = true;
        Ok(())
    }

    /// `process_frame` (and `tlut2_filter_frame`'s inner call): apply the
    /// lookup table to a pair of frames. `x` is the first input, `y` the
    /// second (for `tlut2`, `x` is the current frame and `y` the previous).
    pub fn merge_frames(&mut self, x: &AVFrame, y: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if x.width != self.w || x.height != self.h || y.width != self.w || y.height != self.h {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(x.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, x);
        out.pts = x.pts;
        // 8-bit inputs: lut_mask = -1, index = (y << depthx) | x.
        let lut_mask: i64 = if self.depthx == 8 && self.depthy == 8 {
            -1
        } else {
            (1i64 << self.depth) - 1
        };
        for p in 0..self.nb_planes {
            let lut = &self.lut[p];
            let srcx = x.plane(p);
            let srcy = y.plane(p);
            let lsx = x.linesize[p].max(0) as usize;
            let lsy = y.linesize[p].max(0) as usize;
            let wpx = self.widthx[p].max(0) as usize;
            let hpx = self.heightx[p].max(0) as usize;
            let lsd = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            for row in 0..hpx {
                let sx = row * lsx;
                let sy = row * lsy;
                let d0 = row * lsd;
                if sx + wpx > srcx.len() || sy + wpx > srcy.len() || d0 + wpx > dst.len() {
                    return Err(EINVAL);
                }
                for col in 0..wpx {
                    let idx = (((srcy[sy + col] as i64) << self.depthx) | srcx[sx + col] as i64)
                        & lut_mask;
                    dst[d0 + col] = av_clip_uintp2(lut[idx as usize] as i32, self.odepth) as u8;
                }
            }
        }
        Ok(out)
    }
}

impl FilterInstance for Lut2Filter {
    fn name(&self) -> &str {
        if self.tlut2 { "tlut2" } else { "lut2" }
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            let link = in_link.clone();
            self.configure_pair(&link, &link)?;
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let y = self.y_frame.take().ok_or(EINVAL)?;
        self.merge_frames(&frame, &y)
    }
}

impl StreamFilter for Lut2Filter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.tlut2 {
            return Ok(vec![self.filter_frame(link, frame)?]);
        }
        if !self.configured {
            self.configure_pair(link, link)?;
        }
        if let Some(prev) = self.prev_frame.take() {
            let out = self.merge_frames(&frame, &prev)?;
            self.prev_frame = Some(frame);
            Ok(vec![out])
        } else {
            self.prev_frame = Some(frame);
            Ok(Vec::new())
        }
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // The last frame stays buffered in the C as well (no flush callback).
        Ok(Vec::new())
    }
}

// =================================================================== tpad

const TPAD_MODE_ADD: i32 = 0;
const TPAD_MODE_CLONE: i32 = 1;

/// `FFDrawContext` subset for 8-bit formats (`drawutils.c:ff_draw_init2`).
#[derive(Clone)]
struct DrawContext {
    desc: rustmpeg_util::PixDesc,
    nb_planes: usize,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    range_jpeg: bool,
    is_rgb: bool,
    /// `rgb2yuv` matrix (`ff_fill_rgb2yuv_table`), identity for RGB.
    rgb2yuv: [[f64; 3]; 3],
}

/// `FFDrawColor`: per-plane pattern bytes.
#[derive(Clone, Copy)]
struct DrawColor {
    comp: [[u8; 8]; 4],
}

impl DrawContext {
    /// `ff_draw_init2(format, AVCOL_SPC_UNSPECIFIED, color_range,
    /// AVALPHA_MODE_UNSPECIFIED, 0)` limited to 8-bit samples. `color_range`
    /// is the link's range (0 = unspecified).
    fn init(format: i32, color_range: i32) -> Result<Self, i32> {
        let desc = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        if desc.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0
        {
            return Err(EINVAL);
        }
        let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
        // csp: RGB for RGB formats, SMPTE170M otherwise.
        // range: the link's range; when unspecified, JPEG for the yuvj*
        // formats and RGB, MPEG otherwise.
        let range_jpeg = match color_range {
            AVCOL_RANGE_JPEG => true,
            AVCOL_RANGE_MPEG => false,
            _ => {
                is_rgb
                    || matches!(
                        desc.name,
                        "yuvj420p" | "yuvj422p" | "yuvj444p" | "yuvj411p" | "yuvj440p"
                    )
            }
        };
        let mut pixelstep = [0i32; 4];
        let mut nb_planes = 0usize;
        for i in 0..desc.nb_components.max(0) as usize {
            let c = &desc.comp[i];
            if c.depth != 8 {
                // Mixed >8 and <=8 depth (or a higher-depth path) is not ported.
                return Err(EINVAL);
            }
            if c.plane >= 4 {
                return Err(EINVAL);
            }
            if c.shift != 0 || c.offset != 0 {
                // Only plain one-byte components are handled here.
                if c.shift != 0 {
                    return Err(EINVAL);
                }
            }
            if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
                return Err(EINVAL);
            }
            pixelstep[c.plane as usize] = c.step;
            if pixelstep[c.plane as usize] >= 8 {
                return Err(EINVAL);
            }
            nb_planes = nb_planes.max(c.plane as usize + 1);
        }
        let mut rgb2yuv = [[0f64; 3]; 3];
        if is_rgb {
            for i in 0..3 {
                rgb2yuv[i][i] = 1.0;
            }
        } else {
            // ff_fill_rgb2yuv_table with SMPTE170M luma coefficients
            // (BT.470BG: 299/1000, 587/1000, 114/1000).
            let cr = 299.0f64 / 1000.0;
            let cg = 587.0f64 / 1000.0;
            let cb = 114.0f64 / 1000.0;
            rgb2yuv[0][0] = cr;
            rgb2yuv[0][1] = cg;
            rgb2yuv[0][2] = cb;
            let bscale = 0.5 / (cb - 1.0);
            let rscale = 0.5 / (cr - 1.0);
            rgb2yuv[1][0] = bscale * cr;
            rgb2yuv[1][1] = bscale * cg;
            rgb2yuv[1][2] = 0.5;
            rgb2yuv[2][0] = 0.5;
            rgb2yuv[2][1] = rscale * cg;
            rgb2yuv[2][2] = rscale * cb;
        }
        Ok(Self {
            desc: *desc,
            nb_planes,
            pixelstep,
            hsub: [0, desc.log2_chroma_w, desc.log2_chroma_w, 0],
            vsub: [0, desc.log2_chroma_h, desc.log2_chroma_h, 0],
            range_jpeg,
            is_rgb,
            rgb2yuv,
        })
    }

    /// `ff_draw_color`.
    fn color(&self, rgba: [u8; 4]) -> DrawColor {
        let mut color = DrawColor {
            comp: [[0u8; 8]; 4],
        };
        let mut rgbad = [0f64; 4];
        for i in 0..4 {
            rgbad[i] = f64::from(rgba[i]) / 255.0;
        }
        let mut yuvad = [0f64; 4];
        if self.is_rgb {
            yuvad[..3].copy_from_slice(&rgbad[..3]);
        } else {
            for m in 0..3 {
                yuvad[m] = rgbad[0] * self.rgb2yuv[m][0]
                    + rgbad[1] * self.rgb2yuv[m][1]
                    + rgbad[2] * self.rgb2yuv[m][2];
            }
        }
        yuvad[3] = rgbad[3];
        for i in 0..3 {
            let chroma = !self.is_rgb && i > 0;
            if !self.range_jpeg {
                yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
                yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
            } else if chroma {
                yuvad[i] += 0.5;
            }
        }
        if self.desc.nb_components <= 2 {
            yuvad[1] = yuvad[3];
        }
        for i in 0..self.desc.nb_components.max(0) as usize {
            let c = &self.desc.comp[i];
            let val = yuvad[i] * f64::from((1i32 << (c.depth + c.shift)) - 1) + 0.5;
            // uint8_t/uint16_t store: only 8-bit is ported.
            color.comp[c.plane as usize][c.offset as usize] = val as u8;
        }
        color
    }

    /// `ff_fill_rectangle` for a full frame.
    fn fill_rectangle(&self, color: &DrawColor, frame: &mut AVFrame) {
        let w = frame.width;
        let h = frame.height;
        for plane in 0..self.nb_planes {
            let step = self.pixelstep[plane].max(0) as usize;
            let wp = ceil_rshift(w, self.hsub[plane]).max(0) as usize;
            let hp = ceil_rshift(h, self.vsub[plane]).max(0) as usize;
            if hp == 0 {
                return;
            }
            let ls = frame.linesize[plane].max(0) as usize;
            let data = frame.plane_mut(plane);
            let pattern = &color.comp[plane][..step];
            let mut off = 0usize;
            for _y in 0..hp {
                for x in 0..wp {
                    let p = off + x * step;
                    if p + step > data.len() {
                        return;
                    }
                    data[p..p + step].copy_from_slice(pattern);
                }
                off += ls;
            }
        }
    }
}

/// `vf_tpad.c` - temporarily pad video frames.
pub struct TPadFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `start`: frames to delay the input.
    pub pad_start: i32,
    /// `stop`: frames to add after the input.
    pub pad_stop: i32,
    /// `start_mode`: 0 = add, 1 = clone.
    pub start_mode: i32,
    /// `stop_mode`: 0 = add, 1 = clone.
    pub stop_mode: i32,
    /// `start_duration` in microseconds.
    pub start_duration: i64,
    /// `stop_duration` in microseconds.
    pub stop_duration: i64,
    /// `color` (RGBA).
    pub rgba_color: [u8; 4],
    /// Link frame rate; upstream reads it from the filter link, which this
    /// crate's [`Link`] does not model. Used by the duration options.
    pub frame_rate: AVRational,
    /// Link color range (`AVCOL_RANGE_*`); upstream reads it from the link.
    pub color_range: i32,
    pts: i64,
    cache_start: Option<AVFrame>,
    cache_stop: Option<AVFrame>,
    draw: Option<DrawContext>,
    color: Option<DrawColor>,
    time_base: AVRational,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
    pending: Vec<AVFrame>,
    in_queue: std::collections::VecDeque<AVFrame>,
}

impl TPadFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            pad_start: 0,
            pad_stop: 0,
            start_mode: TPAD_MODE_ADD,
            stop_mode: TPAD_MODE_ADD,
            start_duration: 0,
            stop_duration: 0,
            rgba_color: [0, 0, 0, 255],
            frame_rate: AVRational::new(25, 1),
            color_range: AVCOL_RANGE_UNSPECIFIED,
            pts: 0,
            cache_start: None,
            cache_stop: None,
            draw: None,
            color: None,
            time_base: AVRational::new(0, 1),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
            pending: Vec::new(),
            in_queue: std::collections::VecDeque::new(),
        });
        walk_opts(
            args,
            &[
                "start",
                "stop",
                "start_mode",
                "stop_mode",
                "start_duration",
                "stop_duration",
                "color",
            ],
            |k, v| {
                match k {
                    "start" => s.pad_start = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32,
                    "stop" => s.pad_stop = parse_int_opt(v, -1.0, i32::MAX as f64)? as i32,
                    "start_mode" => {
                        s.start_mode =
                            parse_int_named(v, &[("add", 0), ("clone", 1)], 0.0, 1.0)? as i32;
                    }
                    "stop_mode" => {
                        s.stop_mode =
                            parse_int_named(v, &[("add", 0), ("clone", 1)], 0.0, 1.0)? as i32;
                    }
                    "start_duration" => {
                        let mut t = 0i64;
                        if rustmpeg_util::parseutils::av_parse_time(&mut t, &strip_quotes(v), true)
                            < 0
                        {
                            return Err(EINVAL);
                        }
                        if t < 0 {
                            return Err(EINVAL);
                        }
                        s.start_duration = t;
                    }
                    "stop_duration" => {
                        let mut t = 0i64;
                        if rustmpeg_util::parseutils::av_parse_time(&mut t, &strip_quotes(v), true)
                            < 0
                        {
                            return Err(EINVAL);
                        }
                        if t < 0 {
                            return Err(EINVAL);
                        }
                        s.stop_duration = t;
                    }
                    "color" => s.rgba_color = parse_color_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `needs_drawing`.
    fn needs_drawing(&self) -> bool {
        (self.stop_mode == TPAD_MODE_ADD && (self.pad_stop != 0 || self.stop_duration != 0))
            || (self.start_mode == TPAD_MODE_ADD
                && (self.pad_start != 0 || self.start_duration != 0))
    }

    /// Duration of one output frame (`av_rescale_q(1, av_inv_q(frame_rate),
    /// time_base)`).
    fn frame_duration(&self) -> i64 {
        let inv = AVRational::new(self.frame_rate.den, self.frame_rate.num.max(1));
        rustmpeg_util::mathematics::av_rescale_q(1, inv, self.time_base)
    }

    /// Allocate a blank frame of the configured size and fill it with the
    /// configured color (`ff_get_video_buffer` + `ff_fill_rectangle`).
    fn make_blank(&mut self) -> Result<AVFrame, i32> {
        let mut f = alloc_video_frame(self.format, self.w, self.h)?;
        let draw = self.draw.as_ref().ok_or(EINVAL)?;
        let color = self.color.as_ref().ok_or(EINVAL)?;
        draw.fill_rectangle(color, &mut f);
        Ok(f)
    }
}

impl FilterInstance for TPadFilter {
    fn name(&self) -> &str {
        "tpad"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Ok(());
        }
        self.w = in_link.w;
        self.h = in_link.h;
        self.format = in_link.format;
        self.time_base = in_link.time_base;
        if self.needs_drawing() {
            let draw = DrawContext::init(in_link.format, self.color_range)?;
            self.color = Some(draw.color(self.rgba_color));
            self.draw = Some(draw);
        }
        // config_input duration -> frame-count conversion.
        let inv_time_base = AVRational::new(1_000_000, 1);
        if self.start_duration != 0 {
            self.pad_start = rustmpeg_util::mathematics::av_rescale_q(
                self.start_duration,
                self.frame_rate,
                inv_time_base,
            ) as i32;
        }
        if self.stop_duration != 0 {
            self.pad_stop = rustmpeg_util::mathematics::av_rescale_q(
                self.stop_duration,
                self.frame_rate,
                inv_time_base,
            ) as i32;
        }
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.in_queue.push_back(frame);
        while self.pending.is_empty() {
            let f = self.in_queue.pop_front().ok_or(EINVAL)?;
            let out = self.push_frame(link, f)?;
            self.pending.extend(out);
        }
        Ok(self.pending.remove(0))
    }
}

impl StreamFilter for TPadFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        // Start padding.
        if self.start_mode == TPAD_MODE_ADD {
            while self.pad_start > 0 {
                let mut f = self.make_blank()?;
                let duration = self.frame_duration();
                f.pts = self.pts;
                f.duration = duration;
                self.pts += duration;
                self.pad_start -= 1;
                out.push(f);
            }
        } else if self.pad_start > 0 {
            if self.cache_start.is_none() {
                self.cache_start = Some(frame.clone());
            }
            while self.pad_start > 0 {
                let mut f = self.cache_start.clone().ok_or(EINVAL)?;
                let duration = self.frame_duration();
                f.pts = self.pts;
                f.duration = duration;
                self.pts += duration;
                self.pad_start -= 1;
                out.push(f);
            }
            self.cache_start = None;
        }
        // The frame itself.
        if self.stop_mode == TPAD_MODE_CLONE && self.pad_stop != 0 {
            self.cache_stop = Some(frame.clone());
        }
        let mut frame = frame;
        frame.pts = frame.pts.wrapping_add(self.pts);
        out.push(frame);
        Ok(out)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        // A pending ADD start pad still runs at EOF in the C.
        if self.start_mode == TPAD_MODE_ADD {
            while self.pad_start > 0 {
                let mut f = self.make_blank()?;
                let duration = self.frame_duration();
                f.pts = self.pts;
                f.duration = duration;
                self.pts += duration;
                self.pad_start -= 1;
                out.push(f);
            }
        }
        if self.pad_stop == 0 {
            return Ok(out);
        }
        if self.stop_mode == TPAD_MODE_ADD {
            // stop=-1 means "pad forever" upstream; a finite stream cannot
            // express it, so nothing more is emitted here.
            while self.pad_stop > 0 {
                let mut f = self.make_blank()?;
                let duration = self.frame_duration();
                f.pts = self.pts;
                f.duration = duration;
                self.pts += duration;
                self.pad_stop -= 1;
                out.push(f);
            }
        } else if let Some(cached) = self.cache_stop.clone() {
            while self.pad_stop > 0 {
                let mut f = cached.clone();
                let duration = self.frame_duration();
                f.pts = self.pts;
                f.duration = duration;
                self.pts += duration;
                self.pad_stop -= 1;
                out.push(f);
            }
        }
        Ok(out)
    }
}

// ========================================================== huesaturation

const HS_R: usize = 0;
const HS_G: usize = 1;
const HS_B: usize = 2;

const HS_REDS: i32 = 0;
const HS_YELLOWS: i32 = 1;
const HS_GREENS: i32 = 2;
const HS_CYANS: i32 = 3;
const HS_BLUES: i32 = 4;
const HS_MAGENTAS: i32 = 5;

const HS_RED: i32 = 1 << HS_REDS;
const HS_YELLOW: i32 = 1 << HS_YELLOWS;
const HS_GREEN: i32 = 1 << HS_GREENS;
const HS_CYAN: i32 = 1 << HS_CYANS;
const HS_BLUE: i32 = 1 << HS_BLUES;
const HS_MAGENTA: i32 = 1 << HS_MAGENTAS;
const HS_ALL: i32 = 0x3F;

const HS_DENOM: i64 = 0x10000;

/// 8-bit members of `vf_huesaturation.c`'s `pixel_fmts[]`.
pub const HUESATURATION_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "abgr", "argb", "0bgr", "0rgb", "rgb0", "bgr0",
];

fn hs_fast_div255(x: i32) -> i32 {
    ((x + 128) * 257) >> 16
}

fn hs_lerpi8(v0: i32, v1: i32, f: i32, _max: i32) -> i32 {
    v0 + hs_fast_div255((v1 - v0) * f)
}

fn hs_get_triplet(m: &[[i64; 4]; 4], r: &mut i64, g: &mut i64, b: &mut i64) {
    let (ir, ig, ib) = (*r, *g, *b);
    *r = (ir * m[0][0] + ig * m[1][0] + ib * m[2][0]) >> 16;
    *g = (ir * m[0][1] + ig * m[1][1] + ib * m[2][1]) >> 16;
    *b = (ir * m[0][2] + ig * m[1][2] + ib * m[2][2]) >> 16;
}

fn hs_identity_matrix(matrix: &mut [[f32; 4]; 4]) {
    for y in 0..4 {
        for x in 0..4 {
            matrix[y][x] = (y == x) as i32 as f32;
        }
    }
}

fn hs_matrix_multiply(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], c: &mut [[f32; 4]; 4]) {
    let mut temp = [[0f32; 4]; 4];
    for y in 0..4 {
        for x in 0..4 {
            temp[y][x] =
                b[y][0] * a[0][x] + b[y][1] * a[1][x] + b[y][2] * a[2][x] + b[y][3] * a[3][x];
        }
    }
    *c = temp;
}

fn hs_colorscale_matrix(matrix: &mut [[f32; 4]; 4], r: f32, g: f32, b: f32) {
    let mut temp = [[0f32; 4]; 4];
    temp[0][0] = r;
    temp[0][1] = 0.0;
    temp[0][2] = 0.0;
    temp[0][3] = 0.0;
    temp[1][0] = 0.0;
    temp[1][1] = g;
    temp[1][2] = 0.0;
    temp[1][3] = 0.0;
    temp[2][0] = 0.0;
    temp[2][1] = 0.0;
    temp[2][2] = b;
    temp[2][3] = 0.0;
    temp[3][0] = 0.0;
    temp[3][1] = 0.0;
    temp[3][2] = 0.0;
    temp[3][3] = 1.0;
    let orig = *matrix;
    hs_matrix_multiply(&temp, &orig, matrix);
}

fn hs_saturation_matrix(matrix: &mut [[f32; 4]; 4], saturation: f32, rlw: f32, glw: f32, blw: f32) {
    let s = 1.0f32 - saturation;
    let a = s * rlw + saturation;
    let b = s * rlw;
    let c = s * rlw;
    let d = s * glw;
    let e = s * glw + saturation;
    let f = s * glw;
    let g = s * blw;
    let h = s * blw;
    let i = s * blw + saturation;
    let mut m = [[0f32; 4]; 4];
    m[0][0] = a;
    m[0][1] = b;
    m[0][2] = c;
    m[0][3] = 0.0;
    m[1][0] = d;
    m[1][1] = e;
    m[1][2] = f;
    m[1][3] = 0.0;
    m[2][0] = g;
    m[2][1] = h;
    m[2][2] = i;
    m[2][3] = 0.0;
    m[3][0] = 0.0;
    m[3][1] = 0.0;
    m[3][2] = 0.0;
    m[3][3] = 1.0;
    let orig = *matrix;
    hs_matrix_multiply(&m, &orig, matrix);
}

fn hs_matrix2imatrix(matrix: &[[f32; 4]; 4], imatrix: &mut [[i64; 4]; 4]) {
    for y in 0..4 {
        for x in 0..4 {
            imatrix[y][x] = lrintf(matrix[y][x] * HS_DENOM as f32);
        }
    }
}

fn hs_x_rotate_matrix(matrix: &mut [[f32; 4]; 4], rs: f32, rc: f32) {
    let mut m = [[0f32; 4]; 4];
    m[0] = [1.0, 0.0, 0.0, 0.0];
    m[1] = [0.0, rc, rs, 0.0];
    m[2] = [0.0, -rs, rc, 0.0];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    let orig = *matrix;
    hs_matrix_multiply(&m, &orig, matrix);
}

fn hs_y_rotate_matrix(matrix: &mut [[f32; 4]; 4], rs: f32, rc: f32) {
    let mut m = [[0f32; 4]; 4];
    m[0] = [rc, 0.0, -rs, 0.0];
    m[1] = [0.0, 1.0, 0.0, 0.0];
    m[2] = [rs, 0.0, rc, 0.0];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    let orig = *matrix;
    hs_matrix_multiply(&m, &orig, matrix);
}

fn hs_z_rotate_matrix(matrix: &mut [[f32; 4]; 4], rs: f32, rc: f32) {
    let mut m = [[0f32; 4]; 4];
    m[0] = [rc, rs, 0.0, 0.0];
    m[1] = [-rs, rc, 0.0, 0.0];
    m[2] = [0.0, 0.0, 1.0, 0.0];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    let orig = *matrix;
    hs_matrix_multiply(&m, &orig, matrix);
}

fn hs_z_shear_matrix(matrix: &mut [[f32; 4]; 4], dx: f32, dy: f32) {
    let mut m = [[0f32; 4]; 4];
    m[0] = [1.0, 0.0, dx, 0.0];
    m[1] = [0.0, 1.0, dy, 0.0];
    m[2] = [0.0, 0.0, 1.0, 0.0];
    m[3] = [0.0, 0.0, 0.0, 1.0];
    let orig = *matrix;
    hs_matrix_multiply(&m, &orig, matrix);
}

fn hs_transform_point(
    matrix: &[[f32; 4]; 4],
    x: f32,
    y: f32,
    z: f32,
    tx: &mut f32,
    ty: &mut f32,
    tz: &mut f32,
) {
    *tx = x * matrix[0][0] + y * matrix[1][0] + z * matrix[2][0] + matrix[3][0];
    *ty = x * matrix[0][1] + y * matrix[1][1] + z * matrix[2][1] + matrix[3][1];
    *tz = x * matrix[0][2] + y * matrix[1][2] + z * matrix[2][2] + matrix[3][2];
}

/// `sinf(rotation * M_PI / 180.f)` with the C double promotion of `M_PI`.
fn hs_sin_deg(rotation: f32) -> f32 {
    let arg = (f64::from(rotation) * std::f64::consts::PI / 180.0f64) as f32;
    arg.sin()
}

fn hs_cos_deg(rotation: f32) -> f32 {
    let arg = (f64::from(rotation) * std::f64::consts::PI / 180.0f64) as f32;
    arg.cos()
}

fn hs_hue_rotate_matrix(matrix: &mut [[f32; 4]; 4], rotation: f32, rlw: f32, glw: f32, blw: f32) {
    let mag = std::f32::consts::SQRT_2;
    let xrs = 1.0f32 / mag;
    let xrc = 1.0f32 / mag;
    hs_x_rotate_matrix(matrix, xrs, xrc);

    let mag = 3.0f32.sqrt();
    let yrs = -1.0f32 / mag;
    let yrc = std::f32::consts::SQRT_2 / mag;
    hs_y_rotate_matrix(matrix, yrs, yrc);

    let (mut lx, mut ly, mut lz) = (0f32, 0f32, 0f32);
    hs_transform_point(matrix, rlw, glw, blw, &mut lx, &mut ly, &mut lz);
    let zsx = if lz == 0.0 { 0.0 } else { lx / lz };
    let zsy = if lz == 0.0 { 0.0 } else { ly / lz };
    hs_z_shear_matrix(matrix, zsx, zsy);

    let zrs = hs_sin_deg(rotation);
    let zrc = hs_cos_deg(rotation);
    hs_z_rotate_matrix(matrix, zrs, zrc);

    hs_z_shear_matrix(matrix, -zsx, -zsy);

    hs_y_rotate_matrix(matrix, -yrs, yrc);
    hs_x_rotate_matrix(matrix, -xrs, xrc);
}

fn hs_shue_rotate_matrix(matrix: &mut [[f32; 4]; 4], rotation: f32) {
    let mag = std::f32::consts::SQRT_2;
    let xrs = 1.0f32 / mag;
    let xrc = 1.0f32 / mag;
    hs_x_rotate_matrix(matrix, xrs, xrc);

    let mag = 3.0f32.sqrt();
    let yrs = -1.0f32 / mag;
    let yrc = std::f32::consts::SQRT_2 / mag;
    hs_y_rotate_matrix(matrix, yrs, yrc);

    let zrs = hs_sin_deg(rotation);
    let zrc = hs_cos_deg(rotation);
    hs_z_rotate_matrix(matrix, zrs, zrc);

    hs_y_rotate_matrix(matrix, -yrs, yrc);
    hs_x_rotate_matrix(matrix, -xrs, xrc);
}

/// `ff_fill_rgba_map` for an 8-bit RGB pixel format.
fn hs_rgba_map(d: &rustmpeg_util::PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    if d.flags
        & (AV_PIX_FMT_FLAG_BITSTREAM
            | AV_PIX_FMT_FLAG_HWACCEL
            | AV_PIX_FMT_FLAG_BAYER
            | AV_PIX_FMT_FLAG_XYZ
            | AV_PIX_FMT_FLAG_PALETTE)
        != 0
    {
        return Err(EINVAL);
    }
    if d.nb_components != 3 + i32::from(d.flags & AV_PIX_FMT_FLAG_ALPHA != 0) {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        if d.nb_components != plane_count(d) as i32 {
            return Err(EINVAL);
        }
        map[HS_R] = d.comp[0].plane as u8;
        map[HS_G] = d.comp[1].plane as u8;
        map[HS_B] = d.comp[2].plane as u8;
        map[3] = if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            d.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = false;
        for i in 0..d.nb_components.max(0) as usize {
            if d.comp[i].depth != 8 {
                return Err(EINVAL);
            }
            let pos = d.comp[i].offset as u8;
            had0 |= pos == 0;
            map[i] = pos;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    if map[HS_R] == map[HS_G]
        || map[HS_G] == map[HS_B]
        || map[HS_B] == map[HS_R]
        || map[HS_R] == map[3]
        || map[HS_G] == map[3]
        || map[HS_B] == map[3]
    {
        return Err(EINVAL);
    }
    Ok(map)
}

/// `vf_huesaturation.c` - apply hue/saturation/intensity adjustments to RGB.
pub struct HueSaturationFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `hue` in degrees.
    pub hue: f32,
    /// `saturation` shift.
    pub saturation: f32,
    /// `intensity` shift.
    pub intensity: f32,
    /// `strength`.
    pub strength: f32,
    /// `rw` channel weight.
    pub rlw: f32,
    /// `gw` channel weight.
    pub glw: f32,
    /// `bw` channel weight.
    pub blw: f32,
    /// `lightness` bool.
    pub lightness: i32,
    /// `colors` flags.
    pub colors: i32,
    depth: i32,
    matrix: [[f32; 4]; 4],
    imatrix: [[i64; 4]; 4],
    step: i32,
    rgba_map: [u8; 4],
    configured: bool,
}

impl HueSaturationFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hue: 0.0,
            saturation: 0.0,
            intensity: 0.0,
            strength: 1.0,
            rlw: 0.333,
            glw: 0.334,
            blw: 0.333,
            lightness: 0,
            colors: HS_ALL,
            depth: 8,
            matrix: [[0f32; 4]; 4],
            imatrix: [[0i64; 4]; 4],
            step: 0,
            rgba_map: [0; 4],
            configured: false,
        });
        walk_opts(
            args,
            &[
                "hue",
                "saturation",
                "intensity",
                "colors",
                "strength",
                "rw",
                "gw",
                "bw",
                "lightness",
            ],
            |k, v| {
                match k {
                    "hue" => s.hue = parse_float_opt(v, -180.0, 180.0)?,
                    "saturation" => s.saturation = parse_float_opt(v, -1.0, 1.0)?,
                    "intensity" => s.intensity = parse_float_opt(v, -1.0, 1.0)?,
                    "colors" => {
                        s.colors = parse_flags_opt(
                            v,
                            &[
                                ("r", i64::from(HS_RED)),
                                ("y", i64::from(HS_YELLOW)),
                                ("g", i64::from(HS_GREEN)),
                                ("c", i64::from(HS_CYAN)),
                                ("b", i64::from(HS_BLUE)),
                                ("m", i64::from(HS_MAGENTA)),
                                ("a", i64::from(HS_ALL)),
                            ],
                            i64::from(HS_ALL),
                            0,
                            i64::from(HS_ALL),
                            i64::from(s.colors),
                        )? as i32;
                    }
                    "strength" => s.strength = parse_float_opt(v, 0.0, 100.0)?,
                    "rw" => s.rlw = parse_float_opt(v, 0.0, 1.0)?,
                    "gw" => s.glw = parse_float_opt(v, 0.0, 1.0)?,
                    "bw" => s.blw = parse_float_opt(v, 0.0, 1.0)?,
                    "lightness" => s.lightness = parse_int_opt(v, 0.0, 1.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, _w: i32, _h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if !named_in(&d, HUESATURATION_FORMATS8) || d.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        let bpp = self.depth >> 3;
        self.step =
            rustmpeg_util::av_get_padded_bits_per_pixel(format) >> (3 + i32::from(bpp == 2));
        self.rgba_map = hs_rgba_map(&d)?;
        self.configured = true;
        Ok(())
    }

    /// `init_matrix`.
    fn init_matrix(&mut self) {
        let i = 1.0f32 + self.intensity;
        let saturation = 1.0f32 + self.saturation;
        let hue = self.hue;

        hs_identity_matrix(&mut self.matrix);
        hs_colorscale_matrix(&mut self.matrix, i, i, i);
        hs_saturation_matrix(&mut self.matrix, saturation, self.rlw, self.glw, self.blw);

        if self.lightness != 0 {
            hs_hue_rotate_matrix(&mut self.matrix, hue, self.rlw, self.glw, self.blw);
        } else {
            hs_shue_rotate_matrix(&mut self.matrix, hue);
        }

        hs_matrix2imatrix(&self.matrix, &mut self.imatrix);
    }

    /// One full-frame slice of the 8-bit path (`do_slice_8_xall`).
    fn do_slice(&self, frame: &mut AVFrame, xall: bool) {
        let imax = 255i32;
        let strength = self.strength;
        let colors = self.colors;
        let step = self.step.max(1) as usize;
        let width = frame.width.max(0) as usize;
        let process_h = frame.height.max(0) as usize;
        let linesize = frame.linesize[0].max(0) as usize;
        let offset_r = self.rgba_map[HS_R] as usize;
        let offset_g = self.rgba_map[HS_G] as usize;
        let offset_b = self.rgba_map[HS_B] as usize;
        let plane = frame.plane_mut(0);
        for y in 0..process_h {
            let row = y * linesize;
            for x in (0..width * step).step_by(step) {
                let mut ir = i64::from(plane[row + offset_r + x]);
                let mut ig = i64::from(plane[row + offset_g + x]);
                let mut ib = i64::from(plane[row + offset_b + x]);
                let ro = ir;
                let go = ig;
                let bo = ib;

                if xall {
                    hs_get_triplet(&self.imatrix, &mut ir, &mut ig, &mut ib);
                } else {
                    let min = ir.min(ig).min(ib);
                    let max = ir.max(ig).max(ib);
                    let flags = (i32::from(ir == max) << HS_REDS)
                        | (i32::from(ir == min) << HS_CYANS)
                        | (i32::from(ig == max) << HS_GREENS)
                        | (i32::from(ig == min) << HS_MAGENTAS)
                        | (i32::from(ib == max) << HS_BLUES)
                        | (i32::from(ib == min) << HS_YELLOWS);
                    if colors & flags != 0 {
                        let mut f = 0i64;
                        if colors & HS_RED != 0 {
                            f = f.max(ir - ig.max(ib));
                        }
                        if colors & HS_YELLOW != 0 {
                            f = f.max(ir.min(ig) - ib);
                        }
                        if colors & HS_GREEN != 0 {
                            f = f.max(ig - ir.max(ib));
                        }
                        if colors & HS_CYAN != 0 {
                            f = f.max(ig.min(ib) - ir);
                        }
                        if colors & HS_BLUE != 0 {
                            f = f.max(ib - ir.max(ig));
                        }
                        if colors & HS_MAGENTA != 0 {
                            f = f.max(ir.min(ib) - ig);
                        }
                        let ff = f as f32 * strength;
                        let f = cvt_f32_i32(if ff > imax as f32 { imax as f32 } else { ff }) as i64;
                        hs_get_triplet(&self.imatrix, &mut ir, &mut ig, &mut ib);
                        ir = i64::from(hs_lerpi8(ro as i32, ir as i32, f as i32, imax));
                        ig = i64::from(hs_lerpi8(go as i32, ig as i32, f as i32, imax));
                        ib = i64::from(hs_lerpi8(bo as i32, ib as i32, f as i32, imax));
                    }
                }

                plane[row + offset_r + x] = av_clip_uint8(ir as i32);
                plane[row + offset_g + x] = av_clip_uint8(ig as i32);
                plane[row + offset_b + x] = av_clip_uint8(ib as i32);
            }
        }
    }
}

impl FilterInstance for HueSaturationFilter {
    fn name(&self) -> &str {
        "huesaturation"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.init_matrix();
        let xall = self.strength >= 99.0 && self.colors == HS_ALL;
        self.do_slice(&mut frame, xall);
        Ok(frame)
    }
}

// ==================================================================== pp7

const PP7_MODE_HARD: i32 = 0;
const PP7_MODE_SOFT: i32 = 1;
const PP7_MODE_MEDIUM: i32 = 2;

const PP7_N0: f64 = 4.0;
const PP7_N1: f64 = 5.0;
const PP7_N2: f64 = 10.0;
const PP7_SN0: f64 = 2.0;
const PP7_SN2: f64 = 3.16227766017;
const PP7_N: i32 = 1 << 16;

const PP7_FACTOR: [i32; 16] = [
    (PP7_N as f64 / (PP7_N0 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N1)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N2)) as i32,
    (PP7_N as f64 / (PP7_N1 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N1 * PP7_N1)) as i32,
    (PP7_N as f64 / (PP7_N1 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N1 * PP7_N2)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N1)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N0 * PP7_N2)) as i32,
    (PP7_N as f64 / (PP7_N2 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N2 * PP7_N1)) as i32,
    (PP7_N as f64 / (PP7_N2 * PP7_N0)) as i32,
    (PP7_N as f64 / (PP7_N2 * PP7_N2)) as i32,
];

const PP7_DITHER: [[u8; 8]; 8] = [
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
];

/// 8-bit members of `vf_pp7.c`'s `pix_fmts[]` (the whole list is 8-bit).
pub const PP7_FORMATS: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuvj444p", "yuvj422p",
    "yuvj420p", "yuvj440p", "gbrp", "gray",
];

fn pp7_dct_a(dst: &mut [u8], di0: usize, src: &[u8], si0: usize, stride: usize) {
    for k in 0..4 {
        let si = si0 + k;
        let di = di0 + 8 * k;
        let s0 = i32::from(src[si]) + i32::from(src[si + 6 * stride]);
        let s1 = i32::from(src[si + stride]) + i32::from(src[si + 5 * stride]);
        let s2 = i32::from(src[si + 2 * stride]) + i32::from(src[si + 4 * stride]);
        let mut s3 = i32::from(src[si + 3 * stride]);
        let mut s0 = s0;
        let mut s2 = s2;
        let mut s = s3 + s3;
        s3 = s - s0;
        s0 = s + s0;
        s = s2 + s1;
        s2 -= s1;
        set_i16_at(dst, di, (s0 + s) as i16);
        set_i16_at(dst, di + 4, (s0 - s) as i16);
        set_i16_at(dst, di + 2, (2 * s3 + s2) as i16);
        set_i16_at(dst, di + 6, (s3 - 2 * s2) as i16);
    }
}

/// `dctB_c` from `vf_pp7dsp.h`; `base` is the byte offset of the 16-bit
/// `temp` window.
fn pp7_dct_b(dst: &mut [i16; 16], src: &[u8], base: usize) {
    for i in 0..4 {
        let si = base + 2 * i;
        let s0 = i32::from(i16_at(src, si)) + i32::from(i16_at(src, si + 6 * 4 * 2));
        let s1 = i32::from(i16_at(src, si + 4 * 2)) + i32::from(i16_at(src, si + 5 * 4 * 2));
        let s2 = i32::from(i16_at(src, si + 2 * 4 * 2)) + i32::from(i16_at(src, si + 4 * 4 * 2));
        let mut s3 = i32::from(i16_at(src, si + 3 * 4 * 2));
        let mut s0 = s0;
        let mut s2 = s2;
        let mut s = s3 + s3;
        s3 = s - s0;
        s0 = s + s0;
        s = s2 + s1;
        s2 -= s1;
        dst[i] = (s0 + s) as i16;
        dst[i + 2 * 4] = (s0 - s) as i16;
        dst[i + 4] = (2 * s3 + s2) as i16;
        dst[i + 3 * 4] = (s3 - 2 * s2) as i16;
    }
}

fn i16_at(buf: &[u8], idx: usize) -> i16 {
    i16::from_ne_bytes([buf[idx], buf[idx + 1]])
}

fn set_i16_at(buf: &mut [u8], idx: usize, v: i16) {
    buf[idx..idx + 2].copy_from_slice(&v.to_ne_bytes());
}

/// `vf_pp7.c` - apply the postprocessing-7 denoiser.
pub struct PP7Filter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    thres2: [[i32; 16]; 99],
    /// `qp` forced quantizer (0 = read from frame side data).
    pub qp: i32,
    /// `mode`: hard/soft/medium.
    pub mode: i32,
    hsub: i32,
    vsub: i32,
    temp_stride: usize,
    src: Vec<u8>,
    configured: bool,
}

impl PP7Filter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            thres2: [[0; 16]; 99],
            qp: 0,
            mode: PP7_MODE_MEDIUM,
            hsub: 0,
            vsub: 0,
            temp_stride: 0,
            src: Vec::new(),
            configured: false,
        });
        walk_opts(args, &["qp", "mode"], |k, v| {
            match k {
                "qp" => s.qp = parse_int_opt(v, 0.0, 64.0)? as i32,
                "mode" => {
                    s.mode =
                        parse_int_named(v, &[("hard", 0), ("soft", 1), ("medium", 2)], 0.0, 2.0)?
                            as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn init_thres2(&mut self) {
        for qp in 0..99usize {
            for i in 0..16usize {
                let a = if i & 1 != 0 { PP7_SN2 } else { PP7_SN0 };
                let b = if i & 4 != 0 { PP7_SN2 } else { PP7_SN0 };
                self.thres2[qp][i] = (a * b * (qp.max(1) as f64) * (1 << 2) as f64 - 1.0) as i32;
            }
        }
    }

    fn requantize(&self, src: &[i16; 16], qp: usize) -> i32 {
        let thres = &self.thres2[qp];
        match self.mode {
            PP7_MODE_HARD => {
                let mut a = i32::from(src[0]) * PP7_FACTOR[0];
                for i in 1..16 {
                    let threshold1 = thres[i] as u32;
                    let threshold2 = threshold1 << 1;
                    let level = i32::from(src[i]);
                    if (level as u32).wrapping_add(threshold1) > threshold2 {
                        a = a.wrapping_add(level.wrapping_mul(PP7_FACTOR[i]));
                    }
                }
                (a + (1 << 11)) >> 12
            }
            PP7_MODE_SOFT => {
                let mut a = i32::from(src[0]) * PP7_FACTOR[0];
                for i in 1..16 {
                    let threshold1 = thres[i] as u32;
                    let threshold2 = threshold1 << 1;
                    let level = i32::from(src[i]);
                    if (level as u32).wrapping_add(threshold1) > threshold2 {
                        if level > 0 {
                            a = a.wrapping_add(
                                (level - threshold1 as i32).wrapping_mul(PP7_FACTOR[i]),
                            );
                        } else {
                            a = a.wrapping_add(
                                (level + threshold1 as i32).wrapping_mul(PP7_FACTOR[i]),
                            );
                        }
                    }
                }
                (a + (1 << 11)) >> 12
            }
            _ => {
                let mut a = i32::from(src[0]) * PP7_FACTOR[0];
                for i in 1..16 {
                    let threshold1 = thres[i] as u32;
                    let threshold2 = threshold1 << 1;
                    let level = i32::from(src[i]);
                    if (level as u32).wrapping_add(threshold1) > threshold2 {
                        if (level as u32).wrapping_add(2u32.wrapping_mul(threshold1))
                            > 2u32.wrapping_mul(threshold2)
                        {
                            a = a.wrapping_add(level.wrapping_mul(PP7_FACTOR[i]));
                        } else if level > 0 {
                            a = a.wrapping_add(
                                2i32.wrapping_mul(level - threshold1 as i32)
                                    .wrapping_mul(PP7_FACTOR[i]),
                            );
                        } else {
                            a = a.wrapping_add(
                                2i32.wrapping_mul(level + threshold1 as i32)
                                    .wrapping_mul(PP7_FACTOR[i]),
                            );
                        }
                    }
                }
                (a + (1 << 11)) >> 12
            }
        }
    }

    /// `filter()` for one plane. `dst`/`src` are the plane views (tight or
    /// padded rows, addressed with the given strides).
    fn filter_plane(
        &mut self,
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        qp: usize,
        is_luma: bool,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let stride = if is_luma {
            self.temp_stride
        } else {
            (width + 16 + 15) & !15
        };
        let p_src_off = 8 * stride;
        // The C aliases int16_t block/temp over the byte buffer; `block` is
        // kept separate here and `temp` is the region at byte 32.
        let temp_off = 32usize;
        let mut buf = std::mem::take(&mut self.src);
        if p_src_off + (height + 16) * stride > buf.len() {
            self.src = buf;
            return;
        }

        for y in 0..height {
            let index = 8 + 8 * stride + y * stride;
            let src_row = y * src_stride;
            if src_row + width > src.len() || p_src_off + index + width + 8 > buf.len() {
                self.src = buf;
                return;
            }
            buf[p_src_off + index..p_src_off + index + width]
                .copy_from_slice(&src[src_row..src_row + width]);
            for x in 0..8 {
                buf[p_src_off + index - x - 1] = buf[p_src_off + index + x];
                buf[p_src_off + index + width + x] = buf[p_src_off + index + width - x - 1];
            }
        }
        for y in 0..8 {
            let d0 = p_src_off + (7 - y) * stride;
            let s0 = p_src_off + (y + 8) * stride;
            let d1 = p_src_off + (height + 8 + y) * stride;
            let s1 = p_src_off + ((height as isize - y as isize + 7) * stride as isize) as usize;
            let row = buf[s0..s0 + stride].to_vec();
            buf[d0..d0 + stride].copy_from_slice(&row);
            let row = buf[s1..s1 + stride].to_vec();
            buf[d1..d1 + stride].copy_from_slice(&row);
        }

        let mut block = [0i16; 16];
        for y in 0..height {
            for xi in (-8..0isize).step_by(4) {
                let index = xi + (y * stride) as isize + (8 - 3) * (1 + stride as isize) + 8;
                let di = (temp_off as isize + 8 * xi + 64) as usize;
                let (lo, hi) = buf.split_at_mut(p_src_off);
                pp7_dct_a(lo, di, hi, index as usize, stride);
            }
            let mut x = 0usize;
            while x < width {
                let end = (x + 8).min(width);
                while x < end {
                    let index = x + y * stride + (8 - 3) * (1 + stride) + 8;
                    let tp = temp_off + 8 * x;
                    if x & 3 == 0 {
                        let (lo, hi) = buf.split_at_mut(p_src_off);
                        pp7_dct_a(lo, tp + 64, hi, index, stride);
                    }
                    pp7_dct_b(&mut block, &buf, tp);
                    let mut v = self.requantize(&block, qp);
                    v = (v.wrapping_add(i32::from(PP7_DITHER[y & 7][x & 7]))) >> 6;
                    if (v as u32) > 255 {
                        v = (-v) >> 31;
                    }
                    dst[x + y * dst_stride] = v as u8;
                    x += 1;
                }
            }
        }
        self.src = buf;
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if !named_in(&d, PP7_FORMATS) || d.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        let hh = ((h + 16 + 15) / 16) * 16;
        self.temp_stride = (((w + 16) + 15) / 16 * 16) as usize;
        self.src = vec![0u8; self.temp_stride * (hh as usize + 8)];
        self.init_thres2();
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for PP7Filter {
    fn name(&self) -> &str {
        "pp7"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // ff_qp_table_extract(): the QP side data path is not modelled, so
        // with qp=0 there is no table and the C filter does nothing.
        if self.qp == 0 {
            return Ok(frame);
        }
        let qp = self.qp as usize;
        let w = frame.width;
        let h = frame.height;
        let cw = ceil_rshift(w, self.hsub);
        let ch = ceil_rshift(h, self.vsub);
        let mut out = alloc_video_frame(frame.format, w, h)?;
        av_frame_copy_props(&mut out, &frame);
        let nplanes = av_pix_fmt_count_planes(frame.format).map_err(|_| EINVAL)?;
        for p in 0..3usize {
            if p as i32 >= nplanes {
                break;
            }
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let dst_stride = out.linesize[p].max(0) as usize;
            let src_stride = frame.linesize[p].max(0) as usize;
            let mut dst_plane = out.plane_mut(p).to_vec();
            let src_plane = frame.plane(p);
            self.filter_plane(
                &mut dst_plane,
                dst_stride,
                src_plane,
                src_stride,
                pw.max(0) as usize,
                ph.max(0) as usize,
                qp,
                p == 0,
            );
            out.plane_mut(p).copy_from_slice(&dst_plane);
            let _ = src_stride;
        }
        // Alpha plane is copied verbatim by the C when a new frame is used.
        for p in 3..nplanes as usize {
            let n = out.plane(p).len();
            let src = frame.plane(p)[..n].to_vec();
            out.plane_mut(p)[..n].copy_from_slice(&src);
        }
        Ok(out)
    }
}

// ============================================================ vectorscope

const CGA_FONT: [u8; 2048] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x81, 0xa5, 0x81, 0xbd, 0x99, 0x81, 0x7e,
    0x7e, 0xff, 0xdb, 0xff, 0xc3, 0xe7, 0xff, 0x7e, 0x6c, 0xfe, 0xfe, 0xfe, 0x7c, 0x38, 0x10, 0x00,
    0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x10, 0x00, 0x38, 0x7c, 0x38, 0xfe, 0xfe, 0x7c, 0x38, 0x7c,
    0x10, 0x10, 0x38, 0x7c, 0xfe, 0x7c, 0x38, 0x7c, 0x00, 0x00, 0x18, 0x3c, 0x3c, 0x18, 0x00, 0x00,
    0xff, 0xff, 0xe7, 0xc3, 0xc3, 0xe7, 0xff, 0xff, 0x00, 0x3c, 0x66, 0x42, 0x42, 0x66, 0x3c, 0x00,
    0xff, 0xc3, 0x99, 0xbd, 0xbd, 0x99, 0xc3, 0xff, 0x0f, 0x07, 0x0f, 0x7d, 0xcc, 0xcc, 0xcc, 0x78,
    0x3c, 0x66, 0x66, 0x66, 0x3c, 0x18, 0x7e, 0x18, 0x3f, 0x33, 0x3f, 0x30, 0x30, 0x70, 0xf0, 0xe0,
    0x7f, 0x63, 0x7f, 0x63, 0x63, 0x67, 0xe6, 0xc0, 0x99, 0x5a, 0x3c, 0xe7, 0xe7, 0x3c, 0x5a, 0x99,
    0x80, 0xe0, 0xf8, 0xfe, 0xf8, 0xe0, 0x80, 0x00, 0x02, 0x0e, 0x3e, 0xfe, 0x3e, 0x0e, 0x02, 0x00,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x66, 0x00,
    0x7f, 0xdb, 0xdb, 0x7b, 0x1b, 0x1b, 0x1b, 0x00, 0x3e, 0x63, 0x38, 0x6c, 0x6c, 0x38, 0xcc, 0x78,
    0x00, 0x00, 0x00, 0x00, 0x7e, 0x7e, 0x7e, 0x00, 0x18, 0x3c, 0x7e, 0x18, 0x7e, 0x3c, 0x18, 0xff,
    0x18, 0x3c, 0x7e, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x7e, 0x3c, 0x18, 0x00,
    0x00, 0x18, 0x0c, 0xfe, 0x0c, 0x18, 0x00, 0x00, 0x00, 0x30, 0x60, 0xfe, 0x60, 0x30, 0x00, 0x00,
    0x00, 0x00, 0xc0, 0xc0, 0xc0, 0xfe, 0x00, 0x00, 0x00, 0x24, 0x66, 0xff, 0x66, 0x24, 0x00, 0x00,
    0x00, 0x18, 0x3c, 0x7e, 0xff, 0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0x7e, 0x3c, 0x18, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x78, 0x78, 0x30, 0x30, 0x00, 0x30, 0x00,
    0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6c, 0x6c, 0xfe, 0x6c, 0xfe, 0x6c, 0x6c, 0x00,
    0x30, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x30, 0x00, 0x00, 0xc6, 0xcc, 0x18, 0x30, 0x66, 0xc6, 0x00,
    0x38, 0x6c, 0x38, 0x76, 0xdc, 0xcc, 0x76, 0x00, 0x60, 0x60, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x18, 0x30, 0x60, 0x60, 0x60, 0x30, 0x18, 0x00, 0x60, 0x30, 0x18, 0x18, 0x18, 0x30, 0x60, 0x00,
    0x00, 0x66, 0x3c, 0xff, 0x3c, 0x66, 0x00, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x60, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x30, 0x00, 0x06, 0x0c, 0x18, 0x30, 0x60, 0xc0, 0x80, 0x00,
    0x7c, 0xc6, 0xce, 0xde, 0xf6, 0xe6, 0x7c, 0x00, 0x30, 0x70, 0x30, 0x30, 0x30, 0x30, 0xfc, 0x00,
    0x78, 0xcc, 0x0c, 0x38, 0x60, 0xcc, 0xfc, 0x00, 0x78, 0xcc, 0x0c, 0x38, 0x0c, 0xcc, 0x78, 0x00,
    0x1c, 0x3c, 0x6c, 0xcc, 0xfe, 0x0c, 0x1e, 0x00, 0xfc, 0xc0, 0xf8, 0x0c, 0x0c, 0xcc, 0x78, 0x00,
    0x38, 0x60, 0xc0, 0xf8, 0xcc, 0xcc, 0x78, 0x00, 0xfc, 0xcc, 0x0c, 0x18, 0x30, 0x30, 0x30, 0x00,
    0x78, 0xcc, 0xcc, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x78, 0xcc, 0xcc, 0x7c, 0x0c, 0x18, 0x70, 0x00,
    0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x00, 0x00, 0x30, 0x30, 0x60,
    0x18, 0x30, 0x60, 0xc0, 0x60, 0x30, 0x18, 0x00, 0x00, 0x00, 0xfc, 0x00, 0x00, 0xfc, 0x00, 0x00,
    0x60, 0x30, 0x18, 0x0c, 0x18, 0x30, 0x60, 0x00, 0x78, 0xcc, 0x0c, 0x18, 0x30, 0x00, 0x30, 0x00,
    0x7c, 0xc6, 0xde, 0xde, 0xde, 0xc0, 0x78, 0x00, 0x30, 0x78, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x66, 0x66, 0xfc, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xc0, 0x66, 0x3c, 0x00,
    0xf8, 0x6c, 0x66, 0x66, 0x66, 0x6c, 0xf8, 0x00, 0xfe, 0x62, 0x68, 0x78, 0x68, 0x62, 0xfe, 0x00,
    0xfe, 0x62, 0x68, 0x78, 0x68, 0x60, 0xf0, 0x00, 0x3c, 0x66, 0xc0, 0xc0, 0xce, 0x66, 0x3e, 0x00,
    0xcc, 0xcc, 0xcc, 0xfc, 0xcc, 0xcc, 0xcc, 0x00, 0x78, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x1e, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0x00, 0xe6, 0x66, 0x6c, 0x78, 0x6c, 0x66, 0xe6, 0x00,
    0xf0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xfe, 0x00, 0xc6, 0xee, 0xfe, 0xfe, 0xd6, 0xc6, 0xc6, 0x00,
    0xc6, 0xe6, 0xf6, 0xde, 0xce, 0xc6, 0xc6, 0x00, 0x38, 0x6c, 0xc6, 0xc6, 0xc6, 0x6c, 0x38, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x60, 0x60, 0xf0, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xdc, 0x78, 0x1c, 0x00,
    0xfc, 0x66, 0x66, 0x7c, 0x6c, 0x66, 0xe6, 0x00, 0x78, 0xcc, 0xe0, 0x70, 0x1c, 0xcc, 0x78, 0x00,
    0xfc, 0xb4, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xfc, 0x00,
    0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0xc6, 0xc6, 0xc6, 0xd6, 0xfe, 0xee, 0xc6, 0x00,
    0xc6, 0xc6, 0x6c, 0x38, 0x38, 0x6c, 0xc6, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x30, 0x78, 0x00,
    0xfe, 0xc6, 0x8c, 0x18, 0x32, 0x66, 0xfe, 0x00, 0x78, 0x60, 0x60, 0x60, 0x60, 0x60, 0x78, 0x00,
    0xc0, 0x60, 0x30, 0x18, 0x0c, 0x06, 0x02, 0x00, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x78, 0x00,
    0x10, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0x30, 0x30, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x76, 0x00,
    0xe0, 0x60, 0x60, 0x7c, 0x66, 0x66, 0xdc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x00,
    0x1c, 0x0c, 0x0c, 0x7c, 0xcc, 0xcc, 0x76, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0x38, 0x6c, 0x60, 0xf0, 0x60, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0xe0, 0x60, 0x6c, 0x76, 0x66, 0x66, 0xe6, 0x00, 0x30, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x0c, 0x00, 0x0c, 0x0c, 0x0c, 0xcc, 0xcc, 0x78, 0xe0, 0x60, 0x66, 0x6c, 0x78, 0x6c, 0xe6, 0x00,
    0x70, 0x30, 0x30, 0x30, 0x30, 0x30, 0x78, 0x00, 0x00, 0x00, 0xcc, 0xfe, 0xfe, 0xd6, 0xc6, 0x00,
    0x00, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0xcc, 0x00, 0x00, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0xdc, 0x66, 0x66, 0x7c, 0x60, 0xf0, 0x00, 0x00, 0x76, 0xcc, 0xcc, 0x7c, 0x0c, 0x1e,
    0x00, 0x00, 0xdc, 0x76, 0x66, 0x60, 0xf0, 0x00, 0x00, 0x00, 0x7c, 0xc0, 0x78, 0x0c, 0xf8, 0x00,
    0x10, 0x30, 0x7c, 0x30, 0x30, 0x34, 0x18, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x76, 0x00,
    0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x78, 0x30, 0x00, 0x00, 0x00, 0xc6, 0xd6, 0xfe, 0xfe, 0x6c, 0x00,
    0x00, 0x00, 0xc6, 0x6c, 0x38, 0x6c, 0xc6, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8,
    0x00, 0x00, 0xfc, 0x98, 0x30, 0x64, 0xfc, 0x00, 0x1c, 0x30, 0x30, 0xe0, 0x30, 0x30, 0x1c, 0x00,
    0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00, 0xe0, 0x30, 0x30, 0x1c, 0x30, 0x30, 0xe0, 0x00,
    0x76, 0xdc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x38, 0x6c, 0xc6, 0xc6, 0xfe, 0x00,
    0x78, 0xcc, 0xc0, 0xcc, 0x78, 0x18, 0x0c, 0x78, 0x00, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x1c, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0x7e, 0xc3, 0x3c, 0x06, 0x3e, 0x66, 0x3f, 0x00,
    0xcc, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0xe0, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00,
    0x30, 0x30, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x00, 0x00, 0x78, 0xc0, 0xc0, 0x78, 0x0c, 0x38,
    0x7e, 0xc3, 0x3c, 0x66, 0x7e, 0x60, 0x3c, 0x00, 0xcc, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00,
    0xe0, 0x00, 0x78, 0xcc, 0xfc, 0xc0, 0x78, 0x00, 0xcc, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x7c, 0xc6, 0x38, 0x18, 0x18, 0x18, 0x3c, 0x00, 0xe0, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0xc6, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0xc6, 0x00, 0x30, 0x30, 0x00, 0x78, 0xcc, 0xfc, 0xcc, 0x00,
    0x1c, 0x00, 0xfc, 0x60, 0x78, 0x60, 0xfc, 0x00, 0x00, 0x00, 0x7f, 0x0c, 0x7f, 0xcc, 0x7f, 0x00,
    0x3e, 0x6c, 0xcc, 0xfe, 0xcc, 0xcc, 0xce, 0x00, 0x78, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0xcc, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0xe0, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00,
    0x78, 0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00, 0x00, 0xe0, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xcc, 0x00, 0xcc, 0xcc, 0x7c, 0x0c, 0xf8, 0xc3, 0x18, 0x3c, 0x66, 0x66, 0x3c, 0x18, 0x00,
    0xcc, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0x78, 0x00, 0x18, 0x18, 0x7e, 0xc0, 0xc0, 0x7e, 0x18, 0x18,
    0x38, 0x6c, 0x64, 0xf0, 0x60, 0xe6, 0xfc, 0x00, 0xcc, 0xcc, 0x78, 0xfc, 0x30, 0xfc, 0x30, 0x30,
    0xf8, 0xcc, 0xcc, 0xfa, 0xc6, 0xcf, 0xc6, 0xc7, 0x0e, 0x1b, 0x18, 0x3c, 0x18, 0x18, 0xd8, 0x70,
    0x1c, 0x00, 0x78, 0x0c, 0x7c, 0xcc, 0x7e, 0x00, 0x38, 0x00, 0x70, 0x30, 0x30, 0x30, 0x78, 0x00,
    0x00, 0x1c, 0x00, 0x78, 0xcc, 0xcc, 0x78, 0x00, 0x00, 0x1c, 0x00, 0xcc, 0xcc, 0xcc, 0x7e, 0x00,
    0x00, 0xf8, 0x00, 0xf8, 0xcc, 0xcc, 0xcc, 0x00, 0xfc, 0x00, 0xcc, 0xec, 0xfc, 0xdc, 0xcc, 0x00,
    0x3c, 0x6c, 0x6c, 0x3e, 0x00, 0x7e, 0x00, 0x00, 0x38, 0x6c, 0x6c, 0x38, 0x00, 0x7c, 0x00, 0x00,
    0x30, 0x00, 0x30, 0x60, 0xc0, 0xcc, 0x78, 0x00, 0x00, 0x00, 0x00, 0xfc, 0xc0, 0xc0, 0x00, 0x00,
    0x00, 0x00, 0x00, 0xfc, 0x0c, 0x0c, 0x00, 0x00, 0xc3, 0xc6, 0xcc, 0xde, 0x33, 0x66, 0xcc, 0x0f,
    0xc3, 0xc6, 0xcc, 0xdb, 0x37, 0x6f, 0xcf, 0x03, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x18, 0x00,
    0x00, 0x33, 0x66, 0xcc, 0x66, 0x33, 0x00, 0x00, 0x00, 0xcc, 0x66, 0x33, 0x66, 0xcc, 0x00, 0x00,
    0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x22, 0x88, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa, 0x55, 0xaa,
    0xdb, 0x77, 0xdb, 0xee, 0xdb, 0x77, 0xdb, 0xee, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18,
    0x36, 0x36, 0x36, 0x36, 0xf6, 0x36, 0x36, 0x36, 0x00, 0x00, 0x00, 0x00, 0xfe, 0x36, 0x36, 0x36,
    0x00, 0x00, 0xf8, 0x18, 0xf8, 0x18, 0x18, 0x18, 0x36, 0x36, 0xf6, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x00, 0x00, 0xfe, 0x06, 0xf6, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf6, 0x06, 0xfe, 0x00, 0x00, 0x00, 0x36, 0x36, 0x36, 0x36, 0xfe, 0x00, 0x00, 0x00,
    0x18, 0x18, 0xf8, 0x18, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf8, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x18, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0xff, 0x18, 0x18, 0x18,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18, 0x36, 0x36, 0x36, 0x36, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x3f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x30, 0x37, 0x36, 0x36, 0x36,
    0x36, 0x36, 0xf7, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xf7, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x37, 0x30, 0x37, 0x36, 0x36, 0x36, 0x00, 0x00, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0xf7, 0x00, 0xf7, 0x36, 0x36, 0x36, 0x18, 0x18, 0xff, 0x00, 0xff, 0x00, 0x00, 0x00,
    0x36, 0x36, 0x36, 0x36, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xff, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0xff, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x3f, 0x00, 0x00, 0x00,
    0x18, 0x18, 0x1f, 0x18, 0x1f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x1f, 0x18, 0x18, 0x18,
    0x00, 0x00, 0x00, 0x00, 0x3f, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0xff, 0x36, 0x36, 0x36,
    0x18, 0x18, 0xff, 0x18, 0xff, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xf8, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x1f, 0x18, 0x18, 0x18, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0, 0xf0,
    0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0x0f, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x76, 0xdc, 0xc8, 0xdc, 0x76, 0x00, 0x00, 0x78, 0xcc, 0xf8, 0xcc, 0xf8, 0xc0, 0xc0,
    0x00, 0xfc, 0xcc, 0xc0, 0xc0, 0xc0, 0xc0, 0x00, 0x00, 0xfe, 0x6c, 0x6c, 0x6c, 0x6c, 0x6c, 0x00,
    0xfc, 0xcc, 0x60, 0x30, 0x60, 0xcc, 0xfc, 0x00, 0x00, 0x00, 0x7e, 0xd8, 0xd8, 0xd8, 0x70, 0x00,
    0x00, 0x66, 0x66, 0x66, 0x66, 0x7c, 0x60, 0xc0, 0x00, 0x76, 0xdc, 0x18, 0x18, 0x18, 0x18, 0x00,
    0xfc, 0x30, 0x78, 0xcc, 0xcc, 0x78, 0x30, 0xfc, 0x38, 0x6c, 0xc6, 0xfe, 0xc6, 0x6c, 0x38, 0x00,
    0x38, 0x6c, 0xc6, 0xc6, 0x6c, 0x6c, 0xee, 0x00, 0x1c, 0x30, 0x18, 0x7c, 0xcc, 0xcc, 0x78, 0x00,
    0x00, 0x00, 0x7e, 0xdb, 0xdb, 0x7e, 0x00, 0x00, 0x06, 0x0c, 0x7e, 0xdb, 0xdb, 0x7e, 0x60, 0xc0,
    0x38, 0x60, 0xc0, 0xf8, 0xc0, 0x60, 0x38, 0x00, 0x78, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0x00,
    0x00, 0xfc, 0x00, 0xfc, 0x00, 0xfc, 0x00, 0x00, 0x30, 0x30, 0xfc, 0x30, 0x30, 0x00, 0xfc, 0x00,
    0x60, 0x30, 0x18, 0x30, 0x60, 0x00, 0xfc, 0x00, 0x18, 0x30, 0x60, 0x30, 0x18, 0x00, 0xfc, 0x00,
    0x0e, 0x1b, 0x1b, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0xd8, 0xd8, 0x70,
    0x30, 0x30, 0x00, 0xfc, 0x00, 0x30, 0x30, 0x00, 0x00, 0x76, 0xdc, 0x00, 0x76, 0xdc, 0x00, 0x00,
    0x38, 0x6c, 0x6c, 0x38, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00, 0x0f, 0x0c, 0x0c, 0x0c, 0xec, 0x6c, 0x3c, 0x1c,
    0x78, 0x6c, 0x6c, 0x6c, 0x6c, 0x00, 0x00, 0x00, 0x70, 0x18, 0x30, 0x60, 0x78, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x3c, 0x3c, 0x3c, 0x3c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

const VS_TINT: i32 = 0;
const VS_COLOR: i32 = 1;
const VS_COLOR2: i32 = 2;
const VS_COLOR3: i32 = 3;
const VS_COLOR4: i32 = 4;
const VS_COLOR5: i32 = 5;

const VS_GRAT_NONE: i32 = 0;
const VS_GRAT_GREEN: i32 = 1;
const VS_GRAT_COLOR: i32 = 2;
const VS_GRAT_INVERT: i32 = 3;

const AVCOL_SPC_BT470BG: i32 = 5;
const AVCOL_SPC_SMPTE170M: i32 = 6;

const VS_POSITION_NAMES: [&str; 6] = ["R", "B", "Cy", "Yl", "G", "Mg"];

/// `positions[][14][3]` from `vf_vectorscope.c` (index 0/1 are the 8-bit
/// entries; the rest belong to the skipped 9/10/12-bit paths).
const VS_POSITIONS: [[[u16; 3]; 14]; 10] = [
    [
        [81, 90, 240],
        [41, 240, 110],
        [170, 166, 16],
        [210, 16, 146],
        [145, 54, 34],
        [106, 202, 222],
        [162, 44, 142],
        [131, 156, 44],
        [112, 72, 58],
        [84, 184, 198],
        [65, 100, 212],
        [35, 212, 114],
        [235, 128, 128],
        [16, 128, 128],
    ],
    [
        [63, 102, 240],
        [32, 240, 118],
        [188, 154, 16],
        [219, 16, 138],
        [173, 42, 26],
        [78, 214, 230],
        [28, 212, 120],
        [51, 109, 212],
        [63, 193, 204],
        [133, 63, 52],
        [145, 147, 44],
        [168, 44, 136],
        [235, 128, 128],
        [16, 128, 128],
    ],
    [
        [81 * 2, 90 * 2, 240 * 2],
        [41 * 2, 240 * 2, 110 * 2],
        [170 * 2, 166 * 2, 16 * 2],
        [210 * 2, 16 * 2, 146 * 2],
        [145 * 2, 54 * 2, 34 * 2],
        [106 * 2, 202 * 2, 222 * 2],
        [162 * 2, 44 * 2, 142 * 2],
        [131 * 2, 156 * 2, 44 * 2],
        [112 * 2, 72 * 2, 58 * 2],
        [84 * 2, 184 * 2, 198 * 2],
        [65 * 2, 100 * 2, 212 * 2],
        [35 * 2, 212 * 2, 114 * 2],
        [470, 256, 256],
        [32, 256, 256],
    ],
    [
        [63 * 2, 102 * 2, 240 * 2],
        [32 * 2, 240 * 2, 118 * 2],
        [188 * 2, 154 * 2, 16 * 2],
        [219 * 2, 16 * 2, 138 * 2],
        [173 * 2, 42 * 2, 26 * 2],
        [78 * 2, 214 * 2, 230 * 2],
        [28 * 2, 212 * 2, 120 * 2],
        [51 * 2, 109 * 2, 212 * 2],
        [63 * 2, 193 * 2, 204 * 2],
        [133 * 2, 63 * 2, 52 * 2],
        [145 * 2, 147 * 2, 44 * 2],
        [168 * 2, 44 * 2, 136 * 2],
        [470, 256, 256],
        [32, 256, 256],
    ],
    [
        [81 * 4, 90 * 4, 240 * 4],
        [41 * 4, 240 * 4, 110 * 4],
        [170 * 4, 166 * 4, 16 * 4],
        [210 * 4, 16 * 4, 146 * 4],
        [145 * 4, 54 * 4, 34 * 4],
        [106 * 4, 202 * 4, 222 * 4],
        [162 * 4, 44 * 4, 142 * 4],
        [131 * 4, 156 * 4, 44 * 4],
        [112 * 4, 72 * 4, 58 * 4],
        [84 * 4, 184 * 4, 198 * 4],
        [65 * 4, 100 * 4, 212 * 4],
        [35 * 4, 212 * 4, 114 * 4],
        [940, 512, 512],
        [64, 512, 512],
    ],
    [
        [63 * 4, 102 * 4, 240 * 4],
        [32 * 4, 240 * 4, 118 * 4],
        [188 * 4, 154 * 4, 16 * 4],
        [219 * 4, 16 * 4, 138 * 4],
        [173 * 4, 42 * 4, 26 * 4],
        [78 * 4, 214 * 4, 230 * 4],
        [28 * 4, 212 * 4, 120 * 4],
        [51 * 4, 109 * 4, 212 * 4],
        [63 * 4, 193 * 4, 204 * 4],
        [133 * 4, 63 * 4, 52 * 4],
        [145 * 4, 147 * 4, 44 * 4],
        [168 * 4, 44 * 4, 136 * 4],
        [940, 512, 512],
        [64, 512, 512],
    ],
    [
        [81 * 8, 90 * 4, 240 * 8],
        [41 * 8, 240 * 8, 110 * 8],
        [170 * 8, 166 * 8, 16 * 8],
        [210 * 8, 16 * 4, 146 * 8],
        [145 * 8, 54 * 8, 34 * 8],
        [106 * 8, 202 * 8, 222 * 8],
        [162 * 8, 44 * 4, 142 * 8],
        [131 * 8, 156 * 8, 44 * 8],
        [112 * 8, 72 * 8, 58 * 8],
        [84 * 8, 184 * 4, 198 * 8],
        [65 * 8, 100 * 8, 212 * 8],
        [35 * 8, 212 * 8, 114 * 8],
        [1880, 1024, 1024],
        [128, 1024, 1024],
    ],
    [
        [63 * 8, 102 * 8, 240 * 8],
        [32 * 8, 240 * 8, 118 * 8],
        [188 * 8, 154 * 8, 16 * 8],
        [219 * 8, 16 * 8, 138 * 8],
        [173 * 8, 42 * 8, 26 * 8],
        [78 * 8, 214 * 8, 230 * 8],
        [28 * 8, 212 * 8, 120 * 8],
        [51 * 8, 109 * 8, 212 * 8],
        [63 * 8, 193 * 8, 204 * 8],
        [133 * 8, 63 * 8, 52 * 8],
        [145 * 8, 147 * 8, 44 * 8],
        [168 * 8, 44 * 8, 136 * 8],
        [1880, 1024, 1024],
        [128, 1024, 1024],
    ],
    [
        [81 * 16, 90 * 16, 240 * 16],
        [41 * 16, 240 * 16, 110 * 16],
        [170 * 16, 166 * 16, 16 * 16],
        [210 * 16, 16 * 16, 146 * 16],
        [145 * 16, 54 * 16, 34 * 16],
        [106 * 16, 202 * 16, 222 * 16],
        [162 * 16, 44 * 16, 142 * 16],
        [131 * 16, 156 * 16, 44 * 16],
        [112 * 16, 72 * 16, 58 * 16],
        [84 * 16, 184 * 16, 198 * 16],
        [65 * 16, 100 * 16, 212 * 16],
        [35 * 16, 212 * 16, 114 * 16],
        [3760, 2048, 2048],
        [256, 2048, 2048],
    ],
    [
        [63 * 16, 102 * 16, 240 * 16],
        [32 * 16, 240 * 16, 118 * 16],
        [188 * 16, 154 * 16, 16 * 16],
        [219 * 16, 16 * 16, 138 * 16],
        [173 * 16, 42 * 16, 26 * 16],
        [78 * 16, 214 * 16, 230 * 16],
        [28 * 16, 212 * 16, 120 * 16],
        [51 * 16, 109 * 16, 212 * 16],
        [63 * 16, 193 * 16, 204 * 16],
        [133 * 16, 63 * 16, 52 * 16],
        [145 * 16, 147 * 16, 44 * 16],
        [168 * 16, 44 * 16, 136 * 16],
        [3760, 2048, 2048],
        [256, 2048, 2048],
    ],
];

/// Plane sample with C padding reads folded to zero: upstream frames have
/// padded linesizes, the frames built by this crate may be tight.
fn sample(p: &[u8], i: usize) -> u8 {
    p.get(i).copied().unwrap_or(0)
}

fn vs_pos(p: usize, i: usize, axis: usize) -> i32 {
    VS_POSITIONS[p][i][axis] as i32
}

/// `draw_dots`: blend four/eight pixels around (x,y) with value `v`.
fn vs_draw_dots(plane: &mut [u8], linesize: usize, x: i32, y: i32, v: i32, o: f32) {
    let f = 1.0f32 - o;
    let vv = o * v as f32;
    let base = y as isize * linesize as isize + x as isize;
    let mut put = |idx: isize, val: f32| {
        if idx >= 0 && (idx as usize) < plane.len() {
            let p = &mut plane[idx as usize];
            *p = (f32::from(*p) * f + val) as u8;
        }
    };
    let mut l = linesize as isize * 2;
    put(base + l - 3, vv);
    put(base + l + 3, vv);
    put(base - l - 3, vv);
    put(base - l + 3, vv);

    l += linesize as isize;

    put(base + l - 3, vv);
    put(base + l + 3, vv);
    put(base + l - 2, vv);
    put(base + l + 2, vv);
    put(base - l - 3, vv);
    put(base - l + 3, vv);
    put(base - l - 2, vv);
    put(base - l + 2, vv);
}

/// `draw_idots`: invert-blend around (x,y).
fn vs_draw_idots(plane: &mut [u8], linesize: usize, x: i32, y: i32, o: f32) {
    let f = 1.0f32 - o;
    let base = y as isize * linesize as isize + x as isize;
    let mut put = |idx: isize| {
        if idx >= 0 && (idx as usize) < plane.len() {
            let p = &mut plane[idx as usize];
            *p = (f32::from(*p) * f + f32::from(255 - *p) * o) as u8;
        }
    };
    let mut l = linesize as isize * 2;
    put(base + l - 3);
    put(base + l + 3);
    put(base - l - 3);
    put(base - l + 3);

    l += linesize as isize;

    put(base + l - 3);
    put(base + l + 3);
    put(base + l - 2);
    put(base + l + 2);
    put(base - l - 3);
    put(base - l + 3);
    put(base - l - 2);
    put(base - l + 2);
}

/// `draw_htext`: blend the CGA glyph bitmap for one plane.
fn vs_draw_htext(
    plane: &mut [u8],
    linesize: usize,
    x: i32,
    y: i32,
    o1: f32,
    o2: f32,
    txt: &[u8],
    v: i32,
) {
    for (i, &ch) in txt.iter().enumerate() {
        let start = y as usize * linesize + (x + i as i32 * 8) as usize;
        let mut p = start;
        for char_y in (0..8).rev() {
            for mask in 0..8 {
                if CGA_FONT[ch as usize * 8 + char_y] & (0x80 >> mask) != 0 && p < plane.len() {
                    plane[p] = (f32::from(plane[p]) * o2 + v as f32 * o1) as u8;
                }
                p += 1;
            }
            p += linesize - 8;
        }
    }
}

/// `draw_ihtext`: invert-blend the CGA glyph bitmap for one plane.
fn vs_draw_ihtext(plane: &mut [u8], linesize: usize, x: i32, y: i32, o1: f32, o2: f32, txt: &[u8]) {
    for (i, &ch) in txt.iter().enumerate() {
        let start = y as usize * linesize + (x + i as i32 * 8) as usize;
        let mut p = start;
        for char_y in (0..8).rev() {
            for mask in 0..8 {
                if CGA_FONT[ch as usize * 8 + char_y] & (0x80 >> mask) != 0 && p < plane.len() {
                    plane[p] = (f32::from(plane[p]) * o2 + f32::from(255 - plane[p]) * o1) as u8;
                }
                p += 1;
            }
            p += linesize - 8;
        }
    }
}

/// 8-bit members of the `in1_pix_fmts[]`/`in2_pix_fmts[]` lists.
pub const VECTORSCOPE_IN1_FORMATS8: &[&str] = &["yuva444p", "yuv444p", "yuvj444p", "gbrap", "gbrp"];

/// 8-bit members of `in2_pix_fmts[]`.
pub const VECTORSCOPE_IN2_FORMATS8: &[&str] = &[
    "yuva420p", "yuv420p", "yuvj420p", "yuva422p", "yuv422p", "yuvj422p", "yuva444p", "yuv444p",
    "yuvj444p", "yuv411p", "yuvj411p", "yuv440p", "yuv410p", "gbrap", "gbrp",
];

/// `vf_vectorscope.c` - video vectorscope with optional graticules.
pub struct VectorscopeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode`.
    pub mode: i32,
    /// `x` component on the X axis.
    pub x: i32,
    /// `y` component on the Y axis.
    pub y: i32,
    /// `intensity`.
    pub fintensity: f32,
    /// `envelope`.
    pub envelope: i32,
    /// `graticule`.
    pub graticule: i32,
    /// `opacity`.
    pub opacity: f32,
    /// `flags`.
    pub flags: i32,
    /// `bgopacity`.
    pub bgopacity: f32,
    /// `lthreshold`.
    pub lthreshold: f32,
    /// `hthreshold`.
    pub hthreshold: f32,
    /// `colorspace`.
    pub colorspace: i32,
    /// `tint0`/`tint1`.
    pub ftint: [f32; 2],
    bg_color: [u8; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    hsub: i32,
    vsub: i32,
    pd: usize,
    is_yuv: bool,
    size: i32,
    depth: i32,
    tint: [i32; 2],
    tmin: i32,
    tmax: i32,
    intensity: i32,
    peak: Vec<Vec<u8>>,
    cs: usize,
    out_format: i32,
    configured: bool,
}

impl VectorscopeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: VS_TINT,
            x: 1,
            y: 2,
            fintensity: 0.004,
            envelope: 0,
            graticule: VS_GRAT_NONE,
            opacity: 0.75,
            flags: 4,
            bgopacity: 0.3,
            lthreshold: 0.0,
            hthreshold: 1.0,
            colorspace: 0,
            ftint: [0.0, 0.0],
            bg_color: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            hsub: 0,
            vsub: 0,
            pd: 0,
            is_yuv: true,
            size: 0,
            depth: 0,
            tint: [0; 2],
            tmin: 0,
            tmax: 0,
            intensity: 0,
            peak: Vec::new(),
            cs: 0,
            out_format: -1,
            configured: false,
        });
        let mode_names: &[(&str, i64)] = &[
            ("gray", 0),
            ("tint", 0),
            ("color", 1),
            ("color2", 2),
            ("color3", 3),
            ("color4", 4),
            ("color5", 5),
        ];
        let env_names: &[(&str, i64)] = &[
            ("none", 0),
            ("instant", 1),
            ("peak", 2),
            ("peak+instant", 3),
        ];
        let grat_names: &[(&str, i64)] = &[("none", 0), ("green", 1), ("color", 2), ("invert", 3)];
        let cs_names: &[(&str, i64)] = &[("auto", 0), ("601", 1), ("709", 2)];
        let flag_names: &[(&str, i64)] = &[("white", 1), ("black", 2), ("name", 4)];
        walk_opts(
            args,
            &[
                "mode",
                "x",
                "y",
                "intensity",
                "envelope",
                "graticule",
                "opacity",
                "flags",
                "bgopacity",
                "lthreshold",
                "hthreshold",
                "colorspace",
                "tint0",
                "tint1",
            ],
            |k, v| {
                match k {
                    "mode" | "m" => s.mode = parse_int_named(v, mode_names, 0.0, 5.0)? as i32,
                    "x" => s.x = parse_int_opt(v, 0.0, 2.0)? as i32,
                    "y" => s.y = parse_int_opt(v, 0.0, 2.0)? as i32,
                    "intensity" | "i" => s.fintensity = parse_float_opt(v, 0.0, 1.0)?,
                    "envelope" | "e" => {
                        s.envelope = parse_int_named(v, env_names, 0.0, 3.0)? as i32;
                    }
                    "graticule" | "g" => {
                        s.graticule = parse_int_named(v, grat_names, 0.0, 3.0)? as i32;
                    }
                    "opacity" | "o" => s.opacity = parse_float_opt(v, 0.0, 1.0)?,
                    "flags" | "f" => {
                        s.flags =
                            parse_flags_opt(v, flag_names, 4, 0, 7, i64::from(s.flags))? as i32;
                    }
                    "bgopacity" | "b" => s.bgopacity = parse_float_opt(v, 0.0, 1.0)?,
                    "lthreshold" | "l" => s.lthreshold = parse_float_opt(v, 0.0, 1.0)?,
                    "hthreshold" | "h" => s.hthreshold = parse_float_opt(v, 0.0, 1.0)?,
                    "colorspace" | "c" => {
                        s.colorspace = parse_int_named(v, cs_names, 0.0, 2.0)? as i32;
                    }
                    "tint0" | "t0" => s.ftint[0] = parse_float_opt(v, -1.0, 1.0)?,
                    "tint1" | "t1" => s.ftint[1] = parse_float_opt(v, -1.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn in_formats8(&self) -> &'static [&'static str] {
        if (self.x == 1 && self.y == 2) || (self.x == 2 && self.y == 1) {
            VECTORSCOPE_IN2_FORMATS8
        } else {
            VECTORSCOPE_IN1_FORMATS8
        }
    }

    fn pick_out_format(&self, in_fmt: i32) -> Result<i32, i32> {
        let d = av_pix_fmt_desc_get(in_fmt).ok_or(EINVAL)?;
        let has_alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            Ok(if has_alpha {
                AV_PIX_FMT_GBRAP
            } else {
                AV_PIX_FMT_GBRP
            })
        } else {
            Ok(if has_alpha {
                AV_PIX_FMT_YUVA444P
            } else {
                AV_PIX_FMT_YUV444P
            })
        }
    }

    /// `config_input` + `config_output`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if !named_in(&d, self.in_formats8()) || d.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        self.is_yuv = d.flags & AV_PIX_FMT_FLAG_RGB == 0;
        self.size = 1 << d.comp[0].depth;
        self.depth = d.comp[0].depth;
        self.tmin = (self.lthreshold * (self.size - 1) as f32) as i32;
        self.tmax = (self.hthreshold * (self.size - 1) as f32) as i32;
        if self.tmin > self.tmax {
            return Err(EINVAL);
        }
        if self.mode == VS_TINT && self.is_yuv {
            self.pd = 0;
        } else if (self.x == 1 && self.y == 2) || (self.x == 2 && self.y == 1) {
            self.pd = 0;
        } else if (self.x == 0 && self.y == 2) || (self.x == 2 && self.y == 0) {
            self.pd = 1;
        } else if (self.x == 0 && self.y == 1) || (self.x == 1 && self.y == 0) {
            self.pd = 2;
        }
        // bg_color
        self.bg_color[0] = 0;
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            self.bg_color[1] = 0;
            self.bg_color[2] = 0;
        } else {
            self.bg_color[1] = (self.size / 2) as u8;
            self.bg_color[2] = (self.size / 2) as u8;
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;

        // config_output
        self.out_format = self.pick_out_format(format)?;
        let n = self.size.max(0) as usize;
        self.peak = vec![vec![0u8; n]; n];
        self.configured = true;
        Ok(())
    }

    /// `vectorscope8`.
    fn vectorscope8(&mut self, input: &AVFrame, dst: &mut [Vec<u8>], dlinesize: usize) {
        let px = self.x.clamp(0, 2) as usize;
        let py = self.y.clamp(0, 2) as usize;
        let pd = self.pd;
        let h = self.planeheight[py].max(0) as usize;
        let w = self.planewidth[px].max(0) as usize;
        let slx = input.linesize[px].max(0) as usize;
        let sly = input.linesize[py].max(0) as usize;
        let sld = input.linesize[pd].max(0) as usize;
        let spx = input.plane(px);
        let spy = input.plane(py);
        let spd = input.plane(pd);
        let intensity = self.intensity;
        let hsub = self.hsub;
        let vsub = self.vsub;
        let tmin = self.tmin;
        let tmax = self.tmax;
        let size = self.size as usize;
        let in_w = input.width;
        let in_h = input.height;

        for k in 0..4 {
            if k >= dst.len() {
                break;
            }
            let val = if (self.mode == VS_COLOR || self.mode == VS_COLOR5) && k == pd {
                0
            } else {
                self.bg_color[k]
            };
            for i in 0..size {
                let off = i * dlinesize;
                if off + size <= dst[k].len() {
                    dst[k][off..off + size].fill(val);
                }
            }
        }

        match self.mode {
            VS_COLOR5 | VS_COLOR | VS_TINT => {
                for i in 0..h {
                    let iwx = i * slx;
                    let iwy = i * sly;
                    let iwd = i * sld;
                    for j in 0..w {
                        let x = sample(spx, iwx + j) as usize;
                        let y = sample(spy, iwy + j) as usize;
                        let z = i32::from(sample(spd, iwd + j));
                        let pos = y * dlinesize + x;
                        if z < tmin || z > tmax {
                            continue;
                        }
                        let cur = i32::from(dst[pd][pos]);
                        dst[pd][pos] = (cur + intensity).min(255) as u8;
                    }
                }
            }
            VS_COLOR2 => {
                if self.is_yuv {
                    for i in 0..h {
                        let iw1 = i * slx;
                        let iw2 = i * sly;
                        let iwd = i * sld;
                        for j in 0..w {
                            let x = sample(spx, iw1 + j) as usize;
                            let y = sample(spy, iw2 + j) as usize;
                            let z = i32::from(sample(spd, iwd + j));
                            let pos = y * dlinesize + x;
                            if z < tmin || z > tmax {
                                continue;
                            }
                            if dst[pd][pos] == 0 {
                                dst[pd][pos] =
                                    ((128 - x as i32).abs() + (128 - y as i32).abs()) as u8;
                            }
                            dst[px][pos] = x as u8;
                            dst[py][pos] = y as u8;
                        }
                    }
                } else {
                    for i in 0..h {
                        let iw1 = i * slx;
                        let iw2 = i * sly;
                        let iwd = i * sld;
                        for j in 0..w {
                            let x = sample(spx, iw1 + j) as usize;
                            let y = sample(spy, iw2 + j) as usize;
                            let z = i32::from(sample(spd, iwd + j));
                            let pos = y * dlinesize + x;
                            if z < tmin || z > tmax {
                                continue;
                            }
                            if dst[pd][pos] == 0 {
                                dst[pd][pos] = (x + y).min(255) as u8;
                            }
                            dst[px][pos] = x as u8;
                            dst[py][pos] = y as u8;
                        }
                    }
                }
            }
            VS_COLOR3 => {
                for i in 0..h {
                    let iw1 = i * slx;
                    let iw2 = i * sly;
                    let iwd = i * sld;
                    for j in 0..w {
                        let x = sample(spx, iw1 + j) as usize;
                        let y = sample(spy, iw2 + j) as usize;
                        let z = i32::from(sample(spd, iwd + j));
                        let pos = y * dlinesize + x;
                        if z < tmin || z > tmax {
                            continue;
                        }
                        dst[pd][pos] = (i32::from(dst[pd][pos]) + intensity).min(255) as u8;
                        dst[px][pos] = x as u8;
                        dst[py][pos] = y as u8;
                    }
                }
            }
            VS_COLOR4 => {
                for i in 0..in_h.max(0) as usize {
                    let iwx = (i >> vsub) * slx;
                    let iwy = (i >> vsub) * sly;
                    let iwd = i * sld;
                    for j in 0..in_w.max(0) as usize {
                        let x = sample(spx, iwx + (j >> hsub)) as usize;
                        let y = sample(spy, iwy + (j >> hsub)) as usize;
                        let z = i32::from(sample(spd, iwd + j));
                        let pos = y * dlinesize + x;
                        if z < tmin || z > tmax {
                            continue;
                        }
                        dst[pd][pos] = z.max(i32::from(dst[pd][pos])) as u8;
                        dst[px][pos] = x as u8;
                        dst[py][pos] = y as u8;
                    }
                }
            }
            _ => {}
        }

        self.envelope(dst, dlinesize);

        if dst.len() > 3 {
            for i in 0..size {
                for j in 0..size {
                    let pos = i * dlinesize + j;
                    if dst[pd][pos] != 0 {
                        dst[3][pos] = 255;
                    }
                }
            }
        }

        if self.mode == VS_TINT && self.is_yuv && (self.tint[0] != 128 || self.tint[1] != 128) {
            for i in 0..size {
                for j in 0..size {
                    let pos = i * dlinesize + j;
                    if dst[pd][pos] != 0 {
                        dst[1][pos] = self.tint[0] as u8;
                        dst[2][pos] = self.tint[1] as u8;
                    }
                }
            }
        } else if self.mode == VS_TINT && !self.is_yuv {
            for i in 0..size {
                for j in 0..size {
                    let pos = i * dlinesize + j;
                    if dst[pd][pos] != 0 {
                        let v = i32::from(dst[pd][pos]);
                        dst[px][pos] = av_clip_uint8((v as f32 + v as f32 * self.ftint[0]) as i32);
                        dst[py][pos] = av_clip_uint8((v as f32 + v as f32 * self.ftint[1]) as i32);
                    }
                }
            }
        } else if self.mode == VS_COLOR {
            for i in 0..size {
                for j in 0..size {
                    let pos = i * dlinesize + j;
                    if dst[pd][pos] == 0 {
                        dst[px][pos] = j as u8;
                        dst[py][pos] = i as u8;
                        dst[pd][pos] = 128;
                    }
                }
            }
        } else if self.mode == VS_COLOR5 {
            for i in 0..size {
                for j in 0..size {
                    let pos = i * dlinesize + j;
                    if dst[pd][pos] == 0 {
                        dst[px][pos] = j as u8;
                        dst[py][pos] = i as u8;
                        dst[pd][pos] = (128.0f64 * std::f64::consts::SQRT_2
                            - f64::hypot(i as f64 - 128.0, j as f64 - 128.0))
                            as u8;
                    }
                }
            }
        }
    }

    /// `envelope`.
    fn envelope(&mut self, dst: &mut [Vec<u8>], dlinesize: usize) {
        if self.envelope == 0 {
            return;
        }
        if self.envelope == 1 {
            self.envelope_instant(dst, dlinesize);
        } else {
            self.envelope_peak(dst, dlinesize);
        }
    }

    fn envelope_instant(&mut self, dst: &mut [Vec<u8>], dlinesize: usize) {
        let pd = if self.mode == VS_COLOR || !self.is_yuv {
            self.pd
        } else {
            0
        };
        let size = self.size as usize;
        if pd >= dst.len() {
            return;
        }
        for i in 0..size {
            for j in 0..size {
                let pos = i * dlinesize + j;
                if dst[pd][pos] == 0 {
                    continue;
                }
                let left = j == 0 || dst[pd][pos - 1] == 0;
                let right = j == size - 1 || dst[pd][pos + 1] == 0;
                let up = i == 0 || dst[pd][pos - dlinesize] == 0;
                let down = i == size - 1 || dst[pd][pos + dlinesize] == 0;
                if left || right || up || down {
                    dst[pd][pos] = 255;
                }
            }
        }
    }

    fn envelope_peak(&mut self, dst: &mut [Vec<u8>], dlinesize: usize) {
        let pd = if self.mode == VS_COLOR || !self.is_yuv {
            self.pd
        } else {
            0
        };
        let size = self.size as usize;
        if pd >= dst.len() {
            return;
        }
        for i in 0..size {
            for j in 0..size {
                let pos = i * dlinesize + j;
                if dst[pd][pos] != 0 {
                    self.peak[i][j] = 1;
                }
            }
        }
        if self.envelope == 3 {
            self.envelope_instant(dst, dlinesize);
        }
        for i in 0..size {
            for j in 0..size {
                let pos = i * dlinesize + j;
                if self.peak[i][j] == 0 {
                    continue;
                }
                let left = j == 0 || self.peak[i][j - 1] == 0;
                let right = j == size - 1 || self.peak[i][j + 1] == 0;
                let up = i == 0 || self.peak[i - 1][j] == 0;
                let down = i == size - 1 || self.peak[i + 1][j] == 0;
                if left || right || up || down {
                    dst[pd][pos] = 255;
                }
            }
        }
    }

    /// Select and run the graticule drawing function (8-bit YUV only, like
    /// the upstream function-pointer assignment in `config_input`).
    fn draw_graticule(
        &mut self,
        dst: &mut [Vec<u8>],
        dlinesize: usize,
        x: usize,
        y: usize,
        d: usize,
        p: usize,
    ) {
        if !self.is_yuv || self.size != 256 {
            return;
        }
        match self.graticule {
            VS_GRAT_GREEN => self.graticule_green(dst, dlinesize, x, y, d, p),
            VS_GRAT_COLOR => self.graticule_color(dst, dlinesize, x, y, d, p),
            VS_GRAT_INVERT => self.graticule_invert(dst, dlinesize, x, y, d, p),
            _ => {}
        }
    }

    fn graticule_green(
        &mut self,
        dst: &mut [Vec<u8>],
        dlinesize: usize,
        x_ax: usize,
        y_ax: usize,
        _d_ax: usize,
        p: usize,
    ) {
        let o = self.opacity;
        let nplanes = dst.len();
        for i in 0..12 {
            let x = vs_pos(p, i, x_ax);
            let y = vs_pos(p, i, y_ax);
            vs_draw_dots(&mut dst[0], dlinesize, x, y, 128, o);
            if nplanes > 1 {
                vs_draw_dots(&mut dst[1], dlinesize, x, y, 0, o);
            }
            if nplanes > 2 {
                vs_draw_dots(&mut dst[2], dlinesize, x, y, 0, o);
            }
            if nplanes > 3 {
                vs_draw_dots(&mut dst[3], dlinesize, x, y, 255, o);
            }
        }
        for (flag, pi) in [(1, 12usize), (2, 13usize)] {
            if self.flags & flag != 0 {
                let x = vs_pos(p, pi, x_ax);
                let y = vs_pos(p, pi, y_ax);
                vs_draw_dots(&mut dst[0], dlinesize, x, y, 128, o);
                if nplanes > 1 {
                    vs_draw_dots(&mut dst[1], dlinesize, x, y, 0, o);
                }
                if nplanes > 2 {
                    vs_draw_dots(&mut dst[2], dlinesize, x, y, 0, o);
                }
                if nplanes > 3 {
                    vs_draw_dots(&mut dst[3], dlinesize, x, y, 255, o);
                }
            }
        }
        if self.flags & 4 != 0 {
            let color = [128i32, 0, 0, 255];
            for i in 0..6 {
                let mut x = vs_pos(p, i, x_ax);
                let mut y = vs_pos(p, i, y_ax);
                if x > 128 {
                    x += 8;
                } else {
                    x -= 14;
                }
                if y > 128 {
                    y += 8;
                } else {
                    y -= 14;
                }
                x = av_clip(x, 0, self.size - 9);
                y = av_clip(y, 0, self.size - 9);
                for plane in 0..nplanes.min(4) {
                    vs_draw_htext(
                        &mut dst[plane],
                        dlinesize,
                        x,
                        y,
                        o,
                        1.0 - o,
                        VS_POSITION_NAMES[i].as_bytes(),
                        color[plane],
                    );
                }
            }
        }
    }

    fn graticule_color(
        &mut self,
        dst: &mut [Vec<u8>],
        dlinesize: usize,
        x_ax: usize,
        y_ax: usize,
        d_ax: usize,
        p: usize,
    ) {
        let o = self.opacity;
        let nplanes = dst.len();
        for i in 0..14 {
            if i >= 12 && !(i == 12 && self.flags & 1 != 0 || i == 13 && self.flags & 2 != 0) {
                continue;
            }
            // literal upstream quirk: the black point uses positions[..][12][D]
            let d = if i == 13 {
                vs_pos(p, 12, d_ax)
            } else {
                vs_pos(p, i, d_ax)
            };
            let x = vs_pos(p, i, x_ax);
            let y = vs_pos(p, i, y_ax);
            vs_draw_dots(&mut dst[d_ax], dlinesize, x, y, d, o);
            vs_draw_dots(&mut dst[x_ax], dlinesize, x, y, x, o);
            vs_draw_dots(&mut dst[y_ax], dlinesize, x, y, y, o);
            if nplanes > 3 {
                vs_draw_dots(&mut dst[3], dlinesize, x, y, 255, o);
            }
        }
        if self.flags & 4 != 0 {
            for i in 0..6 {
                let mut color = [0i32; 4];
                color[3] = 255;
                let mut x = vs_pos(p, i, x_ax);
                let mut y = vs_pos(p, i, y_ax);
                let d = vs_pos(p, i, d_ax);
                color[d_ax] = d;
                color[x_ax] = x;
                color[y_ax] = y;
                if x > 128 {
                    x += 8;
                } else {
                    x -= 14;
                }
                if y > 128 {
                    y += 8;
                } else {
                    y -= 14;
                }
                x = av_clip(x, 0, self.size - 9);
                y = av_clip(y, 0, self.size - 9);
                for plane in 0..nplanes.min(4) {
                    vs_draw_htext(
                        &mut dst[plane],
                        dlinesize,
                        x,
                        y,
                        o,
                        1.0 - o,
                        VS_POSITION_NAMES[i].as_bytes(),
                        color[plane],
                    );
                }
            }
        }
    }

    fn graticule_invert(
        &mut self,
        dst: &mut [Vec<u8>],
        dlinesize: usize,
        x_ax: usize,
        y_ax: usize,
        d_ax: usize,
        p: usize,
    ) {
        let o = self.opacity;
        let nplanes = dst.len();
        for i in 0..14 {
            if i >= 12 && !(i == 12 && self.flags & 1 != 0 || i == 13 && self.flags & 2 != 0) {
                continue;
            }
            let x = vs_pos(p, i, x_ax);
            let y = vs_pos(p, i, y_ax);
            vs_draw_idots(&mut dst[d_ax], dlinesize, x, y, o);
            vs_draw_idots(&mut dst[x_ax], dlinesize, x, y, o);
            vs_draw_idots(&mut dst[y_ax], dlinesize, x, y, o);
            if nplanes > 3 {
                vs_draw_idots(&mut dst[3], dlinesize, x, y, o);
            }
        }
        if self.flags & 4 != 0 {
            for i in 0..6 {
                let mut x = vs_pos(p, i, x_ax);
                let mut y = vs_pos(p, i, y_ax);
                if x > 128 {
                    x += 8;
                } else {
                    x -= 14;
                }
                if y > 128 {
                    y += 8;
                } else {
                    y -= 14;
                }
                x = av_clip(x, 0, self.size - 9);
                y = av_clip(y, 0, self.size - 9);
                for plane in 0..nplanes.min(4) {
                    vs_draw_ihtext(
                        &mut dst[plane],
                        dlinesize,
                        x,
                        y,
                        o,
                        1.0 - o,
                        VS_POSITION_NAMES[i].as_bytes(),
                    );
                }
            }
        }
    }
}

/// The C hands the frame out with every plane's `data` moved to the last row
/// and a negated linesize. The same visible image is expressed here by
/// reversing the rows of each plane (keeping positive linesizes).
fn flip_planes_vertical(f: &mut AVFrame) {
    let h = f.height.max(0) as usize;
    let nplanes = av_pix_fmt_count_planes(f.format).unwrap_or(1).max(1) as usize;
    let active = av_image_fill_linesizes(f.format, f.width).unwrap_or([0; 4]);
    for p in 0..nplanes {
        let ls = f.linesize[p].max(0) as usize;
        let n = active[p].max(0) as usize;
        let plane = f.plane_mut(p);
        for r in 0..h / 2 {
            let a = r * ls;
            let b = (h - 1 - r) * ls;
            if a + n > plane.len() || b + n > plane.len() {
                return;
            }
            for k in 0..n {
                plane.swap(a + k, b + k);
            }
        }
    }
}

impl FilterInstance for VectorscopeFilter {
    fn name(&self) -> &str {
        "vectorscope"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, input: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        // filter_frame: per-frame derived values.
        let bg_alpha = (self.bgopacity * (self.size - 1) as f32) as u8;
        self.bg_color[3] = bg_alpha;
        self.tint[0] = (0.5f32 * (self.ftint[0] + 1.0f32) * (self.size - 1) as f32) as i32;
        self.tint[1] = (0.5f32 * (self.ftint[1] + 1.0f32) * (self.size - 1) as f32) as i32;
        self.intensity = (self.fintensity * (self.size - 1) as f32) as i32;
        let cs = if self.colorspace != 0 {
            ((self.depth - 8) * 2 + self.colorspace - 1) as usize
        } else {
            match input.colorspace {
                AVCOL_SPC_SMPTE170M | AVCOL_SPC_BT470BG => 0usize,
                _ => 1usize,
            }
        };
        self.cs = cs;

        let mut out = alloc_video_frame(self.out_format, self.size, self.size)?;
        av_frame_copy_props(&mut out, &input);
        out.sample_aspect_ratio = AVRational::new(1, 1);

        let dlinesize = out.linesize[0].max(0) as usize;
        let nplanes = av_pix_fmt_count_planes(self.out_format).map_err(|_| EINVAL)? as usize;
        let mut planes: Vec<Vec<u8>> = (0..nplanes).map(|p| out.plane(p).to_vec()).collect();
        self.vectorscope8(&input, &mut planes, dlinesize);
        self.draw_graticule(
            &mut planes,
            dlinesize,
            self.x.clamp(0, 2) as usize,
            self.y.clamp(0, 2) as usize,
            self.pd,
            cs,
        );
        for p in 0..nplanes {
            out.plane_mut(p).copy_from_slice(&planes[p]);
        }
        flip_planes_vertical(&mut out);
        Ok(out)
    }
}
