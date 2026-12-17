//! Filter batch 26: scroll, vibrance, guided, edgedetect and morpho
//! (wave-78).
//!
//! Clean-room ports of `libavfilter/vf_scroll.c`,
//! `libavfilter/vf_vibrance.c`, `libavfilter/vf_guided.c`,
//! `libavfilter/vf_edgedetect.c` (with `libavfilter/edge_common.c` and
//! `libavfilter/edge_template.c`) and `libavfilter/vf_morpho.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS). The system ffmpeg 9.1 on
//! PATH exposes all five filters (`scroll`, `vibrance`, `guided`,
//! `edgedetect`, `morpho`). All are deterministic, single-frame-state (the
//! two framesync filters pair inputs by index) and have 8-bit paths.
//! Rejected candidates: `vf_exposure.c` (float-only `GBRPF32`/`GBRAPF32`
//! formats, no 8-bit path), `vf_vectorscope.c`/`vf_waveform.c` (depend on the
//! `avpriv_cga_font` drawing tables and the full `ff_draw_*` graticule
//! machinery), `vf_vmafmotion.c` (needs libvmaf), `vf_huesaturation.c`
//! (matrix rounding goes through `sinf`/`cosf`/`lrintf`, whose libm results
//! are not guaranteed bit-identical across compilers), `vf_tonemap.c`
//! (colour-transfer LUTs from `libavutil/csp.h`), `vf_signature.c` (hash
//! backends plus temporal frame selection), `vf_find_rect.c` (loads an image
//! file and is metadata-only), `vf_deshake.c` (motion-vector estimation plus
//! transform machinery) and `vf_tpad.c` (needs the link frame rate and
//! EOF/status bookkeeping that this crate's push link model does not carry).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `scroll`:
//!   - `horizontal`/`h` (float, default 0, range -1..1, runtime option) -
//!     horizontal scrolling speed (fraction of the width per frame).
//!   - `vertical`/`v` (float, default 0, range -1..1, runtime option) -
//!     vertical scrolling speed.
//!   - `hpos` (float, default 0, range 0..1) - initial horizontal position.
//!   - `vpos` (float, default 0, range 0..1) - initial vertical position.
//!   - Positional: `horizontal vertical hpos vpos`.
//! * `vibrance`:
//!   - `intensity` (float, default 0, range -2..2, runtime option).
//!   - `rbal`, `gbal`, `bbal` (float, defaults 1, range -10..10).
//!   - `rlum` (float, default 0.212656), `glum` (0.715158), `blum`
//!     (0.072186), range 0..1.
//!   - `alternate` (bool, default 0, range 0..1).
//!   - Positional: `intensity rbal gbal bbal rlum glum blum alternate`.
//! * `guided`:
//!   - `radius` (int, default 3, range 1..20, runtime option).
//!   - `eps` (float, default 0.01, range 0..1).
//!   - `mode` (int, default `basic` = 0, range 0..1, unit `mode`):
//!     `basic`=0, `fast`=1.
//!   - `sub` (int, default 4, range 2..64).
//!   - `guidance` (int, default `off` = 0, range 0..1, unit `guidance`):
//!     `off`=0, `on`=1.
//!   - `planes` (int, default 1, range 0..0xF).
//!   - Positional: `radius eps mode sub guidance planes`, then framesync
//!     options (`eof_action`, `shortest`, `repeatlast`, `ts_sync_mode`).
//! * `edgedetect`:
//!   - `high` (double, default 50/255, range 0..1).
//!   - `low` (double, default 20/255, range 0..1).
//!   - `mode` (int, default `wires` = 0, range 0..2, unit `mode`):
//!     `wires`=0, `colormix`=1, `canny`=2.
//!   - `planes` (flags, default 7, range 1..7, unit `flags`):
//!     `y`/`r`=1, `u`/`b`=2, `v`=4 (`g`=1).
//!   - Positional: `high low mode planes`.
//! * `morpho` (two inputs `default`/`structure`, framesync options):
//!   - `mode` (int, default `erode` = 0, range 0..6, unit `mode`):
//!     `erode`, `dilate`, `open`, `close`, `gradient`, `tophat`, `blackhat`.
//!   - `planes` (int, default 7, range 0..15).
//!   - `structure` (int, default `all` = 1, range 0..1, unit `str`):
//!     `first`=0, `all`=1.
//!   - Positional: `mode planes structure`, then framesync options.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `scroll`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (the 8-bit members of its `pix_fmts[]`).
//! * `vibrance`: `rgb24 bgr24 rgba bgra argb abgr 0rgb 0bgr rgb0 bgr0 gbrp
//!   gbrap` (the 8-bit members of its `pix_fmts[]`).
//! * `guided`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (the 8-bit members of its `pix_fmts[]`).
//! * `edgedetect`: `wires` accepts `gray`; `colormix` accepts `gbrp gray`;
//!   `canny` accepts `yuv420p yuv422p yuv444p gbrp gray`.
//! * `morpho`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (the 8-bit members of its `pix_fmts[]`).
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. The skipped paths are
//!   `edge_template.c` at DEPTH 16, `guided`'s `GUIDED(uint16_t, word)`
//!   variant and all of `morpho`'s `type_size == 2` function-pointer
//!   variants (`min16_fun`, `max16_fun`, ...). Formats whose sample depth is
//!   above 8 are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates and timeline
//!   `is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * `scroll` keeps the upstream float position state (`fmodf` maps to Rust's
//!   `%` on `f32`); plane positions are recomputed per frame exactly like
//!   `scroll()`.
//! * `vibrance` works on an owned output frame (upstream's writable-input
//!   `direct` path); both paths produce identical pixels.
//! * `guided` implements `box_slice` as one full-height job; the float
//!   accumulation order is the C order (row-major, clamped coordinates).
//!   `guidance=on` pairs main/guidance frames by index, supplied through
//!   [`GuidedFilter::set_guidance`]; `guidance=off` reuses the main frame as
//!   the guidance frame like upstream. The final float-to-`uint8_t`
//!   assignment truncates like the C conversion for in-range values.
//! * `edgedetect` always allocates an output frame (the upstream `direct`
//!   path is an aliasing optimisation only; the produced bytes are the same).
//!   `init` truncates `low * 255 + 0.5` into `uint8_t` exactly like the C
//!   assignment.
//! * `morpho` is a literal port of the LUT/chord algorithm for
//!   `type_size == 1`. Structure images are paired by index through
//!   [`MorphoFilter::set_structure`] (framesync `sync = 1` behaviour for
//!   equal-rate inputs). The `structure=first` caching and `structure=all`
//!   re-reading are both implemented; the LUT state is per filter instance.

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
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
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

/// `AV_OPT_TYPE_BOOL` value parsing (`av_opt_parse_bool`).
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

/// `av_clip_uint8_c`.
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        (((-a) >> 31) & 0xFF) as u8
    } else {
        a as u8
    }
}

/// The common 8-bit planar video format list shared by scroll/guided/morpho
/// (the 8-bit members of their `pix_fmts[]`).
pub const VIDEO_PLANAR_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

// ----------------------------------------------------------------- scroll

/// `vf_scroll.c` - scroll the input video by a per-frame offset.
pub struct ScrollFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `horizontal` (fraction of width per frame).
    pub h_speed: f32,
    /// `vertical`.
    pub v_speed: f32,
    /// `hpos` initial position (0..1).
    pub h_ipos: f32,
    /// `vpos`.
    pub v_ipos: f32,
    h_pos: f32,
    v_pos: f32,
    pos_h: [i32; 4],
    pos_v: [i32; 4],
    nb_planes: usize,
    bytes: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl ScrollFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            h_speed: 0.0,
            v_speed: 0.0,
            h_ipos: 0.0,
            v_ipos: 0.0,
            h_pos: 0.0,
            v_pos: 0.0,
            pos_h: [0; 4],
            pos_v: [0; 4],
            nb_planes: 0,
            bytes: 1,
            planewidth: [0; 4],
            planeheight: [0; 4],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["horizontal", "vertical", "hpos", "vpos"], |k, v| {
            match k {
                "horizontal" | "h" => s.h_speed = parse_float_opt(v, -1.0, 1.0)?,
                "vertical" | "v" => s.v_speed = parse_float_opt(v, -1.0, 1.0)?,
                "hpos" => s.h_ipos = parse_float_opt(v, 0.0, 1.0)?,
                "vpos" => s.v_ipos = parse_float_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, VIDEO_PLANAR_FORMATS8) {
            return Err(EINVAL);
        }
        self.nb_planes = d.nb_components.max(0) as usize;
        self.bytes = (d.comp[0].depth + 7) >> 3;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.h_pos = (1.0 - self.h_ipos) * w as f32;
        self.v_pos = (1.0 - self.v_ipos) * h as f32;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `scroll_slice` for the whole frame (one job).
    fn scroll(&mut self, input: &AVFrame, out: &mut AVFrame) {
        let d = match av_pix_fmt_desc_get(self.format) {
            Some(d) => d,
            None => return,
        };
        self.h_pos %= input.width as f32;
        self.v_pos %= input.height as f32;

        let mut h_pos = self.h_pos as i32;
        let mut v_pos = self.v_pos as i32;

        if h_pos < 0 {
            h_pos += input.width;
        }
        if v_pos < 0 {
            v_pos += input.height;
        }

        self.pos_v[1] = ceil_rshift(v_pos, d.log2_chroma_h);
        self.pos_v[2] = self.pos_v[1];
        self.pos_v[0] = v_pos;
        self.pos_v[3] = v_pos;
        self.pos_h[1] = ceil_rshift(h_pos, d.log2_chroma_w) * self.bytes;
        self.pos_h[2] = self.pos_h[1];
        self.pos_h[0] = h_pos * self.bytes;
        self.pos_h[3] = self.pos_h[0];

        for p in 0..self.nb_planes {
            let h = self.planeheight[p].max(0) as usize;
            let w = self.planewidth[p].max(0) as usize * self.bytes as usize;
            let il = input.linesize[p].max(0) as usize;
            let ol = out.linesize[p].max(0) as usize;
            let src = input.plane(p);
            let dst = out.plane_mut(p);
            let ph = self.pos_h[p].max(0) as usize;
            let pv = self.pos_v[p].max(0) as usize;
            for y in 0..h {
                let yy = (y + pv) % h;
                let s0 = yy * il;
                let d0 = y * ol;
                if s0 + w > src.len() || d0 + w > dst.len() {
                    continue;
                }
                if ph < w {
                    dst[d0..d0 + w - ph].copy_from_slice(&src[s0 + ph..s0 + w]);
                }
                if ph > 0 {
                    let n = ph.min(w);
                    dst[d0 + w - n..d0 + w].copy_from_slice(&src[s0..s0 + n]);
                }
            }
        }

        self.h_pos += self.h_speed * input.width as f32;
        self.v_pos += self.v_speed * input.height as f32;
    }
}

impl FilterInstance for ScrollFilter {
    fn name(&self) -> &str {
        "scroll"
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
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        self.scroll(&r#in, &mut out);
        out.pts = r#in.pts;
        Ok(out)
    }
}

impl StreamFilter for ScrollFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// --------------------------------------------------------------- vibrance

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

/// 8-bit members of `vf_vibrance.c`'s `pix_fmts[]`.
pub const VIBRANCE_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0", "gbrp",
    "gbrap",
];

/// `vf_vibrance.c` - boost or alter saturation.
pub struct VibranceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `intensity`.
    pub intensity: f32,
    /// `rbal`, `gbal`, `bbal` (indexed R, G, B like upstream `balance[]`).
    pub balance: [f32; 3],
    /// `rlum`, `glum`, `blum` (indexed R, G, B like upstream `lcoeffs[]`).
    pub lcoeffs: [f32; 3],
    /// `alternate`.
    pub alternate: i32,
    step: usize,
    depth: i32,
    rgba_map: [u8; 4],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl VibranceFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            intensity: 0.0,
            balance: [1.0; 3],
            lcoeffs: [0.0; 3],
            alternate: 0,
            step: 3,
            depth: 8,
            rgba_map: [0, 1, 2, 3],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        // upstream initialises lcoeffs[] from the AVOption defaults
        s.lcoeffs[2] = 0.212656;
        s.lcoeffs[0] = 0.715158;
        s.lcoeffs[1] = 0.072186;
        walk_opts(
            args,
            &[
                "intensity", "rbal", "gbal", "bbal", "rlum", "glum", "blum", "alternate",
            ],
            |k, v| {
                match k {
                    "intensity" => s.intensity = parse_float_opt(v, -2.0, 2.0)?,
                    "rbal" => s.balance[2] = parse_float_opt(v, -10.0, 10.0)?,
                    "gbal" => s.balance[0] = parse_float_opt(v, -10.0, 10.0)?,
                    "bbal" => s.balance[1] = parse_float_opt(v, -10.0, 10.0)?,
                    "rlum" => s.lcoeffs[2] = parse_float_opt(v, 0.0, 1.0)?,
                    "glum" => s.lcoeffs[0] = parse_float_opt(v, 0.0, 1.0)?,
                    "blum" => s.lcoeffs[1] = parse_float_opt(v, 0.0, 1.0)?,
                    "alternate" => s.alternate = parse_bool_opt(v, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, VIBRANCE_FORMATS8) {
            return Err(EINVAL);
        }
        self.step = d.nb_components.max(0) as usize;
        if matches!(d.name, "rgb0" | "0rgb" | "bgr0" | "0bgr") {
            self.step = 4;
        }
        self.depth = d.comp[0].depth;
        self.rgba_map = fill_rgba_map(&d)?;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn params(&self) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
        let gc = self.lcoeffs[0];
        let bc = self.lcoeffs[1];
        let rc = self.lcoeffs[2];
        let intensity = self.intensity;
        let alternate = if self.alternate != 0 { 1.0f32 } else { -1.0f32 };
        let gintensity = intensity * self.balance[0];
        let bintensity = intensity * self.balance[1];
        let rintensity = intensity * self.balance[2];
        let sign = |v: f32| -> f32 {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        };
        let sgintensity = alternate * sign(gintensity);
        let sbintensity = alternate * sign(bintensity);
        let srintensity = alternate * sign(rintensity);
        (gc, bc, rc, gintensity, bintensity, rintensity, sgintensity, sbintensity, srintensity, alternate)
    }

    fn lerpf(v0: f32, v1: f32, f: f32) -> f32 {
        v0 + (v1 - v0) * f
    }

    /// `vibrance_slice8` (planar GBR formats).
    fn slice8(&self, input: &AVFrame, out: &mut AVFrame) {
        let width = out.width.max(0) as usize;
        let height = out.height.max(0) as usize;
        let scale = 1.0f32 / 255.0;
        let (gc, bc, rc, gintensity, bintensity, rintensity, sgintensity, sbintensity, srintensity, _) =
            self.params();
        let gl = input.linesize[0].max(0) as usize;
        let bl = input.linesize[1].max(0) as usize;
        let rl = input.linesize[2].max(0) as usize;
        let gs = input.plane(0).to_vec();
        let bs = input.plane(1).to_vec();
        let rs = input.plane(2).to_vec();
        for y in 0..height {
            let mut row_g = vec![0u8; width];
            let mut row_b = vec![0u8; width];
            let mut row_r = vec![0u8; width];
            for x in 0..width {
                let gi = y * gl + x;
                let bi = y * bl + x;
                let ri = y * rl + x;
                if gi >= gs.len() || bi >= bs.len() || ri >= rs.len() {
                    continue;
                }
                let mut g = gs[gi] as f32 * scale;
                let mut b = bs[bi] as f32 * scale;
                let mut r = rs[ri] as f32 * scale;
                let max_color = g.max(b).max(r);
                let min_color = g.min(b).min(r);
                let color_saturation = max_color - min_color;
                let luma = g * gc + r * rc + b * bc;
                let cg = 1.0 + gintensity * (1.0 - sgintensity * color_saturation);
                let cb = 1.0 + bintensity * (1.0 - sbintensity * color_saturation);
                let cr = 1.0 + rintensity * (1.0 - srintensity * color_saturation);
                g = Self::lerpf(luma, g, cg);
                b = Self::lerpf(luma, b, cb);
                r = Self::lerpf(luma, r, cr);
                row_g[x] = av_clip_uint8((g * 255.0) as i32);
                row_b[x] = av_clip_uint8((b * 255.0) as i32);
                row_r[x] = av_clip_uint8((r * 255.0) as i32);
            }
            for (p, row) in [(0usize, &row_g), (1, &row_b), (2, &row_r)] {
                let dl = out.linesize[p].max(0) as usize;
                let dst = out.plane_mut(p);
                for x in 0..width {
                    let di = y * dl + x;
                    if di < dst.len() {
                        dst[di] = row[x];
                    }
                }
            }
        }
    }

    /// `vibrance_slice8p` (packed RGB formats).
    fn slice8p(&self, input: &AVFrame, out: &mut AVFrame) {
        let width = out.width.max(0) as usize;
        let height = out.height.max(0) as usize;
        let step = self.step;
        let scale = 1.0f32 / 255.0;
        let (gc, bc, rc, gintensity, bintensity, rintensity, sgintensity, sbintensity, srintensity, _) =
            self.params();
        let ro = self.rgba_map[0] as usize;
        let go = self.rgba_map[1] as usize;
        let bo = self.rgba_map[2] as usize;
        let ao = self.rgba_map[3] as usize;
        let sl = input.linesize[0].max(0) as usize;
        let dl = out.linesize[0].max(0) as usize;
        let src = input.plane(0);
        let dst = out.plane_mut(0);
        for y in 0..height {
            for x in 0..width {
                let si = y * sl + x * step;
                let di = y * dl + x * step;
                if si + step > src.len() || di + step > dst.len() {
                    continue;
                }
                let mut g = src[si + go] as f32 * scale;
                let mut b = src[si + bo] as f32 * scale;
                let mut r = src[si + ro] as f32 * scale;
                let max_color = g.max(b).max(r);
                let min_color = g.min(b).min(r);
                let color_saturation = max_color - min_color;
                let luma = g * gc + r * rc + b * bc;
                let cg = 1.0 + gintensity * (1.0 - sgintensity * color_saturation);
                let cb = 1.0 + bintensity * (1.0 - sbintensity * color_saturation);
                let cr = 1.0 + rintensity * (1.0 - srintensity * color_saturation);
                g = Self::lerpf(luma, g, cg);
                b = Self::lerpf(luma, b, cb);
                r = Self::lerpf(luma, r, cr);
                dst[di + go] = av_clip_uint8((g * 255.0) as i32);
                dst[di + bo] = av_clip_uint8((b * 255.0) as i32);
                dst[di + ro] = av_clip_uint8((r * 255.0) as i32);
                if ao < step {
                    dst[di + ao] = src[si + ao];
                }
            }
        }
    }
}

impl FilterInstance for VibranceFilter {
    fn name(&self) -> &str {
        "vibrance"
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
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        let d = av_pix_fmt_desc_get(self.format).ok_or(EINVAL)?;
        if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
            self.slice8(&r#in, &mut out);
            // alpha plane is copied verbatim by the planar path
            if d.nb_components >= 4 {
                let sl = r#in.linesize[3].max(0) as usize;
                let dl = out.linesize[3].max(0) as usize;
                let w = out.width.max(0) as usize;
                let h = out.height.max(0) as usize;
                copy_plane(
                    out.plane_mut(3),
                    dl,
                    r#in.plane(3),
                    sl,
                    w,
                    h,
                );
            }
        } else {
            self.slice8p(&r#in, &mut out);
        }
        out.pts = r#in.pts;
        Ok(out)
    }
}

impl StreamFilter for VibranceFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ----------------------------------------------------------------- guided

/// `vf_guided.c` - guided edge-preserving smoothing filter.
///
/// `guidance=off` uses the input itself as the guidance image; with
/// `guidance=on` the second (`guidance`) input is supplied through
/// [`GuidedFilter::set_guidance`] and paired by index.
pub struct GuidedFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `radius` (after the fast-mode adjustment in `config_input`).
    pub radius: i32,
    /// `eps`.
    pub eps: f32,
    /// `mode` (`basic` = 0, `fast` = 1).
    pub mode: i32,
    /// `sub`.
    pub sub: i32,
    /// `guidance` (`off` = 0, `on` = 1).
    pub guidance: i32,
    /// `planes`.
    pub planes: i32,
    /// Framesync options.
    pub fs: crate::filters25::FrameSyncOpts,
    width: i32,
    height: i32,
    nb_planes: usize,
    depth: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    guidance_frame: Option<AVFrame>,
    format: i32,
    configured: bool,
}

const GUIDED_FORMATS8: &[&str] = VIDEO_PLANAR_FORMATS8;

impl GuidedFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("source", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            radius: 3,
            eps: 0.01,
            mode: 0,
            sub: 4,
            guidance: 0,
            planes: 1,
            fs: crate::filters25::FrameSyncOpts::default(),
            width: 0,
            height: 0,
            nb_planes: 0,
            depth: 8,
            planewidth: [0; 4],
            planeheight: [0; 4],
            guidance_frame: None,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["radius", "eps", "mode", "sub", "guidance", "planes"],
            |k, v| {
                if s.fs.set(k, v)? {
                    return Ok(());
                }
                match k {
                    "radius" => s.radius = parse_int_opt(v, 1.0, 20.0)? as i32,
                    "eps" => s.eps = parse_float_opt(v, 0.0, 1.0)?,
                    "mode" => {
                        s.mode = parse_int_named(v, &[("basic", 0), ("fast", 1)], 0.0, 1.0)? as i32;
                    }
                    "sub" => s.sub = parse_int_opt(v, 2.0, 64.0)? as i32,
                    "guidance" => {
                        s.guidance = parse_int_named(v, &[("off", 0), ("on", 1)], 0.0, 1.0)? as i32;
                    }
                    "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// Queue the `guidance` input frame (`guidance=on`).
    pub fn set_guidance(&mut self, frame: AVFrame) {
        self.guidance_frame = Some(frame);
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, GUIDED_FORMATS8) {
            return Err(EINVAL);
        }
        if !self.configured {
            if self.mode == 0 {
                self.sub = 1;
            } else if self.mode == 1 {
                if self.radius >= self.sub {
                    self.radius /= self.sub;
                } else {
                    self.radius = 1;
                }
            }
        }
        self.depth = d.comp[0].depth;
        self.width = w;
        self.height = h;
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.format = format;
        self.fs.normalize();
        self.configured = true;
        Ok(())
    }

    /// `box_slice` with a single job covering every row.
    fn box_slice(
        &self,
        width: usize,
        height: usize,
        src: &[f32],
        dst: &mut [f32],
        src_stride: usize,
        dst_stride: usize,
    ) {
        let radius = self.radius.max(0) as isize;
        let win = radius * 2 + 1;
        let num_pix = (win * win) as f32;
        for i in 0..height {
            for j in 0..width {
                let mut temp = 0.0f32;
                for row in -radius..=radius {
                    for col in -radius..=radius {
                        let mut x = i as isize + row;
                        let mut y = j as isize + col;
                        x = if x < 0 {
                            0
                        } else if x >= height as isize {
                            height as isize - 1
                        } else {
                            x
                        };
                        y = if y < 0 {
                            0
                        } else if y >= width as isize {
                            width as isize - 1
                        } else {
                            y
                        };
                        let idx = x as usize * src_stride + y as usize;
                        if idx < src.len() {
                            temp += src[idx];
                        }
                    }
                }
                dst[i * dst_stride + j] = temp / num_pix;
            }
        }
    }

    /// `GUIDED(uint8_t, byte)` for one plane.
    fn guided_byte(
        &self,
        ssrc: &[u8],
        src_stride: usize,
        ssrc_ref: &[u8],
        src_ref_stride: usize,
        ddst: &mut [u8],
        dst_stride: usize,
        width: usize,
        height: usize,
    ) {
        let sub = self.sub.max(1) as usize;
        let h = if height % sub == 0 {
            height / sub
        } else {
            height / sub + 1
        };
        let w = if width % sub == 0 {
            width / sub
        } else {
            width / sub + 1
        };
        let n = w * h;
        let mut i_buf = vec![0f32; n];
        let mut ii_buf = vec![0f32; n];
        let mut p_buf = vec![0f32; n];
        let mut ip_buf = vec![0f32; n];
        let mut mean_i = vec![0f32; n];
        let mut mean_ii = vec![0f32; n];
        let mut mean_p = vec![0f32; n];
        let mut mean_ip = vec![0f32; n];
        let mut a_buf = vec![0f32; n];
        let mut b_buf = vec![0f32; n];
        let mut mean_a = vec![0f32; n];
        let mut mean_b = vec![0f32; n];
        let maxval = ((1i32 << self.depth) - 1) as f32;

        for i in 0..h {
            for j in 0..w {
                let x = i * w + j;
                let si = (i * src_stride + j) * sub;
                let ri = (i * src_ref_stride + j) * sub;
                let sv = if si < ssrc.len() { ssrc[si] } else { 0 };
                let rv = if ri < ssrc_ref.len() { ssrc_ref[ri] } else { 0 };
                i_buf[x] = sv as f32 / maxval;
                ii_buf[x] = i_buf[x] * i_buf[x];
                p_buf[x] = rv as f32 / maxval;
                ip_buf[x] = i_buf[x] * p_buf[x];
            }
        }

        self.box_slice(w, h, &i_buf, &mut mean_i, w, w);
        self.box_slice(w, h, &ii_buf, &mut mean_ii, w, w);
        self.box_slice(w, h, &p_buf, &mut mean_p, w, w);
        self.box_slice(w, h, &ip_buf, &mut mean_ip, w, w);

        for i in 0..h {
            for j in 0..w {
                let x = i * w + j;
                let var_i = mean_ii[x] - (mean_i[x] * mean_i[x]);
                let cov_ip = mean_ip[x] - (mean_i[x] * mean_p[x]);
                a_buf[x] = cov_ip / (var_i + self.eps);
                b_buf[x] = mean_p[x] - a_buf[x] * mean_i[x];
            }
        }

        self.box_slice(w, h, &a_buf, &mut mean_a, w, w);
        self.box_slice(w, h, &b_buf, &mut mean_b, w, w);

        for i in 0..height {
            for j in 0..width {
                let x = i / sub * w + j / sub;
                let si = i * src_stride + j;
                let di = i * dst_stride + j;
                if x >= mean_a.len() || si >= ssrc.len() || di >= ddst.len() {
                    continue;
                }
                ddst[di] = (mean_a[x] * ssrc[si] as f32 + mean_b[x] * maxval) as u8;
            }
        }
    }
}

impl FilterInstance for GuidedFilter {
    fn name(&self) -> &str {
        "guided"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)?;
        if self.guidance == 1 && self.in_pads.len() < 2 {
            self.in_pads.push(FilterPad::new("guidance", MEDIA_VIDEO));
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, r#in: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let ref_frame = if self.guidance == 1 {
            self.guidance_frame.take().ok_or(EAGAIN)?
        } else {
            r#in.clone_ref()
        };
        if ref_frame.width != self.width || ref_frame.height != self.height {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(self.format, self.width, self.height)?;
        av_frame_copy_props(&mut out, &r#in);
        for p in 0..self.nb_planes {
            let pw = self.planewidth[p].max(0) as usize;
            let ph = self.planeheight[p].max(0) as usize;
            let il = r#in.linesize[p].max(0) as usize;
            let rl = ref_frame.linesize[p].max(0) as usize;
            let ol = out.linesize[p].max(0) as usize;
            if self.planes & (1 << p) == 0 {
                copy_plane(out.plane_mut(p), ol, r#in.plane(p), il, pw, ph);
                continue;
            }
            let src = r#in.plane(p).to_vec();
            let sref = ref_frame.plane(p).to_vec();
            let mut dst = out.plane_mut(p).to_vec();
            self.guided_byte(&src, il, &sref, rl, &mut dst, ol, pw, ph);
            let plen = out.plane(p).len();
            let n = dst.len().min(plen);
            out.plane_mut(p)[..n].copy_from_slice(&dst[..n]);
        }
        out.pts = r#in.pts;
        Ok(out)
    }
}

impl StreamFilter for GuidedFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ------------------------------------------------------------ edgedetect
//
// Literal port of `libavfilter/edge_common.c` + `edge_template.c` (DEPTH 8)
// as used by `vf_edgedetect.c`.

const DIRECTION_45UP: i8 = 0;
const DIRECTION_45DOWN: i8 = 1;
const DIRECTION_HORIZONTAL: i8 = 2;
const DIRECTION_VERTICAL: i8 = 3;

/// `get_rounded_direction()` from `edge_common.c`.
fn get_rounded_direction(gx: i32, gy: i32) -> i8 {
    let mut gx = gx;
    let mut gy = gy;
    if gx != 0 {
        if gx < 0 {
            gx = -gx;
            gy = -gy;
        }
        gy *= 1 << 16;
        let tanpi8gx = 27146 * gx;
        let tan3pi8gx = 158218 * gx;
        if gy > -tan3pi8gx && gy < -tanpi8gx {
            return DIRECTION_45UP;
        }
        if gy > -tanpi8gx && gy < tanpi8gx {
            return DIRECTION_HORIZONTAL;
        }
        if gy > tanpi8gx && gy < tan3pi8gx {
            return DIRECTION_45DOWN;
        }
    }
    DIRECTION_VERTICAL
}

fn edge_at(src: &[u8], linesize: usize, row: isize, col: isize) -> i32 {
    if row < 0 || col < 0 {
        return 0;
    }
    let idx = row as usize * linesize + col as usize;
    src.get(idx).copied().unwrap_or(0) as i32
}

/// `ff_gaussian_blur_8()`; destination stride is `w` (the edgedetect
/// temporary buffer is exactly plane-width wide).
fn gaussian_blur8(w: usize, h: usize, src: &[u8], src_linesize: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let mut j = 0usize;
    while j < h.min(2) {
        for i in 0..w {
            dst[j * w + i] = src[j * src_linesize + i];
        }
        j += 1;
    }
    let hlim = h as isize - 2;
    while (j as isize) < hlim {
        let mut i = 0usize;
        while i < w.min(2) {
            dst[j * w + i] = src[j * src_linesize + i];
            i += 1;
        }
        let wlim = w as isize - 2;
        while (i as isize) < wlim {
            let s = |dy: isize, dx: isize| -> i32 {
                edge_at(src, src_linesize, j as isize + dy, i as isize + dx)
            };
            let v = ((s(-2, -2) + s(2, -2)) * 2
                + (s(-2, -1) + s(2, -1)) * 4
                + (s(-2, 0) + s(2, 0)) * 5
                + (s(-2, 1) + s(2, 1)) * 4
                + (s(-2, 2) + s(2, 2)) * 2
                + (s(-1, -2) + s(1, -2)) * 4
                + (s(-1, -1) + s(1, -1)) * 9
                + (s(-1, 0) + s(1, 0)) * 12
                + (s(-1, 1) + s(1, 1)) * 9
                + (s(-1, 2) + s(1, 2)) * 4
                + s(0, -2) * 5
                + s(0, -1) * 12
                + s(0, 0) * 15
                + s(0, 1) * 12
                + s(0, 2) * 5)
                / 159;
            dst[j * w + i] = v as u8;
            i += 1;
        }
        while i < w {
            dst[j * w + i] = src[j * src_linesize + i];
            i += 1;
        }
        j += 1;
    }
    while j < h {
        for i in 0..w {
            dst[j * w + i] = src[j * src_linesize + i];
        }
        j += 1;
    }
    dst
}

/// `ff_sobel_8()`; destination and direction strides are `w`.
fn sobel8(w: usize, h: usize, src: &[u8], src_linesize: usize) -> (Vec<u16>, Vec<i8>) {
    let mut grad = vec![0u16; w * h];
    let mut dir = vec![0i8; w * h];
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let gx = -edge_at(src, src_linesize, j as isize - 1, i as isize - 1)
                + edge_at(src, src_linesize, j as isize - 1, i as isize + 1)
                - 2 * edge_at(src, src_linesize, j as isize, i as isize - 1)
                + 2 * edge_at(src, src_linesize, j as isize, i as isize + 1)
                - edge_at(src, src_linesize, j as isize + 1, i as isize - 1)
                + edge_at(src, src_linesize, j as isize + 1, i as isize + 1);
            let gy = -edge_at(src, src_linesize, j as isize - 1, i as isize - 1)
                + edge_at(src, src_linesize, j as isize + 1, i as isize - 1)
                - 2 * edge_at(src, src_linesize, j as isize - 1, i as isize)
                + 2 * edge_at(src, src_linesize, j as isize + 1, i as isize)
                - edge_at(src, src_linesize, j as isize - 1, i as isize + 1)
                + edge_at(src, src_linesize, j as isize + 1, i as isize + 1);
            grad[j * w + i] = (gx.abs() + gy.abs()) as u16;
            dir[j * w + i] = get_rounded_direction(gx, gy);
        }
    }
    (grad, dir)
}

/// `ff_non_maximum_suppression()` (destination is zeroed).
fn non_maximum_suppression(w: usize, h: usize, dir: &[i8], src: &[u16]) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let cur = src[j * w + i];
            let keep = match dir[j * w + i] {
                DIRECTION_45UP => cur > src[(j + 1) * w + i - 1] && cur > src[(j - 1) * w + i + 1],
                DIRECTION_45DOWN => cur > src[(j - 1) * w + i - 1] && cur > src[(j + 1) * w + i + 1],
                DIRECTION_HORIZONTAL => cur > src[j * w + i - 1] && cur > src[j * w + i + 1],
                DIRECTION_VERTICAL => cur > src[(j - 1) * w + i] && cur > src[(j + 1) * w + i],
                _ => false,
            };
            if keep {
                dst[j * w + i] = av_clip_uint8(cur as i32);
            }
        }
    }
    dst
}

/// `ff_double_threshold()` with distinct source/destination buffers.
fn double_threshold(
    low: i32,
    high: i32,
    w: usize,
    h: usize,
    src: &[u8],
    src_linesize: usize,
    dst: &mut [u8],
    dst_linesize: usize,
) {
    for j in 0..h {
        for i in 0..w {
            let si = j * src_linesize + i;
            let di = j * dst_linesize + i;
            if si >= src.len() || di >= dst.len() {
                continue;
            }
            let cur = src[si];
            if i32::from(cur) > high {
                dst[di] = cur;
                continue;
            }
            let border = i == 0 || i == w - 1 || j == 0 || j == h - 1;
            let ding = |y: isize, x: isize| -> u8 {
                if y < 0 || x < 0 {
                    return 0;
                }
                src.get(y as usize * src_linesize + x as usize)
                    .copied()
                    .unwrap_or(0)
            };
            if !border
                && i32::from(cur) > low
                && (i32::from(ding(j as isize - 1, i as isize - 1)) > high
                    || i32::from(ding(j as isize - 1, i as isize)) > high
                    || i32::from(ding(j as isize - 1, i as isize + 1)) > high
                    || i32::from(ding(j as isize, i as isize - 1)) > high
                    || i32::from(ding(j as isize, i as isize + 1)) > high
                    || i32::from(ding(j as isize + 1, i as isize - 1)) > high
                    || i32::from(ding(j as isize + 1, i as isize)) > high
                    || i32::from(ding(j as isize + 1, i as isize + 1)) > high)
            {
                dst[di] = cur;
            } else {
                dst[di] = 0;
            }
        }
    }
}

const EDGEDETECT_WIRES_FORMATS: &[&str] = &["gray"];
const EDGEDETECT_COLORMIX_FORMATS: &[&str] = &["gbrp", "gray"];
const EDGEDETECT_CANNY_FORMATS: &[&str] = &["yuv420p", "yuv422p", "yuv444p", "gbrp", "gray"];

/// `vf_edgedetect.c` - detect and draw edges (wires / colormix / canny).
pub struct EdgeDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `high` (0..1).
    pub high: f64,
    /// `low` (0..1).
    pub low: f64,
    /// `mode` (`wires` = 0, `colormix` = 1, `canny` = 2).
    pub mode: i32,
    /// `planes` bitmask.
    pub filter_planes: i32,
    low_u8: u8,
    high_u8: u8,
    nb_planes: usize,
    planewidth: [i32; 3],
    planeheight: [i32; 3],
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl EdgeDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            high: 50.0 / 255.0,
            low: 20.0 / 255.0,
            mode: 0,
            filter_planes: 7,
            low_u8: 0,
            high_u8: 0,
            nb_planes: 0,
            planewidth: [0; 3],
            planeheight: [0; 3],
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["high", "low", "mode", "planes"], |k, v| {
            match k {
                "high" => {
                    s.high = parse_f64(v)?;
                    if !(0.0..=1.0).contains(&s.high) {
                        return Err(EINVAL);
                    }
                }
                "low" => {
                    s.low = parse_f64(v)?;
                    if !(0.0..=1.0).contains(&s.low) {
                        return Err(EINVAL);
                    }
                }
                "mode" => {
                    s.mode = parse_int_named(
                        v,
                        &[("wires", 0), ("colormix", 1), ("canny", 2)],
                        0.0,
                        2.0,
                    )? as i32
                }
                "planes" => {
                    s.filter_planes = parse_flags_opt(
                        v,
                        &[
                            ("y", 1),
                            ("u", 2),
                            ("v", 4),
                            ("r", 4),
                            ("g", 1),
                            ("b", 2),
                        ],
                        1,
                        7,
                    )? as i32
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // `init`: the C assignment truncates the double into uint8_t.
        s.low_u8 = (s.low * 255.0 + 0.5) as u8;
        s.high_u8 = (s.high * 255.0 + 0.5) as u8;
        Ok(s)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        let fmts = match self.mode {
            0 => EDGEDETECT_WIRES_FORMATS,
            1 => EDGEDETECT_COLORMIX_FORMATS,
            2 => EDGEDETECT_CANNY_FORMATS,
            _ => return Err(EINVAL),
        };
        if !named_in(&d, fmts) {
            return Err(EINVAL);
        }
        self.nb_planes = if format == AV_PIX_FMT_GRAY8 { 1 } else { 3 };
        for p in 0..self.nb_planes {
            let vsub = if p > 0 { d.log2_chroma_h } else { 0 };
            let hsub = if p > 0 { d.log2_chroma_w } else { 0 };
            self.planewidth[p] = ceil_rshift(w, hsub);
            self.planeheight[p] = ceil_rshift(h, vsub);
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn color_mix(w: usize, h: usize, dst: &mut [u8], dst_linesize: usize, src: &[u8], src_linesize: usize) {
        for j in 0..h {
            for i in 0..w {
                let di = j * dst_linesize + i;
                let si = j * src_linesize + i;
                if di < dst.len() && si < src.len() {
                    dst[di] = ((dst[di] as u32 + src[si] as u32) >> 1) as u8;
                }
            }
        }
    }
}

impl FilterInstance for EdgeDetectFilter {
    fn name(&self) -> &str {
        "edgedetect"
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
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &r#in);
        for p in 0..self.nb_planes {
            let width = self.planewidth[p].max(0) as usize;
            let height = self.planeheight[p].max(0) as usize;
            let il = r#in.linesize[p].max(0) as usize;
            let ol = out.linesize[p].max(0) as usize;
            if (1 << p) & self.filter_planes == 0 {
                copy_plane(out.plane_mut(p), ol, r#in.plane(p), il, width, height);
                continue;
            }
            let tmp = gaussian_blur8(width, height, r#in.plane(p), il);
            let (gradients, directions) = sobel8(width, height, &tmp, width);
            let maxima = non_maximum_suppression(width, height, &directions, &gradients);
            double_threshold(
                i32::from(self.low_u8),
                i32::from(self.high_u8),
                width,
                height,
                &maxima,
                width,
                out.plane_mut(p),
                ol,
            );
            if self.mode == 1 {
                let src = r#in.plane(p).to_vec();
                Self::color_mix(width, height, out.plane_mut(p), ol, &src, il);
            }
        }
        out.pts = r#in.pts;
        Ok(out)
    }
}

impl StreamFilter for EdgeDetectFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ----------------------------------------------------------------- morpho
//
// Literal port of `vf_morpho.c` for `type_size == 1` (8-bit).

const MORPH_ERODE: i32 = 0;
const MORPH_DILATE: i32 = 1;
const MORPH_OPEN: i32 = 2;
const MORPH_CLOSE: i32 = 3;
const MORPH_GRADIENT: i32 = 4;
const MORPH_TOPHAT: i32 = 5;
const MORPH_BLACKHAT: i32 = 6;

const INT16_MAX_I32: i32 = i16::MAX as i32;
const INT16_MIN_I32: i32 = i16::MIN as i32;

#[derive(Clone, Copy)]
struct Chord {
    x: i32,
    y: i32,
    l: i32,
    i: i32,
}

struct ChordSet {
    c: Vec<Chord>,
    r: Vec<i32>,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    nb_elements: u32,
}

impl ChordSet {
    fn new() -> Self {
        Self {
            c: Vec::new(),
            r: Vec::new(),
            min_x: INT16_MAX_I32,
            max_x: INT16_MIN_I32,
            min_y: INT16_MAX_I32,
            max_y: INT16_MIN_I32,
            nb_elements: 0,
        }
    }
}

/// A plane held as `h` tightly packed rows of `w` bytes.
struct IPlane {
    img: Vec<u8>,
    w: usize,
    h: usize,
}

impl IPlane {
    fn zeroed(w: usize, h: usize) -> Self {
        Self {
            img: vec![0u8; w * h],
            w,
            h,
        }
    }

    fn row(&self, y: usize) -> &[u8] {
        &self.img[y * self.w..y * self.w + self.w]
    }

    fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.img[y * self.w..y * self.w + self.w]
    }
}

/// Lookup table of padded chord rows. Entries are physically `pre_pad_x`
/// bytes ahead of their logical origin, exactly like the C pointer shift.
struct Lut {
    rows: Vec<Vec<Vec<u8>>>,
    min_r: i32,
    max_r: i32,
    i_num: usize,
    x: usize,
    pre_pad_x: usize,
}

impl Lut {
    fn empty() -> Self {
        Self {
            rows: Vec::new(),
            min_r: 0,
            max_r: 0,
            i_num: 0,
            x: 0,
            pre_pad_x: 0,
        }
    }

    fn alloc(&mut self, se: &ChordSet, mode: i32) {
        let pre_pad_x = if se.min_x < 0 {
            (-se.min_x) as usize
        } else {
            0
        };
        self.pre_pad_x = pre_pad_x;
        self.rows = Vec::new();
        let count = (self.max_r - self.min_r + 1).max(0) as usize;
        for _ in 0..count {
            let mut entries = Vec::with_capacity(self.i_num);
            for _ in 0..self.i_num {
                let mut e = vec![0u8; self.x + pre_pad_x];
                if mode == MORPH_ERODE && pre_pad_x > 0 {
                    e[..pre_pad_x].fill(u8::MAX);
                }
                entries.push(e);
            }
            self.rows.push(entries);
        }
    }

    fn alloc_if_necessary(&mut self, f: &IPlane, se: &ChordSet, num: i32, mode: i32) {
        if self.rows.is_empty()
            || self.i_num != se.r.len()
            || self.x != f.w
            || (se.min_x < 0 && (-se.min_x) as usize > self.pre_pad_x)
            || self.min_r != se.min_y
            || self.max_r != se.max_y + num - 1
        {
            self.i_num = se.r.len();
            self.x = f.w;
            self.min_r = se.min_y;
            self.max_r = se.max_y + num - 1;
            self.alloc(se, mode);
        }
    }

    fn swap(&mut self) {
        if self.max_r - self.min_r > 0 && !self.rows.is_empty() {
            self.rows.rotate_left(1);
        }
    }

    fn entry(&self, r: i32, i: usize) -> &[u8] {
        &self.rows[(r - self.min_r) as usize][i]
    }

    fn entry_mut(&mut self, r: i32, i: usize) -> &mut [u8] {
        &mut self.rows[(r - self.min_r) as usize][i]
    }
}

fn compute_min_row(f: &IPlane, lut: &mut Lut, se: &ChordSet, r: i32, y: i32) {
    let pre = lut.pre_pad_x;
    let x = lut.x;
    {
        let row = lut.entry_mut(r, 0);
        let yy = y + r;
        if yy >= 0 && (yy as usize) < f.h {
            let src = f.row(yy as usize);
            row[pre..pre + x].copy_from_slice(&src[..x]);
        } else {
            row[pre..pre + x].fill(u8::MAX);
        }
    }
    let rows = &mut lut.rows[(r - lut.min_r) as usize];
    for i in 1..se.r.len() {
        let d = (se.r[i] - se.r[i - 1]) as usize;
        let len = (x + pre).saturating_sub(d);
        let src_entry = std::mem::take(&mut rows[i - 1]);
        let dst_entry = &mut rows[i];
        for k in 0..len {
            let av = src_entry.get(k).copied().unwrap_or(0);
            let bv = src_entry.get(d + k).copied().unwrap_or(0);
            dst_entry[k] = av.min(bv);
        }
        if d <= pre + x {
            let o = pre + x - d;
            for k in 0..d {
                dst_entry[o + k] = src_entry[o + k];
            }
        }
        rows[i - 1] = src_entry;
    }
}

fn compute_max_row(f: &IPlane, lut: &mut Lut, se: &ChordSet, r: i32, y: i32) {
    let pre = lut.pre_pad_x;
    let x = lut.x;
    {
        let row = lut.entry_mut(r, 0);
        let yy = y + r;
        if yy >= 0 && (yy as usize) < f.h {
            let src = f.row(yy as usize);
            row[pre..pre + x].copy_from_slice(&src[..x]);
        } else {
            row[pre..pre + x].fill(0);
        }
    }
    let rows = &mut lut.rows[(r - lut.min_r) as usize];
    for i in 1..se.r.len() {
        let d = (se.r[i] - se.r[i - 1]) as usize;
        let len = (x + pre).saturating_sub(d);
        let src_entry = std::mem::take(&mut rows[i - 1]);
        let dst_entry = &mut rows[i];
        for k in 0..len {
            let av = src_entry.get(k).copied().unwrap_or(0);
            let bv = src_entry.get(d + k).copied().unwrap_or(0);
            dst_entry[k] = av.max(bv);
        }
        if d <= pre + x {
            let o = pre + x - d;
            for k in 0..d {
                dst_entry[o + k] = src_entry[o + k];
            }
        }
        rows[i - 1] = src_entry;
    }
}

fn update_min_lut(f: &IPlane, lut: &mut Lut, se: &ChordSet, y: i32, num: i32) {
    for _ in 0..num {
        lut.swap();
    }
    compute_min_row(f, lut, se, lut.max_r, y);
}

fn compute_min_lut(lut: &mut Lut, f: &IPlane, se: &ChordSet, y: i32, num: i32) {
    lut.alloc_if_necessary(f, se, num, MORPH_ERODE);
    for r in lut.min_r..=lut.max_r {
        compute_min_row(f, lut, se, r, y);
    }
}

fn update_max_lut(f: &IPlane, lut: &mut Lut, se: &ChordSet, y: i32, num: i32) {
    for _ in 0..num {
        lut.swap();
    }
    compute_max_row(f, lut, se, lut.max_r, y);
}

fn compute_max_lut(lut: &mut Lut, f: &IPlane, se: &ChordSet, y: i32, num: i32) {
    lut.alloc_if_necessary(f, se, num, MORPH_DILATE);
    for r in lut.min_r..=lut.max_r {
        compute_max_row(f, lut, se, r, y);
    }
}

fn line_dilate(g: &mut IPlane, lut: &Lut, se: &ChordSet, y: usize) {
    let w = g.w;
    {
        let row = g.row_mut(y);
        row.fill(0);
    }
    for c in &se.c {
        let entry = lut.entry(c.y, c.i as usize);
        let src_off = (lut.pre_pad_x as i32 + c.x).max(0) as usize;
        let len = av_clip(w as i32 - c.x, 0, w as i32) as usize;
        let row = g.row_mut(y);
        for i in 0..len {
            let sv = entry.get(src_off + i).copied().unwrap_or(0);
            row[i] = row[i].max(sv);
        }
    }
}

fn line_erode(g: &mut IPlane, lut: &Lut, se: &ChordSet, y: usize) {
    let w = g.w;
    {
        let row = g.row_mut(y);
        row.fill(u8::MAX);
    }
    for c in &se.c {
        let entry = lut.entry(c.y, c.i as usize);
        let src_off = (lut.pre_pad_x as i32 + c.x).max(0) as usize;
        let len = av_clip(w as i32 - c.x, 0, w as i32) as usize;
        let row = g.row_mut(y);
        for i in 0..len {
            let sv = entry.get(src_off + i).copied().unwrap_or(u8::MAX);
            row[i] = row[i].min(sv);
        }
    }
}

fn morph_dilate(g: &mut IPlane, f: &IPlane, se: &ChordSet, lut: &mut Lut, y0: usize, y1: usize) {
    compute_max_lut(lut, f, se, y0 as i32, 1);
    line_dilate(g, lut, se, y0);
    for y in y0 + 1..y1 {
        update_max_lut(f, lut, se, y as i32, 1);
        line_dilate(g, lut, se, y);
    }
}

fn morph_erode(g: &mut IPlane, f: &IPlane, se: &ChordSet, lut: &mut Lut, y0: usize, y1: usize) {
    compute_min_lut(lut, f, se, y0 as i32, 1);
    line_erode(g, lut, se, y0);
    for y in y0 + 1..y1 {
        update_min_lut(f, lut, se, y as i32, 1);
        line_erode(g, lut, se, y);
    }
}

fn morph_difference(g: &mut IPlane, f: &IPlane) {
    for y in 0..g.h {
        let grow = &mut g.img[y * g.w..y * g.w + g.w];
        let frow = &f.img[y * f.w..y * f.w + f.w];
        for i in 0..g.w {
            grow[i] = (grow[i].saturating_sub(frow[i])) as u8;
        }
    }
}

fn morph_difference2(g: &mut IPlane, f: &IPlane) {
    for y in 0..g.h {
        let grow = &mut g.img[y * g.w..y * g.w + g.w];
        let frow = &f.img[y * f.w..y * f.w + f.w];
        for i in 0..g.w {
            grow[i] = frow[i].saturating_sub(grow[i]);
        }
    }
}

/// `build_chord_set()`.
fn build_chord_set(se: &IPlane, depth: i32) -> ChordSet {
    let mid = 1i32 << (depth - 1);
    let mut chords = ChordSet::new();
    let center_x = (se.w as i32 - 1) / 2;
    let center_y = (se.h as i32 - 1) / 2;

    for y in 0..se.h {
        let mut chord_start: i32 = -1;
        let mut x = 0usize;
        while x < se.w {
            let v = i32::from(se.img[y * se.w + x]);
            chords.nb_elements += u32::from(v >= mid);
            if v >= mid && chord_start == -1 {
                chord_start = x as i32;
            } else if v < mid && chord_start != -1 {
                chords.c.push(Chord {
                    x: chord_start - center_x,
                    y: y as i32 - center_y,
                    l: x as i32 - chord_start,
                    i: 0,
                });
                chord_start = -1;
            }
            x += 1;
        }
        if chord_start != -1 {
            chords.c.push(Chord {
                x: chord_start - center_x,
                y: y as i32 - center_y,
                l: x as i32 - chord_start,
                i: 0,
            });
        }
    }

    for c in &chords.c {
        chords.min_x = chords.min_x.min(c.x);
        chords.max_x = chords.max_x.max(c.x);
        chords.min_y = chords.min_y.min(c.y);
        chords.max_y = chords.max_y.max(c.y);
    }

    chords.c.sort_by(|a, b| a.l.cmp(&b.l));

    let mut val = 0i32;
    if !chords.c.is_empty() {
        chords.r.push(1);
        val = 1;
    }
    for c in &chords.c {
        if val != c.l {
            while 2 * val < c.l && val != 0 {
                chords.r.push(2 * val);
                val *= 2;
            }
            val = c.l;
            chords.r.push(val);
        }
    }

    let mut idx = 0usize;
    for i in 0..chords.c.len() {
        while idx < chords.r.len() && chords.r[idx] < chords.c[i].l {
            idx += 1;
        }
        chords.c[i].i = idx as i32;
    }

    chords.c.sort_by(|a, b| a.y.cmp(&b.y));
    chords
}

/// 8-bit members of `vf_morpho.c`'s `pix_fmts[]`.
pub const MORPHO_FORMATS8: &[&str] = VIDEO_PLANAR_FORMATS8;

/// `vf_morpho.c` - apply a morphological transform using a structure
/// element image supplied on the second (`structure`) input.
pub struct MorphoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (`erode` = 0 ... `blackhat` = 6).
    pub mode: i32,
    /// `planes` bitmask.
    pub planes: i32,
    /// `structure` (`first` = 0, `all` = 1).
    pub structures: i32,
    /// Framesync options.
    pub fs: crate::filters25::FrameSyncOpts,
    depth: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    got_structure: [bool; 4],
    se: [ChordSet; 4],
    seimg: [Option<IPlane>; 4],
    f: [Option<IPlane>; 4],
    g: [Option<IPlane>; 4],
    tmp: [Option<IPlane>; 4],
    lut0: [Lut; 4],
    lut1: [Lut; 4],
    structure_frame: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl MorphoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("default", MEDIA_VIDEO),
                FilterPad::new("structure", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            planes: 7,
            structures: 1,
            fs: crate::filters25::FrameSyncOpts::default(),
            depth: 8,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            got_structure: [false; 4],
            se: [
                ChordSet::new(),
                ChordSet::new(),
                ChordSet::new(),
                ChordSet::new(),
            ],
            seimg: [None, None, None, None],
            f: [None, None, None, None],
            g: [None, None, None, None],
            tmp: [None, None, None, None],
            lut0: [Lut::empty(), Lut::empty(), Lut::empty(), Lut::empty()],
            lut1: [Lut::empty(), Lut::empty(), Lut::empty(), Lut::empty()],
            structure_frame: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["mode", "planes", "structure"], |k, v| {
            if s.fs.set(k, v)? {
                return Ok(());
            }
            match k {
                "mode" => {
                    s.mode = parse_int_named(
                        v,
                        &[
                            ("erode", 0),
                            ("dilate", 1),
                            ("open", 2),
                            ("close", 3),
                            ("gradient", 4),
                            ("tophat", 5),
                            ("blackhat", 6),
                        ],
                        0.0,
                        6.0,
                    )? as i32
                }
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                "structure" => {
                    s.structures = parse_int_named(v, &[("first", 0), ("all", 1)], 0.0, 1.0)? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// Queue the `structure` input frame.
    pub fn set_structure(&mut self, frame: AVFrame) {
        self.structure_frame = Some(frame);
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        check_depth8(&d)?;
        if !named_in(&d, MORPHO_FORMATS8) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.nb_planes = plane_count(&d);
        self.planewidth[1] = ceil_rshift(w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.format = format;
        self.w = w;
        self.h = h;
        self.fs.normalize();
        self.configured = true;
        Ok(())
    }

    fn read_plane(frame: &AVFrame, p: usize, w: usize, h: usize) -> IPlane {
        let ls = frame.linesize[p].max(0) as usize;
        let src = frame.plane(p);
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                if let Some(v) = src.get(y * ls + x) {
                    img[y * w + x] = *v;
                }
            }
        }
        IPlane { img, w, h }
    }

    fn copy_plane_out(input: &AVFrame, out: &mut AVFrame, p: usize, w: usize, h: usize) {
        let il = input.linesize[p].max(0) as usize;
        let ol = out.linesize[p].max(0) as usize;
        copy_plane(out.plane_mut(p), ol, input.plane(p), il, w, h);
    }

    fn do_morpho(&mut self, input: AVFrame, structure: Option<AVFrame>) -> Result<AVFrame, i32> {
        let structure = match structure {
            Some(s) => s,
            None => return Ok(input),
        };
        let mut out = alloc_video_frame(self.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &input);
        let sdesc = av_pix_fmt_desc_get(structure.format).ok_or(EINVAL)?;

        for p in 0..self.nb_planes {
            let pw = self.planewidth[p].max(0) as usize;
            let ph = self.planeheight[p].max(0) as usize;

            if !self.got_structure[p] || self.structures != 0 {
                let sw = {
                    let mut v = structure.width.max(0);
                    if p > 0 && !is_alpha_plane(&sdesc, p) {
                        v = ceil_rshift(v, sdesc.log2_chroma_w);
                    }
                    v as usize
                };
                let sh = {
                    let mut v = structure.height.max(0);
                    if p > 0 && !is_alpha_plane(&sdesc, p) {
                        v = ceil_rshift(v, sdesc.log2_chroma_h);
                    }
                    v as usize
                };
                self.seimg[p] = Some(Self::read_plane(&structure, p, sw, sh));
                self.se[p] = build_chord_set(self.seimg[p].as_ref().unwrap(), self.depth);
                self.got_structure[p] = true;
            }

            self.f[p] = Some(Self::read_plane(&input, p, pw, ph));
            self.g[p] = Some(IPlane::zeroed(pw, ph));
            if matches!(
                self.mode,
                MORPH_OPEN | MORPH_CLOSE | MORPH_GRADIENT | MORPH_TOPHAT | MORPH_BLACKHAT
            ) {
                self.tmp[p] = Some(IPlane::zeroed(pw, ph));
            }
        }

        for p in 0..self.nb_planes {
            let pw = self.planewidth[p].max(0) as usize;
            let ph = self.planeheight[p].max(0) as usize;

            if self.planes & (1 << p) == 0 {
                Self::copy_plane_out(&input, &mut out, p, pw, ph);
                continue;
            }
            let se = &self.se[p];
            if se.min_x == INT16_MAX_I32
                || se.min_y == INT16_MAX_I32
                || se.max_x == INT16_MIN_I32
                || se.max_y == INT16_MIN_I32
            {
                Self::copy_plane_out(&input, &mut out, p, pw, ph);
                continue;
            }
            let f = self.f[p].as_ref().unwrap();
            let mut g = self.g[p].take().unwrap();
            match self.mode {
                MORPH_ERODE => {
                    morph_erode(&mut g, f, se, &mut self.lut0[p], 0, ph);
                }
                MORPH_DILATE | MORPH_GRADIENT => {
                    morph_dilate(&mut g, f, se, &mut self.lut0[p], 0, ph);
                }
                MORPH_OPEN | MORPH_TOPHAT => {
                    let mut hh = self.tmp[p].take().unwrap();
                    morph_erode(&mut hh, f, se, &mut self.lut0[p], 0, ph);
                    self.tmp[p] = Some(hh);
                }
                MORPH_CLOSE | MORPH_BLACKHAT => {
                    let mut hh = self.tmp[p].take().unwrap();
                    morph_dilate(&mut hh, f, se, &mut self.lut0[p], 0, ph);
                    self.tmp[p] = Some(hh);
                }
                _ => {}
            }
            self.g[p] = Some(g);
        }

        if self.mode != MORPH_ERODE && self.mode != MORPH_DILATE {
            for p in 0..self.nb_planes {
                let ph = self.planeheight[p].max(0) as usize;
                if self.planes & (1 << p) == 0 {
                    continue;
                }
                let se = &self.se[p];
                if se.min_x == INT16_MAX_I32
                    || se.min_y == INT16_MAX_I32
                    || se.max_x == INT16_MIN_I32
                    || se.max_y == INT16_MIN_I32
                {
                    continue;
                }
                let mut g = self.g[p].take().unwrap();
                match self.mode {
                    MORPH_OPEN => {
                        let hh = self.tmp[p].take().unwrap();
                        morph_dilate(&mut g, &hh, se, &mut self.lut1[p], 0, ph);
                        self.tmp[p] = Some(hh);
                    }
                    MORPH_CLOSE => {
                        let hh = self.tmp[p].take().unwrap();
                        morph_erode(&mut g, &hh, se, &mut self.lut1[p], 0, ph);
                        self.tmp[p] = Some(hh);
                    }
                    MORPH_GRADIENT => {
                        let mut hh = self.tmp[p].take().unwrap();
                        morph_erode(&mut hh, self.f[p].as_ref().unwrap(), se, &mut self.lut1[p], 0, ph);
                        morph_difference(&mut g, &hh);
                        self.tmp[p] = Some(hh);
                    }
                    MORPH_TOPHAT => {
                        let hh = self.tmp[p].take().unwrap();
                        morph_dilate(&mut g, &hh, se, &mut self.lut1[p], 0, ph);
                        morph_difference2(&mut g, self.f[p].as_ref().unwrap());
                        self.tmp[p] = Some(hh);
                    }
                    MORPH_BLACKHAT => {
                        let hh = self.tmp[p].take().unwrap();
                        morph_erode(&mut g, &hh, se, &mut self.lut1[p], 0, ph);
                        morph_difference(&mut g, self.f[p].as_ref().unwrap());
                        self.tmp[p] = Some(hh);
                    }
                    _ => {}
                }
                self.g[p] = Some(g);
            }
        }

        for p in 0..self.nb_planes {
            if self.planes & (1 << p) == 0 {
                continue;
            }
            let se = &self.se[p];
            if se.min_x == INT16_MAX_I32
                || se.min_y == INT16_MAX_I32
                || se.max_x == INT16_MIN_I32
                || se.max_y == INT16_MIN_I32
            {
                continue;
            }
            let g = self.g[p].as_ref().unwrap();
            let ol = out.linesize[p].max(0) as usize;
            let dst = out.plane_mut(p);
            for y in 0..g.h {
                let d0 = y * ol;
                if d0 + g.w <= dst.len() {
                    dst[d0..d0 + g.w].copy_from_slice(&g.img[y * g.w..y * g.w + g.w]);
                }
            }
        }
        out.pts = input.pts;
        Ok(out)
    }
}

impl FilterInstance for MorphoFilter {
    fn name(&self) -> &str {
        "morpho"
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
        let structure = self.structure_frame.take();
        self.do_morpho(r#in, structure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::AVRational;

    fn link(fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.format = fmt;
        l.w = 8;
        l.h = 6;
        l.time_base = AVRational::new(1, 1);
        l
    }

    fn link_wh(fmt: i32, w: i32, h: i32) -> Link {
        let mut l = link(fmt);
        l.w = w;
        l.h = h;
        l
    }

    fn frame_with(fmt: i32, w: i32, h: i32, planes: &[&[u8]]) -> AVFrame {
        let linesizes = av_image_fill_linesizes(fmt, w).unwrap();
        let mut f = AVFrame::new();
        f.format = fmt;
        f.width = w;
        f.height = h;
        for (p, data) in planes.iter().enumerate() {
            f.buf[p] = Some(AVBuffer::from_bytes(data));
            f.linesize[p] = linesizes[p];
        }
        f
    }

    fn gray(w: i32, h: i32, data: &[u8]) -> AVFrame {
        frame_with(AV_PIX_FMT_GRAY8, w, h, &[data])
    }

    #[test]
    fn formats() {
        for name in VIDEO_PLANAR_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = ScrollFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("scroll {name}: {e}"));
            let mut f = GuidedFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("guided {name}: {e}"));
            let mut f = MorphoFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("morpho {name}: {e}"));
        }
        for name in VIBRANCE_FORMATS8 {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let mut f = VibranceFilter::parse("").unwrap();
            f.configure(&link(fmt)).unwrap_or_else(|e| panic!("vibrance {name}: {e}"));
        }
        // mode-dependent edgedetect lists
        let mut f = EdgeDetectFilter::parse("").unwrap();
        f.configure(&link(AV_PIX_FMT_GRAY8)).unwrap();
        let mut f = EdgeDetectFilter::parse("mode=canny").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap();
        let mut f = EdgeDetectFilter::parse("mode=colormix").unwrap();
        f.configure(&link(AV_PIX_FMT_GBRP)).unwrap();

        // 10-bit and foreign formats are rejected
        let fmt10 = av_pix_fmt_from_name("yuv420p10le").unwrap();
        for (mut f, what) in [
            (ScrollFilter::parse("").unwrap() as Box<dyn FilterInstance>, "scroll"),
            (GuidedFilter::parse("").unwrap(), "guided"),
            (MorphoFilter::parse("").unwrap(), "morpho"),
        ] {
            assert_eq!(f.configure(&link(fmt10)), Err(EINVAL), "{what}");
        }
        let mut f = VibranceFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_YUV420P)), Err(EINVAL));
        assert_eq!(
            f.configure(&link(av_pix_fmt_from_name("rgb48be").unwrap())),
            Err(EINVAL)
        );
        let mut f = ScrollFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_RGB24)), Err(EINVAL));
        let mut f = EdgeDetectFilter::parse("").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_YUV420P)), Err(EINVAL));
        let mut f = EdgeDetectFilter::parse("mode=canny").unwrap();
        assert_eq!(f.configure(&link(AV_PIX_FMT_RGB24)), Err(EINVAL));
    }

    #[test]
    fn option_parsing() {
        // ranges
        assert!(ScrollFilter::parse("h=2").is_err());
        assert!(ScrollFilter::parse("hpos=-0.1").is_err());
        assert!(VibranceFilter::parse("intensity=3").is_err());
        assert!(VibranceFilter::parse("rlum=-1").is_err());
        assert!(GuidedFilter::parse("radius=0").is_err());
        assert!(GuidedFilter::parse("sub=1").is_err());
        assert!(GuidedFilter::parse("planes=16").is_err());
        assert!(EdgeDetectFilter::parse("planes=0").is_err());
        assert!(EdgeDetectFilter::parse("high=2").is_err());
        assert!(MorphoFilter::parse("mode=bogus").is_err());
        assert!(MorphoFilter::parse("planes=16").is_err());

        // positional shorthand and named constants
        let f = ScrollFilter::parse("0.5").unwrap();
        assert_eq!(f.h_speed, 0.5);
        let f = GuidedFilter::parse("5:0.2:fast:2:on:7").unwrap();
        assert_eq!((f.radius, f.eps, f.mode, f.sub, f.guidance, f.planes), (5, 0.2, 1, 2, 1, 7));
        let f = MorphoFilter::parse("open:1:first").unwrap();
        assert_eq!((f.mode, f.planes, f.structures), (MORPH_OPEN, 1, 0));
        let f = EdgeDetectFilter::parse("0.1:0.2:canny:1").unwrap();
        assert_eq!((f.high, f.low, f.mode, f.filter_planes), (0.1, 0.2, 2, 1));
        // AV_OPT_TYPE_FLAGS combinations
        assert_eq!(EdgeDetectFilter::parse("planes=y+u").unwrap().filter_planes, 3);
        assert_eq!(EdgeDetectFilter::parse("planes=v").unwrap().filter_planes, 4);
        assert!(EdgeDetectFilter::parse("planes=-y").is_err());
        let f = VibranceFilter::parse("1:2:3:4:0.5:0.25:0.125:1").unwrap();
        assert_eq!(f.intensity, 1.0);
        assert_eq!(f.balance, [3.0, 4.0, 2.0]);
        assert_eq!(f.lcoeffs, [0.25, 0.125, 0.5]);
        assert_eq!(f.alternate, 1);

        // fast mode divides the radius by sub (clamped to 1)
        let mut f = GuidedFilter::parse("mode=fast:sub=2").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap();
        assert_eq!(f.radius, 1);
        let mut f = GuidedFilter::parse("mode=fast:radius=20:sub=2").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap();
        assert_eq!(f.radius, 10);
    }

    #[test]
    fn scroll_identity() {
        // default position is (1 - 0) * w, which fmods back to 0
        let raw: Vec<u8> = (0..48).collect();
        let mut f = ScrollFilter::parse("").unwrap();
        f.configure(&link(AV_PIX_FMT_GRAY8)).unwrap();
        let out = f.filter_frame(&link(AV_PIX_FMT_GRAY8), gray(8, 6, &raw)).unwrap();
        assert_eq!(out.plane(0), &raw[..48]);
    }

    #[test]
    fn vibrance_identity() {
        // intensity 0 leaves every sample within one code value (the C lerp
        // is `luma + (g - luma) * 1`, which is not bit-exact in float)
        let raw: Vec<u8> = (0..8 * 6 * 3).map(|i| (i * 7) as u8).collect();
        let mut f = VibranceFilter::parse("").unwrap();
        f.configure(&link(AV_PIX_FMT_RGB24)).unwrap();
        let fr = frame_with(AV_PIX_FMT_RGB24, 8, 6, &[&raw]);
        let out = f.filter_frame(&link(AV_PIX_FMT_RGB24), fr).unwrap();
        for (a, b) in out.plane(0).iter().zip(raw.iter()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() <= 1);
        }
    }

    #[test]
    fn guided_planes0_copies() {
        let y: Vec<u8> = (0..48).collect();
        let u = vec![7u8; 12];
        let v = vec![9u8; 12];
        let mut f = GuidedFilter::parse("planes=0").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap();
        let fr = frame_with(AV_PIX_FMT_YUV420P, 8, 6, &[&y, &u, &v]);
        let out = f.filter_frame(&link(AV_PIX_FMT_YUV420P), fr).unwrap();
        assert_eq!(out.plane(0), &y[..]);
        assert_eq!(out.plane(1), &u[..]);
        assert_eq!(out.plane(2), &v[..]);

        // guidance=on waits for the second input
        let mut f = GuidedFilter::parse("guidance=on").unwrap();
        f.configure(&link(AV_PIX_FMT_GRAY8)).unwrap();
        assert_eq!(f.filter_frame(&link(AV_PIX_FMT_GRAY8), gray(8, 6, &y)).err(), Some(EAGAIN));
    }

    #[test]
    fn edgedetect_planes_copy() {
        let y: Vec<u8> = (0..48).collect();
        let u = vec![11u8; 12];
        let v = vec![13u8; 12];
        let mut f = EdgeDetectFilter::parse("mode=canny:planes=1").unwrap();
        f.configure(&link(AV_PIX_FMT_YUV420P)).unwrap();
        let fr = frame_with(AV_PIX_FMT_YUV420P, 8, 6, &[&y, &u, &v]);
        let out = f.filter_frame(&link(AV_PIX_FMT_YUV420P), fr).unwrap();
        assert_eq!(out.plane(1), &u[..]);
        assert_eq!(out.plane(2), &v[..]);
    }

    #[test]
    fn morpho_logic() {
        // 3x3 all-white structure inside a 5x5 black canvas
        let mut se = vec![0u8; 25];
        for y in 1..4 {
            for x in 1..4 {
                se[y * 5 + x] = 255;
            }
        }
        // impulse: erode wipes it, dilate spreads it to the 3x3 neighbourhood
        let mut main = vec![0u8; 16];
        main[1 * 4 + 1] = 100;

        let mut f = MorphoFilter::parse("mode=erode").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        f.set_structure(gray(5, 5, &se));
        let out = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        assert_eq!(out.plane(0), &[0u8; 16][..]);

        let mut f = MorphoFilter::parse("mode=dilate").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        f.set_structure(gray(5, 5, &se));
        let out = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        for y in 0..4usize {
            for x in 0..4usize {
                let near = y.abs_diff(1) <= 1 && x.abs_diff(1) <= 1;
                let want = if near { 100 } else { 0 };
                assert_eq!(out.plane(0)[y * 4 + x], want, "dilate at {x},{y}");
            }
        }

        // without a queued structure frame the main frame passes through
        let mut f = MorphoFilter::parse("mode=erode").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        let out = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        assert_eq!(out.plane(0), &main[..]);

        // an all-black structure element is empty: the frame is copied
        let mut f = MorphoFilter::parse("mode=erode").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        f.set_structure(gray(5, 5, &[0u8; 25]));
        let out = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        assert_eq!(out.plane(0), &main[..]);

        // structure=first caches the element from the first frame
        let mut f = MorphoFilter::parse("mode=erode:structure=first").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        f.set_structure(gray(5, 5, &se));
        let out1 = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        f.set_structure(gray(5, 5, &[0u8; 25]));
        let out2 = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        assert_eq!(out1.plane(0), out2.plane(0));

        // planes=0 copies the main frame even with a non-empty element
        let mut f = MorphoFilter::parse("mode=erode:planes=0").unwrap();
        f.configure(&link_wh(AV_PIX_FMT_GRAY8, 4, 4)).unwrap();
        f.set_structure(gray(5, 5, &se));
        let out = f
            .filter_frame(&link_wh(AV_PIX_FMT_GRAY8, 4, 4), gray(4, 4, &main))
            .unwrap();
        assert_eq!(out.plane(0), &main[..]);
    }
}
