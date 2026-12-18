//! Filter batch 33: geq, fps, decimate, backgroundkey and
//! setparams/setrange/setfield (wave-89).
//!
//! Clean-room ports of `libavfilter/vf_geq.c`, `libavfilter/vf_fps.c`,
//! `libavfilter/vf_decimate.c`, `libavfilter/vf_backgroundkey.c` and
//! `libavfilter/vf_setparams.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`geq`, `fps`, `decimate`,
//! `backgroundkey`, `setparams` - the last file also defines `setrange`
//! and `setfield`, ported here together with it). All are deterministic,
//! single-input filters with 8-bit paths.
//!
//! Rejected candidates from the wave pool: `vf_waveform.c`,
//! `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`, `vf_find_rect.c`,
//! `vf_tonemap.c`, `vf_ciescope.c`, `vf_datascope.c`, `vf_grayworld.c`,
//! `vf_exposure.c`, `vf_hsvkey.c`, `vf_hqx.c`, `vf_sab.c`, `vf_pp.c`
//! (same reasons as earlier batches); `vf_multiply.c` and `vf_varblur.c`
//! (two video inputs - beyond this crate's single-link harness);
//! `vf_colormap.c` (three inputs, float GBRPF32 only, framesync);
//! `vf_lut3d.c` (very large: file format parsers + 8/16/float planar and
//! packed paths); `vf_codecview.c` (needs decoder side data to do anything
//! but pass through); `vf_showinfo.c` (large metadata printer, mostly
//! unrepresentable frame fields in this harness); `vf_signalstats.c`
//! (large metadata statistics filter); `vf_palettegen.c`/
//! `vf_paletteuse.c` (documented rejects in earlier batches).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `geq`:
//!   - `lum_expr`/`lum` (string, default NULL).
//!   - `cb_expr`/`cb`, `cr_expr`/`cr`, `alpha_expr`/`a` (string, NULL).
//!   - `red_expr`/`r`, `green_expr`/`g`, `blue_expr`/`b` (string, NULL).
//!   - `interpolation`/`i` (int, default `bilinear`=1, range 0..1, unit
//!     `interp`): `nearest`/`n`=0, `bilinear`/`b`=1.
//!   - Positional (unique-offset order): `lum cb cr alpha red green blue
//!     interpolation`.
//! * `fps`:
//!   - `fps` (string, default "25"; an expression over `source_fps`,
//!     `ntsc`, `pal`, `film`, `ntsc_film`).
//!   - `start_time` (double, default DBL_MAX, range -DBL_MAX..DBL_MAX).
//!   - `round` (int, default `near`=AV_ROUND_NEAR_INF=5, range 0..5, unit
//!     `round`): `zero`=0, `inf`=1, `down`=2, `up`=3, `near`=5.
//!   - `eof_action` (int, default `round`=0, range 0..1, unit
//!     `eof_action`): `round`=0, `pass`=1.
//!   - Positional: `fps start_time round eof_action`.
//! * `decimate`:
//!   - `cycle` (int, default 5, range 2..25).
//!   - `dupthresh` (double, default 1.1, range 0..100).
//!   - `scthresh` (double, default 15.0, range 0..100).
//!   - `blockx` (int, default 32, range 4..512).
//!   - `blocky` (int, default 32, range 4..512).
//!   - `ppsrc` (bool, default 0).
//!   - `chroma` (bool, default 1).
//!   - `mixed` (bool, default 0).
//!   - Positional: `cycle dupthresh scthresh blockx blocky ppsrc chroma
//!     mixed`.
//! * `backgroundkey`:
//!   - `threshold` (float, default 0.08, range 0..1).
//!   - `similarity` (float, default 0.1, range 0..1).
//!   - `blend` (float, default 0.0, range 0..1).
//!   - Positional: `threshold similarity blend`.
//! * `setparams`:
//!   - `field_mode` (int, default `auto`=-1, range -1..2, unit `mode`):
//!     `auto`=-1, `bff`=0, `tff`=1, `prog`=2.
//!   - `range` (int, default -1, range -1..AVCOL_RANGE_NB-1, unit
//!     `range`): `auto`=-1, `unspecified`/`unknown`=0, `limited`/`tv`/
//!     `mpeg`=1, `full`/`pc`/`jpeg`=2.
//!   - `color_primaries` (int, default -1, range -1..AVCOL_PRI_EXT_NB-1).
//!   - `color_trc` (int, default -1, range -1..AVCOL_TRC_EXT_NB-1).
//!   - `colorspace` (int, default -1, range -1..AVCOL_SPC_NB-1).
//!   - `chroma_location` (int, default -1, range -1..AVCHROMA_LOC_NB-1).
//!   - `alpha_mode` (int, default -1, range -1..AVALPHA_MODE_NB-1).
//!   - Positional: `field_mode range color_primaries color_trc colorspace
//!     chroma_location alpha_mode`.
//!   - `setrange` (same file): `range` only (default -1).
//!   - `setfield` (same file): `mode` (default -1, range -1..2).
//!
//! # Pixel formats
//!
//! * `geq`: in YUV mode the 8-bit members of its `yuv_pix_fmts` list:
//!   `yuv444p yuv422p yuv420p yuv411p yuv410p yuv440p yuva444p yuva422p
//!   yuva420p gray`. In RGB mode (`red/green/blue` expressions) the 8-bit
//!   members of `rgb_pix_fmts`: `gbrp gbrap`.
//! * `fps`: no format list (any video format); frames are duplicated or
//!   dropped untouched.
//! * `decimate`: the 8-bit members of its `pix_fmts` list: `yuv420p
//!   yuv422p yuv444p yuva420p yuva422p yuva444p yuv440p yuv411p yuv410p
//!   yuvj444p yuvj440p yuvj422p yuvj420p yuvj411p gray`.
//! * `backgroundkey`: the 8-bit members of its list: `yuva420p yuva422p
//!   yuva444p gbrap`.
//! * `setparams`/`setrange`/`setfield`: no format list (any video format
//!   with a pixel descriptor); the frame is forwarded untouched.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `geq`'s 9..16-bit and float branches (`geq->bps > 8`, `bps == 32`;
//!   GRAYF32/GBRPF32 inputs), `backgroundkey`'s `do_backgroundkey16_slice`
//!   (9..16-bit YUVA/GBRAP), `decimate`'s 16-bit `CALC_DIFF` instantiations
//!   (9..16-bit formats). Such formats are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates (geq interpolation,
//!   backgroundkey threshold/similarity/blend) and timeline `is_disabled`
//!   handling are not modelled by this crate's filter API: options apply at
//!   configure time.
//! * [`Link`] carries no frame rate. `fps` reads the input rate from
//!   [`FpsFilter::source_frame_rate`] (default 25/1) and stores the output
//!   rate in [`FpsFilter::frame_rate`]; `decimate` reads
//!   [`DecimateFilter::frame_rate`] (default 25/1) for its time-base math.
//!   The oracle inputs are 5 fps, so the tests set those fields to 5/1
//!   (the link time base is 1/5).
//! * `fps` end-of-stream handling: the C gets the status timestamp from the
//!   source link. Here it is modelled as the end of the last input frame
//!   (`last pts + duration`, duration defaulting to 1), which is what the
//!   ffmpeg CLI's buffersrc close passes for rawvideo.
//! * `fps` and `decimate` are not 1:1 filters. The [`FilterInstance`] path
//!   returns only the first output of a push (`EAGAIN` when none); the
//!   [`StreamFilter`] path returns every frame in order.
//! * `fps` closed-caption (A53 CC side data) FIFO handling from
//!   `ccfifo.c` is not modelled: frames with CC side data are passed
//!   through unchanged.
//! * `round=4` is inside the AVOption range but is not a valid
//!   `AVRounding` value; the C asserts in debug builds. The raw rescale in
//!   this crate returns its `INT64_MIN` sentinel for it.
//! * `geq` initialises its expressions at filter-creation time, exactly like
//!   the C. In the C `bps` is still 0 there (`config_props` runs later), so
//!   the default alpha expression is `"0"`, not `"255"` - an upstream quirk
//!   reproduced here and verified against the oracle. The `needs_sum`
//!   detection scans the expression text for the integral function names
//!   because this crate's `av_expr_count_func` does not record function
//!   indices for `func2` nodes (upstream does).
//! * `decimate`'s second (`clean_src`) input only exists when `ppsrc=1`;
//!   the crate's graph path is single-input, so [`DecimateFilter`] exposes
//!   [`DecimateFilter::push_clean_src_frame`] for that queue. The oracle
//!   tests cover `ppsrc=0`.
//! * `backgroundkey` modifies the alpha plane in place when the frame is
//!   writable (the C pad marks the input `NEEDS_WRITABLE`); a shared frame is
//!   copied first. Its first frame becomes the background.
//! * `setparams`/`setrange`/`setfield` only write frame metadata fields
//!   (field flags, color range/primaries/trc/space, chroma location,
//!   alpha mode). The link-level color property negotiation from
//!   `query_formats` is not modelled by [`Link`].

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
    av_d2q, av_div_q, av_expr_eval, av_expr_parse, av_frame_clone, av_frame_copy_props, av_gcd_q,
    av_image_fill_linesizes, av_mul_q, av_pix_fmt_desc_get, AVExpr, AVFrame, AVRational,
    AvRounding, AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const ENOMEM: i32 = -12;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':' (+ the positional shorthand of `ff_filter_opt_parse`
// which walks the AVOption table by unique offset).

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

/// `AV_OPT_TYPE_DOUBLE` value parsing (range checked like `av_opt_set`).
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `AV_OPT_TYPE_BOOL` value parsing (0..1 range).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    match t {
        "true" | "on" | "yes" => return Ok(true),
        "false" | "off" | "no" => return Ok(false),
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

/// `av_clipf` (NaN passes through: both comparisons are false).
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

/// `av_rescale_q_rnd` with an `AVRounding` mode plus optional
/// `AV_ROUND_PASS_MINMAX` bit (raw i32 form, exactly like the C).
fn rescale_q_rnd_pm(a: i64, bq: AVRational, cq: AVRational, rnd: i32) -> i64 {
    let b = i64::from(bq.num) * i64::from(cq.den);
    let c = i64::from(cq.num) * i64::from(bq.den);
    rustmpeg_util::av_rescale_rnd_raw(a, b, c, rnd)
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

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &rustmpeg_util::PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit little-endian membership check (the ported template subset).
fn is_8bit(d: &rustmpeg_util::PixDesc) -> bool {
    d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0
}

// ==================================================================== geq

/// 8-bit members of `vf_geq.c`'s `yuv_pix_fmts`.
pub const GEQ_YUV_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuva444p", "yuva422p",
    "yuva420p", "gray",
];

/// 8-bit members of `vf_geq.c`'s `rgb_pix_fmts`.
pub const GEQ_RGB_FORMATS8: &[&str] = &["gbrp", "gbrap"];

const GEQ_VAR_NAMES: &[&str] = &["X", "Y", "W", "H", "N", "SW", "SH", "T"];
const VAR_X: usize = 0;
const VAR_Y: usize = 1;
const VAR_W: usize = 2;
const VAR_H: usize = 3;
const VAR_N: usize = 4;
const VAR_SW: usize = 5;
const VAR_SH: usize = 6;
const VAR_T: usize = 7;
const VAR_VARS_NB: usize = 8;

const GEQ_NB_PLANES: usize = 4;

// Expression slots: Y, U, V, A, G, B, R.
const EXPR_Y: usize = 0;
const EXPR_U: usize = 1;
const EXPR_V: usize = 2;
const EXPR_A: usize = 3;
const EXPR_G: usize = 4;
const EXPR_B: usize = 5;
const EXPR_R: usize = 6;

#[allow(dead_code)]
const INTERP_NEAREST: i32 = 0;
const INTERP_BILINEAR: i32 = 1;

/// Per-frame evaluation context handed to the `func2` expression callbacks
/// (the C passes the `GEQContext` itself as `opaque`). It owns copies of the
/// input planes so the callbacks can be plain `'static` function items.
struct GeqEval {
    planes: Vec<Vec<u8>>,
    linesizes: Vec<i32>,
    w: i32,
    h: i32,
    hsub: i32,
    vsub: i32,
    interpolation: i32,
    #[allow(dead_code)]
    bps: i32,
    pixel_sums: Vec<Vec<f64>>,
}

impl GeqEval {
    fn plane_w(&self, plane: usize) -> i32 {
        if plane == 1 || plane == 2 {
            ceil_rshift(self.w, self.hsub)
        } else {
            self.w
        }
    }

    fn plane_h(&self, plane: usize) -> i32 {
        if plane == 1 || plane == 2 {
            ceil_rshift(self.h, self.vsub)
        } else {
            self.h
        }
    }

    /// `getpix` (8-bit path).
    fn getpix(&self, x: f64, y: f64, plane: usize) -> f64 {
        let src = match self.planes.get(plane) {
            Some(p) if !p.is_empty() => p,
            _ => return 0.0,
        };
        let linesize = self.linesizes.get(plane).copied().unwrap_or(0) as usize;
        let w = self.plane_w(plane);
        let h = self.plane_h(plane);

        if self.interpolation == INTERP_BILINEAR {
            let xc = av_clipd(x, 0.0, f64::from(w - 1));
            let yc = av_clipd(y, 0.0, f64::from(h - 1));
            let xi = xc as i32;
            let yi = yc as i32;
            let xn = (xi + 1).min(w - 1) as usize;
            let yn = (yi + 1).min(h - 1) as usize;
            let xi = xi as usize;
            let yi = yi as usize;
            let fx = xc - xi as f64;
            let fy = yc - yi as f64;
            let at = |xx: usize, yy: usize| -> f64 { f64::from(src[xx + yy * linesize]) };
            (1.0 - fy) * ((1.0 - fx) * at(xi, yi) + fx * at(xn, yi))
                + fy * ((1.0 - fx) * at(xi, yn) + fx * at(xn, yn))
        } else {
            let xi = av_clipd(x, 0.0, f64::from(w - 1)) as i32;
            let yi = av_clipd(y, 0.0, f64::from(h - 1)) as i32;
            f64::from(src[xi as usize + yi as usize * linesize])
        }
    }

    /// `getpix_integrate_internal`.
    fn integrate_internal(&self, x: i32, y: i32, plane: usize, w: i32, h: i32) -> f64 {
        if x > w - 1 {
            let boundary = self.integrate_internal(w - 1, y, plane, w, h);
            return 2.0 * boundary - self.integrate_internal(2 * (w - 1) - x, y, plane, w, h);
        } else if y > h - 1 {
            let boundary = self.integrate_internal(x, h - 1, plane, w, h);
            return 2.0 * boundary - self.integrate_internal(x, 2 * (h - 1) - y, plane, w, h);
        } else if x < 0 {
            if x == -1 {
                return 0.0;
            }
            return -self.integrate_internal(-x - 2, y, plane, w, h);
        } else if y < 0 {
            if y == -1 {
                return 0.0;
            }
            return -self.integrate_internal(x, -y - 2, plane, w, h);
        }
        self.pixel_sums[plane][x as usize + y as usize * w as usize]
    }

    /// `getpix_integrate`.
    fn getpix_integrate(&self, x: f64, y: f64, plane: usize) -> f64 {
        if self.planes.get(plane).is_none_or(Vec::is_empty) {
            return 0.0;
        }
        let w = self.plane_w(plane);
        let h = self.plane_h(plane);
        let xi = c_lrint(av_clipd(x, f64::from(-w), f64::from(2 * w)));
        let yi = c_lrint(av_clipd(y, f64::from(-h), f64::from(2 * h)));
        self.integrate_internal(xi, yi, plane, w, h)
    }
}

/// `lrint()` under the default round-to-nearest-even FPU mode.
fn c_lrint(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// C `(uint8_t)(double)` on x86-64: truncate to i32
/// (`cvttsd2si`, out-of-range/NaN -> INT_MIN), then keep the low byte.
fn c_double_to_u8(v: f64) -> u8 {
    let i = if v.is_nan() || v >= 2147483648.0 || v <= -2147483649.0 {
        i32::MIN
    } else {
        v as i32
    };
    i as u8
}

fn geq_ctx<'a>(priv_: &'a mut (dyn std::any::Any + 'static)) -> &'a mut GeqEval {
    priv_.downcast_mut::<GeqEval>().expect("geq eval context")
}

fn geq_lum(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix(x, y, 0)
}
fn geq_cb(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix(x, y, 1)
}
fn geq_cr(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix(x, y, 2)
}
fn geq_alpha(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix(x, y, 3)
}
fn geq_lumsum(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix_integrate(x, y, 0)
}
fn geq_cbsum(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix_integrate(x, y, 1)
}
fn geq_crsum(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix_integrate(x, y, 2)
}
fn geq_alphasum(p: &mut (dyn std::any::Any + 'static), x: f64, y: f64) -> f64 {
    geq_ctx(p).getpix_integrate(x, y, 3)
}

/// `vf_geq.c` - apply a generic equation to each pixel.
pub struct GeqFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `expr_str[4+3]`: Y, U, V, A, G, B, R.
    pub expr_str: [Option<String>; 7],
    /// `interpolation` (0 = nearest, 1 = bilinear).
    pub interpolation: i32,
    /// `is_rgb`: set when no luminance expression was given.
    pub is_rgb: bool,
    hsub: i32,
    vsub: i32,
    bps: i32,
    planes: usize,
    exprs: [Option<AVExpr>; GEQ_NB_PLANES],
    needs_sum: [bool; GEQ_NB_PLANES],
    pixel_sums: Vec<Vec<f64>>,
    frame_count: i64,
    configured: bool,
}

/// Function table index 4 (`p`) / 9 (`psum`) callbacks for each plane.
const GEQ_P_FUNCS: [rustmpeg_util::ExprFunc2; GEQ_NB_PLANES] = [geq_lum, geq_cb, geq_cr, geq_alpha];
const GEQ_PSUM_FUNCS: [rustmpeg_util::ExprFunc2; GEQ_NB_PLANES] =
    [geq_lumsum, geq_cbsum, geq_crsum, geq_alphasum];
const GEQ_BASE_FUNCS: [rustmpeg_util::ExprFunc2; 4] = [geq_lum, geq_cb, geq_cr, geq_alpha];
const GEQ_BASE_SUMS: [rustmpeg_util::ExprFunc2; 4] =
    [geq_lumsum, geq_cbsum, geq_crsum, geq_alphasum];

impl GeqFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            expr_str: [None, None, None, None, None, None, None],
            interpolation: INTERP_BILINEAR,
            is_rgb: false,
            hsub: 0,
            vsub: 0,
            bps: 0,
            planes: 0,
            exprs: [None, None, None, None],
            needs_sum: [false; GEQ_NB_PLANES],
            pixel_sums: Vec::new(),
            frame_count: 0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "lum_expr",
                "cb_expr",
                "cr_expr",
                "alpha_expr",
                "red_expr",
                "green_expr",
                "blue_expr",
                "interpolation",
            ],
            |k, v| {
                match k {
                    "lum_expr" | "lum" => s.expr_str[EXPR_Y] = Some(strip_quotes(v)),
                    "cb_expr" | "cb" => s.expr_str[EXPR_U] = Some(strip_quotes(v)),
                    "cr_expr" | "cr" => s.expr_str[EXPR_V] = Some(strip_quotes(v)),
                    "alpha_expr" | "a" => s.expr_str[EXPR_A] = Some(strip_quotes(v)),
                    "red_expr" | "r" => s.expr_str[EXPR_R] = Some(strip_quotes(v)),
                    "green_expr" | "g" => s.expr_str[EXPR_G] = Some(strip_quotes(v)),
                    "blue_expr" | "b" => s.expr_str[EXPR_B] = Some(strip_quotes(v)),
                    "interpolation" | "i" => {
                        s.interpolation = parse_int_named(
                            v,
                            &[("nearest", 0), ("n", 0), ("bilinear", 1), ("b", 1)],
                            0.0,
                            1.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.init()?;
        Ok(s)
    }

    /// `geq_init`: at creation time `bps` is still 0 (an upstream quirk:
    /// `config_props` runs later), so the default alpha expression is "0".
    fn init(&mut self) -> Result<(), i32> {
        if self.expr_str[EXPR_Y].is_none()
            && self.expr_str[EXPR_G].is_none()
            && self.expr_str[EXPR_B].is_none()
            && self.expr_str[EXPR_R].is_none()
        {
            return Err(EINVAL);
        }
        self.is_rgb = self.expr_str[EXPR_Y].is_none();
        if (self.expr_str[EXPR_Y].is_some()
            || self.expr_str[EXPR_U].is_some()
            || self.expr_str[EXPR_V].is_some())
            && (self.expr_str[EXPR_G].is_some()
                || self.expr_str[EXPR_B].is_some()
                || self.expr_str[EXPR_R].is_some())
        {
            return Err(EINVAL);
        }
        if self.expr_str[EXPR_U].is_none() && self.expr_str[EXPR_V].is_none() {
            let y = self.expr_str[EXPR_Y].clone();
            self.expr_str[EXPR_U].clone_from(&y);
            self.expr_str[EXPR_V] = y;
        } else {
            if self.expr_str[EXPR_U].is_none() {
                let v = self.expr_str[EXPR_V].clone();
                self.expr_str[EXPR_U].clone_from(&v);
            }
            if self.expr_str[EXPR_V].is_none() {
                let u = self.expr_str[EXPR_U].clone();
                self.expr_str[EXPR_V] = u;
            }
        }
        if self.expr_str[EXPR_A].is_none() {
            // (1 << bps) - 1 with bps == 0 at init time.
            self.expr_str[EXPR_A] = Some("0".to_string());
        }
        if self.expr_str[EXPR_G].is_none() {
            self.expr_str[EXPR_G] = Some("g(X,Y)".to_string());
        }
        if self.expr_str[EXPR_B].is_none() {
            self.expr_str[EXPR_B] = Some("b(X,Y)".to_string());
        }
        if self.expr_str[EXPR_R].is_none() {
            self.expr_str[EXPR_R] = Some("r(X,Y)".to_string());
        }
        for plane in 0..GEQ_NB_PLANES {
            let idx = if plane < 3 && self.is_rgb {
                plane + 4
            } else {
                plane
            };
            let text = self.expr_str[idx].clone().ok_or(ENOMEM)?;
            let func2_names: Vec<&str> = if self.is_rgb {
                vec![
                    "g", "b", "r", "alpha", "p", "gsum", "bsum", "rsum", "alphasum", "psum",
                ]
            } else {
                vec![
                    "lum", "cb", "cr", "alpha", "p", "lumsum", "cbsum", "crsum", "alphasum", "psum",
                ]
            };
            let funcs2: [rustmpeg_util::ExprFunc2; 10] = [
                GEQ_BASE_FUNCS[0],
                GEQ_BASE_FUNCS[1],
                GEQ_BASE_FUNCS[2],
                GEQ_BASE_FUNCS[3],
                GEQ_P_FUNCS[plane],
                GEQ_BASE_SUMS[0],
                GEQ_BASE_SUMS[1],
                GEQ_BASE_SUMS[2],
                GEQ_BASE_SUMS[3],
                GEQ_PSUM_FUNCS[plane],
            ];
            self.exprs[plane] = Some(av_expr_parse(
                &text,
                GEQ_VAR_NAMES,
                &[],
                &[],
                &func2_names,
                &funcs2,
            )?);
            // `av_expr_count_func(e, counter, 10, 2)` -> needs_sum when any
            // of the integral functions (indexes 5..9) is used. The crate's
            // counter does not record func2 indexes, so scan the text.
            let sum_names: &[&str] = if self.is_rgb {
                &["gsum", "bsum", "rsum", "alphasum", "psum"]
            } else {
                &["lumsum", "cbsum", "crsum", "alphasum", "psum"]
            };
            self.needs_sum[plane] = sum_names.iter().any(|n| text.contains(n));
        }
        Ok(())
    }

    /// `geq_config_props` + format negotiation.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        let ok = if self.is_rgb {
            named_in(&desc, GEQ_RGB_FORMATS8)
        } else {
            named_in(&desc, GEQ_YUV_FORMATS8)
        };
        if !ok || !is_8bit(&desc) {
            return Err(EINVAL);
        }
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        self.bps = desc.comp[0].depth;
        self.planes = desc.nb_components.max(0) as usize;
        if self.pixel_sums.len() < GEQ_NB_PLANES {
            self.pixel_sums = vec![Vec::new(); GEQ_NB_PLANES];
        }
        self.configured = true;
        Ok(())
    }

    /// The expression text after init (the C `expr_str` array).
    #[must_use]
    pub fn expression(&self, slot: usize) -> Option<&str> {
        self.expr_str.get(slot).and_then(|e| e.as_deref())
    }

    /// `needs_sum[plane]` after parsing (integral functions used).
    #[must_use]
    pub fn needs_sum(&self, plane: usize) -> bool {
        self.needs_sum.get(plane).copied().unwrap_or(false)
    }

    /// Input frames seen so far (`inl->frame_count_out`).
    #[must_use]
    pub fn frame_count(&self) -> i64 {
        self.frame_count
    }

    /// `calculate_sums`.
    fn calculate_sums(ev: &mut GeqEval, plane: usize, w: usize, h: usize) {
        let linesize = ev.linesizes.get(plane).copied().unwrap_or(0).max(0) as usize;
        let src = match ev.planes.get(plane) {
            Some(p) if !p.is_empty() => p,
            _ => return,
        };
        let sums = &mut ev.pixel_sums[plane];
        if sums.len() < w * h {
            sums.resize(w * h, 0.0);
        }
        for yi in 0..h {
            let mut linesum = 0.0f64;
            for xi in 0..w {
                linesum += f64::from(src[xi + yi * linesize]);
                sums[xi + yi * w] = linesum;
            }
            if yi > 0 {
                for xi in 0..w {
                    sums[xi + yi * w] += sums[xi + yi * w - w];
                }
            }
        }
    }
}

impl FilterInstance for GeqFilter {
    fn name(&self) -> &str {
        "geq"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        Vec::new()
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// `geq_filter_frame`: evaluate every plane expression per pixel.
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);

        let mut ev = GeqEval {
            planes: Vec::new(),
            linesizes: Vec::new(),
            w: frame.width,
            h: frame.height,
            hsub: self.hsub,
            vsub: self.vsub,
            interpolation: self.interpolation,
            bps: self.bps,
            pixel_sums: vec![Vec::new(); GEQ_NB_PLANES],
        };
        for p in 0..GEQ_NB_PLANES {
            ev.planes.push(frame.plane(p).to_vec());
            ev.linesizes.push(frame.linesize[p]);
        }

        let mut values = [0f64; VAR_VARS_NB];
        values[VAR_N] = self.frame_count as f64;
        values[VAR_T] = if frame.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            frame.pts as f64 * link.time_base.q2d()
        };
        self.frame_count += 1;

        for plane in 0..self.planes.min(GEQ_NB_PLANES) {
            if !out.plane_exists(plane) || out.linesize[plane] <= 0 {
                continue;
            }
            let width = if plane == 1 || plane == 2 {
                ceil_rshift(frame.width, self.hsub)
            } else {
                frame.width
            };
            let height = if plane == 1 || plane == 2 {
                ceil_rshift(frame.height, self.vsub)
            } else {
                frame.height
            };
            values[VAR_W] = f64::from(width);
            values[VAR_H] = f64::from(height);
            values[VAR_SW] = f64::from(width) / f64::from(frame.width);
            values[VAR_SH] = f64::from(height) / f64::from(frame.height);

            if self.needs_sum[plane] {
                Self::calculate_sums(
                    &mut ev,
                    plane,
                    width.max(0) as usize,
                    height.max(0) as usize,
                );
            }

            let Some(mut expr) = self.exprs[plane].take() else {
                return Err(EINVAL);
            };
            let linesize = out.linesize[plane].max(0) as usize;
            let dst = out.plane_mut(plane);
            for y in 0..height.max(0) as usize {
                values[VAR_Y] = y as f64;
                for x in 0..width.max(0) as usize {
                    values[VAR_X] = x as f64;
                    let v = av_expr_eval(&mut expr, &values, &mut ev);
                    dst[y * linesize + x] = c_double_to_u8(v);
                }
            }
            self.exprs[plane] = Some(expr);
        }
        Ok(out)
    }
}

impl StreamFilter for GeqFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ========================================================== backgroundkey

/// 8-bit members of `vf_backgroundkey.c`'s `backgroundkey_fmts`.
pub const BACKGROUNDKEY_FORMATS8: &[&str] = &["yuva420p", "yuva422p", "yuva444p", "gbrap"];

/// `vf_backgroundkey.c` - turn a static background into transparency.
pub struct BackgroundKeyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold` (0..1, default 0.08).
    pub threshold: f32,
    /// `similarity` (0..1, default 0.1).
    pub similarity: f32,
    /// `blend` (0..1, default 0).
    pub blend: f32,
    max: i32,
    hsub_log2: i32,
    vsub_log2: i32,
    max_sum: i64,
    background: Option<AVFrame>,
    configured: bool,
}

impl BackgroundKeyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 0.08,
            similarity: 0.1,
            blend: 0.0,
            max: 0,
            hsub_log2: 0,
            vsub_log2: 0,
            max_sum: 0,
            background: None,
            configured: false,
        });
        walk_opts(args, &["threshold", "similarity", "blend"], |k, v| {
            match k {
                "threshold" => s.threshold = parse_float_opt(v, 0.0, 1.0)?,
                "similarity" => s.similarity = parse_float_opt(v, 0.0, 1.0)?,
                "blend" => s.blend = parse_float_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, BACKGROUNDKEY_FORMATS8) || !is_8bit(&desc) {
            return Err(EINVAL);
        }
        self.hsub_log2 = desc.log2_chroma_w;
        self.vsub_log2 = desc.log2_chroma_h;
        self.max = (1 << desc.comp[0].depth) - 1;
        self.max_sum = i64::from(in_link.w) * i64::from(in_link.h) * i64::from(self.max);
        self.max_sum += 2
            * i64::from(in_link.w >> self.hsub_log2)
            * i64::from(in_link.h >> self.vsub_log2)
            * i64::from(self.max);
        self.background = None;
        self.configured = true;
        Ok(())
    }

    /// The retained background frame (first frame / scene-change updates).
    #[must_use]
    pub fn background(&self) -> Option<&AVFrame> {
        self.background.as_ref()
    }

    /// `do_backgroundkey_slice`, single job.
    fn do_slice(&self, frame: &mut AVFrame) -> i64 {
        let min_diff = ((255 + 255 + 255) as f32 * self.similarity) as i32;
        let blend = self.blend;
        let hsub = self.hsub_log2;
        let vsub = self.vsub_log2;
        let mut sum = 0i64;
        let w = frame.width;
        let h = frame.height;
        let bg = self.background.as_ref().expect("background");
        let yls = frame.linesize[0].max(0) as usize;
        let uls = frame.linesize[1].max(0) as usize;
        let vls = frame.linesize[2].max(0) as usize;
        let als = frame.linesize[3].max(0) as usize;
        let byls = bg.linesize[0].max(0) as usize;
        let buls = bg.linesize[1].max(0) as usize;
        let bvls = bg.linesize[2].max(0) as usize;
        let src_y = frame.plane(0).to_vec();
        let src_u = frame.plane(1).to_vec();
        let src_v = frame.plane(2).to_vec();
        let bsrc_y = bg.plane(0).to_vec();
        let bsrc_u = bg.plane(1).to_vec();
        let bsrc_v = bg.plane(2).to_vec();
        let dst_plane = frame.plane_mut(3);
        for y in 0..h.max(0) as usize {
            let yy = y >> vsub;
            for x in 0..w.max(0) as usize {
                let xx = x >> hsub;
                let diff = (i32::from(src_y[y * yls + x]) - i32::from(bsrc_y[y * byls + x])).abs()
                    + (i32::from(src_u[yy * uls + xx]) - i32::from(bsrc_u[yy * buls + xx])).abs()
                    + (i32::from(src_v[yy * vls + xx]) - i32::from(bsrc_v[yy * bvls + xx])).abs();
                sum += i64::from(diff);
                let a = if blend > 0.0 {
                    (255.0 - av_clipf((min_diff - diff) as f32 / blend, 0.0, 255.0)) as i32
                } else if diff > min_diff {
                    255
                } else {
                    0
                };
                dst_plane[y * als + x] = a as u8;
            }
        }
        sum
    }
}

impl FilterInstance for BackgroundKeyFilter {
    fn name(&self) -> &str {
        "backgroundkey"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// `filter_frame`.
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.background.is_none() {
            let mut bg = alloc_video_frame(frame.format, frame.width, frame.height)?;
            if rustmpeg_util::av_frame_copy(&mut bg, &frame) < 0 {
                return Err(ENOMEM);
            }
            self.background = Some(bg);
        }
        frame.make_writable();
        let sum = self.do_slice(&mut frame);
        // C: s->max_sum * s->threshold < sum (float multiplication, then a
        // float comparison against the int64 sum).
        if (self.max_sum as f32) * self.threshold < sum as f32 {
            let mut bg = self.background.take().expect("background");
            if rustmpeg_util::av_frame_copy(&mut bg, &frame) < 0 {
                return Err(ENOMEM);
            }
            self.background = Some(bg);
        }
        Ok(frame)
    }
}

impl StreamFilter for BackgroundKeyFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================== setparams

/// `MODE_*` of `vf_setparams.c`.
pub const MODE_AUTO: i32 = -1;
pub const MODE_BFF: i32 = 0;
pub const MODE_TFF: i32 = 1;
pub const MODE_PROG: i32 = 2;

/// Which of the three filters defined in `vf_setparams.c` this is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SetParamsKind {
    SetParams,
    SetRange,
    SetField,
}

/// `vf_setparams.c` - `setparams`, `setrange` and `setfield` (metadata only).
pub struct SetParamsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: SetParamsKind,
    /// `field_mode` (`setparams`) / `mode` (`setfield`).
    pub field_mode: i32,
    /// `range`.
    pub color_range: i32,
    /// `color_primaries`.
    pub color_primaries: i32,
    /// `color_trc`.
    pub color_trc: i32,
    /// `colorspace`.
    pub colorspace: i32,
    /// `chroma_location`.
    pub chroma_location: i32,
    /// `alpha_mode`.
    pub alpha_mode: i32,
}

const RANGE_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("unspecified", 0),
    ("unknown", 0),
    ("limited", 1),
    ("tv", 1),
    ("mpeg", 1),
    ("full", 2),
    ("pc", 2),
    ("jpeg", 2),
];

const FIELD_NAMES: &[(&str, i64)] = &[("auto", -1), ("bff", 0), ("tff", 1), ("prog", 2)];

const PRIMARIES_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
    ("jedec-p22", 22),
    ("ebu3213", 22),
    ("vgamut", 256),
];

const TRC_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("bt709", 1),
    ("unknown", 2),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("log100", 9),
    ("log316", 10),
    ("iec61966-2-4", 11),
    ("bt1361e", 12),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
    ("smpte2084", 16),
    ("smpte428", 17),
    ("arib-std-b67", 18),
    ("vlog", 256),
];

const SPACE_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("gbr", 0),
    ("bt709", 1),
    ("unknown", 2),
    ("fcc", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("ycgco", 8),
    ("ycgco-re", 16),
    ("ycgco-ro", 17),
    ("bt2020nc", 9),
    ("bt2020c", 10),
    ("smpte2085", 11),
    ("chroma-derived-nc", 12),
    ("chroma-derived-c", 13),
    ("ictcp", 14),
    ("ipt-c2", 15),
];

const CHROMA_LOC_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("unspecified", 0),
    ("unknown", 0),
    ("left", 1),
    ("center", 2),
    ("topleft", 3),
    ("top", 4),
    ("bottomleft", 5),
    ("bottom", 6),
];

const ALPHA_MODE_NAMES: &[(&str, i64)] = &[
    ("auto", -1),
    ("unspecified", 0),
    ("unknown", 0),
    ("premultiplied", 1),
    ("straight", 2),
];

impl SetParamsFilter {
    /// `setparams`.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind: SetParamsKind::SetParams,
            field_mode: MODE_AUTO,
            color_range: -1,
            color_primaries: -1,
            color_trc: -1,
            colorspace: -1,
            chroma_location: -1,
            alpha_mode: -1,
        });
        walk_opts(
            args,
            &[
                "field_mode",
                "range",
                "color_primaries",
                "color_trc",
                "colorspace",
                "chroma_location",
                "alpha_mode",
            ],
            |k, v| s.set_opt(k, v),
        )?;
        Ok(s)
    }

    /// `setrange`.
    pub fn parse_range(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind: SetParamsKind::SetRange,
            field_mode: MODE_AUTO,
            color_range: -1,
            color_primaries: -1,
            color_trc: -1,
            colorspace: -1,
            chroma_location: -1,
            alpha_mode: -1,
        });
        walk_opts(args, &["range"], |k, v| s.set_opt(k, v))?;
        Ok(s)
    }

    /// `setfield`.
    pub fn parse_field(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind: SetParamsKind::SetField,
            field_mode: MODE_AUTO,
            color_range: -1,
            color_primaries: -1,
            color_trc: -1,
            colorspace: -1,
            chroma_location: -1,
            alpha_mode: -1,
        });
        walk_opts(args, &["mode"], |k, v| s.set_opt(k, v))?;
        Ok(s)
    }

    fn set_opt(&mut self, k: &str, v: &str) -> Result<(), i32> {
        match (self.kind, k) {
            (SetParamsKind::SetParams, "field_mode") => {
                self.field_mode = parse_int_named(v, FIELD_NAMES, -1.0, 2.0)? as i32;
            }
            (SetParamsKind::SetField, "mode") => {
                self.field_mode = parse_int_named(v, FIELD_NAMES, -1.0, 2.0)? as i32;
            }
            (_, "range") => {
                self.color_range = parse_int_named(v, RANGE_NAMES, -1.0, 2.0)? as i32;
            }
            (SetParamsKind::SetParams, "color_primaries") => {
                self.color_primaries = parse_int_named(v, PRIMARIES_NAMES, -1.0, 256.0)? as i32;
            }
            (SetParamsKind::SetParams, "color_trc") => {
                self.color_trc = parse_int_named(v, TRC_NAMES, -1.0, 256.0)? as i32;
            }
            (SetParamsKind::SetParams, "colorspace") => {
                self.colorspace = parse_int_named(v, SPACE_NAMES, -1.0, 17.0)? as i32;
            }
            (SetParamsKind::SetParams, "chroma_location") => {
                self.chroma_location = parse_int_named(v, CHROMA_LOC_NAMES, -1.0, 6.0)? as i32;
            }
            (SetParamsKind::SetParams, "alpha_mode") => {
                self.alpha_mode = parse_int_named(v, ALPHA_MODE_NAMES, -1.0, 2.0)? as i32;
            }
            _ => return Err(EINVAL),
        }
        Ok(())
    }

    /// Which filter this instance mirrors.
    #[must_use]
    pub fn kind(&self) -> SetParamsKind {
        self.kind
    }
}

impl FilterInstance for SetParamsFilter {
    fn name(&self) -> &str {
        match self.kind {
            SetParamsKind::SetParams => "setparams",
            SetParamsKind::SetRange => "setrange",
            SetParamsKind::SetField => "setfield",
        }
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `filter_frame`: update the frame fields and forward it untouched.
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if self.field_mode == MODE_PROG {
            frame.flags &= !frame_flag::INTERLACED;
        } else if self.field_mode != MODE_AUTO {
            frame.flags |= frame_flag::INTERLACED;
            if self.field_mode != 0 {
                frame.flags |= frame_flag::TOP_FIELD_FIRST;
            } else {
                frame.flags &= !frame_flag::TOP_FIELD_FIRST;
            }
        }
        if self.color_range >= 0 {
            frame.color_range = self.color_range;
        }
        if self.color_primaries >= 0 {
            frame.color_primaries = self.color_primaries;
        }
        if self.color_trc >= 0 {
            frame.color_trc = self.color_trc;
        }
        if self.colorspace >= 0 {
            frame.colorspace = self.colorspace;
        }
        if self.chroma_location >= 0 {
            frame.chroma_location = self.chroma_location;
        }
        if self.alpha_mode >= 0 {
            frame.alpha_mode = self.alpha_mode;
        }
        Ok(frame)
    }
}

impl StreamFilter for SetParamsFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ==================================================================== fps

const EOF_ACTION_ROUND: i32 = 0;
const EOF_ACTION_PASS: i32 = 1;

const AV_TIME_BASE: f64 = 1_000_000.0;
const AV_TIME_BASE_Q: AVRational = AVRational {
    num: 1,
    den: 1_000_000,
};

/// `vf_fps.c` - force a constant frame rate (frames are duplicated/dropped,
/// never modified).
pub struct FpsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `fps` (an expression; default "25").
    pub framerate: String,
    /// `start_time` (default DBL_MAX = unset).
    pub start_time: f64,
    /// `round` (0..5, default AV_ROUND_NEAR_INF).
    pub rounding: i32,
    /// `eof_action` (0 = round, 1 = pass).
    pub eof_action: i32,
    /// Input frame rate. [`Link`] carries no frame rate; the caller sets it
    /// (default 25/1) for the `source_fps` expression variable.
    pub source_frame_rate: AVRational,
    /// Output frame rate (`ol->frame_rate`), computed at configure time.
    pub frame_rate: AVRational,
    in_pts_off: i64,
    out_pts_off: i64,
    status: i32,
    status_pts: i64,
    last_in_pts: i64,
    last_in_duration: i64,
    last_frame_trimmed: bool,
    frames: [Option<AVFrame>; 2],
    frames_count: usize,
    next_pts: i64,
    cur_frame_out: i32,
    /// Statistics (`frames_in`/`frames_out`/`dup`/`drop`).
    pub frames_in: i32,
    pub frames_out: i32,
    pub dup: i32,
    pub drop: i32,
    time_base_in: AVRational,
    time_base_out: AVRational,
    configured: bool,
    /// Debug messages the C would av_log at AV_LOG_DEBUG/VERBOSE.
    pub log: Vec<String>,
}

impl FpsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            framerate: "25".to_string(),
            start_time: f64::MAX,
            rounding: AvRounding::NearInf.as_i32(),
            eof_action: EOF_ACTION_ROUND,
            source_frame_rate: AVRational::new(25, 1),
            frame_rate: AVRational::new(0, 1),
            in_pts_off: 0,
            out_pts_off: 0,
            status: 0,
            status_pts: AV_NOPTS_VALUE,
            last_in_pts: AV_NOPTS_VALUE,
            last_in_duration: 1,
            last_frame_trimmed: false,
            frames: [None, None],
            frames_count: 0,
            next_pts: AV_NOPTS_VALUE,
            cur_frame_out: 0,
            frames_in: 0,
            frames_out: 0,
            dup: 0,
            drop: 0,
            time_base_in: AVRational::new(0, 1),
            time_base_out: AVRational::new(0, 1),
            configured: false,
            log: Vec::new(),
        });
        walk_opts(
            args,
            &["fps", "start_time", "round", "eof_action"],
            |k, v| {
                match k {
                    "fps" => s.framerate = strip_quotes(v),
                    "start_time" => s.start_time = parse_double_opt(v, -f64::MAX, f64::MAX)?,
                    "round" => {
                        s.rounding = parse_int_named(
                            v,
                            &[("zero", 0), ("inf", 1), ("down", 2), ("up", 3), ("near", 5)],
                            0.0,
                            5.0,
                        )? as i32;
                    }
                    "eof_action" => {
                        s.eof_action =
                            parse_int_named(v, &[("round", 0), ("pass", 1)], 0.0, 1.0)? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_props`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        if av_pix_fmt_desc_get(in_link.format).is_none() {
            return Err(EINVAL);
        }
        self.time_base_in = in_link.time_base;
        let ntsc_fps = 30000.0 / 1001.0;
        let pal_fps = 25.0;
        let film_fps = 24.0;
        let ntsc_film_fps = 24000.0 / 1001.0;
        let var_names = ["source_fps", "ntsc", "pal", "film", "ntsc_film"];
        let values = [
            self.source_frame_rate.q2d(),
            ntsc_fps,
            pal_fps,
            film_fps,
            ntsc_film_fps,
        ];
        let mut expr = av_expr_parse(&self.framerate, &var_names, &[], &[], &[], &[])?;
        let res = av_expr_eval(&mut expr, &values, &mut ());
        // av_expr_parse_and_eval maps a NaN result to AVERROR(EINVAL).
        if res.is_nan() {
            return Err(EINVAL);
        }
        self.frame_rate = av_d2q(res, i32::MAX);
        self.time_base_out = AVRational::new(self.frame_rate.den, self.frame_rate.num);

        if self.start_time != f64::MAX && self.start_time != AV_NOPTS_VALUE as f64 {
            let first_pts = self.start_time * AV_TIME_BASE;
            if first_pts < i64::MIN as f64 || first_pts > i64::MAX as f64 {
                return Err(EINVAL);
            }
            self.in_pts_off = rescale_q_rnd_pm(
                first_pts as i64,
                AV_TIME_BASE_Q,
                self.time_base_in,
                self.rounding | AvRounding::PASS_MINMAX,
            );
            self.out_pts_off = rescale_q_rnd_pm(
                first_pts as i64,
                AV_TIME_BASE_Q,
                self.time_base_out,
                self.rounding | AvRounding::PASS_MINMAX,
            );
            self.next_pts = self.out_pts_off;
            self.log.push(format!(
                "Set first pts to (in:{} out:{}) from start time {:.6}",
                self.in_pts_off, self.out_pts_off, self.start_time
            ));
        }
        self.log.push(format!(
            "fps={}/{}",
            self.frame_rate.num, self.frame_rate.den
        ));
        self.configured = true;
        Ok(())
    }

    /// `shift_frame`: pop the oldest buffered frame.
    fn shift_frame(&mut self) -> Option<AVFrame> {
        let frame = self.frames[0].take();
        self.frames[0] = self.frames[1].take();
        self.frames_count -= 1;
        self.frames_out += self.cur_frame_out;
        if self.cur_frame_out > 1 {
            if let Some(f) = &frame {
                self.log.push(format!(
                    "Duplicated frame with pts {} {} times",
                    f.pts,
                    self.cur_frame_out - 1
                ));
            }
            self.dup += self.cur_frame_out - 1;
        } else if self.cur_frame_out == 0 {
            if let Some(f) = &frame {
                self.log.push(format!("Dropping frame with pts {}", f.pts));
            }
            self.drop += 1;
        }
        self.cur_frame_out = 0;
        frame
    }

    /// `read_frame`: store one input frame with its pts converted.
    fn read_frame(&mut self, mut frame: AVFrame) {
        let in_pts = frame.pts;
        self.last_in_pts = in_pts;
        // The source's end-of-stream timestamp is the end of the last frame.
        self.last_in_duration = if frame.duration > 0 {
            frame.duration
        } else {
            1
        };
        frame.pts = self.out_pts_off
            + rescale_q_rnd_pm(
                in_pts.wrapping_sub(self.in_pts_off),
                self.time_base_in,
                self.time_base_out,
                self.rounding | AvRounding::PASS_MINMAX,
            );
        self.log.push(format!(
            "Read frame with in pts {}, out pts {}",
            in_pts, frame.pts
        ));
        self.frames[self.frames_count] = Some(frame);
        self.frames_count += 1;
        self.frames_in += 1;
    }

    /// `write_frame`: returns (frame to output, whether another step is
    /// possible).
    #[allow(clippy::if_not_else)]
    fn write_frame(&mut self) -> (Option<AVFrame>, bool) {
        if self.next_pts == AV_NOPTS_VALUE {
            let first = self.frames[0].as_ref().expect("frame");
            if first.pts != AV_NOPTS_VALUE {
                self.next_pts = first.pts;
                self.log.push(format!("Set first pts to {}", self.next_pts));
            } else {
                self.log
                    .push("Discarding initial frame(s) with no timestamp.".to_string());
                let _ = self.shift_frame();
                return (None, true);
            }
        }
        let eof_before_or_at_next = self.status != 0 && self.status_pts <= self.next_pts;
        let first_output_due = self.frames_out == 0
            && self.cur_frame_out == 0
            && !self.last_frame_trimmed
            && self.frames[0]
                .as_ref()
                .is_some_and(|f| f.pts == self.next_pts)
            && self.status_pts == self.next_pts;

        if (self.frames_count == 2 && self.frames[1].as_ref().expect("frame").pts <= self.next_pts)
            || (eof_before_or_at_next && !first_output_due)
        {
            let _ = self.shift_frame();
            (None, true)
        } else {
            let mut frame = av_frame_clone(self.frames[0].as_ref().expect("frame")).expect("clone");
            frame.pts = self.next_pts;
            self.next_pts += 1;
            frame.duration = 1;
            self.log.push(format!(
                "Writing frame with pts {} to pts {}",
                self.frames[0].as_ref().expect("frame").pts,
                frame.pts
            ));
            self.cur_frame_out += 1;
            (Some(frame), true)
        }
    }

    /// Run `write_frame` as long as the C state machine could.
    fn drain(&mut self, out: &mut Vec<AVFrame>) {
        while self.frames_count == 2 || (self.status != 0 && self.frames_count == 1) {
            let (frame, again) = self.write_frame();
            if let Some(f) = frame {
                out.push(f);
            }
            if !again {
                break;
            }
        }
    }
}

impl FilterInstance for FpsFilter {
    fn name(&self) -> &str {
        "fps"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// Not a 1:1 filter (frames are duplicated/dropped); the graph path
    /// returns the first output of a push, use [`StreamFilter`] for all.
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_frame(link, frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for FpsFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.status != 0 {
            return Ok(Vec::new());
        }
        self.read_frame(frame);
        let mut out = Vec::new();
        self.drain(&mut out);
        Ok(out)
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if !self.configured || self.status != 0 {
            return Ok(Vec::new());
        }
        self.status = -541_478_725; // AVERROR_EOF
        let status_pts_in = if self.last_in_pts == AV_NOPTS_VALUE {
            AV_NOPTS_VALUE
        } else {
            self.last_in_pts.wrapping_add(self.last_in_duration)
        };
        let eof_rounding = if self.eof_action == EOF_ACTION_PASS {
            AvRounding::Up.as_i32()
        } else {
            self.rounding
        };
        self.last_frame_trimmed = self.start_time != f64::MAX
            && self.start_time != AV_NOPTS_VALUE as f64
            && self.last_in_pts < self.in_pts_off
            && status_pts_in <= self.in_pts_off;
        self.status_pts = rescale_q_rnd_pm(
            status_pts_in,
            self.time_base_in,
            self.time_base_out,
            eof_rounding | AvRounding::PASS_MINMAX,
        );
        self.log.push(format!("EOF is at pts {}", self.status_pts));
        let mut out = Vec::new();
        self.drain(&mut out);
        Ok(out)
    }
}

// =============================================================== decimate

/// 8-bit members of `vf_decimate.c`'s `pix_fmts`.
pub const DECIMATE_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuva420p", "yuva422p", "yuva444p", "yuv440p", "yuv411p",
    "yuv410p", "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p", "gray",
];

const INPUT_MAIN: usize = 0;
const INPUT_CLEANSRC: usize = 1;

#[derive(Default)]
struct QItem {
    frame: Option<AVFrame>,
    maxbdiff: i64,
    totdiff: i64,
}

/// `vf_decimate.c` - drop one frame per cycle based on inter-frame metrics.
pub struct DecimateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `cycle` (2..25, default 5).
    pub cycle: i32,
    /// `dupthresh` (0..100, default 1.1).
    pub dupthresh_flt: f64,
    /// `scthresh` (0..100, default 15.0).
    pub scthresh_flt: f64,
    /// `blockx` (4..512, default 32).
    pub blockx: i32,
    /// `blocky` (4..512, default 32).
    pub blocky: i32,
    /// `ppsrc` (default 0): use a second clean source input.
    pub ppsrc: bool,
    /// `chroma` (default 1).
    pub chroma: bool,
    /// `mixed` (default 0).
    pub mixed: bool,
    /// Input frame rate. [`Link`] carries no frame rate; the caller sets it
    /// (default 25/1).
    pub frame_rate: AVRational,
    queue: Vec<QItem>,
    fid: usize,
    last: Option<AVFrame>,
    clean_src: Vec<Option<AVFrame>>,
    got_frame: [bool; 2],
    last_pts: i64,
    last_duration: i64,
    start_pts: i64,
    hsub: i32,
    vsub: i32,
    depth: i32,
    nxblocks: i32,
    nyblocks: i32,
    bdiffsize: usize,
    bdiffs: Vec<i64>,
    in_tb: AVRational,
    nondec_tb: AVRational,
    dec_tb: AVRational,
    out_tb: AVRational,
    dupthresh: i64,
    scthresh: i64,
    configured: bool,
    /// Debug messages the C would av_log at AV_LOG_DEBUG/VERBOSE.
    pub log: Vec<String>,
    /// Index (0-based in the cycle) dropped by the last completed cycle, or
    /// -1 when no frame was dropped.
    pub last_drop: i32,
}

impl DecimateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("main", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cycle: 5,
            dupthresh_flt: 1.1,
            scthresh_flt: 15.0,
            blockx: 32,
            blocky: 32,
            ppsrc: false,
            chroma: true,
            mixed: false,
            frame_rate: AVRational::new(25, 1),
            queue: Vec::new(),
            fid: 0,
            last: None,
            clean_src: Vec::new(),
            got_frame: [false; 2],
            last_pts: 0,
            last_duration: 0,
            start_pts: AV_NOPTS_VALUE,
            hsub: 0,
            vsub: 0,
            depth: 0,
            nxblocks: 0,
            nyblocks: 0,
            bdiffsize: 0,
            bdiffs: Vec::new(),
            in_tb: AVRational::new(0, 1),
            nondec_tb: AVRational::new(0, 1),
            dec_tb: AVRational::new(0, 1),
            out_tb: AVRational::new(0, 1),
            dupthresh: 0,
            scthresh: 0,
            configured: false,
            log: Vec::new(),
            last_drop: -1,
        });
        walk_opts(
            args,
            &[
                "cycle",
                "dupthresh",
                "scthresh",
                "blockx",
                "blocky",
                "ppsrc",
                "chroma",
                "mixed",
            ],
            |k, v| {
                match k {
                    "cycle" => s.cycle = parse_int_opt(v, 2.0, 25.0)? as i32,
                    "dupthresh" => s.dupthresh_flt = parse_double_opt(v, 0.0, 100.0)?,
                    "scthresh" => s.scthresh_flt = parse_double_opt(v, 0.0, 100.0)?,
                    "blockx" => s.blockx = parse_int_opt(v, 4.0, 512.0)? as i32,
                    "blocky" => s.blocky = parse_int_opt(v, 4.0, 512.0)? as i32,
                    "ppsrc" => s.ppsrc = parse_bool_opt(v)?,
                    "chroma" => s.chroma = parse_bool_opt(v)?,
                    "mixed" => s.mixed = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // decimate_init: block sizes must be powers of two.
        if (s.blockx & (s.blockx - 1)) != 0 || (s.blocky & (s.blocky - 1)) != 0 {
            return Err(EINVAL);
        }
        Ok(s)
    }

    /// `config_output`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, DECIMATE_FORMATS8) || !is_8bit(&desc) {
            return Err(EINVAL);
        }
        let w = in_link.w;
        let h = in_link.h;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        if self.chroma
            && (((self.blockx / 2) >> self.hsub) == 0 || ((self.blocky / 2) >> self.vsub) == 0)
        {
            return Err(EINVAL);
        }
        self.depth = desc.comp[0].depth;
        let max_value: i32 = (1 << self.depth) - 1;
        self.scthresh = ((i64::from(max_value) * i64::from(w) * i64::from(h)) as f64
            * self.scthresh_flt
            / 100.0) as i64;
        self.dupthresh = ((i64::from(max_value) * i64::from(self.blockx) * i64::from(self.blocky))
            as f64
            * self.dupthresh_flt
            / 100.0) as i64;
        self.nxblocks = (w + self.blockx / 2 - 1) / (self.blockx / 2);
        self.nyblocks = (h + self.blocky / 2 - 1) / (self.blocky / 2);
        self.bdiffsize = (self.nxblocks * self.nyblocks).max(0) as usize;
        self.bdiffs = vec![0i64; self.bdiffsize];
        self.queue = (0..self.cycle.max(0) as usize)
            .map(|_| QItem::default())
            .collect();
        self.in_tb = in_link.time_base;
        let fps = self.frame_rate;
        self.nondec_tb = AVRational::new(fps.den, fps.num);
        self.dec_tb = av_mul_q(self.nondec_tb, AVRational::new(self.cycle, self.cycle - 1));
        if self.ppsrc {
            self.clean_src = vec![None; self.cycle.max(0) as usize];
        }
        if fps.num == 0 || fps.den == 0 {
            return Err(EINVAL);
        }
        if self.mixed {
            self.out_tb = av_gcd_q(self.nondec_tb, self.dec_tb, 500_000, AV_TIME_BASE_Q);
            self.log.push(format!(
                "FPS: {}/{} -> VFR (use {}/{} if CFR required)",
                fps.num, fps.den, self.out_tb.den, self.out_tb.num
            ));
        } else {
            self.out_tb = self.dec_tb;
            let out_rate = AVRational::new(self.out_tb.den, self.out_tb.num);
            self.log.push(format!(
                "FPS: {}/{} -> {}/{}",
                fps.num, fps.den, out_rate.num, out_rate.den
            ));
        }
        self.start_pts = AV_NOPTS_VALUE;
        self.last_duration = 0;
        self.configured = true;
        Ok(())
    }

    /// `calc_diffs` (8-bit template).
    fn calc_diffs(&mut self, qi: usize, f1: &AVFrame, f2: &AVFrame) {
        let mut maxdiff: i64 = -1;
        self.bdiffs.iter_mut().for_each(|v| *v = 0);
        let nb_planes = if self.chroma && !f1.plane(2).is_empty() {
            3
        } else {
            1
        };
        for plane in 0..nb_planes {
            let linesize1 = f1.linesize[plane].max(0) as usize;
            let linesize2 = f2.linesize[plane].max(0) as usize;
            let f1p = f1.plane(plane);
            let f2p = f2.plane(plane);
            let width = if plane != 0 {
                ceil_rshift(f1.width, self.hsub)
            } else {
                f1.width
            };
            let height = if plane != 0 {
                ceil_rshift(f1.height, self.vsub)
            } else {
                f1.height
            };
            let mut hblockx = self.blockx / 2;
            let mut hblocky = self.blocky / 2;
            if plane != 0 {
                hblockx >>= self.hsub;
                hblocky >>= self.vsub;
            }
            if hblockx <= 0 || hblocky <= 0 {
                continue;
            }
            for y in 0..height.max(0) as usize {
                let ydest = y / hblocky as usize;
                let mut xdest = 0usize;
                let mut x = 0usize;
                while x < width.max(0) as usize {
                    let mut acc: i64 = 0;
                    let m = (width.max(0) as usize).min(x + hblockx as usize);
                    for xl in x..m {
                        let a = i32::from(f1p[y * linesize1 + xl]);
                        let b = i32::from(f2p[y * linesize2 + xl]);
                        acc += i64::from((a - b).abs());
                    }
                    let idx = ydest * self.nxblocks.max(0) as usize + xdest;
                    if idx < self.bdiffs.len() {
                        self.bdiffs[idx] += acc;
                    }
                    xdest += 1;
                    x += hblockx as usize;
                }
            }
        }
        for i in 0..self.nyblocks.max(0) as usize {
            for j in 0..(self.nxblocks.max(0) as usize) {
                if i + 1 >= self.nyblocks.max(0) as usize || j + 1 >= self.nxblocks.max(0) as usize
                {
                    continue;
                }
                let nx = self.nxblocks.max(0) as usize;
                let tmp = self.bdiffs[i * nx + j]
                    + self.bdiffs[i * nx + j + 1]
                    + self.bdiffs[(i + 1) * nx + j]
                    + self.bdiffs[(i + 1) * nx + j + 1];
                if tmp > maxdiff {
                    maxdiff = tmp;
                }
            }
        }
        let totdiff: i64 = self.bdiffs.iter().copied().fold(0i64, i64::wrapping_add);
        self.queue[qi].totdiff = totdiff;
        self.queue[qi].maxbdiff = maxdiff;
    }

    /// `filter_frame`'s output stage: push every queued frame except `drop`.
    fn push_cycle(&mut self, drop: i32) -> Vec<AVFrame> {
        let mut out = Vec::new();
        for i in 0..self.cycle.max(0) as usize {
            if self.queue[i].frame.is_none() {
                break;
            }
            if i == drop as usize {
                if self.ppsrc {
                    self.clean_src[i] = None;
                }
                self.queue[i].frame = None;
            } else {
                let mut frame = self.queue[i].frame.take().expect("frame");
                if frame.pts != AV_NOPTS_VALUE && self.start_pts == AV_NOPTS_VALUE {
                    self.start_pts =
                        rustmpeg_util::av_rescale_q(frame.pts, self.in_tb, self.out_tb);
                }
                if self.ppsrc {
                    match self.clean_src[i].take() {
                        Some(clean) => frame = clean,
                        None => continue,
                    }
                }
                frame.pts = if self.last_duration != 0 {
                    self.last_pts + self.last_duration
                } else if self.start_pts == AV_NOPTS_VALUE {
                    0
                } else {
                    self.start_pts
                };
                frame.duration = if self.mixed {
                    let tb = if drop < 0 {
                        self.nondec_tb
                    } else {
                        self.dec_tb
                    };
                    av_div_q(tb, self.out_tb).num as i64
                } else {
                    1
                };
                self.last_duration = frame.duration;
                self.last_pts = frame.pts;
                out.push(frame);
            }
        }
        out
    }

    fn log_cycle(&mut self, scpos: i32, duppos: i32, lowest: i32, drop: i32) {
        self.log.push(format!("1/{} frame drop:", self.cycle));
        for i in 0..self.cycle.max(0) as usize {
            if self.queue[i].frame.is_none() {
                break;
            }
            self.log.push(format!(
                "  #{}: totdiff={:08x} maxbdiff={:08x}{}{}{}{}",
                i + 1,
                self.queue[i].totdiff,
                self.queue[i].maxbdiff,
                if i == scpos as usize { " sc" } else { "" },
                if i == duppos as usize { " dup" } else { "" },
                if i == lowest as usize { " lowest" } else { "" },
                if i == drop as usize { " [DROP]" } else { "" },
            ));
        }
    }

    /// Shared `filter_frame` body once both required frames are queued.
    fn maybe_process(&mut self) -> Vec<AVFrame> {
        if !self.got_frame[INPUT_MAIN] || (self.ppsrc && !self.got_frame[INPUT_CLEANSRC]) {
            return Vec::new();
        }
        self.got_frame = [false, false];
        let fid = self.fid;
        let in_frame = self.queue[fid].frame.as_ref().map(AVFrame::clone_ref);
        if let Some(in_frame) = in_frame {
            let prv = if fid > 0 {
                self.queue[fid - 1].frame.as_ref().map(AVFrame::clone_ref)
            } else {
                self.last.as_ref().map(AVFrame::clone_ref)
            };
            match prv {
                None => {
                    self.queue[fid].maxbdiff = i64::MAX;
                    self.queue[fid].totdiff = i64::MAX;
                }
                Some(prv) => self.calc_diffs(fid, &prv, &in_frame),
            }
            self.fid += 1;
            if self.fid != self.cycle.max(0) as usize {
                return Vec::new();
            }
            self.last = Some(in_frame);
            self.fid = 0;

            let mut scpos: i32 = -1;
            let mut duppos: i32 = -1;
            let mut lowest: i32 = 0;
            for i in 0..self.cycle.max(0) as usize {
                if self.queue[i].totdiff > self.scthresh {
                    scpos = i as i32;
                }
                if self.queue[i].maxbdiff < self.queue[lowest as usize].maxbdiff {
                    lowest = i as i32;
                }
            }
            if self.queue[lowest as usize].maxbdiff < self.dupthresh {
                duppos = lowest;
            }
            let drop = if self.mixed && duppos < 0 {
                -1
            } else if scpos >= 0 && duppos < 0 {
                scpos
            } else {
                lowest
            };
            self.last_drop = drop;
            self.log_cycle(scpos, duppos, lowest, drop);
            return self.push_cycle(drop);
        }
        Vec::new()
    }
}

impl FilterInstance for DecimateFilter {
    fn name(&self) -> &str {
        "decimate"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.configure_output(in_link)
    }

    /// Not a 1:1 filter: a completed cycle emits `cycle - 1` frames, of
    /// which the graph path keeps only the first (use [`StreamFilter`]).
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_frame(link, frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for DecimateFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.queue[self.fid].frame = Some(frame);
        self.got_frame[INPUT_MAIN] = true;
        Ok(self.maybe_process())
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Ok(Vec::new());
        }
        // The C EOF path calls filter_frame(NULL): no metrics, debug dump
        // with the defaults (lowest = 0, no sc/dup/drop markers), then every
        // remaining queued frame is forwarded.
        self.queue[self.fid].frame = None;
        if self.ppsrc {
            self.clean_src[self.fid] = None;
        }
        self.log_cycle(-1, -1, 0, i32::MIN);
        Ok(self.push_cycle(i32::MIN))
    }
}

impl DecimateFilter {
    /// Feed a frame on the `clean_src` input (only when `ppsrc=1`).
    pub fn push_clean_src_frame(&mut self, frame: AVFrame) -> Vec<AVFrame> {
        if !self.ppsrc {
            return Vec::new();
        }
        self.clean_src[self.fid] = Some(frame);
        self.got_frame[INPUT_CLEANSRC] = true;
        self.maybe_process()
    }
}
