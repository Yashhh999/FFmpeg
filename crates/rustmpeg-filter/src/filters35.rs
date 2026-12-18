//! Filter batch 35: owdenoise, showpalette, tmidequalizer, colordetect and
//! addroi (wave-91).
//!
//! Clean-room ports of `libavfilter/vf_owdenoise.c`,
//! `libavfilter/vf_showpalette.c`, `libavfilter/vf_tmidequalizer.c`,
//! `libavfilter/vf_colordetect.c` (with the scalar helpers of
//! `libavfilter/vf_colordetectdsp.h`) and `libavfilter/vf_addroi.c`
//! against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`owdenoise`, `showpalette`,
//! `tmidequalizer`, `colordetect`, `addroi`). All are deterministic,
//! single-input filters with 8-bit paths. None is on the documented reject
//! list and none is already implemented in this crate.
//!
//! `vf_detelecine.c` was evaluated and dropped: its `filter_frame` emits
//! `av_frame_clone()`s of internal buffers that it later overwrites without
//! a writability check, so the ffmpeg 9.1 CLI output for it is
//! nondeterministic across runs (reproduced while building this batch) and
//! no byte-exact oracle is possible.
//!
//! Rejected candidates from the PENDING pool: `vf_waveform.c`,
//! `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`, `vf_find_rect.c`,
//! `vf_tonemap.c`, `vf_ciescope.c`, `vf_datascope.c`, `vf_grayworld.c`,
//! `vf_exposure.c`, `vf_hsvkey.c`, `vf_hqx.c`, `vf_sab.c`, `vf_pp.c`,
//! `vf_palettegen.c`, `vf_paletteuse.c`, `vf_luk.c`, `vf_xfade.c`,
//! `vf_v360.c`, `vf_vaguedenoiser.c`, `vf_stack.c`, `vf_mergeplanes.c`,
//! `vf_framepack.c`, `vf_vif.c`, `vf_xpsnr.c`, `vf_psnr.c`, `vf_corr.c`,
//! `vf_identity.c`, `vf_uspp.c`, `vf_fspp.c`, `vf_pullup.c`,
//! `vf_fieldmatch.c`, `vf_idet.c`, `vf_mestimate.c`, `vf_multiply.c`
//! (documented rejects in the wave brief / earlier batches); two-input
//! filters (`vf_alphamerge.c`, `vf_displace.c`, `vf_convolve.c`,
//! `vf_freezeframes.c`, `vf_limitdiff.c`, `vf_fsync.c`, `vf_feedback.c`,
//! `vf_gainmap.c`, `vf_cover_rect.c`, `vf_varblur.c`); FFT/external-library
//! or GPU filters. `vf_pixdesctest.c`, `vf_readeia608.c`, `vf_qp.c`,
//! `vf_ccrepack.c`, `vf_iccdetect.c`/`vf_iccgen.c`, `vf_bwdif.c`,
//! `vf_nlmeans.c` and friends remain PENDING for later batches.
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `owdenoise`:
//!   - `depth` (int, default 8, range 8..16).
//!   - `luma_strength`/`ls` (double, default 1.0, range 0..1000).
//!   - `chroma_strength`/`cs` (double, default 1.0, range 0..1000).
//!   - Positional (unique-offset order): `depth luma_strength
//!     chroma_strength`.
//! * `showpalette`:
//!   - `s` (int, default 30, range 1..100): pixel box size.
//!   - Positional: `s`.
//! * `tmidequalizer`:
//!   - `radius` (int, default 5, range 1..127).
//!   - `sigma` (float, default 0.5, range 0..1).
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - Positional: `radius sigma planes`.
//! * `colordetect`:
//!   - `mode` (flags, default -1 / all, range 0..UINT_MAX, unit `mode`):
//!     `color_range`=1, `alpha_mode`=2, `all`=-1.
//!   - `threshold` (float, default 0.001, range 0..0.05).
//!   - Positional: `mode threshold`.
//! * `addroi`:
//!   - `x`, `y`, `w`, `h` (string expressions over `iw`/`ih`, default
//!     "0").
//!   - `qoffset` (rational, default -0.1, range -1..1).
//!   - `clear` (bool, default 0, range 0..1).
//!   - Positional: `x y w h qoffset clear`.
//!
//! # Pixel formats
//!
//! * `owdenoise`: the 8-bit members of its `pix_fmts[]` list: `yuv444p
//!   yuv422p yuv420p yuv411p yuv410p yuv440p yuva444p yuva422p yuva420p`.
//! * `showpalette`: input `pal8` only; output `rgb32` (on little-endian
//!   hosts `AV_PIX_FMT_RGB32` is `bgra`, the format used here).
//! * `tmidequalizer`: the 8-bit members of its list: `yuva444p yuv444p
//!   yuv440p yuvj444p yuvj440p yuva422p yuv422p yuva420p yuv420p yuvj422p
//!   yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap gray8`.
//! * `colordetect`: planar formats only, rejecting paletted, hwaccel,
//!   bitstream, float, bayer, XYZ and (little-endian hosts) big-endian
//!   descriptors; the 8-bit subset is ported.
//! * `addroi`: no format list (any video format); the frame payload is
//!   forwarded untouched and only side data is added.
//!
//! # Port notes / limits
//!
//! * Only 8-bit paths are implemented. Skipped template instantiations:
//!   `owdenoise`'s `pixel_depth > 8` branches (16-bit input and output),
//!   `tmidequalizer`'s `compute_histogram16`/`apply_contrast_change16`
//!   (9..16-bit formats), `colordetect`'s 9..16-bit DSP variants
//!   (`ff_detect_range16_c`, `ff_detect_alpha16_*_c`). Formats with a
//!   component depth other than 8 are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting); `colordetect`'s `ff_filter_execute` slices and
//!   `tmidequalizer`'s per-plane work run sequentially in the same order as
//!   the C single-threaded run.
//! * [`Link`] has no color range. [`ColorDetectFilter`] reads the
//!   negotiated color range from its public `color_range` field (default
//!   unspecified), matching `AVFilterLink.color_range`.
//! * `tmidequalizer` is not a 1:1 filter. [`TMidEqualizerFilter`] implements
//!   [`StreamFilter`]: `push_frame` returns every frame the C filter emits
//!   for one input (0..1) and `flush` drains the delayed frames at EOF. The
//!   [`FilterInstance`] path returns the first output of a push (`EAGAIN`
//!   when none).
//! * `tmidequalizer` buffers `2*radius+1` frames (sharing the input
//!   buffers, exactly like the C ring) and outputs them delayed; the oracle
//!   test compares the whole flushed stream.
//! * `colordetect` and `addroi` are metadata-only: the input frame is
//!   forwarded unchanged (apart from side data / detected state).
//!   [`ColorDetectFilter::report`] returns the exact `Detected color
//!   properties:` lines the C logs at EOF; [`AddRoiFilter`] stores the
//!   region side data on the frame with the upstream `AVRegionOfInterest`
//!   byte layout.
//! * `owdenoise` uses the double-precision wavelet coefficients of the C and
//!   stores each level in `float`, so rounding matches the C on x86-64.
//! * `showpalette` changes the frame dimensions (`16*size` square): the
//!   negotiated output geometry is exposed as
//!   [`ShowPaletteFilter::out_w`]/[`ShowPaletteFilter::out_h`] because
//!   [`Link`] has no field for a downstream shape update.
//! * `addroi`'s expression evaluator is this crate's `av_expr_parse`/
//!   `av_expr_eval` (only `iw`/`ih` are bound, as upstream).
//! * `colordetect`'s `mode` is an `AV_OPT_TYPE_FLAGS` value: numeric values
//!   are range-checked as 0..UINT_MAX, named constants (`all` = -1) are
//!   not, exactly like `av_opt_set`.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.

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
    clippy::field_reassign_with_default,
    clippy::excessive_precision,
    clippy::semicolon_if_nothing_returned
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_d2q, av_expr_eval, av_expr_parse, av_frame_clone, av_frame_copy_props,
    av_frame_get_side_data, av_frame_new_side_data_from_buf, av_frame_remove_side_data,
    av_image_fill_linesizes, av_pix_fmt_count_planes, av_pix_fmt_desc_get, AVBuffer, AVExpr,
    AVFrame, AVRational, PixDesc, AVERROR_EOF, AVERROR_INVALIDDATA,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const ENOMEM: i32 = -12;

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

/// `AV_OPT_TYPE_DOUBLE` value parsing.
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

/// `AV_OPT_TYPE_FLAGS` value parsing: named constants joined by '+' or a
/// plain number. Named constants bypass the numeric range check (upstream
/// `av_opt_set` looks them up before parsing a number).
fn parse_flags(s: &str, names: &[(&str, i64)], min: f64, max: f64) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if !t.is_empty() && t.chars().all(|c| c.is_ascii_digit() || c == '-' || c == '+') {
        return parse_int_opt(t, min, max);
    }
    let mut v = 0i64;
    for part in t.split('+') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (_, val) = names.iter().find(|(n, _)| *n == p).ok_or(EINVAL)?;
        v |= *val;
    }
    Ok(v)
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

// ------------------------------------------------------------- helpers

/// `AV_CEIL_RSHIFT` for nonnegative dimensions.
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else if a < 0 {
        -((-a) >> b)
    } else {
        (a + (1 << b) - 1) >> b
    }
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit little-endian membership check (the ported template subset).
fn is_8bit(d: &PixDesc) -> bool {
    d.comp[0].depth == 8 && d.flags & AV_PIX_FMT_FLAG_BE == 0
}

/// Format check shared by the filters: 8 bits, single byte per component.
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if !is_8bit(d) || d.comp[0].shift != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

fn is_alpha_plane(d: &PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

/// Per-plane dimensions (chroma subsampled planes 1/2, alpha full size).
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

/// Number of distinct data planes (`av_pix_fmt_count_planes` for
/// non-paletted formats).
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

/// Copy one plane into a tightly packed buffer (active width only).
fn tight_plane(f: &AVFrame, p: usize, d: &PixDesc) -> Result<Vec<u8>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (_, ph) = plane_dims(d, f.width, f.height, p);
    let linesizes = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    let row = linesizes[p] as usize;
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 { row } else { ls_raw as usize };
    if linesize < row || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    let need = if ph == 0 {
        0
    } else {
        (ph - 1)
            .checked_mul(linesize)
            .and_then(|v| v.checked_add(row))
            .ok_or(AVERROR_INVALIDDATA)?
    };
    if data.len() < need {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut out = Vec::with_capacity(row * ph);
    for y in 0..ph {
        out.extend_from_slice(&data[y * linesize..y * linesize + row]);
    }
    Ok(out)
}

/// Copy every plane of a frame into tightly packed buffers.
fn copy_planes(f: &AVFrame, d: &PixDesc) -> Result<(Vec<Vec<u8>>, Vec<i32>), i32> {
    let linesizes = av_image_fill_linesizes(f.format, f.width).map_err(|_| AVERROR_INVALIDDATA)?;
    let n = plane_count(d);
    let mut planes = Vec::with_capacity(n);
    let mut ls = Vec::with_capacity(n);
    for p in 0..n {
        planes.push(tight_plane(f, p, d)?);
        ls.push(linesizes[p]);
    }
    Ok((planes, ls))
}

/// Build an output frame from tightly packed planes, copying the frame
/// properties of `src` (`av_frame_copy_props`).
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
    for (i, buf) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    let _ = av_frame_copy_props(&mut out, src);
    out
}

/// `avpriv_mirror` (libavutil/internal.h).
fn avpriv_mirror(x: i32, w: i32) -> i32 {
    if w == 0 {
        return 0;
    }
    let mut x = x;
    while (x as u32) > (w as u32) {
        x = -x;
        if x < 0 {
            x += 2 * w;
        }
    }
    x
}

/// `av_clip_uintp2` for 8-bit samples.
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

// ================================================================= owdenoise

/// 8-bit members of `vf_owdenoise.c`'s `pix_fmts[]`.
pub const OWDENOISE_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuva444p", "yuva422p",
    "yuva420p",
];

/// `vf_owdenoise.c`: wavelet denoiser (Overcomplete Wavelet Transform).
pub struct OwDenoiseFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `depth` option (default 8, range 8..16).
    pub depth: i32,
    /// `luma_strength`/`ls` (default 1.0, range 0..1000).
    pub luma_strength: f64,
    /// `chroma_strength`/`cs` (default 1.0, range 0..1000).
    pub chroma_strength: f64,
    hsub: i32,
    vsub: i32,
    pixel_depth: i32,
    linesize: usize,
    /// `plane[level][subband]`, each `linesize * FFALIGN(h, 16)` floats.
    plane: Vec<[Vec<f32>; 4]>,
    /// Scratch space alias of the C's `plane[0] + 1` / `plane[0] + 2`.
    temp: [Vec<f32>; 2],
    configured: bool,
}

const OWD_DITHER: [[u8; 8]; 8] = [
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
];

/// The C coefficient tables, built from `M_SQRT2` at run time.
fn owd_coeffs() -> ([[f64; 5]; 2], [[f64; 5]; 2]) {
    let sqrt2 = std::f64::consts::SQRT_2;
    let coeff = [
        [
            0.6029490182363579 * sqrt2,
            0.2668641184428723 * sqrt2,
            -0.07822326652898785 * sqrt2,
            -0.01686411844287495 * sqrt2,
            0.02674875741080976 * sqrt2,
        ],
        [
            1.115087052456994 / sqrt2,
            -0.5912717631142470 / sqrt2,
            -0.05754352622849957 / sqrt2,
            0.09127176311424948 / sqrt2,
            0.0,
        ],
    ];
    let icoeff = [
        [
            1.115087052456994 / sqrt2,
            0.5912717631142470 / sqrt2,
            -0.05754352622849957 / sqrt2,
            -0.09127176311424948 / sqrt2,
            0.0,
        ],
        [
            0.6029490182363579 * sqrt2,
            -0.2668641184428723 * sqrt2,
            -0.07822326652898785 * sqrt2,
            0.01686411844287495 * sqrt2,
            0.02674875741080976 * sqrt2,
        ],
    ];
    (coeff, icoeff)
}

impl OwDenoiseFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            depth: 8,
            luma_strength: 1.0,
            chroma_strength: 1.0,
            hsub: 0,
            vsub: 0,
            pixel_depth: 0,
            linesize: 0,
            plane: Vec::new(),
            temp: [Vec::new(), Vec::new()],
            configured: false,
        });
        walk_opts(
            args,
            &["depth", "luma_strength", "chroma_strength"],
            |k, v| {
                match k {
                    "depth" => s.depth = parse_int_opt(v, 8.0, 16.0)? as i32,
                    "luma_strength" | "ls" => {
                        s.luma_strength = parse_double_opt(v, 0.0, 1000.0)?
                    }
                    "chroma_strength" | "cs" => {
                        s.chroma_strength = parse_double_opt(v, 0.0, 1000.0)?
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, OWDENOISE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.pixel_depth = d.comp[0].depth;
        self.linesize = ((link.w + 15) & !15) as usize;
        let h = ((link.h + 15) & !15) as usize;
        let n = self.linesize * h;
        self.plane = (0..=self.depth as usize)
            .map(|_| {
                [
                    vec![0.0f32; n],
                    vec![0.0f32; n],
                    vec![0.0f32; n],
                    vec![0.0f32; n],
                ]
            })
            .collect();
        self.temp = [vec![0.0f32; n], vec![0.0f32; n]];
        self.configured = true;
        Ok(())
    }

    /// `decompose()`: one 1-D wavelet decomposition along `linesize`.
    fn decompose(
        dst_l: &mut [f32],
        dst_h: &mut [f32],
        src: &[f32],
        d_off_l: usize,
        d_off_h: usize,
        s_off: usize,
        linesize: usize,
        w: usize,
        coeff: &[[f64; 5]; 2],
    ) {
        for x in 0..w {
            let mut sum_l = f64::from(src[s_off + x * linesize]) * coeff[0][0];
            let mut sum_h = f64::from(src[s_off + x * linesize]) * coeff[1][0];
            for i in 1..=4 {
                let s = f64::from(src[s_off + avpriv_mirror(x as i32 - i as i32, w as i32 - 1) as usize * linesize])
                    + f64::from(src[s_off + avpriv_mirror(x as i32 + i as i32, w as i32 - 1) as usize * linesize]);
                sum_l += coeff[0][i] * s;
                sum_h += coeff[1][i] * s;
            }
            dst_l[d_off_l + x * linesize] = sum_l as f32;
            dst_h[d_off_h + x * linesize] = sum_h as f32;
        }
    }

    /// `compose()`: one 1-D wavelet recomposition along `linesize`.
    fn compose(
        dst: &mut [f32],
        src_l: &[f32],
        src_h: &[f32],
        d_off: usize,
        s_off_l: usize,
        s_off_h: usize,
        linesize: usize,
        w: usize,
        icoeff: &[[f64; 5]; 2],
    ) {
        for x in 0..w {
            let mut sum_l = f64::from(src_l[s_off_l + x * linesize]) * icoeff[0][0];
            let mut sum_h = f64::from(src_h[s_off_h + x * linesize]) * icoeff[1][0];
            for i in 1..=4 {
                let x0 = avpriv_mirror(x as i32 - i as i32, w as i32 - 1) as usize * linesize;
                let x1 = avpriv_mirror(x as i32 + i as i32, w as i32 - 1) as usize * linesize;
                sum_l += icoeff[0][i]
                    * (f64::from(src_l[s_off_l + x0]) + f64::from(src_l[s_off_l + x1]));
                sum_h += icoeff[1][i]
                    * (f64::from(src_h[s_off_h + x0]) + f64::from(src_h[s_off_h + x1]));
            }
            dst[d_off + x * linesize] = ((sum_l + sum_h) * 0.5) as f32;
        }
    }

    /// `decompose2D()`.
    fn decompose_2d(
        dst_l: &mut [f32],
        dst_h: &mut [f32],
        src: &[f32],
        xlinesize: usize,
        ylinesize: usize,
        step: usize,
        w: usize,
        h: usize,
        coeff: &[[f64; 5]; 2],
    ) {
        for y in 0..h {
            for x in 0..step {
                let off = y * ylinesize + x * xlinesize;
                Self::decompose(
                    dst_l,
                    dst_h,
                    src,
                    off,
                    off,
                    off,
                    step * xlinesize,
                    (w - x + step - 1) / step,
                    coeff,
                );
            }
        }
    }

    /// `compose2D()`.
    fn compose_2d(
        dst: &mut [f32],
        src_l: &[f32],
        src_h: &[f32],
        xlinesize: usize,
        ylinesize: usize,
        step: usize,
        w: usize,
        h: usize,
        icoeff: &[[f64; 5]; 2],
    ) {
        for y in 0..h {
            for x in 0..step {
                let off = y * ylinesize + x * xlinesize;
                Self::compose(
                    dst,
                    src_l,
                    src_h,
                    off,
                    off,
                    off,
                    step * xlinesize,
                    (w - x + step - 1) / step,
                    icoeff,
                );
            }
        }
    }

    /// `decompose2D2()` at level `i`.
    fn decompose_2d2(&mut self, i: usize, step: usize, w: usize, h: usize, coeff: &[[f64; 5]; 2]) {
        let linesize = self.linesize;
        let (plane, temp) = (&mut self.plane, &mut self.temp);
        let (low, high) = plane.split_at_mut(i + 1);
        let src = &low[i][0];
        let [ref mut d0, ref mut d1, ref mut d2, ref mut d3] = high[0];
        let [ref mut t0, ref mut t1] = *temp;
        Self::decompose_2d(t0, t1, src, 1, linesize, step, w, h, coeff);
        Self::decompose_2d(d0, d1, t0, linesize, 1, step, h, w, coeff);
        Self::decompose_2d(d2, d3, t1, linesize, 1, step, h, w, coeff);
    }

    /// `compose2D2()` at level `i`.
    fn compose_2d2(&mut self, i: usize, step: usize, w: usize, h: usize, icoeff: &[[f64; 5]; 2]) {
        let linesize = self.linesize;
        let (plane, temp) = (&mut self.plane, &mut self.temp);
        let (low, high) = plane.split_at_mut(i + 1);
        let dst = &mut low[i][0];
        let src = &high[0];
        let [ref s0, ref s1, ref s2, ref s3] = *src;
        let [ref mut t0, ref mut t1] = *temp;
        Self::compose_2d(t0, s0, s1, linesize, 1, step, h, w, icoeff);
        Self::compose_2d(t1, s2, s3, linesize, 1, step, h, w, icoeff);
        Self::compose_2d(dst, t0, t1, 1, linesize, step, w, h, icoeff);
    }

    /// `filter()` for one 8-bit plane.
    fn filter_plane(
        &mut self,
        dst: &mut [u8],
        dst_linesize: usize,
        src: &[u8],
        src_linesize: usize,
        width: usize,
        height: usize,
        strength: f64,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let (coeff, icoeff) = owd_coeffs();
        let mut depth = self.depth;
        while (1usize << depth) > width || (1usize << depth) > height {
            depth -= 1;
        }
        let linesize = self.linesize;

        {
            let base = &mut self.plane[0][0];
            for y in 0..height {
                for x in 0..width {
                    base[y * linesize + x] = f32::from(src[y * src_linesize + x]);
                }
            }
        }

        for i in 0..depth as usize {
            self.decompose_2d2(i, 1 << i, width, height, &coeff);
        }

        for i in 0..depth as usize {
            for j in 1..4 {
                let band = &mut self.plane[i + 1][j];
                for y in 0..height {
                    for x in 0..width {
                        let mut v = f64::from(band[y * linesize + x]);
                        if v > strength {
                            v -= strength;
                        } else if v < -strength {
                            v += strength;
                        } else {
                            v = 0.0;
                        }
                        band[y * linesize + x] = v as f32;
                    }
                }
            }
        }

        for i in (0..depth as usize).rev() {
            self.compose_2d2(i, 1 << i, width, height, &icoeff);
        }

        let base = &self.plane[0][0];
        for y in 0..height {
            for x in 0..width {
                let mut i = (f64::from(base[y * linesize + x])
                    + f64::from(OWD_DITHER[x & 7][y & 7]) * (1.0 / 64.0)
                    + 1.0 / 128.0) as i32;
                if (i as u32) > 255 {
                    i = !(i >> 31);
                }
                dst[y * dst_linesize + x] = i as u8;
            }
        }
    }
}

impl FilterInstance for OwDenoiseFilter {
    fn name(&self) -> &str {
        "owdenoise"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !self.configured {
            let mut link = Link::new(MEDIA_VIDEO);
            link.format = frame.format;
            link.w = frame.width;
            link.h = frame.height;
            self.configure_link(&link)?;
        }
        if !named_in(&d, OWDENOISE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        let cw = ceil_rshift(frame.width, self.hsub) as usize;
        let ch = ceil_rshift(frame.height, self.vsub) as usize;
        let w = frame.width as usize;
        let h = frame.height as usize;
        for p in 0..self.plane_passes(&d) {
            let (pw, ph, strength) = match p {
                0 => (w, h, self.luma_strength),
                1 | 2 => (cw, ch, self.chroma_strength),
                _ => continue,
            };
            if strength > 0.0 {
                let src = planes[p].clone();
                let ls_p = ls[p] as usize;
                let dst = &mut planes[p];
                self.filter_plane(dst, ls_p, &src, ls_p, pw, ph, strength);
            }
        }
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
    }
}

impl OwDenoiseFilter {
    /// Planes the C touches (luma, then chroma 1 and 2; alpha is copied by
    /// the non-writable path only).
    fn plane_passes(&self, d: &PixDesc) -> usize {
        plane_count(d).min(3)
    }
}

// ============================================================== showpalette

/// `vf_showpalette.c`: draw the 256-entry palette of a `pal8` frame as a
/// 16x16 grid of `size`x`size` boxes in `rgb32` (native `bgra` on
/// little-endian hosts).
pub struct ShowPaletteFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `s` (default 30, range 1..100): pixel box size.
    pub size: i32,
    /// Output dimensions set by `config_output`: `16 * size`.
    pub out_w: i32,
    pub out_h: i32,
    configured: bool,
}

impl ShowPaletteFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            size: 30,
            out_w: 0,
            out_h: 0,
            configured: false,
        });
        walk_opts(args, &["s"], |k, v| {
            match k {
                "s" => s.size = parse_int_opt(v, 1.0, 100.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        if link.format != AV_PIX_FMT_PAL8 || link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.out_w = 16 * self.size;
        self.out_h = 16 * self.size;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for ShowPaletteFilter {
    fn name(&self) -> &str {
        "showpalette"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        // AV_PIX_FMT_RGB32 on a little-endian host.
        vec![AV_PIX_FMT_BGRA]
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link)
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        if frame.format != AV_PIX_FMT_PAL8 {
            return Err(EINVAL);
        }
        let pal = frame.plane(1);
        if pal.len() < 1024 {
            return Err(EINVAL);
        }
        let size = self.size as usize;
        let ow = self.out_w as usize;
        let oh = self.out_h as usize;
        let mut data = vec![0u8; ow * oh * 4];
        for y in 0..16usize {
            for x in 0..16usize {
                let entry = &pal[(y * 16 + x) * 4..(y * 16 + x) * 4 + 4];
                for j in 0..size {
                    for i in 0..size {
                        let pix = (y * ow + x) * size + j * ow + i;
                        data[pix * 4..pix * 4 + 4].copy_from_slice(entry);
                    }
                }
            }
        }
        let mut out = AVFrame::new();
        out.width = self.out_w;
        out.height = self.out_h;
        out.format = AV_PIX_FMT_BGRA;
        out.linesize[0] = self.out_w * 4;
        out.buf[0] = Some(AVBuffer::from_bytes(&data));
        let _ = av_frame_copy_props(&mut out, &frame);
        Ok(out)
    }
}

// ============================================================ tmidequalizer

/// 8-bit members of `vf_tmidequalizer.c`'s `pix_fmts[]`.
pub const TMIDEQUALIZER_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_tmidequalizer.c`: temporal midway equalisation.
pub struct TMidEqualizerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `radius` (default 5, range 1..127).
    pub radius: i32,
    /// `sigma` (default 0.5, range 0..1).
    pub sigma: f32,
    /// `planes` bitmask (default 0xF, range 0..0xF).
    pub planes: i32,
    plane_width: [usize; 4],
    plane_height: [usize; 4],
    nb_frames: usize,
    depth: i32,
    /// Frames received into the ring so far (`f_frames`).
    pub f_frames: usize,
    /// EOF drain counter (`l_frames`).
    pub l_frames: usize,
    del_frame: usize,
    cur_frame: usize,
    nb_planes: usize,
    histogram_size: usize,
    kernel: Vec<f32>,
    /// `histogram[plane][frame][bin]`.
    histogram: Vec<Vec<Vec<f32>>>,
    /// `change[plane][bin]`.
    change: Vec<Vec<f32>>,
    frames: Vec<Option<AVFrame>>,
    configured: bool,
}

impl TMidEqualizerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            radius: 5,
            sigma: 0.5,
            planes: 0xF,
            plane_width: [0; 4],
            plane_height: [0; 4],
            nb_frames: 0,
            depth: 0,
            f_frames: 0,
            l_frames: 0,
            del_frame: 0,
            cur_frame: 0,
            nb_planes: 0,
            histogram_size: 0,
            kernel: Vec::new(),
            histogram: Vec::new(),
            change: Vec::new(),
            frames: Vec::new(),
            configured: false,
        });
        walk_opts(args, &["radius", "sigma", "planes"], |k, v| {
            match k {
                "radius" => s.radius = parse_int_opt(v, 1.0, 127.0)? as i32,
                "sigma" => s.sigma = parse_float_opt(v, 0.0, 1.0)?,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, TMIDEQUALIZER_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.nb_frames = (self.radius * 2 + 1) as usize;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.plane_height[0] = link.h as usize;
        self.plane_height[3] = link.h as usize;
        self.plane_width[0] = link.w as usize;
        self.plane_width[3] = link.w as usize;
        self.plane_height[1] = ceil_rshift(link.h, vsub) as usize;
        self.plane_height[2] = self.plane_height[1];
        self.plane_width[1] = ceil_rshift(link.w, hsub) as usize;
        self.plane_width[2] = self.plane_width[1];
        self.histogram_size = 1usize << self.depth;
        let sigma = self.radius as f32 * self.sigma;
        self.kernel = vec![0.0f32; 127];
        for n in 0..self.radius as usize {
            let den = f64::from(sigma * sigma);
            let arg = (-0.5 * ((n + 1) * (n + 1)) as f64 / den) as f32;
            self.kernel[n] = arg.exp();
        }
        self.histogram = (0..self.nb_planes)
            .map(|_| {
                (0..self.nb_frames)
                    .map(|_| vec![0.0f32; self.histogram_size])
                    .collect()
            })
            .collect();
        self.change = (0..self.nb_planes)
            .map(|_| vec![0.0f32; self.histogram_size])
            .collect();
        if self.frames.is_empty() {
            self.frames = vec![None; self.nb_frames];
        }
        self.configured = true;
        Ok(())
    }

    /// `compute_histogram8()`.
    fn compute_histogram(
        src: &[u8],
        linesize: usize,
        w: usize,
        h: usize,
        histogram: &mut [f32],
    ) {
        for v in histogram.iter_mut() {
            *v = 0.0;
        }
        for y in 0..h {
            for x in 0..w {
                histogram[src[y * linesize + x] as usize] += 1.0;
            }
        }
        let hsize = histogram.len();
        for v in histogram.iter_mut() {
            *v /= hsize as f32;
        }
        for x in 1..hsize {
            histogram[x] += histogram[x - 1];
        }
    }

    /// `compute_contrast_function()`.
    fn compute_contrast_function(
        histograms: &[Vec<f32>],
        kernel: &[f32],
        nb_frames: usize,
        radius: usize,
        hsize: usize,
        f: &mut [f32],
        idx: usize,
    ) {
        let mut p2 = [0i32; 256];
        let h1 = &histograms[idx];
        for p1 in 0..hsize {
            let mut weight = 1.0f32;
            let mut sum = p1 as f32 * weight;
            for j in 0..radius {
                let nidx = (idx as i32 - radius as i32 + j as i32) % nb_frames as i32;
                let nidx = if nidx < 0 {
                    nidx + nb_frames as i32
                } else {
                    nidx
                } as usize;
                let h2 = &histograms[nidx];
                let k = j;
                while p2[k] < hsize as i32 && h2[p2[k] as usize] < h1[p1] {
                    p2[k] += 1;
                }
                if p2[k] == hsize as i32 {
                    p2[k] -= 1;
                }
                weight += kernel[j];
                sum += kernel[j] * p2[k] as f32;
            }
            for j in (radius + 1)..nb_frames {
                let nidx = (idx as i32 - radius as i32 + j as i32) % nb_frames as i32;
                let nidx = if nidx < 0 {
                    nidx + nb_frames as i32
                } else {
                    nidx
                } as usize;
                let h2 = &histograms[nidx];
                let k = j;
                while p2[k] < hsize as i32 && h2[p2[k] as usize] < h1[p1] {
                    p2[k] += 1;
                }
                if p2[k] == hsize as i32 {
                    p2[k] -= 1;
                }
                let kk = j - radius - 1;
                weight += kernel[kk];
                sum += kernel[kk] * p2[k] as f32;
            }
            f[p1] = sum / weight;
        }
    }

    /// `apply_contrast_change8()`.
    fn apply_contrast_change(
        src: &[u8],
        src_linesize: usize,
        dst: &mut [u8],
        dst_linesize: usize,
        w: usize,
        h: usize,
        change: &[f32],
    ) {
        for y in 0..h {
            for x in 0..w {
                dst[y * dst_linesize + x] =
                    change[src[y * src_linesize + x] as usize].round_ties_even() as i32 as u8;
            }
        }
    }

    /// One `filter_frame()` pass (`in == None` is the EOF path).
    fn process(&mut self, in_frame: Option<AVFrame>) -> Result<Option<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut eof = false;
        let mut input = in_frame;
        if input.is_none() {
            let idx = if self.f_frames < self.nb_frames {
                self.radius as usize
            } else if self.del_frame != 0 {
                self.del_frame - 1
            } else {
                self.nb_frames - 1
            };
            if self.f_frames < self.nb_frames {
                self.l_frames = self.nb_frames - self.f_frames;
            } else {
                self.l_frames += 1;
            }
            let fr = self.frames[idx].as_ref().ok_or(AVERROR_EOF)?;
            input = Some(av_frame_clone(fr).ok_or(ENOMEM)?);
            eof = true;
        }
        let input_frame = input.unwrap();

        if self.f_frames < self.nb_frames {
            self.frames[self.f_frames] = Some(input_frame);
            {
                let fr = self.frames[self.f_frames].as_ref().unwrap();
                let ls: Vec<usize> = (0..self.nb_planes)
                    .map(|p| fr.linesize[p].max(0) as usize)
                    .collect();
                for p in 0..self.nb_planes {
                    Self::compute_histogram(
                        &fr.plane(p),
                        ls[p],
                        self.plane_width[p],
                        self.plane_height[p],
                        &mut self.histogram[p][self.f_frames],
                    );
                }
            }
            self.f_frames += 1;
            while self.f_frames <= self.radius as usize {
                let c = {
                    let fr = self.frames[self.f_frames - 1].as_ref().unwrap();
                    av_frame_clone(fr)
                }
                .ok_or(ENOMEM)?;
                self.frames[self.f_frames] = Some(c);
                for p in 0..self.nb_planes {
                    let prev = self.histogram[p][self.f_frames - 1].clone();
                    self.histogram[p][self.f_frames].copy_from_slice(&prev);
                }
                self.f_frames += 1;
            }
            if !eof && self.f_frames < self.nb_frames {
                return Ok(None);
            }
            while self.f_frames < self.nb_frames {
                let c = {
                    let fr = self.frames[self.f_frames - 1].as_ref().unwrap();
                    av_frame_clone(fr)
                }
                .ok_or(ENOMEM)?;
                self.frames[self.f_frames] = Some(c);
                for p in 0..self.nb_planes {
                    let prev = self.histogram[p][self.f_frames - 1].clone();
                    self.histogram[p][self.f_frames].copy_from_slice(&prev);
                }
                self.f_frames += 1;
            }
            self.cur_frame = self.radius as usize;
            self.del_frame = 0;
        } else {
            self.frames[self.del_frame] = None;
            self.frames[self.del_frame] = Some(input_frame);
            {
                let fr = self.frames[self.del_frame].as_ref().unwrap();
                let ls: Vec<usize> = (0..self.nb_planes)
                    .map(|p| fr.linesize[p].max(0) as usize)
                    .collect();
                for p in 0..self.nb_planes {
                    Self::compute_histogram(
                        &fr.plane(p),
                        ls[p],
                        self.plane_width[p],
                        self.plane_height[p],
                        &mut self.histogram[p][self.del_frame],
                    );
                }
            }
            self.del_frame += 1;
            if self.del_frame >= self.nb_frames {
                self.del_frame = 0;
            }
        }

        let idx = self.cur_frame;
        // The C reads s->frames[idx] directly; a refcounted clone keeps the
        // borrow checker happy and shares the same buffers.
        let in_ref = av_frame_clone(self.frames[idx].as_ref().unwrap()).ok_or(ENOMEM)?;
        let linesizes: Vec<i32> = (0..self.nb_planes)
            .map(|p| self.plane_width[p] as i32)
            .collect();
        let mut planes = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            let (pw, ph) = (self.plane_width[p], self.plane_height[p]);
            let ls = in_ref.linesize[p].max(0) as usize;
            let mut v = vec![0u8; pw * ph];
            if (1 << p) & self.planes == 0 {
                for y in 0..ph {
                    v[y * pw..(y + 1) * pw]
                        .copy_from_slice(&in_ref.plane(p)[y * ls..y * ls + pw]);
                }
            } else {
                Self::compute_contrast_function(
                    &self.histogram[p],
                    &self.kernel,
                    self.nb_frames,
                    self.radius as usize,
                    self.histogram_size,
                    &mut self.change[p],
                    idx,
                );
                Self::apply_contrast_change(
                    &in_ref.plane(p),
                    ls,
                    &mut v,
                    pw,
                    pw,
                    ph,
                    &self.change[p],
                );
            }
            planes.push(v);
        }
        let out = make_video_output(&in_ref, in_ref.width, in_ref.height, planes, &linesizes);
        self.cur_frame += 1;
        if self.cur_frame >= self.nb_frames {
            self.cur_frame = 0;
        }
        Ok(Some(out))
    }
}

impl FilterInstance for TMidEqualizerFilter {
    fn name(&self) -> &str {
        "tmidequalizer"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            let mut link = Link::new(MEDIA_VIDEO);
            link.format = frame.format;
            link.w = frame.width;
            link.h = frame.height;
            self.configure_link(&link)?;
        }
        self.process(Some(frame))?.ok_or(EAGAIN)
    }
}

impl StreamFilter for TMidEqualizerFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.process(Some(frame))?.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        while self.l_frames < self.radius as usize {
            match self.process(None) {
                Ok(Some(f)) => out.push(f),
                Ok(None) => break,
                Err(AVERROR_EOF) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }
}

// =============================================================== colordetect

const COLOR_DETECT_COLOR_RANGE: i64 = 1;
const COLOR_DETECT_ALPHA_MODE: i64 = 2;

const FF_ALPHA_NONE: i32 = -1;
const FF_ALPHA_UNDETERMINED: i32 = 0;
const FF_ALPHA_TRANSPARENT: i32 = 1;
const FF_ALPHA_STRAIGHT: i32 = 3;

const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_JPEG: i32 = 2;

/// `vf_colordetect.c`: detect YUV range and alpha mode (metadata/log only).
pub struct ColorDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` flags (default -1 = all).
    pub mode: i64,
    /// `threshold` (default 0.001, range 0..0.05).
    pub threshold: f32,
    /// `AVFilterLink.color_range` (`Link` has no such field).
    pub color_range: i32,
    /// `detected_range` (`AVColorRange`).
    pub detected_range: i32,
    /// `detected_alpha` (`FFAlphaDetect`).
    pub detected_alpha: i32,
    depth: i32,
    range: i32,
    idx_a: usize,
    mpeg_min: i32,
    mpeg_max: i32,
    mpeg_range: i32,
    offset: i32,
    configured: bool,
}

impl ColorDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: -1,
            threshold: 0.001,
            color_range: AVCOL_RANGE_UNSPECIFIED,
            detected_range: AVCOL_RANGE_UNSPECIFIED,
            detected_alpha: FF_ALPHA_NONE,
            depth: 0,
            range: 0,
            idx_a: 0,
            mpeg_min: 0,
            mpeg_max: 0,
            mpeg_range: 0,
            offset: 0,
            configured: false,
        });
        walk_opts(args, &["mode", "threshold"], |k, v| {
            match k {
                "mode" => {
                    s.mode = parse_flags(
                        v,
                        &[
                            ("color_range", COLOR_DETECT_COLOR_RANGE),
                            ("alpha_mode", COLOR_DETECT_ALPHA_MODE),
                            ("all", -1),
                        ],
                        0.0,
                        u32::MAX as f64,
                    )?
                }
                "threshold" => s.threshold = parse_float_opt(v, 0.0, 0.05)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        let reject = AV_PIX_FMT_FLAG_PALETTE
            | AV_PIX_FMT_FLAG_HWACCEL
            | AV_PIX_FMT_FLAG_BITSTREAM
            | AV_PIX_FMT_FLAG_FLOAT
            | AV_PIX_FMT_FLAG_BAYER
            | AV_PIX_FMT_FLAG_XYZ
            | AV_PIX_FMT_FLAG_BE;
        if d.flags & AV_PIX_FMT_FLAG_PLANAR == 0 || d.flags & reject != 0 {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.depth = d.comp[0].depth;
        self.range = (1 << self.depth) - 1;
        let threshold = (self.threshold * self.range as f32).round_ties_even() as i32;
        let mpeg_min = 16 << (self.depth - 8);
        let mpeg_max = 235 << (self.depth - 8);
        self.mpeg_min = av_clip_uintp2(mpeg_min - threshold, self.depth) as i32;
        self.mpeg_max = av_clip_uintp2(mpeg_max + threshold, self.depth) as i32;
        if self.color_range == AVCOL_RANGE_JPEG {
            self.mpeg_range = self.range;
            self.offset = threshold;
        } else {
            self.mpeg_range = mpeg_max - mpeg_min;
            self.offset = self.range * (mpeg_min + threshold) + (1 << (self.depth - 1));
        }
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            self.detected_range = AVCOL_RANGE_JPEG;
        } else {
            self.detected_range = AVCOL_RANGE_UNSPECIFIED;
        }
        if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            self.idx_a = d.comp[(d.nb_components - 1) as usize].plane as usize;
            self.detected_alpha = FF_ALPHA_UNDETERMINED;
        } else {
            self.detected_alpha = FF_ALPHA_NONE;
        }
        self.configured = true;
        Ok(())
    }

    /// `detect_range()` (8-bit scalar): true when an out-of-range value was
    /// seen on any row.
    fn detect_range(
        data: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        mpeg_min: i32,
        mpeg_max: i32,
    ) -> bool {
        for y in 0..height {
            let row = &data[y * stride..];
            let mut cond = false;
            for x in 0..width {
                let val = i32::from(row[x]);
                cond |= val < mpeg_min || val > mpeg_max;
            }
            if cond {
                return true;
            }
        }
        false
    }

    /// `ff_detect_alpha_full_c()` (8-bit).
    fn detect_alpha_full(
        color: &[u8],
        color_stride: usize,
        alpha: &[u8],
        alpha_stride: usize,
        width: usize,
        height: usize,
        alpha_max: i32,
        offset: i32,
    ) -> i32 {
        let max = alpha_max as u8;
        let off = offset as u16;
        let mut transparent = false;
        for y in 0..height {
            let col = &color[y * color_stride..];
            let alp = &alpha[y * alpha_stride..];
            let mut straight = false;
            for x in 0..width {
                straight |= i32::from(col[x]) > i32::from(alp[x]) + i32::from(off);
                transparent |= alp[x] != max;
            }
            if straight {
                return FF_ALPHA_STRAIGHT;
            }
        }
        if transparent {
            FF_ALPHA_TRANSPARENT
        } else {
            0
        }
    }

    /// `ff_detect_alpha_limited_c()` (8-bit).
    fn detect_alpha_limited(
        color: &[u8],
        color_stride: usize,
        alpha: &[u8],
        alpha_stride: usize,
        width: usize,
        height: usize,
        alpha_max: i32,
        mpeg_range: i32,
        offset: i32,
    ) -> i32 {
        let max = alpha_max;
        let off = offset;
        let range = mpeg_range;
        let mut transparent = false;
        for y in 0..height {
            let col = &color[y * color_stride..];
            let alp = &alpha[y * alpha_stride..];
            let mut straight = false;
            for x in 0..width {
                straight |=
                    max * i32::from(col[x]) - off > range * i32::from(alp[x]);
                transparent |= i32::from(alp[x]) != max;
            }
            if straight {
                return FF_ALPHA_STRAIGHT;
            }
        }
        if transparent {
            FF_ALPHA_TRANSPARENT
        } else {
            0
        }
    }

    /// `report_detected_props()`: the exact lines logged at EOF (without the
    /// ffmpeg log prefix).
    pub fn report(&self) -> Vec<String> {
        let mut v = Vec::new();
        if self.mode == 0 {
            return v;
        }
        v.push("Detected color properties:".to_string());
        if self.mode & COLOR_DETECT_COLOR_RANGE != 0 {
            v.push(format!(
                "  Color range: {}",
                if self.detected_range == AVCOL_RANGE_JPEG {
                    "JPEG / full range"
                } else {
                    "undetermined"
                }
            ));
        }
        if self.mode & COLOR_DETECT_ALPHA_MODE != 0 {
            v.push(format!(
                "  Alpha mode: {}",
                if self.detected_alpha == FF_ALPHA_NONE {
                    "none"
                } else if self.detected_alpha == FF_ALPHA_STRAIGHT {
                    "straight"
                } else if self.detected_alpha == FF_ALPHA_TRANSPARENT {
                    "undetermined"
                } else {
                    "opaque"
                }
            ));
        }
        v
    }
}

impl FilterInstance for ColorDetectFilter {
    fn name(&self) -> &str {
        "colordetect"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link)
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        if self.mode & COLOR_DETECT_COLOR_RANGE != 0
            && self.detected_range == AVCOL_RANGE_UNSPECIFIED
        {
            let stride = frame.linesize[0].max(0) as usize;
            if Self::detect_range(
                &frame.plane(0),
                stride,
                w,
                h,
                self.mpeg_min,
                self.mpeg_max,
            ) {
                self.detected_range = AVCOL_RANGE_JPEG;
            }
        }
        if self.mode & COLOR_DETECT_ALPHA_MODE != 0
            && self.detected_alpha != FF_ALPHA_NONE
            && self.detected_alpha != FF_ALPHA_STRAIGHT
        {
            let nb_planes = if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
                3
            } else {
                1
            };
            let alpha_stride = frame.linesize[self.idx_a].max(0) as usize;
            let alpha = frame.plane(self.idx_a);
            for i in 0..nb_planes {
                let stride = frame.linesize[i].max(0) as usize;
                let ret = if self.color_range == AVCOL_RANGE_JPEG {
                    Self::detect_alpha_full(
                        &frame.plane(i),
                        stride,
                        &alpha,
                        alpha_stride,
                        w,
                        h,
                        self.range,
                        self.offset,
                    )
                } else {
                    Self::detect_alpha_limited(
                        &frame.plane(i),
                        stride,
                        &alpha,
                        alpha_stride,
                        w,
                        h,
                        self.range,
                        self.mpeg_range,
                        self.offset,
                    )
                };
                self.detected_alpha |= ret;
                if ret == FF_ALPHA_STRAIGHT {
                    break;
                }
            }
        }
        Ok(frame)
    }
}

// ==================================================================== addroi

/// `AVRegionOfInterest` byte layout: `uint32_t self_size; int top, bottom,
/// left, right; AVRational qoffset;` (28 bytes).
const ROI_SIZE: usize = 28;

fn roi_read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_ne_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

fn roi_write_i32(d: &mut [u8], off: usize, v: i32) {
    d[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

fn roi_write(d: &mut [u8], top: i32, bottom: i32, left: i32, right: i32, q: AVRational) {
    d[..4].copy_from_slice(&(ROI_SIZE as u32).to_ne_bytes());
    roi_write_i32(d, 4, top);
    roi_write_i32(d, 8, bottom);
    roi_write_i32(d, 12, left);
    roi_write_i32(d, 16, right);
    roi_write_i32(d, 20, q.num);
    roi_write_i32(d, 24, q.den);
}

/// C `printf("%g", v)` (default precision 6).
fn c_format_g(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let precision = 6i32;
    let exp = v.abs().log10().floor() as i32;
    let mut s = if exp < -4 || exp >= precision {
        let e = format!("{:.*e}", (precision - 1) as usize, v);
        // Rust: "1.23456e5"; C: "1.23456e+05"
        match e.split_once('e') {
            Some((m, x)) => {
                let (sign, digits) = if let Some(d) = x.strip_prefix('-') {
                    ("-", d)
                } else {
                    ("+", x)
                };
                format!("{m}e{sign}{digits:0>2}")
            }
            None => e,
        }
    } else {
        let dec = (precision - 1 - exp).max(0) as usize;
        format!("{v:.dec$}")
    };
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// `vf_addroi.c`: attach / extend `AV_FRAME_DATA_REGIONS_OF_INTEREST` side
/// data. The frame payload is forwarded untouched.
pub struct AddRoiFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `x`, `y`, `w`, `h` expression strings (default "0").
    pub region_str: [String; 4],
    exprs: [Option<AVExpr>; 4],
    /// Evaluated region `[x, y, w, h]`.
    pub region: [i32; 4],
    /// `qoffset` (default -0.1, range -1..1).
    pub qoffset: AVRational,
    /// `clear` (default 0).
    pub clear: bool,
    /// `av_log(AV_LOG_WARNING, ...)` messages from `config_input`.
    pub warnings: Vec<String>,
    configured: bool,
}

const ADDROI_PARAM_NAMES: [char; 4] = ['x', 'y', 'w', 'h'];

impl AddRoiFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            region_str: [
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
            ],
            exprs: [None, None, None, None],
            region: [0; 4],
            qoffset: AVRational::new(-1, 10),
            clear: false,
            warnings: Vec::new(),
            configured: false,
        });
        walk_opts(
            args,
            &["x", "y", "w", "h", "qoffset", "clear"],
            |k, v| {
                match k {
                    "x" => s.region_str[0] = strip_quotes(v),
                    "y" => s.region_str[1] = strip_quotes(v),
                    "w" => s.region_str[2] = strip_quotes(v),
                    "h" => s.region_str[3] = strip_quotes(v),
                    "qoffset" => {
                        let d = rustmpeg_util::av_expr_parse_and_eval(
                            &strip_quotes(v),
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &[],
                            &mut (),
                        )?;
                        if !(-1.0..=1.0).contains(&d) {
                            return Err(EINVAL);
                        }
                        s.qoffset = av_d2q(d, i32::MAX);
                    }
                    "clear" => s.clear = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        for i in 0..4 {
            s.exprs[i] = Some(av_expr_parse(&s.region_str[i], &["iw", "ih"], &[], &[], &[], &[])?);
        }
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        if link.w < 0 || link.h < 0 {
            return Err(EINVAL);
        }
        let vars = [f64::from(link.w), f64::from(link.h)];
        for i in 0..4 {
            let max_value = match i {
                0 => link.w,
                1 => link.h,
                2 => link.w - self.region[0],
                _ => link.h - self.region[1],
            };
            let expr = self.exprs[i].as_mut().ok_or(EINVAL)?;
            let mut val = av_expr_eval(expr, &vars, &mut ());
            if val < 0.0 {
                self.warnings.push(format!(
                    "Calculated value {} for {} is less than zero - using zero instead.",
                    c_format_g(val),
                    ADDROI_PARAM_NAMES[i]
                ));
                val = 0.0;
            } else if val > f64::from(max_value) {
                self.warnings.push(format!(
                    "Calculated value {} for {} is greater than maximum allowed value {} - using {} instead.",
                    c_format_g(val),
                    ADDROI_PARAM_NAMES[i],
                    max_value,
                    max_value
                ));
                val = f64::from(max_value);
            }
            self.region[i] = val as i32;
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for AddRoiFilter {
    fn name(&self) -> &str {
        "addroi"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.configure_link(link)
    }

    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        let sd = if self.clear {
            av_frame_remove_side_data(&mut frame, rustmpeg_util::frame_side_data::REGIONS_OF_INTEREST);
            None
        } else {
            av_frame_get_side_data(
                &frame,
                rustmpeg_util::frame_side_data::REGIONS_OF_INTEREST,
            )
            .cloned()
        };
        let type_ = rustmpeg_util::frame_side_data::REGIONS_OF_INTEREST;
        if let Some(sd) = sd {
            let data = sd.data();
            if data.len() < 4 {
                return Err(EINVAL);
            }
            let old_size =
                u32::from_ne_bytes([data[0], data[1], data[2], data[3]]) as usize;
            if old_size == 0 || data.len() % old_size != 0 {
                return Err(EINVAL);
            }
            let nb_roi = data.len() / old_size + 1;
            let mut out = vec![0u8; ROI_SIZE * nb_roi];
            for i in 0..nb_roi - 1 {
                let o = &data[i * old_size..];
                let q = AVRational::new(roi_read_i32(o, 20), roi_read_i32(o, 24));
                let d = &mut out[i * ROI_SIZE..(i + 1) * ROI_SIZE];
                roi_write(
                    d,
                    roi_read_i32(o, 4),
                    roi_read_i32(o, 8),
                    roi_read_i32(o, 12),
                    roi_read_i32(o, 16),
                    q,
                );
            }
            let d = &mut out[(nb_roi - 1) * ROI_SIZE..];
            roi_write(
                d,
                self.region[1],
                self.region[1] + self.region[3],
                self.region[0],
                self.region[0] + self.region[2],
                self.qoffset,
            );
            av_frame_remove_side_data(&mut frame, type_);
            av_frame_new_side_data_from_buf(&mut frame, type_, AVBuffer::from_bytes(&out))
                .ok_or(ENOMEM)?;
        } else {
            let mut out = vec![0u8; ROI_SIZE];
            roi_write(
                &mut out,
                self.region[1],
                self.region[1] + self.region[3],
                self.region[0],
                self.region[0] + self.region[2],
                self.qoffset,
            );
            av_frame_new_side_data_from_buf(&mut frame, type_, AVBuffer::from_bytes(&out))
                .ok_or(ENOMEM)?;
        }
        Ok(frame)
    }
}
