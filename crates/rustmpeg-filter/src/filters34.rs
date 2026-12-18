//! Filter batch 34: blockdetect, blurdetect, scdet, readvitc and
//! photosensitivity (wave-90).
//!
//! Clean-room ports of `libavfilter/vf_blockdetect.c`,
//! `libavfilter/vf_blurdetect.c` (together with the `edge_common.c` helpers it
//! shares with `edgedetect`/`blurdetect`: Gaussian blur, Sobel, non-maximum
//! suppression and double threshold), `libavfilter/vf_scdet.c`,
//! `libavfilter/vf_readvitc.c` and `libavfilter/vf_photosensitivity.c`
//! against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`blockdetect`, `blurdetect`, `scdet`,
//! `readvitc`, `photosensitivity`). All are deterministic, single-input
//! filters whose upstream pixel-format lists are 8-bit-only (or whose 8-bit
//! members are the ported subset). None of them is on the wave's reject list
//! and none is already implemented in this crate.
//!
//! Rejected candidates from the PENDING pool: `vf_waveform.c`,
//! `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`, `vf_find_rect.c`,
//! `vf_tonemap.c`, `vf_pp.c`, `vf_ciescope.c`, `vf_datascope.c`,
//! `vf_grayworld.c`, `vf_exposure.c`, `vf_hsvkey.c`, `vf_hqx.c`, `vf_sab.c`,
//! `vf_palettegen.c`, `vf_paletteuse.c`, `vf_luk.c`, `vf_xfade.c`,
//! `vf_v360.c`, `vf_vaguedenoiser.c`, `vf_stack.c`, `vf_mergeplanes.c`,
//! `vf_framepack.c`, `vf_vif.c`, `vf_xpsnr.c`, `vf_psnr.c`, `vf_corr.c`,
//! `vf_identity.c`, `vf_uspp.c`, `vf_fspp.c`, `vf_pullup.c`,
//! `vf_fieldmatch.c`, `vf_idet.c`, `vf_mestimate.c`, `vf_multiply.c`
//! (documented rejects in the wave brief / earlier batches, mostly float
//! internals, DSP tables, multi-input plumbing or very large state
//! machines); `vf_alphamerge.c`/`vf_displace.c`/`vf_convolve.c`/
//! `vf_freezeframes.c`/`vf_limitdiff.c` (two video inputs - beyond this
//! crate's single-link harness); `vf_removelogo.c`/`vf_fftdnoiz.c`/
//! `vf_fftfilt.c` (need the libavutil FFT); `vf_vidstabdetect.c`/
//! `vf_vidstabtransform.c`/`vf_subtitles.c`/`vf_quirc.c`/`vf_libplacebo.c`/
//! `vf_frei0r.c`/`vf_lensfun.c`/`vf_opencolorio.c` (external libraries);
//! `vf_colorspace.c`/`vf_latticepal.c`/`vf_dctdnoiz.c`/`vf_bm3d.c`/
//! `vf_zoompan.c`/`vf_framerate.c` (very large or swscale-dependent);
//! `vf_null.c`/`vf_format.c` (already implemented in `filters.rs` although
//! still listed PENDING); GPU filters (OpenCL/Vulkan/CUDA/VAAPI/QSV/...)
//! are out of scope.
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `blockdetect`:
//!   - `period_min` (int, default 3, range 2..32).
//!   - `period_max` (int, default 24, range 2..64).
//!   - `planes` (int, default 1, range 0..15).
//!   - Positional: `period_min period_max planes`.
//! * `blurdetect`:
//!   - `high` (float, default 30/255, range 0..1).
//!   - `low` (float, default 15/255, range 0..1).
//!   - `radius` (int, default 50, range 1..100).
//!   - `block_pct` (int, default 80, range 1..100).
//!   - `block_width` (int, default -1, range -1..INT_MAX).
//!   - `block_height` (int, default -1, range -1..INT_MAX).
//!   - `planes` (int, default 1, range 0..15).
//!   - Positional: `high low radius block_pct block_width block_height
//!     planes`.
//! * `scdet`:
//!   - `threshold`/`t` (double, default 10, range 0..100).
//!   - `sc_pass`/`s` (bool, default 0, range 0..1).
//!   - Positional: `threshold sc_pass`.
//! * `readvitc`:
//!   - `scan_max` (int, default 45, range -1..INT_MAX).
//!   - `thr_b` (double, default 0.2, range 0..1).
//!   - `thr_w` (double, default 0.6, range 0..1).
//!   - Positional: `scan_max thr_b thr_w`.
//! * `photosensitivity`:
//!   - `frames`/`f` (int, default 30, range 2..240).
//!   - `threshold`/`t` (float, default 1, range 0.1..FLT_MAX).
//!   - `skip` (int, default 1, range 1..1024).
//!   - `bypass` (bool, default 0, range 0..1).
//!   - `blend` (float, default 1, range 0..1).
//!   - Positional: `frames threshold skip bypass blend`.
//!
//! # Pixel formats
//!
//! * `blockdetect`/`blurdetect`: their whole upstream list is 8-bit:
//!   `gray8 gbrp gbrap yuv422p yuv420p yuv444p yuv440p yuv411p yuv410p
//!   yuvj440p yuvj411p yuvj420p yuvj422p yuvj444p yuva444p yuva422p
//!   yuva420p`.
//! * `scdet`: the 8-bit members of its list: `rgb24 bgr24 argb rgba abgr
//!   bgra gbrp gbrap gray8 ya8 yuv410p yuv411p yuvj411p yuv420p yuvj420p
//!   yuv422p yuvj422p yuv440p yuvj440p yuv444p yuvj444p yuva420p yuva422p
//!   yuva444p nv12 nv21 nv16 nv24 nv42`.
//! * `readvitc`: its whole list is 8-bit: `gray8 nv12 nv16 nv21 yuv410p
//!   yuv411p yuv420p yuv422p yuv440p yuv444p yuva420p yuva422p yuva444p
//!   yuvj411p yuvj420p yuvj422p yuvj440p yuvj444p`.
//! * `photosensitivity`: `rgb24 bgr24` only.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `scdet`'s 16-bit SAD (`ff_scene_sad16_c`) and the 9..16-bit / MSB-packed
//!   formats in its list, plus the 16-bit `edge_common` template used by
//!   `edgedetect` (not by `blurdetect`, which always calls the 8-bit
//!   functions). Formats with a component depth other than 8 (or a nonzero
//!   shift) are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `photosensitivity`'s `ff_filter_execute` slices and
//!   `blurdetect`'s blocks are processed sequentially in the same order the
//!   C single-threaded run uses.
//! * `blockdetect`/`blurdetect` keep their scratch gradient buffers across
//!   frames exactly like the C: the first row / column accumulates across
//!   frames (an upstream quirk reproduced here and verified against the
//!   oracle).
//! * `scdet`'s `sc_pass` mode can drop frames. `FilterInstance::filter_frame`
//!   has no way to express "no output": it returns `EAGAIN` for a dropped
//!   frame; [`SCDetFilter::process`] returns the exact `Option<AVFrame>`.
//! * `photosensitivity` blends the previous frame in place when the flash
//!   threshold is exceeded; the frame is made writable first (copy-on-write,
//!   like `ff_inlink_make_frame_writable`). `av_frame_copy_props` copies the
//!   input metadata dictionary, then the filter adds its own keys.
//! * `readvitc` scans `data[0]` only; the pixel-format list merely has to
//!   keep the luma plane first (the C reads `frame->data[0]` regardless).
//! * Metadata-only filters (`blockdetect`, `blurdetect`, `scdet`,
//!   `readvitc`) forward the input frame untouched apart from
//!   `AVFrame.metadata`; `photosensitivity` builds a new output frame.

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

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_dict_set, av_frame_clone, av_frame_copy, av_frame_copy_props, av_frame_make_writable,
    av_image_get_linesize, av_pix_fmt_count_planes, av_pix_fmt_desc_get, AVFrame, AVRational,
    PixDesc, AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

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

/// `FFMIN(a, b)` = `a > b ? b : a` (NaN propagates like the C macro).
fn ffmin_f64(a: f64, b: f64) -> f64 {
    if a > b {
        b
    } else {
        a
    }
}

/// `FFMAX(a, b)` = `a > b ? a : b` (NaN propagates like the C macro).
fn ffmax_f32(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `FFMAX(a, b)` for integers.
fn ffmax_i32(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

/// C `printf("%.*f", prec, v)` for a double, including the lowercase
/// `nan`/`inf` spellings (unlike Rust's `NaN`/`inf`).
fn c_printf_f64_prec(v: f64, prec: usize) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v < 0.0 { "-inf" } else { "inf" }.to_string()
    } else {
        format!("{v:.prec$}")
    }
}

/// C `printf("%f", (double)v)` for a float.
fn c_printf_f32(v: f32) -> String {
    c_printf_f64_prec(f64::from(v), 6)
}

/// `av_clip_uint8`.
fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 {
        0
    } else if a > 255 {
        255
    } else {
        a as u8
    }
}

/// `av_ts_make_time_string2()` (libavutil/timestamp.c), including its
/// trailing-zero stripping quirks.
fn av_ts_make_time_string(ts: i64, tb: AVRational) -> String {
    const AV_TS_MAX_STRING_SIZE: usize = 32;
    if ts == AV_NOPTS_VALUE {
        return "NOPTS".to_string();
    }
    let val = tb.q2d() * ts as f64;
    let log = if val == 0.0 {
        f64::NEG_INFINITY
    } else {
        val.abs().log10().floor()
    };
    let precision = if log.is_finite() && log < 0.0 {
        ((-log) + 5.0) as usize
    } else {
        6
    };
    let mut buf: Vec<u8> = format!("{val:.precision$}").into_bytes();
    let mut last = buf.len().min(AV_TS_MAX_STRING_SIZE - 1) - 1;
    while last > 0 && buf[last] == b'0' {
        last -= 1;
    }
    while last > 0 && buf[last] != b'f' && (buf[last] < b'0' || buf[0] > b'9') {
        last -= 1;
    }
    buf.truncate(last + 1);
    String::from_utf8(buf).expect("timestamp is ASCII")
}

// ============================================================ blockdetect

/// 8-bit members of `vf_blockdetect.c`'s `pix_fmts[]` (the whole list is
/// 8-bit; the C list has no higher-depth entries).
pub const BLOCKDETECT_FORMATS8: &[&str] = &[
    "gray", "gbrp", "gbrap", "yuv422p", "yuv420p", "yuv444p", "yuv440p", "yuv411p", "yuv410p",
    "yuvj440p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj444p", "yuva444p", "yuva422p", "yuva420p",
];

/// `vf_blockdetect.c` - no-reference blockiness measure (metadata only).
pub struct BlockDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `period_min` (default 3, range 2..32).
    pub period_min: i32,
    /// `period_max` (default 24, range 2..64).
    pub period_max: i32,
    /// `planes` bitmask (default 1, range 0..15).
    pub planes: i32,
    hsub: i32,
    vsub: i32,
    nb_planes: i32,
    /// `s->gradients`: `av_calloc(w*h, sizeof(float))` at config time,
    /// kept across frames (row 0 / column 0 accumulate - upstream quirk).
    gradients: Vec<f32>,
    /// `s->block_total`.
    pub block_total: f64,
    /// `s->nb_frames` (`inl->frame_count_in` of the last frame).
    pub nb_frames: u64,
    /// `av_log(AV_LOG_VERBOSE, "block: %.7f")` messages.
    pub log: Vec<String>,
    /// Last metadata value written (`lavfi.block`).
    pub last_block: f32,
    configured: bool,
}

impl BlockDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            period_min: 3,
            period_max: 24,
            planes: 1,
            hsub: 0,
            vsub: 0,
            nb_planes: 0,
            gradients: Vec::new(),
            block_total: 0.0,
            nb_frames: 0,
            log: Vec::new(),
            last_block: 0.0,
            configured: false,
        });
        walk_opts(args, &["period_min", "period_max", "planes"], |k, v| {
            match k {
                "period_min" => s.period_min = parse_int_opt(v, 2.0, 32.0)? as i32,
                "period_max" => s.period_max = parse_int_opt(v, 2.0, 64.0)? as i32,
                "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `calculate_blockiness()`: BS in horizontal and vertical directions,
    /// returning the highest period ratio.
    fn calculate_blockiness(&mut self, w: i32, h: i32, src: &[u8], src_linesize: usize) -> f32 {
        let w = w.max(0) as usize;
        let h = h.max(0) as usize;
        let grad_linesize = w;
        let gradients = &mut self.gradients;
        let mut block: f32;
        let mut nonblock: f32;
        let mut ret: f32 = 0.0;
        let at = |src: &[u8], i: usize| -> i32 { src.get(i).copied().map_or(0, i32::from) };

        // horizontal blockiness (fixed width)
        for j in 1..h {
            for i in 3..w.saturating_sub(4) {
                let base = j * src_linesize + i;
                let mut temp = 0.0f32;
                let gi = j * grad_linesize + i;
                gradients[gi] = (at(src, base) - at(src, base + 1)).abs() as f32;
                temp += (at(src, base + 1) - at(src, base + 2)).abs() as f32;
                temp += (at(src, base + 2) - at(src, base + 3)).abs() as f32;
                temp += (at(src, base + 3) - at(src, base + 4)).abs() as f32;
                temp += (at(src, base) - at(src, base - 1)).abs() as f32;
                temp += (at(src, base - 1) - at(src, base - 2)).abs() as f32;
                temp += (at(src, base - 2) - at(src, base - 3)).abs() as f32;
                let temp = ffmax_f32(1.0, temp);
                gradients[gi] /= temp;

                // use first row to store accumulated results
                gradients[i] += gradients[gi];
            }
        }

        // find horizontal period
        for period in self.period_min..=self.period_max {
            block = 0.0;
            nonblock = 0.0;
            let mut block_count = 0i32;
            let mut nonblock_count = 0i32;
            for i in 3..w.saturating_sub(4) {
                if period > 0 && (i as i32 % period) == (period - 1) {
                    block += ffmax_f32(ffmax_f32(gradients[i], gradients[i + 1]), gradients[i - 1]);
                    block_count += 1;
                } else {
                    nonblock += gradients[i];
                    nonblock_count += 1;
                }
            }
            if block_count != 0 && nonblock_count != 0 {
                let temp = (block / block_count as f32) / (nonblock / nonblock_count as f32);
                ret = ffmax_f32(ret, temp);
            }
        }

        // vertical blockiness (fixed height)
        for j in 3..h.saturating_sub(4) {
            for i in 1..w {
                let mut temp = 0.0f32;
                let gi = j * grad_linesize + i;
                gradients[gi] = (at(src, j * src_linesize + i)
                    - at(src, (j + 1) * src_linesize + i))
                .abs() as f32;
                temp += (at(src, (j + 1) * src_linesize + i) - at(src, (j + 2) * src_linesize + i))
                    .abs() as f32;
                temp += (at(src, (j + 2) * src_linesize + i) - at(src, (j + 3) * src_linesize + i))
                    .abs() as f32;
                temp += (at(src, (j + 3) * src_linesize + i) - at(src, (j + 4) * src_linesize + i))
                    .abs() as f32;
                temp += (at(src, j * src_linesize + i) - at(src, (j - 1) * src_linesize + i)).abs()
                    as f32;
                temp += (at(src, (j - 1) * src_linesize + i) - at(src, (j - 2) * src_linesize + i))
                    .abs() as f32;
                temp += (at(src, (j - 2) * src_linesize + i) - at(src, (j - 3) * src_linesize + i))
                    .abs() as f32;
                let temp = ffmax_f32(1.0, temp);
                gradients[gi] /= temp;

                // use first column to store accumulated results
                gradients[j * grad_linesize] += gradients[gi];
            }
        }

        // find vertical period
        for period in self.period_min..=self.period_max {
            block = 0.0;
            nonblock = 0.0;
            let mut block_count = 0i32;
            let mut nonblock_count = 0i32;
            for j in 3..h.saturating_sub(4) {
                if period > 0 && (j as i32 % period) == (period - 1) {
                    block += ffmax_f32(
                        ffmax_f32(
                            gradients[(j) * grad_linesize],
                            gradients[(j + 1) * grad_linesize],
                        ),
                        gradients[(j - 1) * grad_linesize],
                    );
                    block_count += 1;
                } else {
                    nonblock += gradients[j * grad_linesize];
                    nonblock_count += 1;
                }
            }
            if block_count != 0 && nonblock_count != 0 {
                let temp = (block / block_count as f32) / (nonblock / nonblock_count as f32);
                ret = ffmax_f32(ret, temp);
            }
        }

        ret
    }
}

impl FilterInstance for BlockDetectFilter {
    fn name(&self) -> &str {
        "blockdetect"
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
        if !named_in(&d, BLOCKDETECT_FORMATS8) {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)?;
        self.gradients = vec![0.0f32; (link.w.max(0) as usize) * (link.h.max(0) as usize)];
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let inw = link.w;
        let inh = link.h;
        let mut block = 0.0f32;
        let mut nplanes = 0i32;

        for plane in 0..self.nb_planes.max(0) as usize {
            let hsub = if plane == 1 || plane == 2 {
                self.hsub
            } else {
                0
            };
            let vsub = if plane == 1 || plane == 2 {
                self.vsub
            } else {
                0
            };
            let w = ceil_rshift(inw, hsub);
            let h = ceil_rshift(inh, vsub);

            if (1 << plane) & self.planes == 0 {
                continue;
            }
            nplanes += 1;
            let linesize = frame.linesize[plane].max(0) as usize;
            let data = frame.plane(plane).to_vec();
            block += self.calculate_blockiness(w, h, &data, linesize);
        }
        if nplanes != 0 {
            block /= nplanes as f32;
        }
        self.block_total += f64::from(block);
        self.log.push(format!("block: {block:.7}"));
        av_dict_set(
            &mut frame.metadata,
            Some("lavfi.block"),
            Some(&c_printf_f32(block)),
            0,
        );
        self.nb_frames += 1;
        self.last_block = block;
        Ok(frame)
    }
}

// ============================================================= blurdetect

// `edge_common.h` direction constants.
const DIRECTION_45UP: i8 = 1;
const DIRECTION_45DOWN: i8 = 5;
const DIRECTION_HORIZONTAL: i8 = 2;
const DIRECTION_VERTICAL: i8 = 4;

/// `get_rounded_direction()` from `edge_common.c`.
fn get_rounded_direction(gx: i32, gy: i32) -> i8 {
    let mut gx = gx;
    let mut gy = gy;
    if gx != 0 {
        if gx < 0 {
            gx = -gx;
            gy = -gy;
        }
        let gy = gy.wrapping_mul(1 << 16);
        let tanpi8gx = 27146i32.wrapping_mul(gx);
        let tan3pi8gx = 158218i32.wrapping_mul(gx);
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

/// `ff_gaussian_blur_8()` (edge_template.c). `dst` is `w*h` with
/// `dst_linesize == w`; `src_stride` is the pixel step in bytes.
fn gaussian_blur8(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    src_stride: usize,
) {
    let at = |i: usize| -> u8 { src.get(i).copied().unwrap_or(0) };
    let mut j = 0usize;
    while j < h.min(2) {
        for i in 0..w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
        }
        j += 1;
    }
    while j < h.saturating_sub(2) {
        let mut i = 0usize;
        while i < w.min(2) {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
            i += 1;
        }
        while i < w.saturating_sub(2) {
            let s = |dy: isize, dx: isize| -> i32 {
                let yy = j as isize + dy;
                let xx = i as isize + dx;
                if yy < 0 || xx < 0 {
                    0
                } else {
                    i32::from(at(yy as usize * src_linesize + xx as usize * src_stride))
                }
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
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = v as u8;
            }
            i += 1;
        }
        while i < w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
            i += 1;
        }
        j += 1;
    }
    while j < h {
        for i in 0..w {
            if j * dst_linesize + i < dst.len() {
                dst[j * dst_linesize + i] = at(j * src_linesize + i * src_stride);
            }
        }
        j += 1;
    }
}

/// `ff_sobel_8()` (edge_template.c).
fn sobel8(
    w: usize,
    h: usize,
    dst: &mut [u16],
    dst_linesize: usize,
    dir: &mut [i8],
    dir_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    src_stride: usize,
) {
    let at = |i: usize| -> i32 { src.get(i).copied().map_or(0, i32::from) };
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let base = j * src_linesize;
            let up = base - src_linesize;
            let dn = base + src_linesize;
            let gx = -at(up + (i - 1) * src_stride) + at(up + (i + 1) * src_stride)
                - 2 * at(base + (i - 1) * src_stride)
                + 2 * at(base + (i + 1) * src_stride)
                - at(dn + (i - 1) * src_stride)
                + at(dn + (i + 1) * src_stride);
            let gy = -at(up + (i - 1) * src_stride) + at(dn + (i - 1) * src_stride)
                - 2 * at(up + i * src_stride)
                + 2 * at(dn + i * src_stride)
                - at(up + (i + 1) * src_stride)
                + at(dn + (i + 1) * src_stride);
            let di = j * dst_linesize + i;
            if di < dst.len() {
                dst[di] = (gx.abs() + gy.abs()) as u16;
            }
            let ri = j * dir_linesize + i;
            if ri < dir.len() {
                dir[ri] = get_rounded_direction(gx, gy);
            }
        }
    }
}

/// `ff_non_maximum_suppression()` (destination must be zeroed).
fn non_maximum_suppression(
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_linesize: usize,
    dir: &[i8],
    dir_linesize: usize,
    src: &[u16],
    src_linesize: usize,
) {
    // `src` is the row-relative pointer in the C; (dy, dx) are relative.
    let s = |j: usize, i: usize, dy: isize, dx: isize| -> u16 {
        let yy = j as isize + dy;
        let xx = i as isize + dx;
        if yy < 0 || xx < 0 {
            return 0;
        }
        let idx = (yy as usize) * src_linesize + xx as usize;
        src.get(idx).copied().unwrap_or(0)
    };
    for j in 1..h.saturating_sub(1) {
        for i in 1..w.saturating_sub(1) {
            let di = j * dir_linesize + i;
            if di >= dir.len() {
                continue;
            }
            let cur = src.get(j * src_linesize + i).copied().unwrap_or(0);
            let keep = match dir[di] {
                DIRECTION_45UP => cur > s(j, i, 1, -1) && cur > s(j, i, -1, 1),
                DIRECTION_45DOWN => cur > s(j, i, -1, -1) && cur > s(j, i, 1, 1),
                DIRECTION_HORIZONTAL => cur > s(j, i, 0, -1) && cur > s(j, i, 0, 1),
                DIRECTION_VERTICAL => cur > s(j, i, -1, 0) && cur > s(j, i, 1, 0),
                _ => false,
            };
            if keep {
                let oi = j * dst_linesize + i;
                if oi < dst.len() {
                    dst[oi] = av_clip_uint8(i32::from(cur));
                }
            }
        }
    }
}

/// `ff_double_threshold()` with `src == dst` (in place, as blurdetect calls
/// it): pixels above `high` stay, pixels above `low` surrounded by a pixel
/// above `high` stay, everything else is zeroed. Reads observe earlier
/// writes of the same row/previous rows exactly like the C.
fn double_threshold(low: i32, high: i32, w: usize, h: usize, buf: &mut [u8], linesize: usize) {
    for j in 0..h {
        for i in 0..w {
            let idx = j * linesize + i;
            if idx >= buf.len() {
                continue;
            }
            if i32::from(buf[idx]) > high {
                continue;
            }
            let border = i == 0 || i == w - 1 || j == 0 || j == h - 1;
            let ding = |buf: &[u8], y: isize, x: isize| -> u8 {
                if y < 0 || x < 0 {
                    return 0;
                }
                let idx = (y as usize) * linesize + x as usize;
                buf.get(idx).copied().unwrap_or(0)
            };
            if !border
                && i32::from(buf[idx]) > low
                && (i32::from(ding(buf, j as isize - 1, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize - 1, i as isize)) > high
                    || i32::from(ding(buf, j as isize - 1, i as isize + 1)) > high
                    || i32::from(ding(buf, j as isize, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize, i as isize + 1)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize - 1)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize)) > high
                    || i32::from(ding(buf, j as isize + 1, i as isize + 1)) > high)
            {
                // keep
            } else {
                buf[idx] = 0;
            }
        }
    }
}

/// 8-bit members of `vf_blurdetect.c`'s `pix_fmts[]` (the whole list).
pub const BLURDETECT_FORMATS8: &[&str] = BLOCKDETECT_FORMATS8;

/// `vf_blurdetect.c` - no-reference perceptual blur metric (metadata only).
pub struct BlurDetectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `high` (default 30/255, range 0..1).
    pub high: f32,
    /// `low` (default 15/255, range 0..1).
    pub low: f32,
    /// `radius` (default 50, range 1..100).
    pub radius: i32,
    /// `block_pct` (default 80, range 1..100).
    pub block_pct: i32,
    /// `block_width` (default -1, range -1..INT_MAX).
    pub block_width: i32,
    /// `block_height` (default -1, range -1..INT_MAX).
    pub block_height: i32,
    /// `planes` bitmask (default 1, range 0..15).
    pub planes: i32,
    low_u8: u8,
    high_u8: u8,
    hsub: i32,
    vsub: i32,
    nb_planes: i32,
    tmpbuf: Vec<u8>,
    filterbuf: Vec<u8>,
    gradients: Vec<u16>,
    directions: Vec<i8>,
    blks: Vec<f32>,
    /// `s->blur_total`.
    pub blur_total: f64,
    /// `s->nb_frames` (`inl->frame_count_in`).
    pub nb_frames: u64,
    /// `av_log(AV_LOG_VERBOSE, "blur: %.7f")` messages.
    pub log: Vec<String>,
    /// Last metadata value written (`lavfi.blur`).
    pub last_blur: f32,
    configured: bool,
}

impl BlurDetectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            high: (30.0f64 / 255.0) as f32,
            low: (15.0f64 / 255.0) as f32,
            radius: 50,
            block_pct: 80,
            block_width: -1,
            block_height: -1,
            planes: 1,
            low_u8: 0,
            high_u8: 0,
            hsub: 0,
            vsub: 0,
            nb_planes: 0,
            tmpbuf: Vec::new(),
            filterbuf: Vec::new(),
            gradients: Vec::new(),
            directions: Vec::new(),
            blks: Vec::new(),
            blur_total: 0.0,
            nb_frames: 0,
            log: Vec::new(),
            last_blur: 0.0,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "high",
                "low",
                "radius",
                "block_pct",
                "block_width",
                "block_height",
                "planes",
            ],
            |k, v| {
                match k {
                    "high" => s.high = parse_float_opt(v, 0.0, 1.0)?,
                    "low" => s.low = parse_float_opt(v, 0.0, 1.0)?,
                    "radius" => s.radius = parse_int_opt(v, 1.0, 100.0)? as i32,
                    "block_pct" => s.block_pct = parse_int_opt(v, 1.0, 100.0)? as i32,
                    "block_width" => {
                        s.block_width = parse_int_opt(v, -1.0, f64::from(i32::MAX))? as i32;
                    }
                    "block_height" => {
                        s.block_height = parse_int_opt(v, -1.0, f64::from(i32::MAX))? as i32;
                    }
                    "planes" => s.planes = parse_int_opt(v, 0.0, 15.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): thresholds are stored as 8-bit values.
        s.low_u8 = (f64::from(s.low) * 255.0 + 0.5) as u8;
        s.high_u8 = (f64::from(s.high) * 255.0 + 0.5) as u8;
        Ok(s)
    }

    /// `edge_width()`: distance between the surrounding maxima of an edge
    /// pixel along `dir`.
    fn edge_width(&self, i: usize, j: usize, dir: i8, w: usize, h: usize, src: &[u8]) -> f32 {
        let src_linesize = w;
        let (dx, dy): (isize, isize) = match dir {
            DIRECTION_HORIZONTAL => (1, 0),
            DIRECTION_VERTICAL => (0, 1),
            DIRECTION_45UP => (1, -1),
            DIRECTION_45DOWN => (1, 1),
            _ => (1, 1),
        };
        let mut width = 0.0f32;
        let radius = self.radius.max(0) as isize;
        let g = |y: isize, x: isize| -> i32 {
            if y < 0 || x < 0 {
                return 0;
            }
            src.get(y as usize * src_linesize + x as usize)
                .copied()
                .map_or(0, i32::from)
        };

        // determines if search in direction dX/dY is looking for a maximum
        // or minimum
        let sign: i32 = if g(j as isize, i as isize) > g(j as isize - dy, i as isize - dx) {
            1
        } else {
            -1
        };

        // search in -(dX/dY) direction
        let mut k: isize = 0;
        while k < radius {
            let x = i as isize - k * dx;
            let y = j as isize - k * dy;
            let x2 = x - dx;
            let y2 = y - dy;
            if x2 < 0 || x2 >= w as isize || y2 < 0 || y2 >= h as isize {
                return 0.0;
            }
            let tmp = (g(y, x) - g(y2, x2)) * sign;
            if tmp <= 0 {
                break;
            }
            k += 1;
        }
        width += k as f32;

        // search in +(dX/dY) direction
        k = 0;
        while k < radius {
            let x = i as isize + k * dx;
            let y = j as isize + k * dy;
            let x2 = x + dx;
            let y2 = y + dy;
            if x2 < 0 || x2 >= w as isize || y2 < 0 || y2 >= h as isize {
                return 0.0;
            }
            let tmp = (g(y, x) - g(y2, x2)) * sign;
            if tmp >= 0 {
                break;
            }
            k += 1;
        }
        width += k as f32;

        // for 45 degree directions approximate edge width in pixel units
        // (C: float *= double, i.e. rounded back to float afterwards)
        if dir == DIRECTION_45UP || dir == DIRECTION_45DOWN {
            width = (f64::from(width) * 0.7) as f32;
        }
        width
    }

    /// `calculate_blur()`.
    fn calculate_blur(
        &self,
        w: usize,
        h: usize,
        hsub: i32,
        vsub: i32,
        blks: &mut [f32],
        dir: &[i8],
        dst: &[u8],
        src: &[u8],
    ) -> f32 {
        // C: `float total_width` (accumulated in single precision!)
        let mut total_width = 0.0f32;
        let mut blkcnt = 0usize;
        // C: int / double, then truncated to float
        let block_pool_threshold = (f64::from(self.block_pct) / 100.0) as f32;
        let block_width = ceil_rshift(self.block_width, hsub).max(0) as usize;
        let block_height = ceil_rshift(self.block_height, vsub).max(0) as usize;
        if block_width == 0 || block_height == 0 {
            // C: division by zero in brows/bcols; AV_CEIL_RSHIFT never yields
            // 0 for positive configured sizes, but guard the arithmetic.
            return f32::NAN;
        }
        let brows = h / block_height;
        let bcols = w / block_width;
        let dst_linesize = w;
        let dir_linesize = w;

        for blkj in 0..brows {
            for blki in 0..bcols {
                let mut block_total_width = 0.0f64;
                let mut block_count = 0i32;
                for inj in 0..block_height {
                    for ini in 0..block_width {
                        let i = blki * block_width + ini;
                        let j = blkj * block_height + inj;
                        if i >= w || j >= h {
                            continue;
                        }
                        if dst[j * dst_linesize + i] > 0 {
                            let width = self.edge_width(i, j, dir[j * dir_linesize + i], w, h, src);
                            if width > 0.001 {
                                block_count += 1;
                                block_total_width += f64::from(width);
                            }
                        }
                    }
                }
                // if not enough edge pixels in a block, consider it smooth
                if block_total_width >= 2.0 && block_count != 0 {
                    if blkcnt < blks.len() {
                        blks[blkcnt] = (block_total_width / f64::from(block_count)) as f32;
                    }
                    blkcnt += 1;
                }
            }
        }

        // simple block pooling by sorting and keeping the sharper blocks
        let n = blkcnt.min(blks.len());
        blks[..n].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let kept = (blkcnt as f32 * block_pool_threshold).ceil() as usize;
        for i in 0..kept.min(n) {
            total_width += blks[i];
        }
        total_width / kept as f32
    }
}

impl FilterInstance for BlurDetectFilter {
    fn name(&self) -> &str {
        "blurdetect"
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
        if !named_in(&d, BLURDETECT_FORMATS8) {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)?;
        if self.block_width < 1 || self.block_height < 1 {
            self.block_width = link.w;
            self.block_height = link.h;
        }
        let bufsize = (link.w.max(0) as usize) * (link.h.max(0) as usize);
        self.tmpbuf = vec![0u8; bufsize];
        self.filterbuf = vec![0u8; bufsize];
        self.gradients = vec![0u16; bufsize];
        self.directions = vec![0i8; bufsize];
        let bw = (link.w / self.block_width.max(1)).max(0) as usize;
        let bh = (link.h / self.block_height.max(1)).max(0) as usize;
        self.blks = vec![0.0f32; bw * bh];
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let inw = link.w.max(0) as usize;
        let inh = link.h.max(0) as usize;
        let mut blur = 0.0f32;
        let mut nplanes = 0i32;

        for plane in 0..self.nb_planes.max(0) as usize {
            let hsub = if plane == 1 || plane == 2 {
                self.hsub
            } else {
                0
            };
            let vsub = if plane == 1 || plane == 2 {
                self.vsub
            } else {
                0
            };
            let w = ceil_rshift(link.w, hsub).max(0) as usize;
            let h = ceil_rshift(link.h, vsub).max(0) as usize;

            if (1 << plane) & self.planes == 0 {
                continue;
            }
            nplanes += 1;

            let linesize = frame.linesize[plane].max(0) as usize;
            let data = frame.plane(plane).to_vec();

            // gaussian filter to reduce noise
            gaussian_blur8(w, h, &mut self.filterbuf, w, &data, linesize, 1);

            // compute the 16-bit gradients and directions for the next step
            let mut dirs = std::mem::take(&mut self.directions);
            let mut grads = std::mem::take(&mut self.gradients);
            sobel8(w, h, &mut grads, w, &mut dirs, w, &self.filterbuf, w, 1);

            // non_maximum_suppression() keeps & clips what is necessary
            let clear = (inw * inh).min(self.tmpbuf.len());
            for b in &mut self.tmpbuf[..clear] {
                *b = 0;
            }
            non_maximum_suppression(w, h, &mut self.tmpbuf, w, &dirs, w, &grads, w);

            // keep high values, or low values surrounded by high values
            double_threshold(
                i32::from(self.low_u8),
                i32::from(self.high_u8),
                w,
                h,
                &mut self.tmpbuf,
                w,
            );

            let mut blks = std::mem::take(&mut self.blks);
            blur += self.calculate_blur(
                w,
                h,
                hsub,
                vsub,
                &mut blks,
                &dirs,
                &self.tmpbuf,
                &self.filterbuf,
            );
            self.blks = blks;
            self.directions = dirs;
            self.gradients = grads;
        }

        if nplanes != 0 {
            blur /= nplanes as f32;
        }
        self.blur_total += f64::from(blur);
        self.log.push(format!("blur: {blur:.7}"));
        av_dict_set(
            &mut frame.metadata,
            Some("lavfi.blur"),
            Some(&c_printf_f32(blur)),
            0,
        );
        self.nb_frames += 1;
        self.last_blur = blur;
        Ok(frame)
    }
}

// ================================================================= scdet

/// `ff_scene_sad_c()` (8-bit).
fn scene_sad8(a: &[u8], la: usize, b: &[u8], lb: usize, w: usize, h: usize) -> u64 {
    let mut sad = 0u64;
    for y in 0..h {
        for x in 0..w {
            let ai = y * la + x;
            let bi = y * lb + x;
            let av = a.get(ai).copied().unwrap_or(0);
            let bv = b.get(bi).copied().unwrap_or(0);
            let d = i32::from(av) - i32::from(bv);
            sad += d.unsigned_abs() as u64;
        }
    }
    sad
}

/// 8-bit members of `vf_scdet.c`'s `pix_fmts[]`.
pub const SCDET_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "argb", "rgba", "abgr", "bgra", "gbrp", "gbrap", "gray", "ya8", "yuv410p",
    "yuv411p", "yuvj411p", "yuv420p", "yuvj420p", "yuv422p", "yuvj422p", "yuv440p", "yuvj440p",
    "yuv444p", "yuvj444p", "yuva420p", "yuva422p", "yuva444p", "nv12", "nv21", "nv16", "nv24",
    "nv42",
];

/// `vf_scdet.c` - video scene change detection (metadata only, optionally
/// passing only scene-change frames).
pub struct SCDetFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `threshold`/`t` (default 10, range 0..100).
    pub threshold: f64,
    /// `sc_pass`/`s` (default 0).
    pub sc_pass: bool,
    width: [usize; 4],
    height: [usize; 4],
    nb_planes: i32,
    bitdepth: i32,
    /// `prev_mafd`.
    pub prev_mafd: f64,
    /// `scene_score`.
    pub scene_score: f64,
    prev_picref: Option<AVFrame>,
    /// `av_log(AV_LOG_INFO, "lavfi.scd.score: ...")` messages.
    pub log: Vec<String>,
    /// Metadata values written for the last frame.
    pub last_mafd: Option<String>,
    pub last_score: Option<String>,
    pub last_time: Option<String>,
    configured: bool,
}

impl SCDetFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 10.0,
            sc_pass: false,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            bitdepth: 0,
            prev_mafd: 0.0,
            scene_score: 0.0,
            prev_picref: None,
            log: Vec::new(),
            last_mafd: None,
            last_score: None,
            last_time: None,
            configured: false,
        });
        walk_opts(args, &["threshold", "sc_pass"], |k, v| {
            match k {
                "threshold" | "t" => s.threshold = parse_double_opt(v, 0.0, 100.0)?,
                "sc_pass" | "s" => s.sc_pass = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `get_scene_score()`.
    fn get_scene_score(&mut self, frame: &AVFrame) -> f64 {
        let mut ret = 0.0f64;
        if let Some(prev) = &self.prev_picref {
            if frame.height == prev.height && frame.width == prev.width {
                let mut sad = 0u64;
                let mut count = 0u64;
                for plane in 0..self.nb_planes.max(0) as usize {
                    let w = self.width[plane];
                    let h = self.height[plane];
                    let la = prev.linesize[plane].max(0) as usize;
                    let lb = frame.linesize[plane].max(0) as usize;
                    let plane_sad = scene_sad8(prev.plane(plane), la, frame.plane(plane), lb, w, h);
                    sad += plane_sad;
                    count += (w as u64) * (h as u64);
                }
                let mafd = sad as f64 * 100.0 / count as f64 / ((1u64 << self.bitdepth) as f64);
                let diff = (mafd - self.prev_mafd).abs();
                // C: av_clipf() takes float arguments, so the result is
                // rounded to single precision and back.
                ret = f64::from(av_clipf(ffmin_f64(mafd, diff) as f32, 0.0, 100.0));
                self.prev_mafd = mafd;
            }
        }
        self.prev_picref = av_frame_clone(frame);
        ret
    }

    fn set_meta(frame: &mut AVFrame, key: &str, value: &str) {
        av_dict_set(&mut frame.metadata, Some(key), Some(value), 0);
    }

    /// The `activate()` body: returns `Some(frame)` when the frame is
    /// forwarded and `None` when `sc_pass` drops it.
    pub fn process(&mut self, link: &Link, mut frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.scene_score = self.get_scene_score(&frame);
        let mafd = c_printf_f64_prec(self.prev_mafd, 3);
        Self::set_meta(&mut frame, "lavfi.scd.mafd", &mafd);
        self.last_mafd = Some(mafd);
        let score = c_printf_f64_prec(self.scene_score, 3);
        Self::set_meta(&mut frame, "lavfi.scd.score", &score);
        self.last_score = Some(score);

        self.last_time = None;
        if self.scene_score >= self.threshold {
            let t = av_ts_make_time_string(frame.pts, link.time_base);
            self.log.push(format!(
                "lavfi.scd.score: {:.3}, lavfi.scd.time: {}",
                self.scene_score, t
            ));
            Self::set_meta(&mut frame, "lavfi.scd.time", &t);
            self.last_time = Some(t);
        }
        if self.sc_pass && self.scene_score < self.threshold {
            return Ok(None);
        }
        Ok(Some(frame))
    }
}

impl FilterInstance for SCDetFilter {
    fn name(&self) -> &str {
        "scdet"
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
        if !named_in(&d, SCDET_FORMATS8) {
            return Err(EINVAL);
        }
        let is_yuv = d.flags & AV_PIX_FMT_FLAG_RGB == 0
            && d.flags & AV_PIX_FMT_FLAG_PLANAR != 0
            && d.nb_components >= 3;
        self.bitdepth = d.comp[0].depth + d.comp[0].shift;
        self.nb_planes = if is_yuv {
            1
        } else {
            av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)?
        };
        for plane in 0..4 {
            let line_size =
                av_image_get_linesize(link.format, link.w, plane).map_err(|_| EINVAL)?;
            self.width[plane] = (line_size >> i32::from(self.bitdepth > 8)).max(0) as usize;
            let shift = if plane == 1 || plane == 2 {
                d.log2_chroma_h
            } else {
                0
            };
            self.height[plane] = (link.h >> shift).max(0) as usize;
        }
        self.configured = true;
        Ok(())
    }

    /// Returns `EAGAIN` when `sc_pass` drops the frame (no output).
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.process(link, frame)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

// ============================================================== readvitc

const LINE_DATA_SIZE: usize = 9;

/// 8-bit members of `vf_readvitc.c`'s `pixel_fmts[]` (the whole list).
pub const READVITC_FORMATS8: &[&str] = &[
    "gray", "nv12", "nv16", "nv21", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p",
    "yuv444p", "yuva420p", "yuva422p", "yuva444p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj440p",
    "yuvj444p",
];

/// `get_vitc_crc()`.
fn get_vitc_crc(line: &[u8; LINE_DATA_SIZE]) -> u8 {
    let mut crc: u8;
    crc = 0x01 | (line[0] << 2);
    crc ^= (line[0] >> 6) | 0x04 | (line[1] << 4);
    crc ^= (line[1] >> 4) | 0x10 | (line[2] << 6);
    crc ^= (line[2] >> 2) | 0x40;
    crc ^= line[3];
    crc ^= 0x01 | (line[4] << 2);
    crc ^= (line[4] >> 6) | 0x04 | (line[5] << 4);
    crc ^= (line[5] >> 4) | 0x10 | (line[6] << 6);
    crc ^= (line[6] >> 2) | 0x40;
    crc ^= line[7];
    crc ^= 0x01;
    // rotate byte right by two bits
    crc.rotate_right(2)
}

/// `get_pit_avg3()`.
fn get_pit_avg3(line: &[u8], i: usize) -> u8 {
    let a = line.get(i.wrapping_sub(1)).copied().unwrap_or(0);
    let b = line.get(i).copied().unwrap_or(0);
    let c = line.get(i + 1).copied().unwrap_or(0);
    (((u32::from(a) + u32::from(b) + u32::from(c)) / 3) & 0xff) as u8
}

/// `bcd2uint()`.
fn bcd2uint(high: u8, low: u8) -> u32 {
    if high > 9 || low > 9 {
        return 0;
    }
    10 * u32::from(high) + u32::from(low)
}

/// `vf_readvitc.c` - read the vertical interval timecode into metadata.
pub struct ReadVitcFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `scan_max` (default 45, range -1..INT_MAX).
    pub scan_max: i32,
    /// `thr_b` (default 0.2, range 0..1).
    pub thr_b: f64,
    /// `thr_w` (default 0.6, range 0..1).
    pub thr_w: f64,
    threshold_black: i32,
    threshold_white: i32,
    threshold_gray: i32,
    grp_width: i32,
    line_data: [u8; LINE_DATA_SIZE],
    /// `lavfi.readvitc.found` of the last frame ("1"/"0").
    pub found: bool,
    /// `lavfi.readvitc.tc_str` of the last frame, if found.
    pub tc_str: Option<String>,
}

impl ReadVitcFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            scan_max: 45,
            thr_b: 0.2,
            thr_w: 0.6,
            threshold_black: 0,
            threshold_white: 0,
            threshold_gray: 0,
            grp_width: 0,
            line_data: [0; LINE_DATA_SIZE],
            found: false,
            tc_str: None,
        });
        walk_opts(args, &["scan_max", "thr_b", "thr_w"], |k, v| {
            match k {
                "scan_max" => {
                    s.scan_max = parse_int_opt(v, -1.0, f64::from(i32::MAX))? as i32;
                }
                "thr_b" => s.thr_b = parse_double_opt(v, 0.0, 1.0)?,
                "thr_w" => s.thr_w = parse_double_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): thresholds are truncated to int from the double products.
        s.threshold_black = (s.thr_b * f64::from(u8::MAX)) as i32;
        s.threshold_white = (s.thr_w * f64::from(u8::MAX)) as i32;
        if s.threshold_black > s.threshold_white {
            // C: av_log(AV_LOG_WARNING, ...) then EINVAL.
            return Err(EINVAL);
        }
        s.threshold_gray = s.threshold_white - ((s.threshold_white - s.threshold_black) / 2);
        Ok(s)
    }

    /// `read_vitc_line()`.
    fn read_vitc_line(&mut self, src: &[u8], line_size: usize, width: i32, height: i32) -> bool {
        let mut height = height;
        if self.scan_max >= 0 {
            height = height.min(self.scan_max);
        }
        for y in 0..height.max(0) as usize {
            let base = y * line_size;
            if base >= src.len() {
                break;
            }
            self.line_data = [0; LINE_DATA_SIZE];
            let mut grp_index = 0usize;
            let mut x: i32 = 0;
            while x < width && grp_index < LINE_DATA_SIZE {
                // search next sync pattern
                while x < width && i32::from(src[base + x as usize]) < self.threshold_white {
                    x += 1;
                }
                while x < width && i32::from(src[base + x as usize]) > self.threshold_black {
                    x += 1;
                }
                // step back a half pit
                x = ffmax_i32(x - ((self.grp_width + 10) / 20), 1);
                let grp_start_pos = x;
                if grp_start_pos + self.grp_width > width {
                    break; // not enough pixels for reading a whole pit group
                }
                let pit_value = get_pit_avg3(src, base + x as usize);
                if i32::from(pit_value) < self.threshold_white {
                    break; // first sync bit mismatch
                }
                x = grp_start_pos + (self.grp_width / 10);
                let pit_value = get_pit_avg3(src, base + x as usize);
                if i32::from(pit_value) > self.threshold_black {
                    break; // second sync bit mismatch
                }
                for pit_index in 0..8 {
                    x = grp_start_pos + (((pit_index + 2) * self.grp_width) / 10);
                    let pit_value = get_pit_avg3(src, base + x as usize);
                    if i32::from(pit_value) > self.threshold_gray {
                        self.line_data[grp_index] |= 1 << pit_index;
                    }
                }
                grp_index += 1;
            }
            if grp_index == LINE_DATA_SIZE && get_vitc_crc(&self.line_data) == self.line_data[8] {
                return true;
            }
        }
        false
    }

    /// `make_vitc_tc_string()`.
    fn make_vitc_tc_string(&self) -> String {
        let line = &self.line_data;
        let hh = bcd2uint(line[7] & 0x03, line[6] & 0x0f);
        let mm = bcd2uint(line[5] & 0x07, line[4] & 0x0f);
        let ss = bcd2uint(line[3] & 0x07, line[2] & 0x0f);
        let ff = bcd2uint(line[1] & 0x03, line[0] & 0x0f);
        let drop = line[1] & 0x04;
        format!(
            "{hh:02}:{mm:02}:{ss:02}{}{ff:02}",
            if drop != 0 { ';' } else { ':' }
        )
    }
}

impl FilterInstance for ReadVitcFilter {
    fn name(&self) -> &str {
        "readvitc"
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
        if !named_in(&d, READVITC_FORMATS8) {
            return Err(EINVAL);
        }
        self.grp_width = link.w * 5 / 48;
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        let linesize = frame.linesize[0].max(0) as usize;
        let data = frame.plane(0).to_vec();
        let found = self.read_vitc_line(&data, linesize, link.w, link.h);
        self.found = found;
        av_dict_set(
            &mut frame.metadata,
            Some("lavfi.readvitc.found"),
            Some(if found { "1" } else { "0" }),
            0,
        );
        if found {
            let tc = self.make_vitc_tc_string();
            av_dict_set(
                &mut frame.metadata,
                Some("lavfi.readvitc.tc_str"),
                Some(&tc),
                0,
            );
            self.tc_str = Some(tc);
        } else {
            self.tc_str = None;
        }
        Ok(frame)
    }
}

// ====================================================== photosensitivity

const MAX_FRAMES: usize = 240;
const GRID_SIZE: usize = 8;
const NUM_CHANNELS: usize = 3;
const NUM_CELLS: usize = GRID_SIZE * GRID_SIZE;

/// `PhotosensitivityFrame`: the 8x8 grid of sampled RGB averages (the C has
/// a 4th unused channel).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct PhotosensitivityFrame {
    pub grid: [[[u8; 4]; GRID_SIZE]; GRID_SIZE],
}

/// `vf_photosensitivity.c` - attenuate frames that could trigger
/// photosensitive epilepsy.
pub struct PhotoSensitivityFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `frames`/`f` (default 30, range 2..240).
    pub frames: i32,
    /// `threshold`/`t` (default 1, range 0.1..FLT_MAX).
    pub threshold_multiplier: f32,
    /// `skip` (default 1, range 1..1024).
    pub skip: i32,
    /// `bypass` (default 0).
    pub bypass: bool,
    /// `blend` (default 1, range 0..1).
    pub blend_factor: f32,
    badness_threshold: i32,
    history: [i32; MAX_FRAMES],
    history_pos: usize,
    history_size: usize,
    last_frame_e: PhotosensitivityFrame,
    last_frame_av: Option<AVFrame>,
    /// `av_log(AV_LOG_VERBOSE, ...)` messages.
    pub log: Vec<String>,
    /// Metadata values written for the last output frame.
    pub last_metadata: Vec<(String, String)>,
    configured: bool,
}

impl PhotoSensitivityFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frames: 30,
            threshold_multiplier: 1.0,
            skip: 1,
            bypass: false,
            blend_factor: 1.0,
            badness_threshold: 0,
            history: [0; MAX_FRAMES],
            history_pos: 0,
            history_size: 0,
            last_frame_e: PhotosensitivityFrame::default(),
            last_frame_av: None,
            log: Vec::new(),
            last_metadata: Vec::new(),
            configured: false,
        });
        walk_opts(
            args,
            &["frames", "threshold", "skip", "bypass", "blend"],
            |k, v| {
                match k {
                    "frames" | "f" => s.frames = parse_int_opt(v, 2.0, MAX_FRAMES as f64)? as i32,
                    "threshold" | "t" => {
                        s.threshold_multiplier = parse_float_opt(v, 0.1, f64::from(f32::MAX))?;
                    }
                    "skip" => s.skip = parse_int_opt(v, 1.0, 1024.0)? as i32,
                    "bypass" => s.bypass = parse_bool_opt(v)?,
                    "blend" => s.blend_factor = parse_float_opt(v, 0.0, 1.0)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `convert_frame_partial()` (single job): average RGB over each grid
    /// cell, sampling every `skip` pixels.
    fn convert_frame(&self, in_frame: &AVFrame, out: &mut PhotosensitivityFrame, skip: i32) {
        let width = in_frame.width;
        let height = in_frame.height;
        let linesize = in_frame.linesize[0].max(0) as usize;
        let data = in_frame.plane(0);
        let skip = skip.max(1);
        for cell in 0..NUM_CELLS {
            let gx = cell % GRID_SIZE;
            let gy = cell / GRID_SIZE;
            let x0 = width * gx as i32 / GRID_SIZE as i32;
            let x1 = width * (gx as i32 + 1) / GRID_SIZE as i32;
            let y0 = height * gy as i32 / GRID_SIZE as i32;
            let y1 = height * (gy as i32 + 1) / GRID_SIZE as i32;
            let mut sum = [0i32; NUM_CHANNELS];
            let mut y = y0;
            while y < y1 {
                let mut x = x0;
                while x < x1 {
                    let idx = y as usize * linesize + x as usize * NUM_CHANNELS;
                    if idx + NUM_CHANNELS <= data.len() {
                        for c in 0..NUM_CHANNELS {
                            sum[c] += i32::from(data[idx + c]);
                        }
                    }
                    x += skip;
                }
                y += skip;
            }
            let area = ((x1 - x0 + skip - 1) / skip) * ((y1 - y0 + skip - 1) / skip);
            for c in 0..NUM_CHANNELS {
                if area != 0 {
                    sum[c] /= area;
                }
                out.grid[gy][gx][c] = sum[c] as u8;
            }
        }
    }

    /// `get_badness()`.
    fn get_badness(a: &PhotosensitivityFrame, b: &PhotosensitivityFrame) -> i32 {
        let mut badness = 0i32;
        for c in 0..NUM_CHANNELS {
            for y in 0..GRID_SIZE {
                for x in 0..GRID_SIZE {
                    badness += (i32::from(a.grid[y][x][c]) - i32::from(b.grid[y][x][c])).abs();
                }
            }
        }
        badness
    }

    /// `blend_frame_partial()` (single job): blend source into target.
    fn blend_frame(target: &mut AVFrame, source: &AVFrame, factor: f32) {
        let s_mul = (factor * 0x100 as f32) as u16;
        let t_mul = 0x100u16.wrapping_sub(s_mul);
        let width = target.width.max(0) as usize * NUM_CHANNELS;
        for y in 0..target.height.max(0) as usize {
            let t_off = y * target.linesize[0].max(0) as usize;
            let s_off = y * source.linesize[0].max(0) as usize;
            let t_plane = target.plane_mut(0);
            let s_plane = source.plane(0);
            for x in 0..width {
                let ti = t_off + x;
                let si = s_off + x;
                if ti < t_plane.len() && si < s_plane.len() {
                    let t = i32::from(t_plane[ti]);
                    let s = i32::from(s_plane[si]);
                    t_plane[ti] = ((t * i32::from(t_mul) + s * i32::from(s_mul)) >> 8) as u8;
                }
            }
        }
    }

    fn set_meta(&mut self, metadata: &mut Option<rustmpeg_util::AVDictionary>, key: &str, v: f32) {
        let value = c_printf_f32(v);
        av_dict_set(metadata, Some(key), Some(&value), 0);
        self.last_metadata.push((key.to_string(), value));
    }
}

impl FilterInstance for PhotoSensitivityFilter {
    fn name(&self) -> &str {
        "photosensitivity"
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
        if !named_in(&d, PHOTOSENSITIVITY_FORMATS8) {
            return Err(EINVAL);
        }
        // C: (int)(GRID_SIZE * GRID_SIZE * 4 * 256 * threshold / 128)
        let v = (NUM_CELLS * 4 * 256) as f32 * self.threshold_multiplier / 128.0;
        self.badness_threshold = v as i32;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, in_frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut this_badness: i32;
        let fixed_badness: i32;
        let current_badness: i32;
        let badness_threshold: i32;

        // weighted moving average
        if self.history_size != 0 {
            let ring = self.frames.max(1) as usize;
            let mut cur = 0i32;
            let start = self.frames + self.history_pos as i32 - self.history_size as i32;
            for i in 1..self.history_size {
                let idx = ((start + i as i32) as usize) % ring;
                cur += (i as i32).wrapping_mul(self.history[idx]);
            }
            current_badness = cur / self.history_size as i32;
            badness_threshold = self
                .badness_threshold
                .wrapping_mul(self.history_size as i32);
        } else {
            current_badness = 0;
            badness_threshold = i32::MAX;
        }

        let mut ef = PhotosensitivityFrame::default();
        self.convert_frame(&in_frame, &mut ef, self.skip);
        this_badness = Self::get_badness(&ef, &self.last_frame_e);
        let new_badness = current_badness.wrapping_add(this_badness);
        self.log.push(format!(
            "badness: {:6} -> {:6} / {:6} ({:3}% - {})",
            current_badness,
            new_badness,
            badness_threshold,
            100i32.wrapping_mul(new_badness) / badness_threshold,
            if new_badness < badness_threshold {
                "OK"
            } else {
                "EXCEEDED"
            }
        ));

        let in_frame = in_frame;
        let factor: f32;
        let src: AVFrame;
        if new_badness < badness_threshold || self.last_frame_av.is_none() || self.bypass {
            factor = 1.0;
            self.last_frame_av = Some(in_frame.clone_ref());
            self.last_frame_e = ef;
            fixed_badness = new_badness;
            // C keeps `src = in` while `in` stays alive; a refcounted clone
            // is the Rust equivalent.
            src = in_frame.clone_ref();
        } else {
            let denom = new_badness.wrapping_sub(current_badness);
            factor = (badness_threshold.wrapping_sub(current_badness) as f32) / denom as f32
                * self.blend_factor;
            if factor <= 0.0 {
                // just duplicate the frame
                this_badness = 0;
                fixed_badness = current_badness;
                src = self.last_frame_av.as_ref().expect("frame").clone_ref();
            } else {
                let mut lf = self.last_frame_av.take().expect("frame");
                let _ = av_frame_make_writable(&mut lf);
                Self::blend_frame(&mut lf, &in_frame, factor);
                self.convert_frame(&lf, &mut ef, self.skip);
                this_badness = Self::get_badness(&ef, &self.last_frame_e);
                fixed_badness = current_badness.wrapping_add(this_badness);
                self.log.push(format!(
                    "  fixed: {:6} -> {:6} / {:6} ({:3}%) factor={:5.3}",
                    current_badness,
                    fixed_badness,
                    badness_threshold,
                    100i32.wrapping_mul(new_badness) / badness_threshold,
                    factor
                ));
                self.last_frame_e = ef;
                self.last_frame_av = Some(lf.clone_ref());
                src = lf;
            }
        }
        self.history[self.history_pos] = this_badness;
        self.history_pos = (self.history_pos + 1) % self.frames.max(1) as usize;
        if self.history_size < self.frames.max(1) as usize {
            self.history_size += 1;
        }

        let mut out = AVFrame::new();
        out.format = in_frame.format;
        out.width = in_frame.width;
        out.height = in_frame.height;
        if rustmpeg_util::av_frame_get_buffer(&mut out, 0) < 0 {
            return Err(EINVAL);
        }
        av_frame_copy_props(&mut out, &in_frame);
        self.last_metadata.clear();
        let bt = badness_threshold as f32;
        let new_badness_f = new_badness as f32;
        let fixed_badness_f = fixed_badness as f32;
        let this_badness_f = this_badness as f32;
        self.set_meta(
            &mut out.metadata,
            "lavfi.photosensitivity.badness",
            new_badness_f / bt,
        );
        self.set_meta(
            &mut out.metadata,
            "lavfi.photosensitivity.fixed-badness",
            fixed_badness_f / bt,
        );
        self.set_meta(
            &mut out.metadata,
            "lavfi.photosensitivity.frame-badness",
            this_badness_f / bt,
        );
        self.set_meta(&mut out.metadata, "lavfi.photosensitivity.factor", factor);
        av_frame_copy(&mut out, &src);
        Ok(out)
    }
}

/// 8-bit members of `vf_photosensitivity.c`'s `FILTER_PIXFMTS` (the whole
/// list).
pub const PHOTOSENSITIVITY_FORMATS8: &[&str] = &["rgb24", "bgr24"];

// === end ===

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blockdetect_defaults_and_positional() {
        let f = BlockDetectFilter::parse("").unwrap();
        assert_eq!((f.period_min, f.period_max, f.planes), (3, 24, 1));
        let f = BlockDetectFilter::parse("5:10:3").unwrap();
        assert_eq!((f.period_min, f.period_max, f.planes), (5, 10, 3));
        assert!(BlockDetectFilter::parse("period_min=1").is_err());
        assert!(BlockDetectFilter::parse("planes=16").is_err());
    }

    #[test]
    fn blurdetect_defaults_and_positional() {
        let f = BlurDetectFilter::parse("").unwrap();
        assert_eq!(f.radius, 50);
        assert_eq!(f.block_pct, 80);
        assert_eq!((f.block_width, f.block_height, f.planes), (-1, -1, 1));
        assert_eq!(f.high.to_bits(), ((30.0f64 / 255.0) as f32).to_bits());
        assert_eq!(f.low.to_bits(), ((15.0f64 / 255.0) as f32).to_bits());
        // init() thresholds: (float * 255. + .5) truncated.
        assert_eq!(f.low_u8, 15);
        assert_eq!(f.high_u8, 30);
        let f = BlurDetectFilter::parse("0.2:0.05:10:50:16:8:7").unwrap();
        assert_eq!(f.radius, 10);
        assert_eq!((f.block_width, f.block_height, f.planes), (16, 8, 7));
        assert!(BlurDetectFilter::parse("radius=0").is_err());
    }

    #[test]
    fn scdet_defaults_and_aliases() {
        let f = SCDetFilter::parse("").unwrap();
        assert_eq!(f.threshold, 10.0);
        assert!(!f.sc_pass);
        let f = SCDetFilter::parse("t=2.5:s=1").unwrap();
        assert_eq!(f.threshold, 2.5);
        assert!(f.sc_pass);
        assert!(SCDetFilter::parse("threshold=101").is_err());
    }

    #[test]
    fn readvitc_threshold_truncation() {
        let f = ReadVitcFilter::parse("").unwrap();
        // init() truncates the double products to int: 0.2 * 255 = 51.0,
        // 0.6 * 255 = 153.0, gray = 153 - (153 - 51) / 2 = 102.
        assert_eq!(f.threshold_black, 51);
        assert_eq!(f.threshold_white, 153);
        assert_eq!(f.threshold_gray, 102);
        // A fractional product truncates instead of rounding.
        let f = ReadVitcFilter::parse("thr_b=0.3:thr_w=0.61").unwrap();
        assert_eq!(f.threshold_black, (0.3f64 * 255.0) as i32);
        assert_eq!(f.threshold_white, (0.61f64 * 255.0) as i32);
        assert_eq!(f.scan_max, 45);
        assert!(ReadVitcFilter::parse("thr_b=0.8:thr_w=0.2").is_err());
    }

    #[test]
    fn photosensitivity_defaults_and_aliases() {
        let f = PhotoSensitivityFilter::parse("").unwrap();
        assert_eq!(f.frames, 30);
        assert_eq!(f.skip, 1);
        assert!(!f.bypass);
        assert_eq!(f.blend_factor, 1.0);
        let f = PhotoSensitivityFilter::parse("f=20:t=2:skip=4:bypass=1:blend=0.5").unwrap();
        assert_eq!(f.frames, 20);
        assert_eq!(f.skip, 4);
        assert!(f.bypass);
        assert_eq!(f.blend_factor, 0.5);
        assert!(PhotoSensitivityFilter::parse("frames=1").is_err());
    }
}
