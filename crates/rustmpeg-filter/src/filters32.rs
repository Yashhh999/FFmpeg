//! Filter batch 32: estdif, histogram/thistogram, mpdecimate, shufflepixels
//! and siti (wave-88).
//!
//! Clean-room ports of `libavfilter/vf_estdif.c`,
//! `libavfilter/vf_histogram.c`, `libavfilter/vf_mpdecimate.c`,
//! `libavfilter/vf_shufflepixels.c` and `libavfilter/vf_siti.c` against
//! FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`estdif`, `histogram`/`thistogram`,
//! `mpdecimate`, `shufflepixels`, `siti`). All are single-input filters with
//! 8-bit paths and deterministic pixel math (shufflepixels' default seed is
//! upstream-random; tests pass an explicit seed).
//!
//! Rejected candidates from the wave pool: `vf_waveform.c`,
//! `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`, `vf_find_rect.c`,
//! `vf_tonemap.c`, `vf_ciescope.c`, `vf_datascope.c`, `vf_grayworld.c`,
//! `vf_exposure.c`, `vf_hsvkey.c`, `vf_hqx.c` and `vf_sab.c` (same reasons as
//! the earlier batches); `vf_pp.c` (libpostproc dependency);
//! `vf_tmidequalizer.c` (documented reject in batch 30: float histogram
//! equalizer); `vf_bwdif.c` (shares `yadif_common.c` with the already-ported
//! `vf_yadif.c` and needs `bwdifdsp.c`); `vf_owdenoise.c`/`vf_fftdnoiz.c`/
//! `vf_fftfilt.c` (require the libavutil FFT); `vf_palettegen.c`/
//! `vf_paletteuse.c` (median cut + k-d tree + eight ditherers);
//! `vf_xfade.c`/`vf_v360.c`/`vf_vaguedenoiser.c` (very large); `vf_stack.c`/
//! `vf_mergeplanes.c`/`vf_framepack.c` (multi-input plumbing beyond the
//! single-link harness); `vf_vif.c`/`vf_xpsnr.c`/`vf_psnr.c`/`vf_corr.c`/
//! `vf_identity.c` (float metric internals); `vf_uspp.c`/`vf_fspp.c` (DSP
//! tables); `vf_pullup.c`/`vf_fieldmatch.c`/`vf_decimate.c`/`vf_idet.c`/
//! `vf_mestimate.c` (heavy state machines).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `siti`:
//!   - `print_summary` (bool, default 0, range 0..1).
//! * `mpdecimate`:
//!   - `max` (int, default 0, range INT_MIN..INT_MAX).
//!   - `keep` (int, default 0, range 0..INT_MAX).
//!   - `hi` (int, default 64*12, range INT_MIN..INT_MAX).
//!   - `lo` (int, default 64*5, range INT_MIN..INT_MAX).
//!   - `frac` (float, default 0.33, range 0..1).
//!   - `mode` (int, default 0, range 0..1).
//!   - `min` (int, default 1, range 1..INT_MAX).
//!   - Positional: `max keep hi lo frac mode min`.
//! * `shufflepixels`:
//!   - `direction`/`d` (int, default 0, range 0..1, unit `dir`):
//!     `forward`=0, `inverse`=1.
//!   - `mode`/`m` (int, default 0, range 0..2, unit `mode`):
//!     `horizontal`=0, `vertical`=1, `block`=2.
//!   - `width`/`w` (int, default 10, range 1..8000).
//!   - `height`/`h` (int, default 10, range 1..8000).
//!   - `seed`/`s` (int64, default -1, range -1..UINT_MAX).
//!   - Positional: `direction mode width height seed`.
//! * `estdif`:
//!   - `mode` (int, default `field`=1, range 0..1, unit `mode`):
//!     `frame`=0, `field`=1.
//!   - `parity` (int, default `auto`=-1, range -1..1, unit `parity`):
//!     `auto`=-1, `tff`=0, `bff`=1.
//!   - `deint` (int, default `all`=0, range 0..1, unit `deint`):
//!     `all`=0, `interlaced`=1.
//!   - `rslope` (int, default 1, range 1..15).
//!   - `redge` (int, default 2, range 0..15).
//!   - `ecost` (int, default 2, range 0..50).
//!   - `mcost` (int, default 1, range 0..50).
//!   - `dcost` (int, default 1, range 0..50).
//!   - `interp` (int, default `4p`=1, range 0..2, unit `interp`):
//!     `2p`=0, `4p`=1, `6p`=2.
//!   - Positional: `mode parity deint rslope redge ecost mcost dcost interp`.
//! * `histogram`:
//!   - `level_height` (int, default 200, range 50..2048).
//!   - `scale_height` (int, default 12, range 0..40).
//!   - `display_mode`/`d` (int, default `stack`=2, range 0..2, unit
//!     `display_mode`): `overlay`=0, `parade`=1, `stack`=2.
//!   - `levels_mode`/`m` (int, default `linear`=0, range 0..1, unit
//!     `levels_mode`): `linear`=0, `logarithmic`=1.
//!   - `components`/`c` (int, default 7, range 1..15).
//!   - `fgopacity`/`f` (float, default 0.7, range 0..1).
//!   - `bgopacity`/`b` (float, default 0.5, range 0..1).
//!   - `colors_mode`/`l` (int, default `whiteonblack`=0, range 0..9, unit
//!     `colors_mode`): `whiteonblack`=0, `blackonwhite`=1, `whiteongray`=2,
//!     `blackongray`=3, `coloronblack`=4, `coloronwhite`=5, `colorongray`=6,
//!     `blackoncolor`=7, `whiteoncolor`=8, `grayoncolor`=9.
//!   - Positional: `level_height scale_height display_mode levels_mode
//!     components fgopacity bgopacity colors_mode`.
//! * `thistogram` (same file, temporal variant):
//!   - `width`/`w` (int, default 0, range 0..8192).
//!   - the common options above, plus `bgopacity` default 0.9,
//!     `envelope`/`e` (bool, default 0, range 0..1),
//!     `ecolor`/`ec` (color, default `gold`) and
//!     `slide` (int, default `replace`=1, range 0..4, unit `slide`):
//!     `frame`=0, `replace`=1, `scroll`=2, `rscroll`=3, `picture`=4.
//!   - Positional: `width display_mode levels_mode components bgopacity
//!     envelope ecolor slide`.
//!
//! # Pixel formats
//!
//! * `siti`: the 8-bit members of its `pix_fmts[]`: `yuv420p yuv422p
//!   yuvj420p yuvj422p`.
//! * `mpdecimate`: its whole list is 8-bit: `yuv444p yuv422p yuv420p
//!   yuv411p yuv410p yuv440p yuvj444p yuvj422p yuvj420p yuvj440p yuva420p
//!   gbrp yuva444p yuva422p`.
//! * `shufflepixels`: the 8-bit members of its list: `gray8 yuv444p
//!   yuva444p gbrp gbrap`.
//! * `estdif`: the 8-bit members of its list: `yuv410p yuv411p yuv420p
//!   yuv422p yuv440p yuv444p yuvj444p yuvj440p yuvj422p yuvj420p yuvj411p
//!   yuva420p yuva422p yuva444p gbrp gbrap gray8`.
//! * `histogram`/`thistogram`: the 8-bit members of `levels_in_pix_fmts`
//!   (`yuva420p yuv420p yuvj420p yuva422p yuv422p yuvj422p yuv411p yuvj411p
//!   yuv440p yuv410p yuva444p yuv444p yuvj444p gbrap gbrp gray8`). The
//!   output format is `yuv444p`/`yuva444p` for YUV input and `gbrp`/`gbrap`
//!   for RGB (GBRP) input, picked exactly like `query_formats` + `pick_format`.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `siti`'s `CONVOLVE(16)`/`CALCULATE(16)` (yuv420p10/yuv422p10 inputs),
//!   `shufflepixels`' `SHUFFLE_*(16, uint16_t)` (9..16-bit formats),
//!   `estdif`'s `interpolate_16` (9..16-bit formats), `histogram`'s 16-bit
//!   component loops (9/10/12-bit inputs/outputs). Such formats are rejected
//!   at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the oracle
//!   setting). `process_command` runtime updates (estdif options,
//!   shufflepixels has none) and timeline `is_disabled` handling are not
//!   modelled by this crate's filter API: options apply at configure time.
//! * `estdif` delays one frame and outputs it when the next arrives (the C
//!   `prev` queue); two frames are emitted per input in the default
//!   `mode=field`, one in `mode=frame`. At EOF the C clones the pending frame
//!   and filters it once more (twice for `mode=field`); [`EstdifFilter::flush`]
//!   reproduces that. The output frame rate is not modelled ([`Link`] has no
//!   frame rate); [`EstdifFilter::frame_rate`] carries it for the EOF PTS
//!   calculation (default 1/1, matching the oracle inputs).
//! * `mpdecimate` drops frames: the [`FilterInstance`] path reports a dropped
//!   frame as `EAGAIN`, the [`StreamFilter`] path returns an empty vector.
//! * `shufflepixels`' default `seed=-1` is upstream-random
//!   ([`av_get_random_seed`] stand-in, non-reproducible); tests pass an
//!   explicit seed. The C map arrays are written past the logical `w*h` area
//!   for the inverse direction when a block does not divide the frame (only
//!   into cells the shuffle never reads); the port allocates slack so the
//!   bytes read are identical without out-of-bounds writes.
//! * `histogram`'s output is a fresh frame per input whose size depends only
//!   on the options (`histogram_size * ...` by `(level_height +
//!   scale_height) * ...`); `thistogram` keeps one persistent output frame
//!   and implements the `slide` modes. Upstream emits clones that share that
//!   buffer (later writes are visible in earlier outputs once an encoder
//!   queues them); this crate's `AVBuffer` is copy-on-write, so emitted
//!   frames are stable snapshots of the state at emission time - the filter's
//!   logical per-frame output. `histogram`'s `levels_mode=logarithmic` path
//!   uses `log2` (oracle-verified byte-exactly for the tested inputs; the last
//!   ulp may differ between libm and Rust implementations - the default
//!   linear path is exact integer math).
//! * `siti` is metadata-only (`AVFILTER_FLAG_METADATA_ONLY`): frames are
//!   forwarded untouched and `lavfi.siti.si`/`lavfi.siti.ti` are written to
//!   the frame dictionary as `%0.2f` strings. The float pipeline mirrors the
//!   C literally (double Sobel sums, float gradients, double mean with
//!   float-squared deviations). The summary log is exposed as
//!   [`SitiFilter::summary`].
//! * `histogram`'s `AV_OPT_TYPE_COLOR` option (`thistogram`'s `ecolor`) uses
//!   the crate-wide `av_parse_color` port; `fgopacity`/`bgopacity` are
//!   multiplied by 255 and truncated to `uint8_t` exactly like the C.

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

use crate::filters14::AvLfg;
use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, av_clip, av_dict_set, av_frame_copy_props,
    av_image_fill_linesizes, av_parse_color, av_pix_fmt_count_planes, av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;
const ENOMEM: i32 = -12;

const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_JPEG: i32 = 2;
const AVCOL_RANGE_NB: i32 = 6;

/// `AV_PIX_FMT_YUVJ422P` (pixfmt.h value; the util crate only names a few).
const AV_PIX_FMT_YUVJ422P: i32 = 13;

const AV_FRAME_FLAG_INTERLACED: i32 = frame_flag::INTERLACED;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = frame_flag::TOP_FIELD_FIRST;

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

/// `AV_OPT_TYPE_INT64` value parsing.
fn parse_int64_opt(s: &str, min: i64, max: i64) -> Result<i64, i32> {
    let v = parse_f64(s)?;
    if v < min as f64 || v > max as f64 {
        return Err(EINVAL);
    }
    Ok(v.round_ties_even() as i64)
}

/// `AV_OPT_TYPE_FLOAT`/`DOUBLE` value parsing (range checked as a double).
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

/// `av_clip_uintp2_c` (libavutil/common.h).
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    let mask = (1i32 << p) - 1;
    if a & !mask != 0 {
        ((!a >> 31) & mask) as u32
    } else {
        a as u32
    }
}

// ================================================================= siti
//
// `vf_siti.c`: compute Spatial Information (Sobel gradient standard
// deviation) and Temporal Information (frame-difference standard deviation)
// and attach them to the frame metadata. The frame is forwarded untouched.

/// 8-bit members of `vf_siti.c`'s `pix_fmts[]` (10-bit YUV is skipped).
pub const SITI_FORMATS8: &[&str] = &["yuv420p", "yuv422p", "yuvj420p", "yuvj422p"];

const X_FILTER: [i32; 9] = [1, 0, -1, 2, 0, -2, 1, 0, -1];
const Y_FILTER: [i32; 9] = [1, 2, 1, 0, 0, 0, -1, -2, -1];

/// Determine whether the video is in full or limited range. If not
/// defined, assume limited (except for the YUVJ pixel formats).
fn siti_is_full_range(frame: &AVFrame) -> bool {
    if frame.color_range == AVCOL_RANGE_UNSPECIFIED || frame.color_range == AVCOL_RANGE_NB {
        return frame.format == AV_PIX_FMT_YUVJ420P || frame.format == AV_PIX_FMT_YUVJ422P;
    }
    frame.color_range == AVCOL_RANGE_JPEG
}

/// Check frame's color range and convert to full range if needed.
fn siti_convert_full_range(factor: i32, y: u16) -> u16 {
    let shift = 16 * factor;
    let limit_upper = 235 * factor - shift;
    let full_upper = 256 * factor - 1;
    let y = i32::from(y);
    let limit_y = (y - shift).max(0).min(limit_upper);
    (full_upper * limit_y / limit_upper) as u16
}

/// Applies the Sobel convolution (8-bit instantiation of `CONVOLVE`).
fn siti_convolve_sobel(
    src: &[u8],
    dst: &mut [f32],
    linesize: i32,
    width: i32,
    height: i32,
    full_range: bool,
) {
    let stride = linesize;
    let factor = 1;
    for j in 1..(height - 1) {
        for i in 1..(width - 1) {
            let mut x_conv_sum = 0.0f64;
            let mut y_conv_sum = 0.0f64;
            for k in 0..9 {
                let ki = k % 3 - 1;
                let kj = k / 3 - 1;
                let index = (j + kj) * stride + (i + ki);
                let data = if full_range {
                    u16::from(src[index as usize])
                } else {
                    siti_convert_full_range(factor, u16::from(src[index as usize]))
                };
                x_conv_sum += f64::from(i32::from(data) * X_FILTER[k as usize]);
                y_conv_sum += f64::from(i32::from(data) * Y_FILTER[k as usize]);
            }
            let gradient = (x_conv_sum * x_conv_sum + y_conv_sum * y_conv_sum).sqrt() as f32;
            dst[((j - 1) * (width - 2) + (i - 1)) as usize] = gradient;
        }
    }
}

/// Pixel difference between current and previous frame; updates previous.
fn siti_calculate_motion(
    curr: &[u8],
    prev: &mut [u8],
    motion_matrix: &mut [f32],
    linesize: i32,
    width: i32,
    height: i32,
    nb_frames: u64,
    full_range: bool,
) {
    let stride = linesize;
    let factor = 1;
    for j in 0..height {
        for i in 0..width {
            let curr_index = (j * stride + i) as usize;
            let prev_index = (j * width + i) as usize;
            let curr_data = if full_range {
                u16::from(curr[curr_index])
            } else {
                siti_convert_full_range(factor, u16::from(curr[curr_index]))
            };
            let mut motion = 0.0f32;
            if nb_frames > 1 {
                motion = (i32::from(curr_data) - i32::from(prev[prev_index])) as f32;
            }
            prev[prev_index] = curr_data as u8;
            motion_matrix[prev_index] = motion;
        }
    }
}

fn siti_std_deviation(img_metrics: &[f32], width: i32, height: i32) -> f32 {
    let size = height * width;
    let mut mean = 0.0f64;
    for j in 0..height {
        for i in 0..width {
            mean += f64::from(img_metrics[(j * width + i) as usize]);
        }
    }
    mean /= f64::from(size);
    let mut sqr_diff = 0.0f64;
    for j in 0..height {
        for i in 0..width {
            let mean_diff = (f64::from(img_metrics[(j * width + i) as usize]) - mean) as f32;
            sqr_diff += f64::from(mean_diff * mean_diff);
        }
    }
    sqr_diff /= f64::from(size);
    sqr_diff.sqrt() as f32
}

/// C `printf("%.*f", prec, v)` for f32: `inf`/`nan` spelled like glibc.
fn c_fmt_f32(v: f32, prec: usize) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v == f32::INFINITY {
        "inf".to_string()
    } else if v == f32::NEG_INFINITY {
        "-inf".to_string()
    } else {
        format!("{v:.prec$}")
    }
}

/// `set_meta()`: `%0.2f` metadata value.
fn siti_set_meta(metadata: &mut Option<rustmpeg_util::AVDictionary>, key: &str, d: f32) {
    let value = c_fmt_f32(d, 2);
    av_dict_set(metadata, Some(key), Some(&value), 0);
}

/// `vf_siti.c` - calculate spatial and temporal information.
pub struct SitiFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `print_summary` (default 0).
    pub print_summary: bool,
    pixel_depth: i32,
    width: i32,
    height: i32,
    /// Number of frames seen so far.
    pub nb_frames: u64,
    prev_frame: Vec<u8>,
    /// Running statistics (`max_si`, `max_ti`, `min_si`, `min_ti`,
    /// `sum_si`, `sum_ti`).
    pub max_si: f32,
    pub max_ti: f32,
    pub min_si: f32,
    pub min_ti: f32,
    pub sum_si: f32,
    pub sum_ti: f32,
    gradient_matrix: Vec<f32>,
    motion_matrix: Vec<f32>,
    full_range: bool,
    configured: bool,
    /// Per-frame `lavfi.siti.si` strings (`%0.2f`), in input order.
    pub si_strings: Vec<String>,
    /// Per-frame `lavfi.siti.ti` strings (`%0.2f`), in input order.
    pub ti_strings: Vec<String>,
}

impl SitiFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            print_summary: false,
            pixel_depth: 1,
            width: 0,
            height: 0,
            nb_frames: 0,
            prev_frame: Vec::new(),
            max_si: 0.0,
            max_ti: 0.0,
            min_si: 0.0,
            min_ti: 0.0,
            sum_si: 0.0,
            sum_ti: 0.0,
            gradient_matrix: Vec::new(),
            motion_matrix: Vec::new(),
            full_range: false,
            configured: false,
            si_strings: Vec::new(),
            ti_strings: Vec::new(),
        });
        walk_opts(args, &["print_summary"], |k, v| {
            match k {
                "print_summary" => s.print_summary = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, SITI_FORMATS8) {
            return Err(EINVAL);
        }
        self.pixel_depth = 1;
        self.width = in_link.w;
        self.height = in_link.h;
        // gradient_sz = (width - 2) * sizeof(float) * (height - 2), computed in
        // int then converted to size_t: a negative product fails to allocate.
        let gradient_n = i64::from(self.width - 2) * i64::from(self.height - 2);
        if gradient_n < 0 {
            return Err(ENOMEM);
        }
        self.prev_frame = vec![0u8; (self.width * self.height).max(0) as usize];
        self.gradient_matrix = vec![0f32; gradient_n as usize];
        self.motion_matrix = vec![0f32; (self.width * self.height).max(0) as usize];
        self.configured = true;
        Ok(())
    }

    /// The `uninit()` summary log line (INFO), if `print_summary` is set.
    pub fn summary(&self) -> Option<String> {
        if !self.print_summary {
            return None;
        }
        let avg_si = self.sum_si / self.nb_frames as f32;
        let avg_ti = self.sum_ti / self.nb_frames as f32;
        Some(format!(
            "SITI Summary:\nTotal frames: {}\n\nSpatial Information:\nAverage: {}\nMax: {}\nMin: {}\n\nTemporal Information:\nAverage: {}\nMax: {}\nMin: {}\n",
            self.nb_frames,
            c_fmt_f32(avg_si, 6),
            c_fmt_f32(self.max_si, 6),
            c_fmt_f32(self.min_si, 6),
            c_fmt_f32(avg_ti, 6),
            c_fmt_f32(self.max_ti, 6),
            c_fmt_f32(self.min_ti, 6)
        ))
    }
}

impl FilterInstance for SitiFilter {
    fn name(&self) -> &str {
        "siti"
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

    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.full_range = siti_is_full_range(&frame);
        self.nb_frames += 1;

        let linesize = frame.linesize[0];
        let luma = frame.plane(0);
        siti_convolve_sobel(
            luma,
            &mut self.gradient_matrix,
            linesize,
            self.width,
            self.height,
            self.full_range,
        );
        siti_calculate_motion(
            luma,
            &mut self.prev_frame,
            &mut self.motion_matrix,
            linesize,
            self.width,
            self.height,
            self.nb_frames,
            self.full_range,
        );
        let si = siti_std_deviation(&self.gradient_matrix, self.width - 2, self.height - 2);
        let ti = siti_std_deviation(&self.motion_matrix, self.width, self.height);

        self.max_si = si.max(self.max_si);
        self.max_ti = ti.max(self.max_ti);
        self.sum_si += si;
        self.sum_ti += ti;
        self.min_si = if self.nb_frames == 1 {
            si
        } else {
            si.min(self.min_si)
        };
        self.min_ti = if self.nb_frames == 1 {
            ti
        } else {
            ti.min(self.min_ti)
        };

        siti_set_meta(&mut frame.metadata, "lavfi.siti.si", si);
        siti_set_meta(&mut frame.metadata, "lavfi.siti.ti", ti);
        self.si_strings.push(format!("{si:.2}"));
        self.ti_strings.push(format!("{ti:.2}"));

        Ok(frame)
    }
}

impl StreamFilter for SitiFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ============================================================ mpdecimate
//
// `vf_mpdecimate.c`: drop near-duplicate frames using an 8x8 sum of
// absolute differences over 4x4-strided blocks.

/// `vf_mpdecimate.c`'s `pix_fmts[]` (all 8-bit).
pub const MPDECIMATE_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuvj444p", "yuvj422p",
    "yuvj420p", "yuvj440p", "yuva420p", "gbrp", "yuva444p", "yuva422p",
];

const DECIMATE_DROP: i32 = 0;
const DECIMATE_KEEP_UPDATE: i32 = 1;
const DECIMATE_KEEP_NO_UPDATE: i32 = 2;

/// `av_pixelutils_sad_8x8_c` (libavutil/pixelutils.c).
fn sad_8x8(src1: &[u8], stride1: usize, src2: &[u8], stride2: usize) -> i32 {
    let mut sum = 0i32;
    for y in 0..8usize {
        for x in 0..8usize {
            let a = src1[y * stride1 + x];
            let b = src2[y * stride2 + x];
            sum += i32::from(a).wrapping_sub(i32::from(b)).wrapping_abs();
        }
    }
    sum
}

/// `vf_mpdecimate.c` - remove near-duplicate frames.
pub struct MpDecimateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (0: drop similar frames, 1: drop similar and unique frames).
    pub mode: i32,
    /// `hi` high dropping threshold.
    pub hi: i32,
    /// `lo` low dropping threshold.
    pub lo: i32,
    /// `frac` fraction dropping threshold.
    pub frac: f32,
    /// `max` maximum number of consecutive dropped frames (or negative
    /// minimum interval between dropped frames) for mode 0.
    pub max_drop_count: i32,
    /// `keep` number of similar frames to keep before dropping.
    pub max_keep_count: i32,
    /// `min` minimum duplicated frames before keeping one for mode 1.
    pub min_dup_count: i32,
    drop_count: i32,
    keep_count: i32,
    dup_count: i32,
    hsub: i32,
    vsub: i32,
    reference: Option<AVFrame>,
    configured: bool,
}

impl MpDecimateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            hi: 64 * 12,
            lo: 64 * 5,
            frac: 0.33,
            max_drop_count: 0,
            max_keep_count: 0,
            min_dup_count: 1,
            drop_count: 0,
            keep_count: 0,
            dup_count: 0,
            hsub: 0,
            vsub: 0,
            reference: None,
            configured: false,
        });
        walk_opts(
            args,
            &["max", "keep", "hi", "lo", "frac", "mode", "min"],
            |k, v| {
                match k {
                    "max" => {
                        s.max_drop_count =
                            parse_int_opt(v, f64::from(i32::MIN), f64::from(i32::MAX))? as i32;
                    }
                    "keep" => {
                        s.max_keep_count = parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32;
                    }
                    "hi" => {
                        s.hi = parse_int_opt(v, f64::from(i32::MIN), f64::from(i32::MAX))? as i32;
                    }
                    "lo" => {
                        s.lo = parse_int_opt(v, f64::from(i32::MIN), f64::from(i32::MAX))? as i32;
                    }
                    "frac" => s.frac = parse_double_opt(v, 0.0, 1.0)? as f32,
                    "mode" => s.mode = parse_int_opt(v, 0.0, 1.0)? as i32,
                    "min" => s.min_dup_count = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, MPDECIMATE_FORMATS8) {
            return Err(EINVAL);
        }
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        self.configured = true;
        Ok(())
    }

    /// `diff_planes()`: 1 if the planes differ, 0 otherwise.
    fn diff_planes(
        &self,
        cur: &[u8],
        cur_linesize: usize,
        reference: &[u8],
        ref_linesize: usize,
        w: i32,
        h: i32,
    ) -> bool {
        let t = (((w / 16) * (h / 16)) as f32 * self.frac) as i32;
        let mut c = 0i32;
        let mut y = 0i32;
        while y < h - 7 {
            let mut x = 8i32;
            while x < w - 7 {
                let d = sad_8x8(
                    &cur[y as usize * cur_linesize + x as usize..],
                    cur_linesize,
                    &reference[y as usize * ref_linesize + x as usize..],
                    ref_linesize,
                );
                if d > self.hi {
                    return true;
                }
                if d > self.lo {
                    c += 1;
                    if c > t {
                        return true;
                    }
                }
                x += 4;
            }
            y += 4;
        }
        false
    }

    fn is_frame_different(&self, cur: &AVFrame, reference: &AVFrame) -> bool {
        for plane in 0..8usize {
            if !reference.plane_exists(plane) || reference.linesize[plane] == 0 {
                break;
            }
            let vsub = if plane == 1 || plane == 2 {
                self.vsub
            } else {
                0
            };
            let hsub = if plane == 1 || plane == 2 {
                self.hsub
            } else {
                0
            };
            let w = ceil_rshift(reference.width, hsub);
            let h = ceil_rshift(reference.height, vsub);
            if self.diff_planes(
                cur.plane(plane),
                cur.linesize[plane].max(0) as usize,
                reference.plane(plane),
                reference.linesize[plane].max(0) as usize,
                w,
                h,
            ) {
                return true;
            }
        }
        false
    }

    fn decimate_frame(&mut self, cur: &AVFrame, reference: &AVFrame) -> i32 {
        let is_similar = !self.is_frame_different(cur, reference);
        if !is_similar {
            return DECIMATE_KEEP_UPDATE;
        }
        if self.max_drop_count > 0 && self.drop_count >= self.max_drop_count {
            return DECIMATE_KEEP_NO_UPDATE;
        }
        if self.max_drop_count < 0 && (self.drop_count - 1) > self.max_drop_count {
            return DECIMATE_KEEP_NO_UPDATE;
        }
        if self.max_keep_count > 0 && self.keep_count > -1 && self.keep_count < self.max_keep_count
        {
            self.keep_count += 1;
            return DECIMATE_KEEP_NO_UPDATE;
        }
        DECIMATE_DROP
    }

    fn filter_mode_0(&mut self, cur: AVFrame) -> Option<AVFrame> {
        let reference = self.reference.clone();
        let result = if let Some(reference) = &reference {
            self.decimate_frame(&cur, reference)
        } else {
            DECIMATE_KEEP_UPDATE
        };
        match result {
            DECIMATE_DROP => {
                self.drop_count = 1.max(self.drop_count.wrapping_add(1));
                self.keep_count = -1;
                None
            }
            DECIMATE_KEEP_NO_UPDATE => {
                self.drop_count = (-1).min(self.drop_count.wrapping_sub(1));
                Some(cur)
            }
            _ => {
                let out = cur.clone_ref();
                self.reference = Some(cur);
                self.drop_count = (-1).min(self.drop_count.wrapping_sub(1));
                self.keep_count = 0;
                Some(out)
            }
        }
    }

    fn filter_mode_1(&mut self, cur: AVFrame) -> Result<Option<AVFrame>, i32> {
        let different = match &self.reference {
            None => true,
            Some(reference) => self.is_frame_different(&cur, reference),
        };
        if different {
            let reference = cur.clone_ref();
            self.reference = Some(reference);
            self.dup_count = 0;
        } else {
            self.dup_count += 1;
        }
        if self.dup_count == self.min_dup_count {
            let out = self.reference.as_ref().ok_or(EINVAL)?.clone_ref();
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
}

impl FilterInstance for MpDecimateFilter {
    fn name(&self) -> &str {
        "mpdecimate"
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

    /// A dropped frame is reported as `EAGAIN` (upstream returns 0 without
    /// producing a frame).
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let out = if self.mode == 0 {
            self.filter_mode_0(frame)
        } else {
            self.filter_mode_1(frame)?
        };
        out.ok_or(EAGAIN)
    }
}

impl StreamFilter for MpDecimateFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let out = if self.mode == 0 {
            self.filter_mode_0(frame)
        } else {
            self.filter_mode_1(frame)?
        };
        Ok(out.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ========================================================= shufflepixels
//
// `vf_shufflepixels.c`: shuffle rows/columns/blocks using an AVLFG.

/// 8-bit members of `vf_shufflepixels.c`'s `pix_fmts[]`.
pub const SHUFFLEPIXELS_FORMATS8: &[&str] = &["gray", "yuv444p", "yuva444p", "gbrp", "gbrap"];

/// Non-reproducible stand-in for `av_get_random_seed()` (upstream mixes the
/// clock, pid and other entropy sources; the exact value is never
/// reproducible). Tests always pass an explicit seed.
fn shufflepixels_random_seed() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut x = now ^ (u64::from(std::process::id()) << 32);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x as u32
}

/// `vf_shufflepixels.c` - shuffle video pixels.
pub struct ShufflePixelsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `width`/`w` block width (default 10).
    pub block_w: i32,
    /// `height`/`h` block height (default 10).
    pub block_h: i32,
    /// `mode`/`m` (0 horizontal, 1 vertical, 2 block).
    pub mode: i32,
    /// `direction`/`d` (0 forward, 1 inverse).
    pub direction: i32,
    /// `seed`/`s` (default -1 = random).
    pub seed: i64,
    depth: i32,
    nb_planes: usize,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    nb_blocks: i32,
    used: Vec<u8>,
    map: Vec<i32>,
    lfg: Option<AvLfg>,
    configured: bool,
}

impl ShufflePixelsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            block_w: 10,
            block_h: 10,
            mode: 0,
            direction: 0,
            seed: -1,
            depth: 8,
            nb_planes: 0,
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            nb_blocks: 0,
            used: Vec::new(),
            map: Vec::new(),
            lfg: None,
            configured: false,
        });
        walk_opts(
            args,
            &["direction", "mode", "width", "height", "seed"],
            |k, v| {
                match k {
                    "direction" | "d" => {
                        s.direction =
                            parse_int_named(v, &[("forward", 0), ("inverse", 1)], 0.0, 1.0)? as i32;
                    }
                    "mode" | "m" => {
                        s.mode = parse_int_named(
                            v,
                            &[("horizontal", 0), ("vertical", 1), ("block", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    "width" | "w" => s.block_w = parse_int_opt(v, 1.0, 8000.0)? as i32,
                    "height" | "h" => s.block_h = parse_int_opt(v, 1.0, 8000.0)? as i32,
                    "seed" | "s" => {
                        s.seed = parse_int64_opt(v, -1, i64::from(u32::MAX))?;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn make_horizontal_map(&mut self) {
        let nb_blocks = self.nb_blocks;
        let used = &mut self.used;
        let map = &mut self.map;
        let block_w = self.block_w as usize;
        let planewidth = self.planewidth[0] as usize;
        let direction = self.direction;
        let lfg = self.lfg.as_mut().expect("lfg");
        let mut x = 0usize;
        while x < planewidth {
            let rand = (lfg.get() % nb_blocks as u32) as usize;
            if used[rand] == 0 {
                let width;
                if direction != 0 {
                    width = block_w.min(planewidth - x);
                    map[rand * block_w] = x as i32;
                } else {
                    width = block_w.min(planewidth - rand * block_w);
                    map[x] = (rand * block_w) as i32;
                }
                used[rand] = 1;
                if direction != 0 {
                    for i in 1..width {
                        map[rand * block_w + i] = map[rand * block_w] + i as i32;
                    }
                } else {
                    for i in 1..width {
                        map[x + i] = map[x] + i as i32;
                    }
                }
                x += width;
            }
        }
    }

    fn make_vertical_map(&mut self) {
        let nb_blocks = self.nb_blocks;
        let used = &mut self.used;
        let map = &mut self.map;
        let block_h = self.block_h as usize;
        let planeheight = self.planeheight[0] as usize;
        let direction = self.direction;
        let lfg = self.lfg.as_mut().expect("lfg");
        let mut y = 0usize;
        while y < planeheight {
            let rand = (lfg.get() % nb_blocks as u32) as usize;
            if used[rand] == 0 {
                let height;
                if direction != 0 {
                    height = block_h.min(planeheight - y);
                    map[rand * block_h] = y as i32;
                } else {
                    height = block_h.min(planeheight - rand * block_h);
                    map[y] = (rand * block_h) as i32;
                }
                used[rand] = 1;
                if direction != 0 {
                    for i in 1..height {
                        map[rand * block_h + i] = map[rand * block_h] + i as i32;
                    }
                } else {
                    for i in 1..height {
                        map[y + i] = map[y] + i as i32;
                    }
                }
                y += height;
            }
        }
    }

    fn make_block_map(&mut self) {
        let nb_blocks = self.nb_blocks;
        let nb_blocks_w = self.planewidth[0] / self.block_w;
        let used = &mut self.used;
        let map = &mut self.map;
        let block_w = self.block_w as usize;
        let block_h = self.block_h as usize;
        let planewidth = self.planewidth[0] as usize;
        let direction = self.direction;
        let lfg = self.lfg.as_mut().expect("lfg");
        let mut i = 0i32;
        while i < nb_blocks {
            let rand = (lfg.get() % nb_blocks as u32) as i32;
            if used[rand as usize] == 0 {
                let yin = i / nb_blocks_w;
                let xin = i % nb_blocks_w;
                let in_ = yin as usize * block_h * planewidth + xin as usize * block_w;
                let yout = rand / nb_blocks_w;
                let xout = rand % nb_blocks_w;
                let out = yout as usize * block_h * planewidth + xout as usize * block_w;
                if direction != 0 {
                    map[out] = in_ as i32;
                } else {
                    map[in_] = out as i32;
                }
                used[rand as usize] = 1;
                if direction != 0 {
                    for y in 0..block_h {
                        for x in 0..block_w {
                            map[out + y * planewidth + x] = map[out] + (x + y * planewidth) as i32;
                        }
                    }
                } else {
                    for y in 0..block_h {
                        for x in 0..block_w {
                            map[in_ + y * planewidth + x] = map[in_] + (x + y * planewidth) as i32;
                        }
                    }
                }
                i += 1;
            }
        }
    }

    fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, SHUFFLEPIXELS_FORMATS8) {
            return Err(EINVAL);
        }
        if self.seed == -1 {
            self.seed = i64::from(shufflepixels_random_seed());
        }
        self.lfg = Some(AvLfg::init(self.seed as u32));
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.depth = desc.comp[0].depth;
        self.linesize = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        let w = in_link.w.max(0) as usize;
        let h = in_link.h.max(0) as usize;
        self.nb_blocks = match self.mode {
            0 => (self.planewidth[0] + self.block_w - 1) / self.block_w,
            1 => (self.planeheight[0] + self.block_h - 1) / self.block_h,
            2 => (self.planeheight[0] / self.block_h) * (self.planewidth[0] / self.block_w),
            _ => return Err(EINVAL),
        };
        if self.nb_blocks <= 0 {
            // The C would divide by zero in `av_lfg_get(c) % nb_blocks`.
            return Err(EINVAL);
        }
        // The C map is `w*h` entries; the inverse maps can write past that
        // (into cells never read). Slack keeps the port in bounds.
        let slack = self.block_w.max(self.block_h) as usize + 8;
        self.map = vec![0i32; w * h + slack];
        self.used = vec![0u8; self.nb_blocks as usize];
        match self.mode {
            0 => self.make_horizontal_map(),
            1 => self.make_vertical_map(),
            _ => self.make_block_map(),
        }
        self.configured = true;
        Ok(())
    }

    fn shuffle_frame(&mut self, in_frame: &AVFrame, out: &mut AVFrame) {
        match self.mode {
            0 => {
                for p in 0..self.nb_planes {
                    let pw = self.planewidth[p].max(0) as usize;
                    let ph = self.planeheight[p].max(0) as usize;
                    let dls = out.linesize[p].max(0) as usize;
                    let sls = in_frame.linesize[p].max(0) as usize;
                    for y in 0..ph {
                        for x in 0..pw {
                            let v = in_frame.plane(p)[y * sls + self.map[x] as usize];
                            out.plane_mut(p)[y * dls + x] = v;
                        }
                    }
                }
            }
            1 => {
                for p in 0..self.nb_planes {
                    let ph = self.planeheight[p].max(0) as usize;
                    let dls = out.linesize[p].max(0) as usize;
                    let sls = in_frame.linesize[p].max(0) as usize;
                    let n = self.linesize[p].max(0) as usize;
                    for y in 0..ph {
                        let sy = self.map[y] as usize;
                        for x in 0..n {
                            out.plane_mut(p)[y * dls + x] = in_frame.plane(p)[sy * sls + x];
                        }
                    }
                }
            }
            _ => {
                for p in 0..self.nb_planes {
                    let pw = self.planewidth[p].max(0) as usize;
                    let ph = self.planeheight[p].max(0) as usize;
                    let dls = out.linesize[p].max(0) as usize;
                    let sls = in_frame.linesize[p].max(0) as usize;
                    for y in 0..ph {
                        for x in 0..pw {
                            let m = self.map[y * pw + x];
                            let ymap = (m / pw as i32) as usize;
                            let xmap = (m % pw as i32) as usize;
                            out.plane_mut(p)[y * dls + x] = in_frame.plane(p)[xmap + ymap * sls];
                        }
                    }
                }
            }
        }
    }
}

impl FilterInstance for ShufflePixelsFilter {
    fn name(&self) -> &str {
        "shufflepixels"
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

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = alloc_video_frame(frame.format, frame.width, frame.height)?;
        av_frame_copy_props(&mut out, &frame);
        self.shuffle_frame(&frame, &mut out);
        Ok(out)
    }
}

impl StreamFilter for ShufflePixelsFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =============================================================== estdif
//
// `vf_estdif.c`: Edge Slope Tracing deinterlacer. Only the 8-bit
// instantiation of the INTERPOLATE/MID* macros is ported.

/// 8-bit members of `vf_estdif.c`'s `pix_fmts[]`.
pub const ESTDIF_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj444p", "yuvj440p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p", "gbrp", "gbrap",
    "gray",
];

const MAX_R: usize = 15;
const S: usize = MAX_R * 2 + 1;

/// `midl_8`: clamped two-line midpoint.
fn estdif_midl8(prev: &[u8], next: &[u8], end: i32, x: i32, k: i32) -> u32 {
    (u32::from(prev[av_clip(x + k, 0, end) as usize])
        + u32::from(next[av_clip(x - k, 0, end) as usize])
        + 1)
        >> 1
}

/// `mid2_8`: 2-point interpolation.
fn estdif_mid2_8(
    prev: &[u8],
    next: &[u8],
    _prev2: &[u8],
    _next2: &[u8],
    _prev3: &[u8],
    _next3: &[u8],
    end: i32,
    x: i32,
    k: i32,
    _depth: i32,
) -> u32 {
    estdif_midl8(prev, next, end, x, k)
}

/// `mid4_8`: 4-point interpolation.
fn estdif_mid4_8(
    prev: &[u8],
    next: &[u8],
    prev2: &[u8],
    next2: &[u8],
    _prev3: &[u8],
    _next3: &[u8],
    end: i32,
    x: i32,
    k: i32,
    depth: i32,
) -> u32 {
    let a = 9
        * (i32::from(prev[av_clip(x + k, 0, end) as usize])
            + i32::from(next[av_clip(x - k, 0, end) as usize]));
    let b = i32::from(prev2[av_clip(x + k * 3, 0, end) as usize])
        + i32::from(next2[av_clip(x - k * 3, 0, end) as usize]);
    av_clip_uintp2((a - b + 8) >> 4, depth)
}

/// `mid6_8`: 6-point interpolation.
fn estdif_mid6_8(
    prev: &[u8],
    next: &[u8],
    prev2: &[u8],
    next2: &[u8],
    prev3: &[u8],
    next3: &[u8],
    end: i32,
    x: i32,
    k: i32,
    depth: i32,
) -> u32 {
    let a = 20
        * (i32::from(prev[av_clip(x + k, 0, end) as usize])
            + i32::from(next[av_clip(x - k, 0, end) as usize]));
    let b = 5
        * (i32::from(prev2[av_clip(x + k * 3, 0, end) as usize])
            + i32::from(next2[av_clip(x - k * 3, 0, end) as usize]));
    let c = i32::from(prev3[av_clip(x + k * 5, 0, end) as usize])
        + i32::from(next3[av_clip(x - k * 5, 0, end) as usize]);
    av_clip_uintp2((a - b + c + 16) >> 5, depth)
}

/// `diff_8`.
fn estdif_diff8(prev: &[u8], next: &[u8], x: i32, y: i32) -> u32 {
    (i32::from(prev[x as usize]) - i32::from(next[y as usize])).unsigned_abs()
}

/// `cost_8`.
fn estdif_cost8(prev: &[u8], next: &[u8], end: i32, x: i32, k: i32) -> u32 {
    let m = estdif_midl8(prev, next, end, x, k);
    let p = u32::from(prev[x as usize]);
    let n = u32::from(next[x as usize]);
    p.abs_diff(m) + n.abs_diff(m)
}

/// `vf_estdif.c` - apply Edge Slope Tracing deinterlace.
pub struct EstdifFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `mode` (`frame`=0, `field`=1; default 1).
    pub mode: i32,
    /// `parity` (`auto`=-1, `tff`=0, `bff`=1; default -1).
    pub parity: i32,
    /// `deint` (`all`=0, `interlaced`=1; default 0).
    pub deint: i32,
    /// `rslope` (1..15, default 1).
    pub rslope: i32,
    /// `redge` (0..15, default 2).
    pub redge: i32,
    /// `ecost` (0..50, default 2).
    pub ecost: i32,
    /// `mcost` (0..50, default 1).
    pub mcost: i32,
    /// `dcost` (0..50, default 1).
    pub dcost: i32,
    /// `interp` (`2p`=0, `4p`=1, `6p`=2; default 1).
    pub interp: i32,
    /// Input frame rate (not part of [`Link`]) for the EOF PTS calculation.
    pub frame_rate: AVRational,
    linesize: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    field: i32,
    eof: bool,
    depth: i32,
    /// `max` (unused by the 8-bit C body, kept for parity).
    pub max: i32,
    nb_planes: usize,
    prev: Option<AVFrame>,
    configured: bool,
}

impl EstdifFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 1,
            parity: -1,
            deint: 0,
            rslope: 1,
            redge: 2,
            ecost: 2,
            mcost: 1,
            dcost: 1,
            interp: 1,
            frame_rate: AVRational::new(1, 1),
            linesize: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            field: 0,
            eof: false,
            depth: 8,
            max: 255,
            nb_planes: 0,
            prev: None,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "mode", "parity", "deint", "rslope", "redge", "ecost", "mcost", "dcost", "interp",
            ],
            |k, v| {
                match k {
                    "mode" => {
                        s.mode =
                            parse_int_named(v, &[("frame", 0), ("field", 1)], 0.0, 1.0)? as i32;
                    }
                    "parity" => {
                        s.parity =
                            parse_int_named(v, &[("tff", 0), ("bff", 1), ("auto", -1)], -1.0, 1.0)?
                                as i32;
                    }
                    "deint" => {
                        s.deint =
                            parse_int_named(v, &[("all", 0), ("interlaced", 1)], 0.0, 1.0)? as i32;
                    }
                    "rslope" => s.rslope = parse_int_opt(v, 1.0, MAX_R as f64)? as i32,
                    "redge" => s.redge = parse_int_opt(v, 0.0, MAX_R as f64)? as i32,
                    "ecost" => s.ecost = parse_int_opt(v, 0.0, 50.0)? as i32,
                    "mcost" => s.mcost = parse_int_opt(v, 0.0, 50.0)? as i32,
                    "dcost" => s.dcost = parse_int_opt(v, 0.0, 50.0)? as i32,
                    "interp" => {
                        s.interp = parse_int_named(v, &[("2p", 0), ("4p", 1), ("6p", 2)], 0.0, 2.0)?
                            as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, ESTDIF_FORMATS8) {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(in_link.format, in_link.w).map_err(|_| EINVAL)?;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        if in_link.h < 3 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.depth = desc.comp[0].depth;
        if self.depth > 8 {
            return Err(EINVAL);
        }
        self.max = (1 << self.depth) - 1;
        self.configured = true;
        Ok(())
    }

    /// The 8-bit `INTERPOLATE` body for one pixel.
    fn interpolate8(
        &self,
        dst: &mut [u8],
        prev: &[u8],
        next: &[u8],
        prev2: &[u8],
        next2: &[u8],
        prev3: &[u8],
        next3: &[u8],
        x: i32,
        width: i32,
        rslope: i32,
        redge: i32,
        depth: i32,
        kk: &mut i32,
    ) {
        let end = width - 1;
        let mut sd = [0u32; S];
        let mut s_d = [0u32; S];
        let mut dmin = u32::MAX;
        let mut di = 0i32;
        let mut i_d = 0i32;
        let mut id = 0i32;
        let mut k = *kk;
        let mut i = -rslope;
        while i <= rslope && k.abs() > rslope {
            let mut sum = 0u32;
            for j in -redge..=redge {
                let xx = av_clip(x + i + j, 0, end);
                let yy = av_clip(x - i + j, 0, end);
                sum = sum.wrapping_add(estdif_diff8(prev, next, xx, yy));
                sum = sum.wrapping_add(estdif_diff8(prev2, prev, xx, yy));
                sum = sum.wrapping_add(estdif_diff8(next, next2, xx, yy));
            }
            let idx = (i + rslope) as usize;
            s_d[idx] = (self.ecost as u32).wrapping_mul(sum);
            s_d[idx] = s_d[idx].wrapping_add(
                (self.mcost as u32).wrapping_mul(estdif_cost8(prev, next, end, x, i)),
            );
            s_d[idx] = s_d[idx].wrapping_add((self.dcost * i.abs()) as u32);
            if dmin > s_d[idx] {
                dmin = s_d[idx];
                di = 1;
                i_d = i;
            }
            i += 1;
        }
        for i in -rslope..=rslope {
            let mut sum = 0u32;
            for j in -redge..=redge {
                let xx = av_clip(x + k + i + j, 0, end);
                let yy = av_clip(x - k - i + j, 0, end);
                sum = sum.wrapping_add(estdif_diff8(prev, next, xx, yy));
                sum = sum.wrapping_add(estdif_diff8(prev2, prev, xx, yy));
                sum = sum.wrapping_add(estdif_diff8(next, next2, xx, yy));
            }
            let idx = (i + rslope) as usize;
            sd[idx] = (self.ecost as u32).wrapping_mul(sum);
            sd[idx] = sd[idx].wrapping_add((self.mcost as u32).wrapping_mul(estdif_cost8(
                prev,
                next,
                end,
                x,
                k + i,
            )));
            sd[idx] = sd[idx].wrapping_add((self.dcost * (k + i).abs()) as u32);
            if dmin > sd[idx] {
                dmin = sd[idx];
                di = 0;
                id = i;
            }
        }
        k = if di != 0 { i_d } else { k + id };
        dst[x as usize] = match self.interp {
            0 => estdif_mid2_8(prev, next, prev2, next2, prev3, next3, end, x, k, depth),
            1 => estdif_mid4_8(prev, next, prev2, next2, prev3, next3, end, x, k, depth),
            _ => estdif_mid6_8(prev, next, prev2, next2, prev3, next3, end, x, k, depth),
        } as u8;
        *kk = k;
    }

    /// `deinterlace_slice` (single job).
    fn deinterlace(&self, in_frame: &AVFrame, out: &mut AVFrame) {
        let interlaced = in_frame.flags & AV_FRAME_FLAG_INTERLACED != 0;
        let tff = i32::from(
            self.field
                == if self.parity == -1 {
                    if interlaced {
                        i32::from(in_frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0)
                    } else {
                        1
                    }
                } else {
                    self.parity ^ 1
                },
        );
        for plane in 0..self.nb_planes {
            let src = in_frame.plane(plane);
            let dst_linesize = out.linesize[plane].max(0) as usize;
            let dst = out.plane_mut(plane);
            let linesize = self.linesize[plane].max(0) as usize;
            let width = self.planewidth[plane];
            let height = self.planeheight[plane];
            let src_linesize = in_frame.linesize[plane].max(0) as usize;
            let start = 0i32;
            let end = height;
            let mut y_out = start + (tff ^ (start & 1));
            while y_out < end {
                let so = y_out as usize * src_linesize;
                let do_ = y_out as usize * dst_linesize;
                dst[do_..do_ + linesize].copy_from_slice(&src[so..so + linesize]);
                y_out += 2;
            }
            y_out = start + (i32::from(tff == 0) ^ (start & 1));
            let mut y = y_out;
            while y < end {
                let mut y_prev3_in = y - 5;
                let mut y_next3_in = y + 5;
                let mut y_prev2_in = y - 3;
                let mut y_next2_in = y + 3;
                let mut y_prev_in = y - 1;
                let mut y_next_in = y + 1;
                while y_prev3_in < 0 {
                    y_prev3_in += 2;
                }
                while y_next3_in >= height {
                    y_next3_in -= 2;
                }
                while y_prev2_in < 0 {
                    y_prev2_in += 2;
                }
                while y_next2_in >= height {
                    y_next2_in -= 2;
                }
                while y_prev_in < 0 {
                    y_prev_in += 2;
                }
                while y_next_in >= height {
                    y_next_in -= 2;
                }
                let p3 = &src[y_prev3_in as usize * src_linesize..];
                let n3 = &src[y_next3_in as usize * src_linesize..];
                let p2 = &src[y_prev2_in as usize * src_linesize..];
                let n2 = &src[y_next2_in as usize * src_linesize..];
                let pr = &src[y_prev_in as usize * src_linesize..];
                let nx = &src[y_next_in as usize * src_linesize..];
                let out_row = &mut dst[y as usize * dst_linesize..];
                let mut k = 0i32;
                for x in 0..width {
                    self.interpolate8(
                        out_row,
                        pr,
                        nx,
                        p2,
                        n2,
                        p3,
                        n3,
                        x,
                        width,
                        self.rslope,
                        self.redge,
                        self.depth,
                        &mut k,
                    );
                }
                y += 2;
            }
        }
    }

    /// `filter()`: deinterlace one frame.
    fn filter_one(&mut self, in_frame: &AVFrame, pts: i64, duration: i64) -> Result<AVFrame, i32> {
        let mut out = alloc_video_frame(in_frame.format, in_frame.width, in_frame.height)?;
        av_frame_copy_props(&mut out, in_frame);
        out.flags &= !AV_FRAME_FLAG_INTERLACED;
        out.pts = pts;
        out.duration = duration;
        self.deinterlace(in_frame, &mut out);
        if self.mode != 0 {
            self.field = i32::from(self.field == 0);
        }
        Ok(out)
    }

    /// `filter_frame()`: returns 0..=2 output frames.
    fn process_frame(&mut self, in_frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if self.prev.is_none() {
            self.prev = Some(in_frame);
            return Ok(Vec::new());
        }
        let prev = self.prev.take().expect("prev");
        if self.deint != 0 && prev.flags & AV_FRAME_FLAG_INTERLACED == 0 {
            let mut p = prev;
            p.pts *= 2;
            p.duration *= 2;
            self.prev = Some(in_frame);
            return Ok(vec![p]);
        }
        let pts = prev.pts;
        let duration = prev.duration;
        let out1 = self.filter_one(
            &prev,
            pts * 2,
            duration * if self.mode != 0 { 1 } else { 2 },
        )?;
        if self.mode == 0 {
            self.prev = Some(in_frame);
            return Ok(vec![out1]);
        }
        let out2 = self.filter_one(&prev, pts + in_frame.pts, in_frame.duration)?;
        self.prev = Some(in_frame);
        Ok(vec![out1, out2])
    }

    /// `request_frame()` at EOF: the pending frame is cloned and filtered
    /// once more (twice in field mode).
    pub fn flush_pending(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.eof || self.prev.is_none() {
            return Ok(Vec::new());
        }
        let prev = self.prev.as_ref().expect("prev");
        let mut next = prev.clone_ref();
        let out_tb = rustmpeg_util::rational::av_mul_q(link.time_base, AVRational::new(1, 2));
        let delta = rustmpeg_util::av_rescale_q(
            1,
            AVRational::new(self.frame_rate.den, self.frame_rate.num),
            out_tb,
        );
        next.pts = prev.pts + delta;
        self.eof = true;
        self.process_frame(next)
    }
}

impl FilterInstance for EstdifFilter {
    fn name(&self) -> &str {
        "estdif"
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

    /// The filter is a one-frame queue: no output arrives until the next
    /// frame (or EOF). In field mode two frames are produced per input; the
    /// single-frame API carries only the first (use [`StreamFilter`]).
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = self.process_frame(frame)?;
        if out.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(out.remove(0))
        }
    }
}

impl StreamFilter for EstdifFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.process_frame(frame)
    }

    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        self.flush_pending(link)
    }
}

// ============================================================== histogram
//
// `vf_histogram.c`: draw per-component histograms. The same context backs
// the `histogram` and `thistogram` filters; this module exposes both through
// [`HistogramFilter`] (`parse` / `parse_thistogram`). Only the 8-bit
// component path is ported.

/// 8-bit members of `levels_in_pix_fmts[]` (shared by histogram/thistogram).
pub const HISTOGRAM_FORMATS8: &[&str] = &[
    "yuva420p", "yuv420p", "yuvj420p", "yuva422p", "yuv422p", "yuvj422p", "yuv411p", "yuvj411p",
    "yuv440p", "yuv410p", "yuva444p", "yuv444p", "yuvj444p", "gbrap", "gbrp", "gray",
];

/// 8-bit members of the `thistogram` input list (same `query_formats`).
pub const THISTOGRAM_FORMATS8: &[&str] = HISTOGRAM_FORMATS8;

const BLACK_YUVA_COLOR: [u8; 4] = [0, 127, 127, 255];
const BLACK_GBRP_COLOR: [u8; 4] = [0, 0, 0, 255];
const WHITE_YUVA_COLOR: [u8; 4] = [255, 127, 127, 255];
const WHITE_GBRP_COLOR: [u8; 4] = [255, 255, 255, 255];
const GRAY_COLOR: [u8; 4] = [127, 127, 127, 255];
const RED_YUVA_COLOR: [u8; 4] = [127, 127, 255, 255];
const RED_GBRP_COLOR: [u8; 4] = [255, 0, 0, 255];
const GREEN_YUVA_COLOR: [u8; 4] = [255, 127, 127, 255];
const IGREEN_YUVA_COLOR: [u8; 4] = [0, 127, 127, 255];
const GREEN_GBRP_COLOR: [u8; 4] = [0, 255, 0, 255];
const BLUE_YUVA_COLOR: [u8; 4] = [127, 255, 127, 255];
const BLUE_GBRP_COLOR: [u8; 4] = [0, 0, 255, 255];

const SCALEBITS: i32 = 10;
const ONE_HALF: i32 = 1 << (SCALEBITS - 1);

/// `FIX(x)` (libavutil/colorspace.h).
fn cs_fix(x: f64) -> i32 {
    (x * f64::from(1 << SCALEBITS) + 0.5) as i32
}

/// `RGB_TO_Y_BT709`.
fn rgb_to_y_bt709(r: u8, g: u8, b: u8) -> u8 {
    ((cs_fix(0.21260 * 219.0 / 255.0) * i32::from(r)
        + cs_fix(0.71520 * 219.0 / 255.0) * i32::from(g)
        + cs_fix(0.07220 * 219.0 / 255.0) * i32::from(b)
        + (ONE_HALF + (16 << SCALEBITS)))
        >> SCALEBITS) as u8
}

/// `RGB_TO_U_BT709`.
fn rgb_to_u_bt709(r: u8, g: u8, b: u8, shift: i32) -> u8 {
    ((-cs_fix(0.11457 * 224.0 / 255.0) * i32::from(r)
        - cs_fix(0.38543 * 224.0 / 255.0) * i32::from(g)
        + cs_fix(0.50000 * 224.0 / 255.0) * i32::from(b)
        + (ONE_HALF << shift)
        - 1)
        >> (SCALEBITS + shift))
        .wrapping_add(128) as u8
}

/// `RGB_TO_V_BT709`.
fn rgb_to_v_bt709(r: u8, g: u8, b: u8, shift: i32) -> u8 {
    ((cs_fix(0.50000 * 224.0 / 255.0) * i32::from(r)
        - cs_fix(0.45415 * 224.0 / 255.0) * i32::from(g)
        - cs_fix(0.04585 * 224.0 / 255.0) * i32::from(b)
        + (ONE_HALF << shift)
        - 1)
        >> (SCALEBITS + shift))
        .wrapping_add(128) as u8
}

/// `lrint()` (round to nearest, ties to even, default FPU mode).
fn lrint(x: f64) -> i32 {
    x.round_ties_even() as i32
}

/// Fill `dst` rows of `height` with `value` for `width` bytes.
fn fill_rect(dst: &mut [u8], linesize: usize, height: usize, width: usize, value: u8) {
    for y in 0..height {
        let row = y * linesize;
        let n = width.min(dst.len().saturating_sub(row));
        for b in &mut dst[row..row + n] {
            *b = value;
        }
    }
}

/// `vf_histogram.c` - compute and draw a (temporal) histogram.
pub struct HistogramFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `thistogram` variant flag.
    pub thistogram: bool,
    /// `level_height` (default 200; histogram only).
    pub level_height: i32,
    /// `scale_height` (default 12; histogram only).
    pub scale_height: i32,
    /// `display_mode`/`d` (0 overlay, 1 parade, 2 stack; default 2).
    pub display_mode: i32,
    /// `levels_mode`/`m` (0 linear, 1 logarithmic; default 0).
    pub levels_mode: i32,
    /// `components`/`c` (default 7).
    pub components: i32,
    /// `fgopacity`/`f` (default 0.7; histogram only).
    pub fgopacity: f32,
    /// `bgopacity`/`b` (default 0.5 histogram, 0.9 thistogram).
    pub bgopacity: f32,
    /// `colors_mode`/`l` (default 0; histogram only).
    pub colors_mode: i32,
    /// `width`/`w` (default 0; thistogram only).
    pub width: i32,
    /// `envelope`/`e` (default 0; thistogram only).
    pub envelope: bool,
    /// `ecolor`/`ec` (default `gold`; thistogram only).
    pub envelope_rgba: [u8; 4],
    /// `slide` (default `replace`=1; thistogram only).
    pub slide: i32,
    histogram: Vec<u32>,
    histogram_size: i32,
    x_pos: i32,
    mult: i32,
    mid: i32,
    ncomp: i32,
    dncomp: i32,
    bg_color: [[u8; 4]; 4],
    fg_color: [[u8; 4]; 4],
    envelope_color: [u8; 4],
    desc: Option<rustmpeg_util::PixDesc>,
    odesc: Option<rustmpeg_util::PixDesc>,
    start: [i32; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    out: Option<AVFrame>,
    /// Negotiated output pixel format.
    pub out_fmt: i32,
    /// Output width.
    pub out_w: i32,
    /// Output height.
    pub out_h: i32,
    configured: bool,
}

impl HistogramFilter {
    fn base() -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            thistogram: false,
            level_height: 200,
            scale_height: 12,
            display_mode: 2,
            levels_mode: 0,
            components: 7,
            fgopacity: 0.7,
            bgopacity: 0.5,
            colors_mode: 0,
            width: 0,
            envelope: false,
            envelope_rgba: [0; 4],
            slide: 1,
            histogram: vec![0u32; 256 * 256],
            histogram_size: 256,
            x_pos: 0,
            mult: 1,
            mid: 0,
            ncomp: 0,
            dncomp: 0,
            bg_color: [[0; 4]; 4],
            fg_color: [[0; 4]; 4],
            envelope_color: [0; 4],
            desc: None,
            odesc: None,
            start: [0; 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            out: None,
            out_fmt: -1,
            out_w: 0,
            out_h: 0,
            configured: false,
        }
    }

    /// `histogram` options.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self::base());
        walk_opts(
            args,
            &[
                "level_height",
                "scale_height",
                "display_mode",
                "levels_mode",
                "components",
                "fgopacity",
                "bgopacity",
                "colors_mode",
            ],
            |k, v| {
                match k {
                    "level_height" => s.level_height = parse_int_opt(v, 50.0, 2048.0)? as i32,
                    "scale_height" => s.scale_height = parse_int_opt(v, 0.0, 40.0)? as i32,
                    "display_mode" | "d" => {
                        s.display_mode = parse_int_named(
                            v,
                            &[("overlay", 0), ("parade", 1), ("stack", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    "levels_mode" | "m" => {
                        s.levels_mode =
                            parse_int_named(v, &[("linear", 0), ("logarithmic", 1)], 0.0, 1.0)?
                                as i32;
                    }
                    "components" | "c" => s.components = parse_int_opt(v, 1.0, 15.0)? as i32,
                    "fgopacity" | "f" => s.fgopacity = parse_double_opt(v, 0.0, 1.0)? as f32,
                    "bgopacity" | "b" => s.bgopacity = parse_double_opt(v, 0.0, 1.0)? as f32,
                    "colors_mode" | "l" => {
                        s.colors_mode = parse_int_named(
                            v,
                            &[
                                ("whiteonblack", 0),
                                ("blackonwhite", 1),
                                ("whiteongray", 2),
                                ("blackongray", 3),
                                ("coloronblack", 4),
                                ("coloronwhite", 5),
                                ("colorongray", 6),
                                ("blackoncolor", 7),
                                ("whiteoncolor", 8),
                                ("grayoncolor", 9),
                            ],
                            0.0,
                            9.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `thistogram` options (same context, temporal variant).
    pub fn parse_thistogram(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self::base());
        s.thistogram = true;
        s.level_height = 0;
        s.scale_height = 0;
        s.fgopacity = 0.0;
        s.bgopacity = 0.9;
        s.envelope_rgba = av_parse_color("gold").map_err(|_| EINVAL)?;
        walk_opts(
            args,
            &[
                "width",
                "display_mode",
                "levels_mode",
                "components",
                "bgopacity",
                "envelope",
                "ecolor",
                "slide",
            ],
            |k, v| {
                match k {
                    "width" | "w" => s.width = parse_int_opt(v, 0.0, 8192.0)? as i32,
                    "display_mode" | "d" => {
                        s.display_mode = parse_int_named(
                            v,
                            &[("overlay", 0), ("parade", 1), ("stack", 2)],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    "levels_mode" | "m" => {
                        s.levels_mode =
                            parse_int_named(v, &[("linear", 0), ("logarithmic", 1)], 0.0, 1.0)?
                                as i32;
                    }
                    "components" | "c" => s.components = parse_int_opt(v, 1.0, 15.0)? as i32,
                    "bgopacity" | "b" => s.bgopacity = parse_double_opt(v, 0.0, 1.0)? as f32,
                    "envelope" | "e" => s.envelope = parse_bool_opt(v)?,
                    "ecolor" | "ec" => {
                        s.envelope_rgba = av_parse_color(&strip_quotes(v)).map_err(|_| EINVAL)?;
                    }
                    "slide" => {
                        s.slide = parse_int_named(
                            v,
                            &[
                                ("frame", 0),
                                ("replace", 1),
                                ("scroll", 2),
                                ("rscroll", 3),
                                ("picture", 4),
                            ],
                            0.0,
                            4.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, HISTOGRAM_FORMATS8) {
            return Err(EINVAL);
        }
        self.desc = Some(*desc);
        self.ncomp = desc.nb_components;
        self.histogram_size = 1 << desc.comp[0].depth;
        if self.histogram_size > 256 {
            return Err(EINVAL);
        }
        self.mult = self.histogram_size / 256;
        let mut rgb = false;
        match in_link.format {
            f if f == AV_PIX_FMT_GBRAP || f == AV_PIX_FMT_GBRP => {
                self.bg_color[0] = BLACK_GBRP_COLOR;
                self.fg_color[0] = WHITE_GBRP_COLOR;
                self.start = [0; 4];
                self.envelope_color = self.envelope_rgba;
                rgb = true;
            }
            _ => {
                self.mid = 127;
                self.bg_color[0] = BLACK_YUVA_COLOR;
                self.fg_color[0] = WHITE_YUVA_COLOR;
                self.start[0] = 0;
                self.start[3] = 0;
                self.start[1] = self.histogram_size / 2;
                self.start[2] = self.histogram_size / 2;
                self.envelope_color[0] = rgb_to_y_bt709(
                    self.envelope_rgba[0],
                    self.envelope_rgba[1],
                    self.envelope_rgba[2],
                );
                self.envelope_color[1] = rgb_to_u_bt709(
                    self.envelope_rgba[0],
                    self.envelope_rgba[1],
                    self.envelope_rgba[2],
                    0,
                );
                self.envelope_color[2] = rgb_to_v_bt709(
                    self.envelope_rgba[0],
                    self.envelope_rgba[1],
                    self.envelope_rgba[2],
                    0,
                );
                self.envelope_color[3] = self.envelope_rgba[3];
            }
        }
        for i in 1..4 {
            self.fg_color[i] = self.fg_color[0];
            self.bg_color[i] = self.bg_color[0];
        }
        if self.display_mode != 0 {
            match self.colors_mode {
                1 => {
                    for i in 0..4 {
                        for j in 0..4 {
                            std::mem::swap(&mut self.fg_color[i][j], &mut self.bg_color[i][j]);
                        }
                    }
                }
                2 => {
                    for i in 0..4 {
                        self.bg_color[i] = GRAY_COLOR;
                    }
                }
                3 => {
                    for i in 0..4 {
                        for j in 0..4 {
                            std::mem::swap(&mut self.fg_color[i][j], &mut self.bg_color[i][j]);
                        }
                    }
                    for i in 0..4 {
                        self.bg_color[i] = GRAY_COLOR;
                    }
                }
                4 => {
                    if rgb {
                        self.fg_color[0] = RED_GBRP_COLOR;
                        self.fg_color[1] = GREEN_GBRP_COLOR;
                        self.fg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.fg_color[0] = GREEN_YUVA_COLOR;
                        self.fg_color[1] = BLUE_YUVA_COLOR;
                        self.fg_color[2] = RED_YUVA_COLOR;
                    }
                }
                5 => {
                    for i in 0..4 {
                        for j in 0..4 {
                            std::mem::swap(&mut self.fg_color[i][j], &mut self.bg_color[i][j]);
                        }
                    }
                    if rgb {
                        self.fg_color[0] = RED_GBRP_COLOR;
                        self.fg_color[1] = GREEN_GBRP_COLOR;
                        self.fg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.fg_color[0] = IGREEN_YUVA_COLOR;
                        self.fg_color[1] = BLUE_YUVA_COLOR;
                        self.fg_color[2] = RED_YUVA_COLOR;
                    }
                }
                6 => {
                    for i in 0..4 {
                        self.bg_color[i] = GRAY_COLOR;
                    }
                    if rgb {
                        self.fg_color[0] = RED_GBRP_COLOR;
                        self.fg_color[1] = GREEN_GBRP_COLOR;
                        self.fg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.fg_color[0] = GREEN_YUVA_COLOR;
                        self.fg_color[1] = BLUE_YUVA_COLOR;
                        self.fg_color[2] = RED_YUVA_COLOR;
                    }
                }
                7 => {
                    for i in 0..4 {
                        for j in 0..4 {
                            std::mem::swap(&mut self.fg_color[i][j], &mut self.bg_color[i][j]);
                        }
                    }
                    if rgb {
                        self.bg_color[0] = RED_GBRP_COLOR;
                        self.bg_color[1] = GREEN_GBRP_COLOR;
                        self.bg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.bg_color[0] = GREEN_YUVA_COLOR;
                        self.bg_color[1] = BLUE_YUVA_COLOR;
                        self.bg_color[2] = RED_YUVA_COLOR;
                    }
                }
                8 => {
                    if rgb {
                        self.bg_color[0] = RED_GBRP_COLOR;
                        self.bg_color[1] = GREEN_GBRP_COLOR;
                        self.bg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.bg_color[0] = IGREEN_YUVA_COLOR;
                        self.bg_color[1] = BLUE_YUVA_COLOR;
                        self.bg_color[2] = RED_YUVA_COLOR;
                    }
                }
                9 => {
                    for i in 0..4 {
                        self.fg_color[i] = GRAY_COLOR;
                    }
                    if rgb {
                        self.bg_color[0] = RED_GBRP_COLOR;
                        self.bg_color[1] = GREEN_GBRP_COLOR;
                        self.bg_color[2] = BLUE_GBRP_COLOR;
                    } else {
                        self.bg_color[0] = IGREEN_YUVA_COLOR;
                        self.bg_color[1] = BLUE_YUVA_COLOR;
                        self.bg_color[2] = RED_YUVA_COLOR;
                    }
                }
                _ => {}
            }
        }
        for i in 0..4 {
            self.fg_color[i][3] = (self.fgopacity * 255.0) as u8;
            self.bg_color[i][3] = (self.bgopacity * 255.0) as u8;
        }
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;

        // query_formats + pick_format: output list depends on the reference
        // input format; `has_alpha` is `nb_components % 2 == 0`.
        let candidates: &[i32] = if rgb {
            &[AV_PIX_FMT_GBRAP, AV_PIX_FMT_GBRP]
        } else {
            &[AV_PIX_FMT_YUVA444P, AV_PIX_FMT_YUV444P]
        };
        let has_alpha = desc.nb_components % 2 == 0;
        let mut best = -1i32;
        for &p in candidates {
            best = rustmpeg_util::av_find_best_pix_fmt_of_2(best, p, in_link.format, has_alpha);
        }
        self.out_fmt = best;
        let odesc = av_pix_fmt_desc_get(self.out_fmt).ok_or(EINVAL)?;
        self.odesc = Some(*odesc);
        self.dncomp = odesc.nb_components;

        // config_output
        let mut ncomp_sel = 0;
        for i in 0..self.ncomp {
            if (1 << i) & self.components != 0 {
                ncomp_sel += 1;
            }
        }
        if self.thistogram {
            if self.width == 0 {
                self.width = in_link.w;
            }
            self.out_w = self.width * ((ncomp_sel * i32::from(self.display_mode == 1)).max(1));
            self.out_h =
                self.histogram_size * ((ncomp_sel * i32::from(self.display_mode == 2)).max(1));
        } else {
            self.out_w =
                self.histogram_size * ((ncomp_sel * i32::from(self.display_mode == 1)).max(1));
            self.out_h = (self.level_height + self.scale_height)
                * ((ncomp_sel * i32::from(self.display_mode == 2)).max(1));
        }
        self.configured = true;
        Ok(())
    }

    /// Draw everything for one input frame; `None` means the frame is
    /// dropped (thistogram `slide=picture` intermediate frames).
    fn draw(&mut self, in_frame: &AVFrame) -> Result<Option<AVFrame>, i32> {
        let fresh = !self.thistogram || self.out.is_none();
        let mut out = if fresh {
            alloc_video_frame(self.out_fmt, self.out_w, self.out_h)?
        } else {
            self.out.take().expect("out")
        };
        if fresh {
            // background
            for k in 0..4usize {
                if !out.plane_exists(k) {
                    break;
                }
                let is_chroma = k == 1 || k == 2;
                let odesc = self.odesc.expect("odesc");
                let dst_h = ceil_rshift(self.out_h, if is_chroma { odesc.log2_chroma_h } else { 0 })
                    as usize;
                let dst_w = ceil_rshift(self.out_w, if is_chroma { odesc.log2_chroma_w } else { 0 })
                    as usize;
                let plane = odesc.comp[k].plane as usize;
                let ls = out.linesize[plane].max(0) as usize;
                let color = self.bg_color[0][k];
                fill_rect(out.plane_mut(plane), ls, dst_h, dst_w, color);
            }
        }

        let desc = self.desc.expect("desc");
        let mut m = 0i32;
        for k in 0..self.ncomp as usize {
            let p = desc.comp[k].plane as usize;
            let max_value = self.histogram_size - 1 - self.start[p];
            let height = self.planeheight[p];
            let width = self.planewidth[p];
            let mid = self.mid;

            if (1 << k) & self.components == 0 {
                continue;
            }
            let (starty, startx);
            if self.thistogram {
                starty = m * self.histogram_size * i32::from(self.display_mode == 2);
                startx = m * self.width * i32::from(self.display_mode == 1);
                m += 1;
            } else {
                startx = m * self.histogram_size * i32::from(self.display_mode == 1);
                starty =
                    m * (self.level_height + self.scale_height) * i32::from(self.display_mode == 2);
                m += 1;
            }

            // accumulate the 8-bit histogram
            {
                let data = in_frame.plane(p);
                let ls = in_frame.linesize[p].max(0) as usize;
                for i in 0..height as usize {
                    for j in 0..width as usize {
                        let v = data[i * ls + j] as usize;
                        self.histogram[v] += 1;
                    }
                }
            }
            let mut max_hval: u32 = 1;
            for i in 0..self.histogram_size as usize {
                max_hval = max_hval.max(self.histogram[i]);
            }
            let max_hval_log = f64::from(max_hval + 1).log2();

            if self.thistogram {
                let bpp = 1usize;
                let mut minh = self.histogram_size - 1;
                let mut maxh = 0i32;
                if self.slide == 2 {
                    self.x_pos = self.width - 1;
                    for j in 0..self.out_h as usize {
                        let ls = out.linesize[p].max(0) as usize;
                        let plane = out.plane_mut(p);
                        let row = j * ls;
                        plane.copy_within(row + bpp..row + (self.out_w as usize) * bpp, row);
                    }
                } else if self.slide == 3 {
                    self.x_pos = 0;
                    for j in 0..self.out_h as usize {
                        let ls = out.linesize[p].max(0) as usize;
                        let plane = out.plane_mut(p);
                        let row = j * ls;
                        plane.copy_within(row..row + (self.out_w as usize - 1) * bpp, row + bpp);
                    }
                }
                for i in 0..self.histogram_size as usize {
                    let idx = self.histogram_size as usize - i - 1;
                    let mut value = self.start[p];
                    if self.envelope && self.histogram[idx] != 0 {
                        minh = minh.min(i as i32);
                        maxh = maxh.max(i as i32);
                    }
                    value += if self.levels_mode != 0 {
                        lrint(
                            f64::from(max_value)
                                * (f64::from(self.histogram[idx] + 1).log2() / max_hval_log),
                        )
                    } else {
                        lrint(f64::from(
                            (max_value as f32) * (self.histogram[idx] as f32) / (max_hval as f32),
                        ))
                    };
                    let ls = out.linesize[p].max(0) as usize;
                    let pos = (i + starty as usize) * ls + startx as usize + self.x_pos as usize;
                    out.plane_mut(p)[pos] = value as u8;
                }
                if self.envelope {
                    let ls = out.linesize[p].max(0) as usize;
                    let min_pos =
                        (minh + starty) as usize * ls + startx as usize + self.x_pos as usize;
                    let max_pos =
                        (maxh + starty) as usize * ls + startx as usize + self.x_pos as usize;
                    out.plane_mut(0)[min_pos] = self.envelope_color[0];
                    out.plane_mut(0)[max_pos] = self.envelope_color[0];
                    if self.dncomp >= 3 {
                        out.plane_mut(1)[min_pos] = self.envelope_color[1];
                        out.plane_mut(2)[min_pos] = self.envelope_color[2];
                        out.plane_mut(1)[max_pos] = self.envelope_color[1];
                        out.plane_mut(2)[max_pos] = self.envelope_color[2];
                    }
                }
            } else {
                for i in 0..self.histogram_size as usize {
                    let col_height = if self.levels_mode != 0 {
                        lrint(
                            f64::from(self.level_height)
                                * (1.0 - (f64::from(self.histogram[i] + 1).log2() / max_hval_log)),
                        )
                    } else {
                        self.level_height
                            - ((i64::from(self.histogram[i]) * i64::from(self.level_height)
                                + i64::from(max_hval)
                                - 1)
                                / i64::from(max_hval)) as i32
                    };
                    let mut j = self.level_height - 1;
                    while j >= col_height {
                        if self.display_mode != 0 {
                            for l in 0..self.dncomp as usize {
                                let ls = out.linesize[l].max(0) as usize;
                                let pos = (j + starty) as usize * ls + startx as usize + i;
                                out.plane_mut(l)[pos] = self.fg_color[p][l];
                            }
                        } else {
                            let ls = out.linesize[p].max(0) as usize;
                            let pos = (j + starty) as usize * ls + startx as usize + i;
                            out.plane_mut(p)[pos] = 255;
                        }
                        j -= 1;
                    }
                    if self.display_mode != 0 {
                        let mut j = col_height - 1;
                        while j >= 0 {
                            for l in 0..self.dncomp as usize {
                                let ls = out.linesize[l].max(0) as usize;
                                let pos = (j + starty) as usize * ls + startx as usize + i;
                                out.plane_mut(l)[pos] = self.bg_color[p][l];
                            }
                            j -= 1;
                        }
                    }
                    for j in (self.level_height..self.level_height + self.scale_height).rev() {
                        for l in 0..self.dncomp as usize {
                            let ls = out.linesize[l].max(0) as usize;
                            let pos = (j + starty) as usize * ls + startx as usize + i;
                            out.plane_mut(l)[pos] = if p == l { i as u8 } else { mid as u8 };
                        }
                    }
                }
            }
            for h in &mut self.histogram[..self.histogram_size as usize] {
                *h = 0;
            }
        }

        av_frame_copy_props(&mut out, in_frame);
        out.sample_aspect_ratio = AVRational::new(1, 1);
        if !self.thistogram {
            return Ok(Some(out));
        }
        self.x_pos += 1;
        if self.x_pos >= self.width {
            self.x_pos = 0;
            if self.slide == 4 || self.slide == 0 {
                self.out = None;
                return Ok(Some(out));
            }
        } else if self.slide == 4 {
            self.out = Some(out);
            return Ok(None);
        }
        self.out = Some(out.clone_ref());
        Ok(Some(out))
    }
}

impl FilterInstance for HistogramFilter {
    fn name(&self) -> &str {
        if self.thistogram {
            "thistogram"
        } else {
            "histogram"
        }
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
        self.draw(&frame)?.ok_or(EAGAIN)
    }
}

impl StreamFilter for HistogramFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        Ok(self.draw(&frame)?.into_iter().collect())
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}
