//! Filter batch 20: spp, stereo3d, swapuv, telecine and thumbnail (wave-72).
//!
//! Clean-room ports of `libavfilter/vf_spp.c`,
//! `libavfilter/vf_stereo3d.c`, `libavfilter/vf_swapuv.c`,
//! `libavfilter/vf_telecine.c` and `libavfilter/vf_thumbnail.c` against
//! FFmpeg `release/9.1`. All six files named by the task exist as filters in
//! `release/9.1` (`vf_spp.c`, `vf_stereo3d.c`, `vf_subtitles.c`,
//! `vf_swapuv.c`, `vf_telecine.c`, `vf_thumbnail.c`); `vf_smartblur.c` was
//! already ported in another batch, so the task's replacement `vf_spp.c` is
//! used, and `vf_subtitles.c` is the one left out: its frame work is done
//! entirely by the external libass library (`ass_render_frame` +
//! `ff_blend_mask`) and only its AVOptions/format negotiation could be
//! ported, with no deterministic pixel path to compare. The five ported
//! filters are deterministic scalar filters.
//!
//! `spp` additionally inlines the exact 8-bit transform pair selected by
//! `avcodec_dct_init()` for `bits_per_sample = 8`: `ff_jpeg_fdct_islow_8`
//! (`libavcodec/jfdctint_template.c`) and `ff_simple_idct_int16_8bit`
//! (`libavcodec/simple_idct_template.c`) with the identity permutation
//! (`FF_IDCT_PERM_NONE`), plus `get_pixels_unaligned` from
//! `libavcodec/pixblockdsp.c`.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `spp`:
//!   - `quality` (int, default 3, range 0..6 = `MAX_LEVEL`) - number of
//!     DCT blocks averaged per 8x8 output block is `1 << quality`.
//!   - `qp` (int, default 0, range 0..63) - constant quantiser; 0 means
//!     "read the frame QP table".
//!   - `mode` (int, default `hard` = 0, range 0..1, unit `mode`:
//!     `hard`=0, `soft`=1) - thresholding mode.
//!   - `use_bframe_qp` (bool, default 0, range 0..1) - use B-frames' QP.
//!   - Positional: `quality qp mode use_bframe_qp`.
//! * `stereo3d`:
//!   - `in` (int, default `sbsl` = `SIDE_BY_SIDE_LR`, range
//!     `INTERLEAVE_ROWS_LR`..`HDMI`). Named constants (unit `in`): `ab2l`,
//!     `tb2l`, `ab2r`, `tb2r`, `abl`, `tbl`, `abr`, `tbr`, `al`, `ar`,
//!     `sbs2l`, `sbs2r`, `sbsl`, `sbsr`, `irl`, `irr`, `icl`, `icr`.
//!   - `out` (int, default `arcd` = `ANAGLYPH_RC_DUBOIS`, range
//!     0..`HDMI`). Named constants (unit `out`): the same layout names plus
//!     `agmc agmd agmg agmh`, `arbg arcc arcd arcg arch argg`,
//!     `aybc aybd aybg aybh`, `chl chr`, `hdmi`, `ml mr`.
//!   - Positional: `in out`.
//! * `swapuv`: no options.
//! * `telecine`:
//!   - `first_field` (int, default 0, range 0..1, unit `field`:
//!     `top`/`t`=0, `bottom`/`b`=1).
//!   - `pattern` (string, default `23`) - field display counts; every
//!     character must be a decimal digit, one frame is emitted per pair of
//!     fields.
//!   - Positional: `first_field pattern`.
//! * `thumbnail`:
//!   - `n` (int, default 100, range 2..INT_MAX) - frames per batch.
//!   - `log` (int, default `info` = 32, range INT_MIN..INT_MAX, unit
//!     `level`: `quiet`=-8, `info`=32, `verbose`=40) - stats log level.
//!   - Positional: `n log`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `spp`: `yuv444p yuv422p yuv420p yuv411p yuv410p yuv440p yuvj444p
//!   yuvj422p yuvj420p yuvj440p gray gbrp` (the 8-bit members of its
//!   `pix_fmts[]`; the 9/10-bit members are rejected, see limits).
//! * `stereo3d`: for anaglyph outputs only `rgb24 bgr24`; for every other
//!   output the 8-bit members of `other_pix_fmts[]` (`rgb24 bgr24 rgba
//!   bgra argb abgr rgb0 bgr0 0rgb 0bgr gbrp yuv410p yuv411p yuv420p
//!   yuva420p yuv422p yuva422p yuv440p yuv444p yuva444p yuvj411p yuvj420p
//!   yuvj422p yuvj440p yuvj444p`; the 9..16-bit members are rejected).
//! * `swapuv`: every format for which `is_planar_yuv()` holds - all
//!   components full (offset 0, shift 0), plane index == component index,
//!   at least 3 components, U/V same depth, and no flags besides
//!   BE/PLANAR/ALPHA. Notably this *rejects* packed formats and `gbrp`
//!   (RGB flag), `gray` (<3 components) and `nv12` (U/V share plane 1).
//! * `telecine`: every format without the BITSTREAM, HWACCEL or PAL flags
//!   (any depth - the filter is just plane copies).
//! * `thumbnail`: the ten packed RGB formats `rgb24 bgr24 rgba bgra rgb0
//!   bgr0 abgr argb 0bgr 0rgb`, plus every format whose descriptor has 1
//!   colour component or is planar, is not float/bitstream, is 8-bit or
//!   little-endian on this host, has U and V in different planes (when it
//!   has 3 components) and is at most 16-bit.
//!
//! # Port notes / limits
//!
//! * `spp` implements the 8-bit path only (`store_slice_c`); for 9/10-bit
//!   inputs `store_slice16_c` is not ported and the format is rejected.
//!   The default `avcodec_dct_init` configuration is assumed (8-bit,
//!   `dct_algo`/`idct_algo` auto): the exact IJG islow FDCT and the int16
//!   simple IDCT with the identity permutation. `AVFrame` QP-table side
//!   data (`ff_qp_table_extract`) is not modelled: when `qp=0` the filter
//!   is a passthrough, so tests always set a constant `qp`.
//! * `spp`'s slice threading collapses to one job; `process_command`
//!   runtime updates of `quality`/`level` are not modelled by this
//!   crate's filter API (options apply at configure time).
//! * `stereo3d` models `AVFilterLink.frame_rate`, `time_base`,
//!   `sample_aspect_ratio`, `colorspace` etc. only partially: the filter
//!   exposes public `frame_rate`, `sample_aspect_ratio` and time-base
//!   bookkeeping fields; pixel output does not depend on them. Slice
//!   threading collapses to one job. The `HDMI` output packing and the
//!   alternating-frame modes are implemented through [`StreamFilter`]
//!   (multiple output frames per input, `prev` buffering); the
//!   single-frame [`FilterInstance`] path returns the first frame and
//!   `AVERROR(EAGAIN)` when the C filter would emit nothing.
//! * `stereo3d`'s `MONO_L`/`MONO_R` output from a row-interleaved input
//!   doubles the output linesize in upstream code, which can write past a
//!   tightly allocated frame; this port allocates the extra stride for
//!   that case instead of writing out of bounds (documented deviation;
//!   the visible rows match).
//! * `stereo3d`'s anaglyph-from-column-interleaved path (`anaglyph_ic`)
//!   reads up to one pixel past the end of the right-eye plane in
//!   upstream (it relies on frame padding); the port returns
//!   `AVERROR_INVALIDDATA` when a source read would leave the plane, so
//!   such combinations (e.g. `icl:arcg`) are not oracle-tested. The same
//!   applies where upstream writes into the alignment padding of a frame:
//!   the port clips those writes at the plane end (they are never read
//!   back).
//! * `telecine` reads the input frame rate from `AVFilterLink.frame_rate`,
//!   absent from [`Link`]: [`TelecineFilter`] exposes a public
//!   `frame_rate` field (default `0/1`, i.e. "invalid" like an unset link
//!   rate - configure then fails with EINVAL, as upstream does). The
//!   timestamp bookkeeping follows upstream (`ts_unit`,
//!   `frame_count_in`); rawvideo output bytes do not depend on it. A
//!   pattern of all zeros gives `pts.den == 0`; upstream divides by zero
//!   in `config_output`, the port guards it and never emits a frame.
//! * `telecine` buffers at most one partial field pair; like upstream
//!   `uninit` it is dropped at EOF (no drain).
//! * `thumbnail`'s histogram scan is executed as a single slice (the
//!   per-thread partial histograms sum to the same counts, so
//!   `-filter_threads 1` oracle runs match exactly). Its `log` option
//!   only selects an `av_log` level, which this crate has no sink for.
//! * Timeline support (`AVFILTER_FLAG_SUPPORT_TIMELINE_*`,
//!   `ctx->is_disabled`) and dynamic frame parameters are not modelled by
//!   this crate's filter API.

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
    clippy::never_loop
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_image_fill_linesizes, av_mul_q, av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale,
    frame_flag, AVBuffer, AVFrame, AVRational, PixDesc, AV_NOPTS_VALUE,
};

const AV_FRAME_FLAG_INTERLACED: i32 = frame_flag::INTERLACED;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = frame_flag::TOP_FIELD_FIRST;

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EAGAIN: i32 = -11;

// AVPixelFormat ids absent from `rustmpeg_util::pixfmt` (the descriptor
// table in `pixdesc_data` carries them).
const AV_PIX_FMT_RGB0: i32 = 119;
const AV_PIX_FMT_0BGR: i32 = 120;
const AV_PIX_FMT_BGR0: i32 = 121;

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

/// `FFALIGN` for the positive sizes used here.
fn ffalign(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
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

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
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

/// `av_image_copy_plane()`: copies `rows` rows of `row_bytes` bytes with
/// independent source/destination strides.
fn copy_plane_rows(
    dst: &mut AVFrame,
    dp: usize,
    dst_y0: usize,
    dst_step: usize,
    src: &AVFrame,
    sp: usize,
    src_y0: usize,
    src_step: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<(), i32> {
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    let src_ls_raw = src.linesize[sp];
    if src_ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let src_ls = if src_ls_raw == 0 {
        row_bytes
    } else {
        src_ls_raw as usize
    };
    if src_ls < row_bytes {
        return Err(AVERROR_INVALIDDATA);
    }
    let sdata = src.plane(sp);
    if sdata.len() < plane_need(src_ls, row_bytes, (rows - 1) * src_step + 1) + src_y0 * src_ls {
        return Err(AVERROR_INVALIDDATA);
    }
    let dst_ls_raw = dst.linesize[dp];
    if dst_ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let dst_ls = if dst_ls_raw == 0 {
        row_bytes
    } else {
        dst_ls_raw as usize
    };
    if dst_ls < row_bytes {
        return Err(AVERROR_INVALIDDATA);
    }
    let ddata = dst.plane_mut(dp);
    if ddata.len() < plane_need(dst_ls, row_bytes, (rows - 1) * dst_step + 1) + dst_y0 * dst_ls {
        return Err(AVERROR_INVALIDDATA);
    }
    for k in 0..rows {
        let so = (src_y0 + k * src_step) * src_ls;
        let dofs = (dst_y0 + k * dst_step) * dst_ls;
        ddata[dofs..dofs + row_bytes].copy_from_slice(&sdata[so..so + row_bytes]);
    }
    Ok(())
}

/// Copy all planes of `src` into `dst` (which must already be allocated
/// with the same dimensions/formats or larger linesizes).
fn copy_frame_pixels(dst: &mut AVFrame, src: &AVFrame) -> Result<(), i32> {
    let d = av_pix_fmt_desc_get(src.format).ok_or(AVERROR_INVALIDDATA)?;
    let ls = av_image_fill_linesizes(src.format, src.width).map_err(|_| AVERROR_INVALIDDATA)?;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, src.width, src.height, p);
        copy_plane_rows(dst, p, 0, 1, src, p, 0, 1, ls[p].max(0) as usize, ph)?;
    }
    Ok(())
}

// ================================================================== swapuv

/// `vf_swapuv.c` - swap the U and V planes.
///
/// The C `get_video_buffer` hook swaps the planes of a freshly allocated
/// buffer before the filter writes into it; this port has no buffer
/// allocation hook (frames are owned by the caller), so only the
/// `filter_frame` swap is modelled - which is the observable behaviour for
/// an already allocated input frame.
pub struct SwapUvFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl SwapUvFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        }))
    }
}

/// `is_planar_yuv()` of `vf_swapuv.c`.
fn is_planar_yuv(desc: &PixDesc) -> bool {
    let allowed = AV_PIX_FMT_FLAG_BE | AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_ALPHA;
    if desc.flags & !allowed != 0
        || desc.nb_components < 3
        || desc.comp[1].depth != desc.comp[2].depth
    {
        return false;
    }
    for i in 0..desc.nb_components.max(0) as usize {
        if desc.comp[i].offset != 0 || desc.comp[i].shift != 0 || desc.comp[i].plane != i as i32 {
            return false;
        }
    }
    true
}

impl FilterInstance for SwapUvFilter {
    fn name(&self) -> &str {
        "swapuv"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut out = Vec::new();
        for fmt in 0..1024 {
            if let Some(d) = av_pix_fmt_desc_get(fmt) {
                if is_planar_yuv(&d) {
                    out.push(fmt);
                }
            }
        }
        out
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !is_planar_yuv(&d) {
            return Err(EINVAL);
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        // do_swap(): FFSWAP data/linesize/buf of planes 1 and 2.
        frame.buf.swap(1, 2);
        frame.linesize.swap(1, 2);
        frame.data_offset.swap(1, 2);
        Ok(frame)
    }
}

impl StreamFilter for SwapUvFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================ telecine

/// `vf_telecine.c` - apply a telecine pattern.
pub struct TelecineFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub first_field: i32,
    pub pattern: String,
    /// Input frame rate (`AVFilterLink.frame_rate`, absent from [`Link`]).
    pub frame_rate: AVRational,
    pattern_pos: usize,
    start_time: i64,
    pts: AVRational,
    ts_unit: AVRational,
    out_cnt: i32,
    occupied: bool,
    nb_planes: usize,
    planeheight: [i32; 4],
    stride: [i32; 4],
    frames: Vec<AVFrame>,
    temp: AVFrame,
    frame_count_in: i64,
    configured: bool,
}

impl TelecineFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            first_field: 0,
            pattern: "23".to_string(),
            frame_rate: AVRational::new(0, 1),
            pattern_pos: 0,
            start_time: AV_NOPTS_VALUE,
            pts: AVRational::new(0, 1),
            ts_unit: AVRational::new(0, 1),
            out_cnt: 0,
            occupied: false,
            nb_planes: 0,
            planeheight: [0; 4],
            stride: [0; 4],
            frames: Vec::new(),
            temp: AVFrame::new(),
            frame_count_in: 0,
            configured: false,
        });
        walk_opts(args, &["first_field", "pattern"], |key, val| {
            match key {
                "first_field" => {
                    s.first_field = parse_int_named(
                        val,
                        &[("top", 0), ("t", 0), ("bottom", 1), ("b", 1)],
                        0.0,
                        1.0,
                    )? as i32;
                }
                "pattern" => s.pattern = strip_quotes(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): validate the pattern and derive the pts advance.
        if s.pattern.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut max = 0i32;
        let mut num = 0i32;
        let mut den = 0i32;
        for c in s.pattern.bytes() {
            if !c.is_ascii_digit() {
                return Err(AVERROR_INVALIDDATA);
            }
            max = max.max(i32::from(c - b'0'));
            num += 2;
            den += i32::from(c - b'0');
        }
        s.pts = AVRational::new(num, den);
        s.out_cnt = (max + 1) / 2;
        Ok(s)
    }

    /// `config_input()`: allocate the frame buffers and plane geometry.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if desc.flags
            & (AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            return Err(EINVAL);
        }
        self.temp = alloc_video_frame(format, w, h)?;
        self.frames = Vec::new();
        for _ in 0..self.out_cnt {
            self.frames.push(alloc_video_frame(format, w, h)?);
        }
        self.stride = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        self.planeheight[1] = ceil_rshift(h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        Ok(())
    }

    /// `config_output()`: derive `ts_unit` from the input frame rate.
    fn setup_ts(&mut self, time_base: AVRational) -> Result<(), i32> {
        let fps = self.frame_rate;
        if fps.num == 0 || fps.den == 0 {
            return Err(EINVAL);
        }
        // fps = av_mul_q(fps, av_inv_q(s->pts))
        let inv_pts = AVRational::new(self.pts.den, self.pts.num);
        let fps = av_mul_q(fps, inv_pts);
        // outlink->time_base = av_mul_q(inlink->time_base, s->pts)
        let out_tb = av_mul_q(time_base, self.pts);
        // s->ts_unit = av_inv_q(av_mul_q(fps, outlink->time_base))
        let prod = av_mul_q(fps, out_tb);
        self.ts_unit = if prod.den == 0 || prod.num == 0 {
            AVRational::new(0, 1)
        } else {
            AVRational::new(prod.den, prod.num)
        };
        Ok(())
    }

    fn process(&mut self, frame: &AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        if self.start_time == AV_NOPTS_VALUE {
            self.start_time = frame.pts;
        }
        let mut len = i32::from(self.pattern.as_bytes()[self.pattern_pos] - b'0');
        self.pattern_pos += 1;
        if self.pattern_pos >= self.pattern.len() {
            self.pattern_pos = 0;
        }
        if len == 0 {
            return Ok(out);
        }
        let ff = self.first_field as usize;
        let mut nout = 0usize;
        if self.occupied {
            // Earlier field from the buffered picture, later field from
            // the new one.
            copy_plane_rows(
                &mut self.frames[nout],
                0,
                ff,
                2,
                &self.temp,
                0,
                ff,
                2,
                self.stride[0] as usize,
                ((self.planeheight[0] - self.first_field + 1) / 2) as usize,
            )?;
            copy_plane_rows(
                &mut self.frames[nout],
                0,
                1 - ff,
                2,
                frame,
                0,
                1 - ff,
                2,
                self.stride[0] as usize,
                ((self.planeheight[0] - (1 - self.first_field) + 1) / 2) as usize,
            )?;
            for i in 1..self.nb_planes {
                copy_plane_rows(
                    &mut self.frames[nout],
                    i,
                    ff,
                    2,
                    &self.temp,
                    i,
                    ff,
                    2,
                    self.stride[i] as usize,
                    ((self.planeheight[i] - self.first_field + 1) / 2) as usize,
                )?;
                copy_plane_rows(
                    &mut self.frames[nout],
                    i,
                    1 - ff,
                    2,
                    frame,
                    i,
                    1 - ff,
                    2,
                    self.stride[i] as usize,
                    ((self.planeheight[i] - (1 - self.first_field) + 1) / 2) as usize,
                )?;
            }
            self.frames[nout].flags |= AV_FRAME_FLAG_INTERLACED;
            if self.first_field != 0 {
                self.frames[nout].flags &= !AV_FRAME_FLAG_TOP_FIELD_FIRST;
            } else {
                self.frames[nout].flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
            }
            nout += 1;
            len -= 1;
            self.occupied = false;
        }
        while len >= 2 {
            copy_frame_pixels(&mut self.frames[nout], frame)?;
            self.frames[nout].flags |=
                frame.flags & (AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST);
            nout += 1;
            len -= 2;
        }
        if len >= 1 {
            copy_frame_pixels(&mut self.temp, frame)?;
            self.occupied = true;
        }
        for i in 0..nout {
            let mut oframe = self.frames[i].clone();
            let interlaced = oframe.flags & AV_FRAME_FLAG_INTERLACED != 0;
            let tff = oframe.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0;
            // av_frame_copy_props(oframe, inpicref) - the flag bits below are
            // then restored from the buffered frame, exactly like the C.
            oframe.pts = frame_pts(self.start_time, self.frame_count_in, self.ts_unit);
            oframe.pkt_dts = frame.pkt_dts;
            oframe.time_base = frame.time_base;
            oframe.sample_aspect_ratio = frame.sample_aspect_ratio;
            oframe.color_range = frame.color_range;
            oframe.color_primaries = frame.color_primaries;
            oframe.color_trc = frame.color_trc;
            oframe.colorspace = frame.colorspace;
            oframe.chroma_location = frame.chroma_location;
            if interlaced {
                oframe.flags |= AV_FRAME_FLAG_INTERLACED;
            } else {
                oframe.flags &= !AV_FRAME_FLAG_INTERLACED;
            }
            if tff {
                oframe.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
            } else {
                oframe.flags &= !AV_FRAME_FLAG_TOP_FIELD_FIRST;
            }
            self.frame_count_in += 1;
            out.push(oframe);
        }
        Ok(out)
    }
}

fn frame_pts(start_time: i64, frame_count_in: i64, ts_unit: AVRational) -> i64 {
    let base = if start_time == AV_NOPTS_VALUE {
        0
    } else {
        start_time
    };
    if ts_unit.den == 0 {
        return base;
    }
    base + av_rescale(
        frame_count_in,
        i64::from(ts_unit.num),
        i64::from(ts_unit.den),
    )
}

impl FilterInstance for TelecineFilter {
    fn name(&self) -> &str {
        "telecine"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)?;
        self.setup_ts(link.time_base)?;
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut v = self.process(&frame)?;
        if v.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(v.remove(0))
        }
    }
}

impl StreamFilter for TelecineFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.process(&frame)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =============================================================== thumbnail

/// `HIST_SIZE` of `vf_thumbnail.c`.
pub const HIST_SIZE: usize = 3 * 256;

const AV_LOG_QUIET: i32 = -8;
const AV_LOG_INFO: i32 = 32;
const AV_LOG_VERBOSE: i32 = 40;

struct ThumbFrame {
    buf: Option<AVFrame>,
    histogram: [i32; HIST_SIZE],
}

/// `vf_thumbnail.c` - select the most representative frame of a batch.
pub struct ThumbnailFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub n_frames: i32,
    pub loglevel: i32,
    frames: Vec<ThumbFrame>,
    n: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    planes: i32,
    bitdepth: i32,
    tb: AVRational,
    configured: bool,
}

impl ThumbnailFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            n_frames: 100,
            loglevel: AV_LOG_INFO,
            frames: Vec::new(),
            n: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            planes: 0,
            bitdepth: 0,
            tb: AVRational::new(0, 1),
            configured: false,
        });
        walk_opts(args, &["n", "log"], |key, val| {
            match key {
                "n" => s.n_frames = parse_int_opt(val, 2.0, i32::MAX as f64)? as i32,
                "log" => {
                    s.loglevel = parse_int_named(
                        val,
                        &[
                            ("quiet", i64::from(AV_LOG_QUIET)),
                            ("info", i64::from(AV_LOG_INFO)),
                            ("verbose", i64::from(AV_LOG_VERBOSE)),
                        ],
                        i32::MIN as f64,
                        i32::MAX as f64,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): allocate the frame cache.
        s.frames = (0..s.n_frames)
            .map(|_| ThumbFrame {
                buf: None,
                histogram: [0; HIST_SIZE],
            })
            .collect();
        Ok(s)
    }

    /// `query_formats()` acceptance test for one format.
    fn format_ok(d: &PixDesc) -> bool {
        let packed = matches!(
            d.fmt,
            AV_PIX_FMT_RGB24
                | AV_PIX_FMT_BGR24
                | AV_PIX_FMT_RGBA
                | AV_PIX_FMT_BGRA
                | AV_PIX_FMT_RGB0
                | AV_PIX_FMT_BGR0
                | AV_PIX_FMT_ABGR
                | AV_PIX_FMT_ARGB
                | AV_PIX_FMT_0BGR
                | AV_PIX_FMT_0RGB
        );
        if packed {
            return true;
        }
        let alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
        let color_comps = d.nb_components - i32::from(alpha);
        let planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        (color_comps == 1 || planar)
            && d.flags & (AV_PIX_FMT_FLAG_FLOAT | AV_PIX_FMT_FLAG_BITSTREAM) == 0
            && (d.comp[0].depth <= 8 || d.flags & AV_PIX_FMT_FLAG_BE == 0)
            && (d.nb_components < 3 || d.comp[1].plane != d.comp[2].plane)
            && d.comp[0].depth <= 16
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !Self::format_ok(&d) {
            return Err(EINVAL);
        }
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)?
            - i32::from(d.flags & AV_PIX_FMT_FLAG_ALPHA != 0);
        self.bitdepth = d.comp[0].depth;
        self.tb = link.time_base;
        self.configured = true;
        Ok(())
    }

    /// `get_hist8()`.
    fn get_hist8(hist: &mut [i32], p: &[u8], stride: usize, width: usize, height: usize) {
        for y in 0..height {
            let row = &p[y * stride..];
            for x in 0..width {
                hist[row[x] as usize] += 1;
            }
        }
    }

    /// `get_hist16()` (little-endian host: the `AV_RN64` lanes reduce to
    /// one shifted sample each).
    fn get_hist16(
        hist: &mut [i32],
        p: &[u8],
        stride: usize,
        width: usize,
        height: usize,
        shift: u32,
    ) {
        for y in 0..height {
            let row = &p[y * stride..];
            for x in 0..width {
                let v = u16::from_ne_bytes([row[2 * x], row[2 * x + 1]]);
                hist[((v >> shift) & 0xff) as usize] += 1;
            }
        }
    }

    /// `do_slice()` with a single job (the per-thread partial histograms
    /// sum to the same counts).
    fn do_slice(&self, frame: &AVFrame, hist: &mut [i32; HIST_SIZE]) -> Result<(), i32> {
        hist.fill(0);
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        match frame.format {
            AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => {
                let (p, stride) = plane_view(frame, 0, w * 3, h)?;
                for y in 0..h {
                    let row = &p[y * stride..];
                    for x in 0..w {
                        hist[row[x * 3] as usize] += 1;
                        hist[256 + row[x * 3 + 1] as usize] += 1;
                        hist[2 * 256 + row[x * 3 + 2] as usize] += 1;
                    }
                }
            }
            AV_PIX_FMT_RGB0 | AV_PIX_FMT_BGR0 | AV_PIX_FMT_RGBA | AV_PIX_FMT_BGRA => {
                let (p, stride) = plane_view(frame, 0, w * 4, h)?;
                for y in 0..h {
                    let row = &p[y * stride..];
                    for x in 0..w {
                        hist[row[x * 4] as usize] += 1;
                        hist[256 + row[x * 4 + 1] as usize] += 1;
                        hist[2 * 256 + row[x * 4 + 2] as usize] += 1;
                    }
                }
            }
            AV_PIX_FMT_0RGB | AV_PIX_FMT_0BGR | AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR => {
                let (p, stride) = plane_view(frame, 0, w * 4, h)?;
                for y in 0..h {
                    let row = &p[y * stride..];
                    for x in 0..w {
                        hist[row[x * 4 + 1] as usize] += 1;
                        hist[256 + row[x * 4 + 2] as usize] += 1;
                        hist[2 * 256 + row[x * 4 + 3] as usize] += 1;
                    }
                }
            }
            _ => {
                for plane in 0..self.planes.max(0) as usize {
                    let pw = self.planewidth[plane].max(0) as usize;
                    let ph = self.planeheight[plane].max(0) as usize;
                    let (p, stride) = plane_view(frame, plane, pw, ph)?;
                    let hh = &mut hist[256 * plane..256 * plane + 256];
                    if self.bitdepth > 8 {
                        Self::get_hist16(hh, p, stride, pw, ph, (self.bitdepth - 8) as u32);
                    } else {
                        Self::get_hist8(hh, p, stride, pw, ph);
                    }
                }
            }
        }
        Ok(())
    }

    /// `get_best_frame()`.
    fn get_best_frame(&mut self) -> Result<AVFrame, i32> {
        let nb_frames = self.n as usize;
        let mut avg_hist = [0f64; HIST_SIZE];
        for (j, avg) in avg_hist.iter_mut().enumerate() {
            for i in 0..nb_frames {
                *avg += f64::from(self.frames[i].histogram[j]);
            }
            *avg /= nb_frames as f64;
        }
        let mut best_frame_idx = 0usize;
        let mut min_sq_err = -1f64;
        for i in 0..nb_frames {
            let mut sq_err = 0f64;
            for j in 0..HIST_SIZE {
                let err = avg_hist[j] - f64::from(self.frames[i].histogram[j]);
                sq_err += err * err;
            }
            if i == 0 || sq_err < min_sq_err {
                best_frame_idx = i;
                min_sq_err = sq_err;
            }
        }
        for i in 0..nb_frames {
            self.frames[i].histogram = [0; HIST_SIZE];
            if i != best_frame_idx {
                self.frames[i].buf = None;
            }
        }
        self.n = 0;
        // The upstream av_log() of the selection has no sink in this crate.
        self.frames[best_frame_idx].buf.take().ok_or(EINVAL)
    }

    fn process(&mut self, frame: AVFrame) -> Result<Option<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.n < 0 || self.n as usize >= self.frames.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let idx = self.n as usize;
        self.frames[idx].buf = Some(frame);
        let mut hist = [0i32; HIST_SIZE];
        {
            let f = self.frames[idx].buf.as_ref().ok_or(EINVAL)?;
            self.do_slice(f, &mut hist)?;
        }
        for j in 0..HIST_SIZE {
            self.frames[idx].histogram[j] += hist[j];
        }
        self.n += 1;
        if self.n < self.n_frames {
            return Ok(None);
        }
        Ok(Some(self.get_best_frame()?))
    }
}

impl FilterInstance for ThumbnailFilter {
    fn name(&self) -> &str {
        "thumbnail"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        let mut out = Vec::new();
        for fmt in 0..1024 {
            if let Some(d) = av_pix_fmt_desc_get(fmt) {
                if Self::format_ok(&d) {
                    out.push(fmt);
                }
            }
        }
        out
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        match self.process(frame)? {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for ThumbnailFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(self.process(frame)?.into_iter().collect())
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.n > 0 {
            Ok(vec![self.get_best_frame()?])
        } else {
            Ok(Vec::new())
        }
    }
}

// ====================================================================== spp

/// `MAX_LEVEL` of `vf_spp.h`.
pub const SPP_MAX_LEVEL: i32 = 6;

const MODE_HARD: i32 = 0;
const MODE_SOFT: i32 = 1;

/// 8-bit members of `vf_spp.c`'s `pix_fmts[]`.
const SPP_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuvj444p", "yuvj422p",
    "yuvj420p", "yuvj440p", "gray", "gbrp",
];

/// `ldither[8][8]` of `vf_spp.c`.
const LDITHER: [[u8; 8]; 8] = [
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
];

/// `offset[128][2]` of `vf_spp.c` (sub-block DCT positions per quality).
const SPP_OFFSET: [[u8; 2]; 128] = [
    [0, 0],
    [0, 0],
    [0, 0],
    [4, 4],
    [0, 0],
    [2, 2],
    [6, 4],
    [4, 6],
    [0, 0],
    [5, 1],
    [2, 2],
    [7, 3],
    [4, 4],
    [1, 5],
    [6, 6],
    [3, 7],
    [0, 0],
    [4, 0],
    [1, 1],
    [5, 1],
    [3, 2],
    [7, 2],
    [2, 3],
    [6, 3],
    [0, 4],
    [4, 4],
    [1, 5],
    [5, 5],
    [3, 6],
    [7, 6],
    [2, 7],
    [6, 7],
    [0, 0],
    [0, 2],
    [0, 4],
    [0, 6],
    [1, 1],
    [1, 3],
    [1, 5],
    [1, 7],
    [2, 0],
    [2, 2],
    [2, 4],
    [2, 6],
    [3, 1],
    [3, 3],
    [3, 5],
    [3, 7],
    [4, 0],
    [4, 2],
    [4, 4],
    [4, 6],
    [5, 1],
    [5, 3],
    [5, 5],
    [5, 7],
    [6, 0],
    [6, 2],
    [6, 4],
    [6, 6],
    [7, 1],
    [7, 3],
    [7, 5],
    [7, 7],
    [0, 0],
    [4, 4],
    [0, 4],
    [4, 0],
    [2, 2],
    [6, 6],
    [2, 6],
    [6, 2],
    [0, 2],
    [4, 6],
    [0, 6],
    [4, 2],
    [2, 0],
    [6, 4],
    [2, 4],
    [6, 0],
    [1, 1],
    [5, 5],
    [1, 5],
    [5, 1],
    [3, 3],
    [7, 7],
    [3, 7],
    [7, 3],
    [1, 3],
    [5, 7],
    [1, 7],
    [5, 3],
    [3, 1],
    [7, 5],
    [3, 5],
    [7, 1],
    [0, 1],
    [4, 5],
    [0, 5],
    [4, 1],
    [2, 3],
    [6, 7],
    [2, 7],
    [6, 3],
    [0, 3],
    [4, 7],
    [0, 7],
    [4, 3],
    [2, 1],
    [6, 5],
    [2, 5],
    [6, 1],
    [1, 0],
    [5, 4],
    [1, 4],
    [5, 0],
    [3, 2],
    [7, 6],
    [3, 6],
    [7, 2],
    [1, 2],
    [5, 6],
    [1, 6],
    [5, 2],
    [3, 0],
    [7, 4],
    [3, 4],
    [7, 0],
];

#[inline]
fn descale(x: i32, n: u32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// `ff_jpeg_fdct_islow_8` (`jfdctint_template.c`, `BITS_IN_JSAMPLE == 8`,
/// `CONST_BITS = 13`, `PASS1_BITS = OUT_SHIFT = 4`).
fn fdct_islow_8(block: &mut [i16; 64]) {
    const FIX_0_298631336: i32 = 2446;
    const FIX_0_390180644: i32 = 3196;
    const FIX_0_541196100: i32 = 4433;
    const FIX_0_765366865: i32 = 6270;
    const FIX_0_899976223: i32 = 7373;
    const FIX_1_175875602: i32 = 9633;
    const FIX_1_501321110: i32 = 12299;
    const FIX_1_847759065: i32 = 15137;
    const FIX_1_961570560: i32 = 16069;
    const FIX_2_053119869: i32 = 16819;
    const FIX_2_562915447: i32 = 20995;
    const FIX_3_072711026: i32 = 25172;

    // Pass 1: rows.
    for ctr in 0..8 {
        let d = &mut block[ctr * 8..ctr * 8 + 8];
        let tmp0 = i32::from(d[0]) + i32::from(d[7]);
        let mut tmp7 = i32::from(d[0]) - i32::from(d[7]);
        let tmp1 = i32::from(d[1]) + i32::from(d[6]);
        let mut tmp6 = i32::from(d[1]) - i32::from(d[6]);
        let tmp2 = i32::from(d[2]) + i32::from(d[5]);
        let mut tmp5 = i32::from(d[2]) - i32::from(d[5]);
        let tmp3 = i32::from(d[3]) + i32::from(d[4]);
        let mut tmp4 = i32::from(d[3]) - i32::from(d[4]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        d[0] = ((tmp10 + tmp11) * (1 << 4)) as i16;
        d[4] = ((tmp10 - tmp11) * (1 << 4)) as i16;

        let mut z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        d[2] = descale(z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)), 13 - 4) as i16;
        d[6] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            13 - 4,
        ) as i16;

        z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = z3.wrapping_add(z4).wrapping_mul(FIX_1_175875602);

        tmp4 = tmp4.wrapping_mul(FIX_0_298631336);
        tmp5 = tmp5.wrapping_mul(FIX_2_053119869);
        tmp6 = tmp6.wrapping_mul(FIX_3_072711026);
        tmp7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        d[7] = descale(tmp4.wrapping_add(z1).wrapping_add(z3), 13 - 4) as i16;
        d[5] = descale(tmp5.wrapping_add(z2).wrapping_add(z4), 13 - 4) as i16;
        d[3] = descale(tmp6.wrapping_add(z2).wrapping_add(z3), 13 - 4) as i16;
        d[1] = descale(tmp7.wrapping_add(z1).wrapping_add(z4), 13 - 4) as i16;
    }

    // Pass 2: columns.
    for ctr in 0..8 {
        let tmp0 = i32::from(block[0 * 8 + ctr]) + i32::from(block[7 * 8 + ctr]);
        let mut tmp7 = i32::from(block[0 * 8 + ctr]) - i32::from(block[7 * 8 + ctr]);
        let tmp1 = i32::from(block[1 * 8 + ctr]) + i32::from(block[6 * 8 + ctr]);
        let mut tmp6 = i32::from(block[1 * 8 + ctr]) - i32::from(block[6 * 8 + ctr]);
        let tmp2 = i32::from(block[2 * 8 + ctr]) + i32::from(block[5 * 8 + ctr]);
        let mut tmp5 = i32::from(block[2 * 8 + ctr]) - i32::from(block[5 * 8 + ctr]);
        let tmp3 = i32::from(block[3 * 8 + ctr]) + i32::from(block[4 * 8 + ctr]);
        let mut tmp4 = i32::from(block[3 * 8 + ctr]) - i32::from(block[4 * 8 + ctr]);

        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;

        block[0 * 8 + ctr] = descale(tmp10 + tmp11, 4) as i16;
        block[4 * 8 + ctr] = descale(tmp10 - tmp11, 4) as i16;

        let mut z1 = (tmp12 + tmp13).wrapping_mul(FIX_0_541196100);
        block[2 * 8 + ctr] =
            descale(z1.wrapping_add(tmp13.wrapping_mul(FIX_0_765366865)), 13 + 4) as i16;
        block[6 * 8 + ctr] = descale(
            z1.wrapping_add(tmp12.wrapping_mul(-FIX_1_847759065)),
            13 + 4,
        ) as i16;

        z1 = tmp4 + tmp7;
        let mut z2 = tmp5 + tmp6;
        let mut z3 = tmp4 + tmp6;
        let mut z4 = tmp5 + tmp7;
        let z5 = z3.wrapping_add(z4).wrapping_mul(FIX_1_175875602);

        tmp4 = tmp4.wrapping_mul(FIX_0_298631336);
        tmp5 = tmp5.wrapping_mul(FIX_2_053119869);
        tmp6 = tmp6.wrapping_mul(FIX_3_072711026);
        tmp7 = tmp7.wrapping_mul(FIX_1_501321110);
        z1 = z1.wrapping_mul(-FIX_0_899976223);
        z2 = z2.wrapping_mul(-FIX_2_562915447);
        z3 = z3.wrapping_mul(-FIX_1_961570560);
        z4 = z4.wrapping_mul(-FIX_0_390180644);

        z3 = z3.wrapping_add(z5);
        z4 = z4.wrapping_add(z5);

        block[7 * 8 + ctr] = descale(tmp4.wrapping_add(z1).wrapping_add(z3), 13 + 4) as i16;
        block[5 * 8 + ctr] = descale(tmp5.wrapping_add(z2).wrapping_add(z4), 13 + 4) as i16;
        block[3 * 8 + ctr] = descale(tmp6.wrapping_add(z2).wrapping_add(z3), 13 + 4) as i16;
        block[1 * 8 + ctr] = descale(tmp7.wrapping_add(z1).wrapping_add(z4), 13 + 4) as i16;
    }
}

/// `idctRowCondDC_int16_8bit` (`simple_idct_template.c`, 8-bit,
/// `IN_IDCT_DEPTH == 16`, little-endian 64-bit fast path).
fn idct_row_cond_dc(row: &mut [i16]) {
    const W1: i32 = 22725;
    const W2: i32 = 21407;
    const W3: i32 = 19266;
    const W4: i32 = 16383;
    const W5: i32 = 12873;
    const W6: i32 = 8867;
    const W7: i32 = 4520;
    const ROW_SHIFT: u32 = 11;
    const DC_SHIFT: u32 = 3;

    // AV_RN64A(row) & ~ROW0_MASK with ROW0_MASK = 0xffff on LE: rows 1..7.
    if row[1..8].iter().all(|&v| v == 0) {
        let temp = ((i32::from(row[0]) * (1 << DC_SHIFT)) & 0xffff) as u16;
        for v in row.iter_mut() {
            *v = temp as i16;
        }
        return;
    }

    let mut a0 = W4
        .wrapping_mul(i32::from(row[0]))
        .wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(i32::from(row[2])));
    a1 = a1.wrapping_add(W6.wrapping_mul(i32::from(row[2])));
    a2 = a2.wrapping_sub(W6.wrapping_mul(i32::from(row[2])));
    a3 = a3.wrapping_sub(W2.wrapping_mul(i32::from(row[2])));

    let mut b0 = W1.wrapping_mul(i32::from(row[1]));
    let mut b1 = W3.wrapping_mul(i32::from(row[1]));
    let mut b2 = W5.wrapping_mul(i32::from(row[1]));
    let mut b3 = W7.wrapping_mul(i32::from(row[1]));

    b0 = b0.wrapping_add(W3.wrapping_mul(i32::from(row[3])));
    b1 = b1.wrapping_sub(W7.wrapping_mul(i32::from(row[3])));
    b2 = b2.wrapping_sub(W1.wrapping_mul(i32::from(row[3])));
    b3 = b3.wrapping_sub(W5.wrapping_mul(i32::from(row[3])));

    if row[4..8].iter().any(|&v| v != 0) {
        a0 = a0
            .wrapping_add(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_add(W6.wrapping_mul(i32::from(row[6])));
        a1 = a1
            .wrapping_sub(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_sub(W2.wrapping_mul(i32::from(row[6])));
        a2 = a2
            .wrapping_sub(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_add(W2.wrapping_mul(i32::from(row[6])));
        a3 = a3
            .wrapping_add(W4.wrapping_mul(i32::from(row[4])))
            .wrapping_sub(W6.wrapping_mul(i32::from(row[6])));

        b0 = b0
            .wrapping_add(W5.wrapping_mul(i32::from(row[5])))
            .wrapping_add(W7.wrapping_mul(i32::from(row[7])));
        b1 = b1
            .wrapping_sub(W1.wrapping_mul(i32::from(row[5])))
            .wrapping_sub(W5.wrapping_mul(i32::from(row[7])));
        b2 = b2
            .wrapping_add(W7.wrapping_mul(i32::from(row[5])))
            .wrapping_add(W3.wrapping_mul(i32::from(row[7])));
        b3 = b3
            .wrapping_add(W3.wrapping_mul(i32::from(row[5])))
            .wrapping_sub(W1.wrapping_mul(i32::from(row[7])));
    }

    row[0] = (a0.wrapping_add(b0) >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) >> ROW_SHIFT) as i16;
}

/// `idctSparseCol_int16_8bit`.
fn idct_sparse_col(block: &mut [i16; 64], col: usize) {
    const W1: i32 = 22725;
    const W2: i32 = 21407;
    const W3: i32 = 19266;
    const W4: i32 = 16383;
    const W5: i32 = 12873;
    const W6: i32 = 8867;
    const W7: i32 = 4520;
    const COL_SHIFT: u32 = 20;

    let c0 = i32::from(block[8 * 0 + col]);
    let c1 = i32::from(block[8 * 1 + col]);
    let c2 = i32::from(block[8 * 2 + col]);
    let c3 = i32::from(block[8 * 3 + col]);
    let c4 = i32::from(block[8 * 4 + col]);
    let c5 = i32::from(block[8 * 5 + col]);
    let c6 = i32::from(block[8 * 6 + col]);
    let c7 = i32::from(block[8 * 7 + col]);

    let mut a0 = W4.wrapping_mul(c0.wrapping_add((1 << (COL_SHIFT - 1)) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(c2));
    a1 = a1.wrapping_add(W6.wrapping_mul(c2));
    a2 = a2.wrapping_sub(W6.wrapping_mul(c2));
    a3 = a3.wrapping_sub(W2.wrapping_mul(c2));

    let mut b0 = W1.wrapping_mul(c1);
    let mut b1 = W3.wrapping_mul(c1);
    let mut b2 = W5.wrapping_mul(c1);
    let mut b3 = W7.wrapping_mul(c1);

    b0 = b0.wrapping_add(W3.wrapping_mul(c3));
    b1 = b1.wrapping_sub(W7.wrapping_mul(c3));
    b2 = b2.wrapping_sub(W1.wrapping_mul(c3));
    b3 = b3.wrapping_sub(W5.wrapping_mul(c3));

    if c4 != 0 {
        a0 = a0.wrapping_add(W4.wrapping_mul(c4));
        a1 = a1.wrapping_sub(W4.wrapping_mul(c4));
        a2 = a2.wrapping_sub(W4.wrapping_mul(c4));
        a3 = a3.wrapping_add(W4.wrapping_mul(c4));
    }
    if c5 != 0 {
        b0 = b0.wrapping_add(W5.wrapping_mul(c5));
        b1 = b1.wrapping_sub(W1.wrapping_mul(c5));
        b2 = b2.wrapping_add(W7.wrapping_mul(c5));
        b3 = b3.wrapping_add(W3.wrapping_mul(c5));
    }
    if c6 != 0 {
        a0 = a0.wrapping_add(W6.wrapping_mul(c6));
        a1 = a1.wrapping_sub(W2.wrapping_mul(c6));
        a2 = a2.wrapping_add(W2.wrapping_mul(c6));
        a3 = a3.wrapping_sub(W6.wrapping_mul(c6));
    }
    if c7 != 0 {
        b0 = b0.wrapping_add(W7.wrapping_mul(c7));
        b1 = b1.wrapping_sub(W5.wrapping_mul(c7));
        b2 = b2.wrapping_add(W3.wrapping_mul(c7));
        b3 = b3.wrapping_sub(W1.wrapping_mul(c7));
    }

    block[0 * 8 + col] = (a0.wrapping_add(b0) >> COL_SHIFT) as i16;
    block[1 * 8 + col] = (a1.wrapping_add(b1) >> COL_SHIFT) as i16;
    block[2 * 8 + col] = (a2.wrapping_add(b2) >> COL_SHIFT) as i16;
    block[3 * 8 + col] = (a3.wrapping_add(b3) >> COL_SHIFT) as i16;
    block[4 * 8 + col] = (a3.wrapping_sub(b3) >> COL_SHIFT) as i16;
    block[5 * 8 + col] = (a2.wrapping_sub(b2) >> COL_SHIFT) as i16;
    block[6 * 8 + col] = (a1.wrapping_sub(b1) >> COL_SHIFT) as i16;
    block[7 * 8 + col] = (a0.wrapping_sub(b0) >> COL_SHIFT) as i16;
}

/// `ff_simple_idct_int16_8bit`.
fn simple_idct_8(block: &mut [i16; 64]) {
    for i in 0..8 {
        idct_row_cond_dc(&mut block[i * 8..i * 8 + 8]);
    }
    for i in 0..8 {
        idct_sparse_col(block, i);
    }
}

/// `get_pixels_unaligned` (`pixblockdsp.c`): 8x8 zero-extended bytes.
fn get_pixels_unaligned(block: &mut [i16; 64], src: &[u8], stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            block[y * 8 + x] = i16::from(src[y * stride + x]);
        }
    }
}

/// `hardthresh_c`.
fn hardthresh(dst: &mut [i16; 64], src: &[i16; 64], qp: i32, permutation: &[u8; 64]) {
    let threshold1 = (qp as u32).wrapping_mul(16).wrapping_sub(1);
    let threshold2 = threshold1 << 1;
    dst.fill(0);
    dst[0] = ((i32::from(src[0]) + 4) >> 3) as i16;
    for i in 1..64 {
        let level = i32::from(src[i]);
        if (level as u32).wrapping_add(threshold1) > threshold2 {
            let j = permutation[i] as usize;
            dst[j] = ((level + 4) >> 3) as i16;
        }
    }
}

/// `softthresh_c`.
fn softthresh(dst: &mut [i16; 64], src: &[i16; 64], qp: i32, permutation: &[u8; 64]) {
    let threshold1 = (qp as u32).wrapping_mul(16).wrapping_sub(1);
    let threshold2 = threshold1 << 1;
    dst.fill(0);
    dst[0] = ((i32::from(src[0]) + 4) >> 3) as i16;
    for i in 1..64 {
        let level = i32::from(src[i]);
        if (level as u32).wrapping_add(threshold1) > threshold2 {
            let j = permutation[i] as usize;
            let v = if level > 0 {
                (level as u32).wrapping_sub(threshold1).wrapping_add(4)
            } else {
                (level as u32).wrapping_add(threshold1).wrapping_add(4)
            };
            dst[j] = (v >> 3) as u16 as i16;
        }
    }
}

/// `add_block()`: `uint16_t` accumulator += `int16_t` block.
fn add_block(dst: &mut [i16], linesize: usize, block: &[i16; 64]) {
    for y in 0..8 {
        for x in 0..8 {
            let idx = y * linesize + x;
            dst[idx] = dst[idx].wrapping_add(block[y * 8 + x]);
        }
    }
}

/// `store_slice_c` (8-bit).
fn store_slice(
    dst: &mut [u8],
    dst_linesize: usize,
    src: &[i16],
    src_linesize: usize,
    width: usize,
    height: usize,
    log2_scale: i32,
    dither: &[[u8; 8]; 8],
) {
    for y in 0..height {
        let d = &dither[y];
        for x in (0..width).step_by(8) {
            for pos in 0..8 {
                let mut temp = (i32::from(src[x + y * src_linesize + pos]) * (1 << log2_scale)
                    + i32::from(d[pos]))
                    >> 6;
                if temp & 0x100 != 0 {
                    temp = !(temp >> 31);
                }
                dst[x + y * dst_linesize + pos] = temp as u8;
            }
        }
    }
}

/// `vf_spp.c` spp (simple post-processing), 8-bit path.
pub struct SppFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub log2_count: i32,
    pub qp: i32,
    pub mode: i32,
    pub use_bframe_qp: bool,
    hsub: i32,
    vsub: i32,
    temp_linesize: usize,
    src: Vec<u8>,
    temp: Vec<i16>,
    w: i32,
    h: i32,
    format: i32,
    configured: bool,
}

impl SppFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            log2_count: 3,
            qp: 0,
            mode: MODE_HARD,
            use_bframe_qp: false,
            hsub: 0,
            vsub: 0,
            temp_linesize: 0,
            src: Vec::new(),
            temp: Vec::new(),
            w: 0,
            h: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["quality", "qp", "mode", "use_bframe_qp"],
            |key, val| {
                match key {
                    "quality" => {
                        s.log2_count = parse_int_opt(val, 0.0, SPP_MAX_LEVEL as f64)? as i32;
                    }
                    "qp" => s.qp = parse_int_opt(val, 0.0, 63.0)? as i32,
                    "mode" => {
                        s.mode = parse_int_named(
                            val,
                            &[
                                ("hard", i64::from(MODE_HARD)),
                                ("soft", i64::from(MODE_SOFT)),
                            ],
                            0.0,
                            1.0,
                        )? as i32;
                    }
                    "use_bframe_qp" => s.use_bframe_qp = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `config_input()`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&desc, SPP_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        self.temp_linesize = ffalign(w as usize + 16, 16);
        let h_align = ffalign(h as usize + 16, 16);
        self.src = vec![0u8; self.temp_linesize * h_align * 2];
        self.temp = vec![0i16; self.temp_linesize * h_align];
        self.w = w;
        self.h = h;
        self.format = format;
        self.configured = true;
        Ok(())
    }

    /// First part of `filter()`: copy the plane into the padded source
    /// buffer and replicate the borders.
    fn load_plane(
        &mut self,
        src: &[u8],
        src_linesize: usize,
        width: usize,
        height: usize,
        linesize: usize,
    ) -> Result<(), i32> {
        if src.len() < plane_need(src_linesize, width, height)
            || self.src.len() < (height + 16) * linesize
        {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..height {
            let index = 8 + 8 * linesize + y * linesize;
            self.src[index..index + width]
                .copy_from_slice(&src[y * src_linesize..y * src_linesize + width]);
            for x in 0..8 {
                self.src[index - x - 1] = self.src[index + x];
                self.src[index + width + x] = self.src[index + width - x - 1];
            }
        }
        for y in 0..8 {
            let (drow, srow) = (7 - y, y + 8);
            for k in 0..linesize {
                self.src[drow * linesize + k] = self.src[srow * linesize + k];
            }
            let (drow, srow) = (height + 8 + y, height - y + 7);
            for k in 0..linesize {
                self.src[drow * linesize + k] = self.src[srow * linesize + k];
            }
        }
        Ok(())
    }

    /// Second part of `filter()`: DCT/requantise/IDCT and store.
    fn process_plane(
        &mut self,
        dst: &mut [u8],
        dst_linesize: usize,
        width: usize,
        height: usize,
        linesize: usize,
    ) -> Result<(), i32> {
        let count = 1usize << self.log2_count;
        let mut block = [0i16; 64];
        let mut block2 = [0i16; 64];
        let permutation: [u8; 64] = std::array::from_fn(|i| i as u8);
        let qp = self.qp;
        if dst.len() < plane_need(dst_linesize, width, height) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut y = 0usize;
        while y < height + 8 {
            let start = (8 + y) * linesize;
            for v in &mut self.temp[start..start + 8 * linesize] {
                *v = 0;
            }
            let mut x = 0usize;
            while x < width + 8 {
                for i in 0..count {
                    let x1 = x + SPP_OFFSET[i + count][0] as usize;
                    let y1 = y + SPP_OFFSET[i + count][1] as usize;
                    let index = x1 + y1 * linesize;
                    get_pixels_unaligned(&mut block, &self.src[index..], linesize);
                    fdct_islow_8(&mut block);
                    if self.mode == MODE_SOFT {
                        softthresh(&mut block2, &block, qp, &permutation);
                    } else {
                        hardthresh(&mut block2, &block, qp, &permutation);
                    }
                    simple_idct_8(&mut block2);
                    add_block(&mut self.temp[index..], linesize, &block2);
                }
                x += 8;
            }
            if y > 0 {
                let rows = usize::min(8, height + 8 - y);
                store_slice(
                    &mut dst[(y - 8) * dst_linesize..],
                    dst_linesize,
                    &self.temp[8 + y * linesize..],
                    linesize,
                    width,
                    rows,
                    SPP_MAX_LEVEL - self.log2_count,
                    &LDITHER,
                );
            }
            y += 8;
        }
        Ok(())
    }

    /// In-place plane filtering (`out == in` in the C): the plane buffer is
    /// detached while it is both source and destination.
    fn filter_plane_inplace(
        &mut self,
        f: &mut AVFrame,
        p: usize,
        width: usize,
        height: usize,
        is_luma: bool,
    ) -> Result<(), i32> {
        let linesize = if is_luma {
            self.temp_linesize
        } else {
            ffalign(width + 16, 16)
        };
        let ls_raw = f.linesize[p];
        if ls_raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ls = if ls_raw == 0 { width } else { ls_raw as usize };
        if ls < width {
            return Err(AVERROR_INVALIDDATA);
        }
        if f.buf[p].is_none() {
            // Shared single-allocation layout: work on a detached copy.
            let mut data = f.plane(p).to_vec();
            if data.len() < plane_need(ls, width, height) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.load_plane(&data, ls, width, height, linesize)?;
            self.process_plane(&mut data, ls, width, height, linesize)?;
            f.buf[p] = Some(AVBuffer::from_bytes(&data));
            return Ok(());
        }
        let off = f.data_offset[p];
        let mut b = f.buf[p].take().ok_or(AVERROR_INVALIDDATA)?;
        if b.as_slice().len() < off + plane_need(ls, width, height) {
            f.buf[p] = Some(b);
            return Err(AVERROR_INVALIDDATA);
        }
        {
            let data = &b.as_slice()[off..];
            self.load_plane(data, ls, width, height, linesize)?;
        }
        {
            let data = &mut b.make_mut()[off..];
            self.process_plane(data, ls, width, height, linesize)?;
        }
        f.buf[p] = Some(b);
        Ok(())
    }

    /// Plane filtering into a distinct destination frame.
    fn filter_plane_from(
        &mut self,
        src: &AVFrame,
        dst: &mut AVFrame,
        p: usize,
        width: usize,
        height: usize,
        is_luma: bool,
    ) -> Result<(), i32> {
        let linesize = if is_luma {
            self.temp_linesize
        } else {
            ffalign(width + 16, 16)
        };
        let (sdata, sls) = plane_view(src, p, width, height)?;
        self.load_plane(sdata, sls, width, height, linesize)?;
        let dls_raw = dst.linesize[p];
        if dls_raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dls = if dls_raw == 0 {
            width
        } else {
            dls_raw as usize
        };
        let ddata = dst.plane_mut(p);
        self.process_plane(ddata, dls, width, height, linesize)
    }

    fn process(&mut self, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured
            || frame.format != self.format
            || frame.width != self.w
            || frame.height != self.h
        {
            return Err(EINVAL);
        }
        if self.log2_count == 0 || self.qp == 0 {
            // No QP table side data is modelled: qp == 0 is a passthrough.
            return Ok(frame);
        }
        let cw = ceil_rshift(self.w, self.hsub) as usize;
        let ch = ceil_rshift(self.h, self.vsub) as usize;
        let need_alloc = !frame.is_writable() || (self.w & 7) != 0 || (self.h & 7) != 0;
        if need_alloc {
            let aw = ffalign(self.w as usize, 8) as i32;
            let ah = ffalign(self.h as usize, 8) as i32;
            let mut out = alloc_video_frame(self.format, aw, ah)?;
            out.width = self.w;
            out.height = self.h;
            out.pts = frame.pts;
            out.pkt_dts = frame.pkt_dts;
            out.time_base = frame.time_base;
            out.sample_aspect_ratio = frame.sample_aspect_ratio;
            out.color_range = frame.color_range;
            out.color_primaries = frame.color_primaries;
            out.color_trc = frame.color_trc;
            out.colorspace = frame.colorspace;
            out.chroma_location = frame.chroma_location;
            self.filter_plane_from(&frame, &mut out, 0, self.w as usize, self.h as usize, true)?;
            if frame.plane_exists(2) {
                self.filter_plane_from(&frame, &mut out, 1, cw, ch, false)?;
                self.filter_plane_from(&frame, &mut out, 2, cw, ch, false)?;
            }
            Ok(out)
        } else {
            let mut frame = frame;
            self.filter_plane_inplace(&mut frame, 0, self.w as usize, self.h as usize, true)?;
            if frame.plane_exists(2) {
                self.filter_plane_inplace(&mut frame, 1, cw, ch, false)?;
                self.filter_plane_inplace(&mut frame, 2, cw, ch, false)?;
            }
            Ok(frame)
        }
    }
}

impl FilterInstance for SppFilter {
    fn name(&self) -> &str {
        "spp"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(SPP_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(frame)
    }
}

impl StreamFilter for SppFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================ stereo3d

// `enum StereoCode` of vf_stereo3d.c.
pub const ANAGLYPH_RC_GRAY: i32 = 0;
pub const ANAGLYPH_RC_HALF: i32 = 1;
pub const ANAGLYPH_RC_COLOR: i32 = 2;
pub const ANAGLYPH_RC_DUBOIS: i32 = 3;
pub const ANAGLYPH_GM_GRAY: i32 = 4;
pub const ANAGLYPH_GM_HALF: i32 = 5;
pub const ANAGLYPH_GM_COLOR: i32 = 6;
pub const ANAGLYPH_GM_DUBOIS: i32 = 7;
pub const ANAGLYPH_YB_GRAY: i32 = 8;
pub const ANAGLYPH_YB_HALF: i32 = 9;
pub const ANAGLYPH_YB_COLOR: i32 = 10;
pub const ANAGLYPH_YB_DUBOIS: i32 = 11;
pub const ANAGLYPH_RB_GRAY: i32 = 12;
pub const ANAGLYPH_RG_GRAY: i32 = 13;
pub const MONO_L: i32 = 14;
pub const MONO_R: i32 = 15;
pub const INTERLEAVE_ROWS_LR: i32 = 16;
pub const INTERLEAVE_ROWS_RL: i32 = 17;
pub const SIDE_BY_SIDE_LR: i32 = 18;
pub const SIDE_BY_SIDE_RL: i32 = 19;
pub const SIDE_BY_SIDE_2_LR: i32 = 20;
pub const SIDE_BY_SIDE_2_RL: i32 = 21;
pub const ABOVE_BELOW_LR: i32 = 22;
pub const ABOVE_BELOW_RL: i32 = 23;
pub const ABOVE_BELOW_2_LR: i32 = 24;
pub const ABOVE_BELOW_2_RL: i32 = 25;
pub const ALTERNATING_LR: i32 = 26;
pub const ALTERNATING_RL: i32 = 27;
pub const CHECKERBOARD_LR: i32 = 28;
pub const CHECKERBOARD_RL: i32 = 29;
pub const INTERLEAVE_COLS_LR: i32 = 30;
pub const INTERLEAVE_COLS_RL: i32 = 31;
pub const HDMI: i32 = 32;
pub const STEREO_CODE_COUNT: i32 = 33;

/// `StereoComponent` of vf_stereo3d.c.
#[derive(Clone, Copy, Default)]
struct StereoComponent {
    format: i32,
    width: i32,
    height: i32,
    off_left: i32,
    off_right: i32,
    off_lstep: i32,
    off_rstep: i32,
    row_left: i32,
    row_right: i32,
    row_step: i32,
}

/// `ana_coeff[][3][6]` rows for the fourteen anaglyph output codes.
fn ana_coeff(format: i32) -> [[i32; 6]; 3] {
    match format {
        ANAGLYPH_RB_GRAY => [
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 19595, 38470, 7471],
        ],
        ANAGLYPH_RG_GRAY => [
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 19595, 38470, 7471],
            [0, 0, 0, 0, 0, 0],
        ],
        ANAGLYPH_RC_GRAY => [
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 19595, 38470, 7471],
            [0, 0, 0, 19595, 38470, 7471],
        ],
        ANAGLYPH_RC_HALF => [
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 0, 65536, 0],
            [0, 0, 0, 0, 0, 65536],
        ],
        ANAGLYPH_RC_COLOR => [
            [65536, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 65536, 0],
            [0, 0, 0, 0, 0, 65536],
        ],
        ANAGLYPH_RC_DUBOIS => [
            [29884, 32768, 11534, -2818, -5767, -131],
            [-2621, -2490, -1049, 24773, 48103, -1180],
            [-983, -1376, -328, -4719, -7406, 80347],
        ],
        ANAGLYPH_GM_GRAY => [
            [0, 0, 0, 19595, 38470, 7471],
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 19595, 38470, 7471],
        ],
        ANAGLYPH_GM_HALF => [
            [0, 0, 0, 65536, 0, 0],
            [19595, 38470, 7471, 0, 0, 0],
            [0, 0, 0, 0, 0, 65536],
        ],
        ANAGLYPH_GM_COLOR => [
            [0, 0, 0, 65536, 0, 0],
            [0, 65536, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 65536],
        ],
        ANAGLYPH_GM_DUBOIS => [
            [-4063, -10354, -2556, 34669, 46203, 1573],
            [18612, 43778, 9372, -1049, -983, -4260],
            [-983, -1769, 1376, 590, 4915, 61407],
        ],
        ANAGLYPH_YB_GRAY => [
            [0, 0, 0, 19595, 38470, 7471],
            [0, 0, 0, 19595, 38470, 7471],
            [19595, 38470, 7471, 0, 0, 0],
        ],
        ANAGLYPH_YB_HALF => [
            [0, 0, 0, 65536, 0, 0],
            [0, 0, 0, 0, 65536, 0],
            [19595, 38470, 7471, 0, 0, 0],
        ],
        ANAGLYPH_YB_COLOR => [
            [0, 0, 0, 65536, 0, 0],
            [0, 0, 0, 0, 65536, 0],
            [0, 0, 65536, 0, 0, 0],
        ],
        ANAGLYPH_YB_DUBOIS => [
            [69599, -13435, 19595, -1048, -8061, -1114],
            [-1704, 59507, 4456, 393, 4063, -1114],
            [-2490, -11338, 1442, 6160, 12124, 59703],
        ],
        _ => [[0; 6]; 3],
    }
}

fn is_anaglyph_format(f: i32) -> bool {
    (0..=13).contains(&f)
}

/// 8-bit members of `other_pix_fmts[]`.
const STEREO3D_OTHER_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "rgb0", "bgr0", "0rgb", "0bgr", "gbrp",
    "yuv410p", "yuv411p", "yuv420p", "yuva420p", "yuv422p", "yuva422p", "yuv440p", "yuv444p",
    "yuva444p", "yuvj411p", "yuvj420p", "yuvj422p", "yuvj440p", "yuvj444p",
];

fn av_clip_uint8(a: i32) -> u8 {
    if a & !255 != 0 {
        if a < 0 {
            0
        } else {
            255
        }
    } else {
        a as u8
    }
}

/// `ff_fill_rgba_map()` for the RGB formats accepted by anaglyph output.
fn stereo3d_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    if d.nb_components != 3 && d.nb_components != 4 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        for i in 0..d.nb_components as usize {
            map[i] = d.comp[i].plane as u8;
        }
        map[3] = if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            d.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = false;
        let mut depthb = 0i32;
        for i in 0..d.nb_components as usize {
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

/// `vf_stereo3d.c` stereo3d - convert between stereoscopic 3D layouts.
pub struct Stereo3dFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub in_format: i32,
    pub out_format: i32,
    /// Input frame rate (`AVFilterLink.frame_rate`, absent from [`Link`]).
    pub frame_rate: AVRational,
    /// Input sample aspect ratio (`AVFilterLink.sample_aspect_ratio`).
    pub sample_aspect_ratio: AVRational,
    input: StereoComponent,
    output: StereoComponent,
    width: i32,
    height: i32,
    ana_matrix: [[i32; 6]; 3],
    nb_planes: usize,
    linesize: [i32; 4],
    pheight: [i32; 4],
    hsub: i32,
    vsub: i32,
    pixstep: [i32; 4],
    prev: Option<AVFrame>,
    blanks: i32,
    in_off_left: [i32; 4],
    in_off_right: [i32; 4],
    aspect: AVRational,
    out_w: i32,
    out_h: i32,
    pub out_frame_rate: AVRational,
    pub out_time_base: AVRational,
    format: i32,
    configured: bool,
}

impl Stereo3dFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            in_format: SIDE_BY_SIDE_LR,
            out_format: ANAGLYPH_RC_DUBOIS,
            frame_rate: AVRational::new(0, 1),
            sample_aspect_ratio: AVRational::new(0, 1),
            input: StereoComponent::default(),
            output: StereoComponent::default(),
            width: 0,
            height: 0,
            ana_matrix: [[0; 6]; 3],
            nb_planes: 0,
            linesize: [0; 4],
            pheight: [0; 4],
            hsub: 0,
            vsub: 0,
            pixstep: [0; 4],
            prev: None,
            blanks: 0,
            in_off_left: [0; 4],
            in_off_right: [0; 4],
            aspect: AVRational::new(0, 1),
            out_w: 0,
            out_h: 0,
            out_frame_rate: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            format: -1,
            configured: false,
        });
        let in_names: &[(&str, i64)] = &[
            ("ab2l", ABOVE_BELOW_2_LR as i64),
            ("tb2l", ABOVE_BELOW_2_LR as i64),
            ("ab2r", ABOVE_BELOW_2_RL as i64),
            ("tb2r", ABOVE_BELOW_2_RL as i64),
            ("abl", ABOVE_BELOW_LR as i64),
            ("tbl", ABOVE_BELOW_LR as i64),
            ("abr", ABOVE_BELOW_RL as i64),
            ("tbr", ABOVE_BELOW_RL as i64),
            ("al", ALTERNATING_LR as i64),
            ("ar", ALTERNATING_RL as i64),
            ("sbs2l", SIDE_BY_SIDE_2_LR as i64),
            ("sbs2r", SIDE_BY_SIDE_2_RL as i64),
            ("sbsl", SIDE_BY_SIDE_LR as i64),
            ("sbsr", SIDE_BY_SIDE_RL as i64),
            ("irl", INTERLEAVE_ROWS_LR as i64),
            ("irr", INTERLEAVE_ROWS_RL as i64),
            ("icl", INTERLEAVE_COLS_LR as i64),
            ("icr", INTERLEAVE_COLS_RL as i64),
        ];
        let out_names: &[(&str, i64)] = &[
            ("ab2l", ABOVE_BELOW_2_LR as i64),
            ("tb2l", ABOVE_BELOW_2_LR as i64),
            ("ab2r", ABOVE_BELOW_2_RL as i64),
            ("tb2r", ABOVE_BELOW_2_RL as i64),
            ("abl", ABOVE_BELOW_LR as i64),
            ("tbl", ABOVE_BELOW_LR as i64),
            ("abr", ABOVE_BELOW_RL as i64),
            ("tbr", ABOVE_BELOW_RL as i64),
            ("agmc", ANAGLYPH_GM_COLOR as i64),
            ("agmd", ANAGLYPH_GM_DUBOIS as i64),
            ("agmg", ANAGLYPH_GM_GRAY as i64),
            ("agmh", ANAGLYPH_GM_HALF as i64),
            ("al", ALTERNATING_LR as i64),
            ("ar", ALTERNATING_RL as i64),
            ("arbg", ANAGLYPH_RB_GRAY as i64),
            ("arcc", ANAGLYPH_RC_COLOR as i64),
            ("arcd", ANAGLYPH_RC_DUBOIS as i64),
            ("arcg", ANAGLYPH_RC_GRAY as i64),
            ("arch", ANAGLYPH_RC_HALF as i64),
            ("argg", ANAGLYPH_RG_GRAY as i64),
            ("aybc", ANAGLYPH_YB_COLOR as i64),
            ("aybd", ANAGLYPH_YB_DUBOIS as i64),
            ("aybg", ANAGLYPH_YB_GRAY as i64),
            ("aybh", ANAGLYPH_YB_HALF as i64),
            ("irl", INTERLEAVE_ROWS_LR as i64),
            ("irr", INTERLEAVE_ROWS_RL as i64),
            ("ml", MONO_L as i64),
            ("mr", MONO_R as i64),
            ("sbs2l", SIDE_BY_SIDE_2_LR as i64),
            ("sbs2r", SIDE_BY_SIDE_2_RL as i64),
            ("sbsl", SIDE_BY_SIDE_LR as i64),
            ("sbsr", SIDE_BY_SIDE_RL as i64),
            ("chl", CHECKERBOARD_LR as i64),
            ("chr", CHECKERBOARD_RL as i64),
            ("icl", INTERLEAVE_COLS_LR as i64),
            ("icr", INTERLEAVE_COLS_RL as i64),
            ("hdmi", HDMI as i64),
        ];
        walk_opts(args, &["in", "out"], |key, val| {
            match key {
                "in" => {
                    s.in_format = parse_int_named(
                        val,
                        in_names,
                        INTERLEAVE_ROWS_LR as f64,
                        (STEREO_CODE_COUNT - 1) as f64,
                    )? as i32;
                }
                "out" => {
                    s.out_format =
                        parse_int_named(val, out_names, 0.0, (STEREO_CODE_COUNT - 1) as f64)?
                            as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        s.input.format = s.in_format;
        s.output.format = s.out_format;
        Ok(s)
    }

    /// `query_formats()` acceptance test.
    fn format_ok(&self, d: &PixDesc) -> bool {
        if is_anaglyph_format(self.out_format) {
            named_in(d, &["rgb24", "bgr24"])
        } else {
            named_in(d, STEREO3D_OTHER_FORMATS8) && check_depth8(d).is_ok()
        }
    }

    /// `config_output()`.
    fn setup(&mut self, format: i32, w: i32, h: i32, time_base: AVRational) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if !self.format_ok(&d) {
            return Err(EINVAL);
        }
        let mut fps = self.frame_rate;
        let mut tb = time_base;
        self.aspect = self.sample_aspect_ratio;

        match self.in_format {
            INTERLEAVE_COLS_LR | INTERLEAVE_COLS_RL | SIDE_BY_SIDE_2_LR | SIDE_BY_SIDE_LR
            | SIDE_BY_SIDE_2_RL | SIDE_BY_SIDE_RL => {
                if w & 1 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            INTERLEAVE_ROWS_LR | INTERLEAVE_ROWS_RL | ABOVE_BELOW_2_LR | ABOVE_BELOW_LR
            | ABOVE_BELOW_2_RL | ABOVE_BELOW_RL => {
                if h & 1 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if ceil_rshift(h, d.log2_chroma_h) & 1 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            _ => {}
        }

        self.input.width = w;
        self.width = w;
        self.input.height = h;
        self.height = h;
        self.input.off_lstep = 0;
        self.input.off_rstep = 0;
        self.input.off_left = 0;
        self.input.off_right = 0;
        self.input.row_left = 0;
        self.input.row_right = 0;
        self.input.row_step = 1;

        match self.in_format {
            SIDE_BY_SIDE_2_LR => {
                self.aspect.num *= 2;
                self.width = w / 2;
                self.input.off_right = self.width;
            }
            SIDE_BY_SIDE_LR => {
                self.width = w / 2;
                self.input.off_right = self.width;
            }
            SIDE_BY_SIDE_2_RL => {
                self.aspect.num *= 2;
                self.width = w / 2;
                self.input.off_left = self.width;
            }
            SIDE_BY_SIDE_RL => {
                self.width = w / 2;
                self.input.off_left = self.width;
            }
            ABOVE_BELOW_2_LR => {
                self.aspect.den *= 2;
                self.input.row_right = h / 2;
                self.height = h / 2;
            }
            ABOVE_BELOW_LR => {
                self.input.row_right = h / 2;
                self.height = h / 2;
            }
            ABOVE_BELOW_2_RL => {
                self.aspect.den *= 2;
                self.input.row_left = h / 2;
                self.height = h / 2;
            }
            ABOVE_BELOW_RL => {
                self.input.row_left = h / 2;
                self.height = h / 2;
            }
            ALTERNATING_RL | ALTERNATING_LR => {
                fps.den *= 2;
                tb.num *= 2;
            }
            INTERLEAVE_COLS_RL | INTERLEAVE_COLS_LR => {
                self.width = w / 2;
            }
            INTERLEAVE_ROWS_LR | INTERLEAVE_ROWS_RL => {
                self.input.row_step = 2;
                if self.in_format == INTERLEAVE_ROWS_RL {
                    self.input.off_lstep = 1;
                } else {
                    self.input.off_rstep = 1;
                }
                if self.out_format != CHECKERBOARD_LR && self.out_format != CHECKERBOARD_RL {
                    self.height = h / 2;
                }
            }
            _ => return Err(EINVAL),
        }

        self.output.width = self.width;
        self.output.height = self.height;
        self.output.off_lstep = 0;
        self.output.off_rstep = 0;
        self.output.off_left = 0;
        self.output.off_right = 0;
        self.output.row_left = 0;
        self.output.row_right = 0;
        self.output.row_step = 1;

        match self.out_format {
            f if is_anaglyph_format(f) => {
                let map = stereo3d_rgba_map(&d)?;
                self.ana_matrix = [[0; 6]; 3];
                let coeff = ana_coeff(f);
                self.ana_matrix[map[0] as usize] = coeff[0];
                self.ana_matrix[map[1] as usize] = coeff[1];
                self.ana_matrix[map[2] as usize] = coeff[2];
            }
            SIDE_BY_SIDE_2_LR => {
                self.aspect.den *= 2;
                self.output.width = self.width * 2;
                self.output.off_right = self.width;
            }
            SIDE_BY_SIDE_LR => {
                self.output.width = self.width * 2;
                self.output.off_right = self.width;
            }
            SIDE_BY_SIDE_2_RL => {
                self.aspect.den *= 2;
                self.output.width = self.width * 2;
                self.output.off_left = self.width;
            }
            SIDE_BY_SIDE_RL => {
                self.output.width = self.width * 2;
                self.output.off_left = self.width;
            }
            ABOVE_BELOW_2_LR => {
                self.aspect.num *= 2;
                self.output.height = self.height * 2;
                self.output.row_right = self.height;
            }
            ABOVE_BELOW_LR => {
                self.output.height = self.height * 2;
                self.output.row_right = self.height;
            }
            HDMI => {
                if self.height != 720 && self.height != 1080 {
                    return Err(EINVAL);
                }
                self.blanks = self.height / 24;
                self.output.height = self.height * 2 + self.blanks;
                self.output.row_right = self.height + self.blanks;
            }
            ABOVE_BELOW_2_RL => {
                self.aspect.num *= 2;
                self.output.height = self.height * 2;
                self.output.row_left = self.height;
            }
            ABOVE_BELOW_RL => {
                self.output.height = self.height * 2;
                self.output.row_left = self.height;
            }
            INTERLEAVE_ROWS_LR => {
                self.input.row_step = 1 + i32::from(self.in_format == INTERLEAVE_ROWS_RL);
                self.output.row_step = 2;
                self.output.height = self.height * 2;
                self.output.off_rstep = 1;
            }
            INTERLEAVE_ROWS_RL => {
                self.input.row_step = 1 + i32::from(self.in_format == INTERLEAVE_ROWS_LR);
                self.output.row_step = 2;
                self.output.height = self.height * 2;
                self.output.off_lstep = 1;
            }
            MONO_R => {
                if self.in_format != INTERLEAVE_COLS_LR {
                    self.input.off_left = self.input.off_right;
                    self.input.row_left = self.input.row_right;
                }
                if self.in_format == INTERLEAVE_ROWS_LR {
                    std::mem::swap(&mut self.input.off_lstep, &mut self.input.off_rstep);
                }
            }
            MONO_L => {
                if self.in_format == INTERLEAVE_ROWS_RL {
                    std::mem::swap(&mut self.input.off_lstep, &mut self.input.off_rstep);
                }
            }
            ALTERNATING_RL | ALTERNATING_LR => {
                fps.num *= 2;
                tb.den *= 2;
            }
            CHECKERBOARD_LR | CHECKERBOARD_RL | INTERLEAVE_COLS_LR | INTERLEAVE_COLS_RL => {
                self.output.width = self.width * 2;
            }
            _ => return Err(EINVAL),
        }

        if (self.in_format == INTERLEAVE_COLS_LR || self.in_format == INTERLEAVE_COLS_RL)
            && (self.in_format & 1) != (self.out_format & 1)
        {
            std::mem::swap(&mut self.input.row_left, &mut self.input.row_right);
            std::mem::swap(&mut self.input.off_lstep, &mut self.input.off_rstep);
            std::mem::swap(&mut self.input.off_left, &mut self.input.off_right);
            std::mem::swap(&mut self.output.row_left, &mut self.output.row_right);
            std::mem::swap(&mut self.output.off_lstep, &mut self.output.off_rstep);
            std::mem::swap(&mut self.output.off_left, &mut self.output.off_right);
        }

        self.out_w = self.output.width;
        self.out_h = self.output.height;
        self.out_frame_rate = fps;
        self.out_time_base = tb;

        self.linesize = av_image_fill_linesizes(format, self.width).map_err(|_| EINVAL)?;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| EINVAL)? as usize;
        self.pixstep = d.max_step;
        self.pheight[1] = ceil_rshift(self.height, d.log2_chroma_h);
        self.pheight[2] = self.pheight[1];
        self.pheight[0] = self.height;
        self.pheight[3] = self.height;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.format = format;
        self.configured = true;
        Ok(())
    }

    /// `ana_convert()`.
    fn ana_convert(coeff: &[i32; 6], left: &[u8], right: &[u8]) -> u8 {
        let mut sum = coeff[0] * i32::from(left[0]) + coeff[3] * i32::from(right[0]);
        sum += coeff[1] * i32::from(left[1]) + coeff[4] * i32::from(right[1]);
        sum += coeff[2] * i32::from(left[2]) + coeff[5] * i32::from(right[2]);
        av_clip_uint8(sum >> 16)
    }

    /// `anaglyph()`.
    fn anaglyph(
        dst: &mut [u8],
        dst_ls: usize,
        lsrc: &[u8],
        l_ls: usize,
        rsrc: &[u8],
        r_ls: usize,
        width: usize,
        height: usize,
        m_r: &[i32; 6],
        m_g: &[i32; 6],
        m_b: &[i32; 6],
    ) -> Result<(), i32> {
        let need = 3 * width;
        if dst.len() < (height - 1) * dst_ls + need
            || lsrc.len() < (height - 1) * l_ls + need
            || rsrc.len() < (height - 1) * r_ls + need
        {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..height {
            let drow = &mut dst[y * dst_ls..];
            let lrow = &lsrc[y * l_ls..];
            let rrow = &rsrc[y * r_ls..];
            for x in 0..width {
                let o = x * 3;
                drow[o] = Self::ana_convert(m_r, &lrow[o..], &rrow[o..]);
                drow[o + 1] = Self::ana_convert(m_g, &lrow[o..], &rrow[o..]);
                drow[o + 2] = Self::ana_convert(m_b, &lrow[o..], &rrow[o..]);
            }
        }
        Ok(())
    }

    /// `anaglyph_ic()`.
    fn anaglyph_ic(
        dst: &mut [u8],
        dst_ls: usize,
        lsrc: &[u8],
        l_ls: usize,
        rsrc: &[u8],
        r_ls: usize,
        width: usize,
        height: usize,
        m_r: &[i32; 6],
        m_g: &[i32; 6],
        m_b: &[i32; 6],
    ) -> Result<(), i32> {
        let need = 3 * width;
        if dst.len() < (height - 1) * dst_ls + need
            || lsrc.len() < (height - 1) * l_ls + 2 * need
            || rsrc.len() < (height - 1) * r_ls + 2 * need
        {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..height {
            let drow = &mut dst[y * dst_ls..];
            let lrow = &lsrc[y * l_ls..];
            let rrow = &rsrc[y * r_ls..];
            for x in 0..width {
                let o = x * 3;
                drow[o] = Self::ana_convert(m_r, &lrow[o * 2..], &rrow[o * 2..]);
                drow[o + 1] = Self::ana_convert(m_g, &lrow[o * 2..], &rrow[o * 2..]);
                drow[o + 2] = Self::ana_convert(m_b, &lrow[o * 2..], &rrow[o * 2..]);
            }
        }
        Ok(())
    }

    /// `av_image_copy_plane()` with byte offsets and per-row steps.
    fn copy_plane_off(
        dst: &mut AVFrame,
        dp: usize,
        dst_off: usize,
        dst_row_step: usize,
        src: &AVFrame,
        sp: usize,
        src_off: usize,
        src_row_step: usize,
        row_bytes: usize,
        rows: usize,
    ) -> Result<(), i32> {
        if rows == 0 || row_bytes == 0 {
            return Ok(());
        }
        let src_ls_raw = src.linesize[sp];
        let dst_ls_raw = dst.linesize[dp];
        if src_ls_raw < 0 || dst_ls_raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src_ls = if src_ls_raw == 0 {
            row_bytes
        } else {
            src_ls_raw as usize
        };
        let dst_ls = if dst_ls_raw == 0 {
            row_bytes
        } else {
            dst_ls_raw as usize
        };
        let sstep = src_ls * src_row_step;
        let dstep = dst_ls * dst_row_step;
        let sdata = src.plane(sp);
        let ddata = dst.plane_mut(dp);
        if sdata.len() < src_off + (rows - 1) * sstep + row_bytes {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut tmp = vec![0u8; row_bytes];
        for k in 0..rows {
            let so = src_off + k * sstep;
            let dofs = dst_off + k * dstep;
            if dofs >= ddata.len() {
                break;
            }
            // Upstream writes into the frame's alignment padding past the
            // end of the plane; the port clips at the plane end (those
            // bytes are never read back).
            let n = row_bytes.min(ddata.len() - dofs);
            tmp[..n].copy_from_slice(&sdata[so..so + n]);
            ddata[dofs..dofs + n].copy_from_slice(&tmp[..n]);
        }
        Ok(())
    }

    /// `interleave_cols_to_any()` - the AV_RN/AV_WN pairs are byte copies.
    fn interleave_cols_to_any(
        &self,
        out_off: &[i32; 4],
        p: usize,
        src: &AVFrame,
        dst: &mut AVFrame,
        d: i32,
    ) -> Result<(), i32> {
        let step = self.pixstep[p].max(0) as usize;
        let linesize = self.linesize[p].max(0) as usize;
        let rows = self.pheight[p].max(0) as usize;
        if step == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src_ls = src.linesize[p].max(0) as usize;
        let dst_ls = dst.linesize[p].max(0) as usize;
        let dst_off = out_off[p].max(0) as usize;
        let out_row_step = self.output.row_step.max(0) as usize;
        let sdata = src.plane(p);
        let ddata = dst.plane_mut(p);
        for y in 0..rows {
            let srow = y * src_ls + d as usize * step;
            let drow = dst_off + y * dst_ls * out_row_step;
            if sdata.len() < srow + linesize * 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut x = 0usize;
            while x < linesize {
                let s = srow + x * 2;
                let t = drow + x;
                if s + step > sdata.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if t >= ddata.len() {
                    break;
                }
                let n = step.min(ddata.len() - t);
                let mut tmp = [0u8; 8];
                tmp[..n].copy_from_slice(&sdata[s..s + n]);
                ddata[t..t + n].copy_from_slice(&tmp[..n]);
                x += step;
            }
        }
        Ok(())
    }

    fn process(&mut self, inpicref: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.in_format == self.out_format {
            return Ok(vec![inpicref]);
        }
        let out_alt = self.out_format == ALTERNATING_LR || self.out_format == ALTERNATING_RL;
        let in_alt = self.in_format == ALTERNATING_LR || self.in_format == ALTERNATING_RL;
        if out_alt && self.prev.is_none() {
            self.prev = Some(inpicref);
            return Ok(Vec::new());
        }
        let (ileft, iright) = if in_alt {
            if self.prev.is_none() {
                self.prev = Some(inpicref);
                return Ok(Vec::new());
            }
            // The C keeps s->prev set here (it is freed later by the tail).
            let p = self.prev.as_ref().ok_or(EINVAL)?.clone();
            if self.in_format == ALTERNATING_RL {
                (inpicref.clone(), p)
            } else {
                (p, inpicref.clone())
            }
        } else {
            (inpicref.clone(), inpicref.clone())
        };

        let in_sbslike = matches!(
            self.in_format,
            SIDE_BY_SIDE_LR
                | SIDE_BY_SIDE_RL
                | SIDE_BY_SIDE_2_LR
                | SIDE_BY_SIDE_2_RL
                | ABOVE_BELOW_LR
                | ABOVE_BELOW_RL
                | ABOVE_BELOW_2_LR
                | ABOVE_BELOW_2_RL
                | INTERLEAVE_ROWS_LR
                | INTERLEAVE_ROWS_RL
        );

        let mut oright: Option<AVFrame>;
        let mut out: AVFrame;
        let mut split_out = false;

        if out_alt && in_sbslike {
            let p = self.prev.as_ref().ok_or(EINVAL)?;
            out = p.clone();
            oright = Some(p.clone());
            split_out = true;
        } else if (self.out_format == MONO_L || self.out_format == MONO_R) && in_sbslike {
            out = inpicref.clone();
            oright = None;
        } else if (self.out_format == MONO_L && self.in_format == ALTERNATING_LR)
            || (self.out_format == MONO_R && self.in_format == ALTERNATING_RL)
        {
            let mut p = self.prev.take().ok_or(EINVAL)?;
            p.pts /= 2;
            return Ok(vec![p]);
        } else if (self.out_format == MONO_L && self.in_format == ALTERNATING_RL)
            || (self.out_format == MONO_R && self.in_format == ALTERNATING_LR)
        {
            self.prev = None;
            let mut pic = inpicref;
            pic.pts /= 2;
            return Ok(vec![pic]);
        } else if (self.out_format == ALTERNATING_LR && self.in_format == ALTERNATING_RL)
            || (self.out_format == ALTERNATING_RL && self.in_format == ALTERNATING_LR)
        {
            let mut p = self.prev.take().ok_or(EINVAL)?;
            let mut pic = inpicref;
            std::mem::swap(&mut p.pts, &mut pic.pts);
            return Ok(vec![pic, p]);
        } else {
            let mut o = alloc_video_frame(self.format, self.out_w, self.out_h)?;
            o.pts = inpicref.pts;
            o.time_base = inpicref.time_base;
            o.flags = inpicref.flags;
            out = o;
            oright = None;
            if out_alt {
                let p = self.prev.as_ref().ok_or(EINVAL)?;
                let mut r = alloc_video_frame(self.format, self.out_w, self.out_h)?;
                r.pts = p.pts;
                r.time_base = p.time_base;
                oright = Some(r);
                split_out = true;
            }
        }

        for i in 0..4usize {
            let hsub = if i == 1 || i == 2 { self.hsub } else { 0 };
            let vsub = if i == 1 || i == 2 { self.vsub } else { 0 };
            self.in_off_left[i] = (ceil_rshift(self.input.row_left, vsub) + self.input.off_lstep)
                * ileft.linesize[i]
                + ceil_rshift(self.input.off_left * self.pixstep[i], hsub);
            self.in_off_right[i] = (ceil_rshift(self.input.row_right, vsub) + self.input.off_rstep)
                * iright.linesize[i]
                + ceil_rshift(self.input.off_right * self.pixstep[i], hsub);
        }
        let mut out_off_left = [0i32; 4];
        let mut out_off_right = [0i32; 4];
        for i in 0..4usize {
            let hsub = if i == 1 || i == 2 { self.hsub } else { 0 };
            let vsub = if i == 1 || i == 2 { self.vsub } else { 0 };
            let rls = oright.as_ref().map_or(out.linesize[i], |r| r.linesize[i]);
            out_off_left[i] = (ceil_rshift(self.output.row_left, vsub) + self.output.off_lstep)
                * out.linesize[i]
                + ceil_rshift(self.output.off_left * self.pixstep[i], hsub);
            out_off_right[i] = (ceil_rshift(self.output.row_right, vsub) + self.output.off_rstep)
                * rls
                + ceil_rshift(self.output.off_right * self.pixstep[i], hsub);
        }

        let mut do_copy = false;
        match self.out_format {
            ALTERNATING_LR | ALTERNATING_RL => {
                let in_rows =
                    self.in_format == INTERLEAVE_ROWS_LR || self.in_format == INTERLEAVE_ROWS_RL;
                if in_rows || in_sbslike {
                    let r = oright.as_mut().ok_or(EINVAL)?;
                    if in_rows {
                        for i in 0..self.nb_planes {
                            out.linesize[i] *= 2;
                            r.linesize[i] *= 2;
                        }
                    }
                    out.width = self.out_w;
                    r.width = self.out_w;
                    out.height = self.out_h;
                    r.height = self.out_h;
                    for i in 0..self.nb_planes {
                        out.data_offset[i] += self.in_off_left[i].max(0) as usize;
                        r.data_offset[i] += self.in_off_right[i].max(0) as usize;
                    }
                } else {
                    do_copy = true;
                }
            }
            HDMI => {
                for i in 0..self.nb_planes {
                    let h = (self.height >> if i == 1 || i == 2 { self.vsub } else { 0 }).max(0)
                        as usize;
                    let b = (self.blanks >> if i == 1 || i == 2 { self.vsub } else { 0 }).max(0)
                        as usize;
                    let ls = self.linesize[i].max(0) as usize;
                    let plane = out.plane_mut(i);
                    for j in h..h + b {
                        if (j + 1) * ls > plane.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        plane[j * ls..(j + 1) * ls].fill(0);
                    }
                }
                do_copy = true;
            }
            SIDE_BY_SIDE_LR | SIDE_BY_SIDE_RL | SIDE_BY_SIDE_2_LR | SIDE_BY_SIDE_2_RL
            | ABOVE_BELOW_LR | ABOVE_BELOW_RL | ABOVE_BELOW_2_LR | ABOVE_BELOW_2_RL
            | INTERLEAVE_ROWS_LR | INTERLEAVE_ROWS_RL => {
                do_copy = true;
            }
            _ => {}
        }
        if do_copy {
            if self.in_format == INTERLEAVE_COLS_LR || self.in_format == INTERLEAVE_COLS_RL {
                for i in 0..self.nb_planes {
                    let d = i32::from((self.in_format & 1) != (self.out_format & 1));
                    self.interleave_cols_to_any(&out_off_left, i, &ileft, &mut out, d)?;
                    match oright.as_mut() {
                        Some(r) => {
                            self.interleave_cols_to_any(&out_off_right, i, &iright, r, 1 - d)?;
                        }
                        None => {
                            self.interleave_cols_to_any(
                                &out_off_right,
                                i,
                                &iright,
                                &mut out,
                                1 - d,
                            )?;
                        }
                    }
                }
            } else {
                for i in 0..self.nb_planes {
                    let row_bytes = self.linesize[i].max(0) as usize;
                    let rows = self.pheight[i].max(0) as usize;
                    Self::copy_plane_off(
                        &mut out,
                        i,
                        out_off_left[i].max(0) as usize,
                        self.output.row_step.max(0) as usize,
                        &ileft,
                        i,
                        self.in_off_left[i].max(0) as usize,
                        self.input.row_step.max(0) as usize,
                        row_bytes,
                        rows,
                    )?;
                    match oright.as_mut() {
                        Some(r) => Self::copy_plane_off(
                            r,
                            i,
                            out_off_right[i].max(0) as usize,
                            self.output.row_step.max(0) as usize,
                            &iright,
                            i,
                            self.in_off_right[i].max(0) as usize,
                            self.input.row_step.max(0) as usize,
                            row_bytes,
                            rows,
                        )?,
                        None => Self::copy_plane_off(
                            &mut out,
                            i,
                            out_off_right[i].max(0) as usize,
                            self.output.row_step.max(0) as usize,
                            &iright,
                            i,
                            self.in_off_right[i].max(0) as usize,
                            self.input.row_step.max(0) as usize,
                            row_bytes,
                            rows,
                        )?,
                    }
                }
            }
        }

        match self.out_format {
            MONO_L | MONO_R => {
                // MONO_L falls through to MONO_R with iright = ileft.
                let mono_src = if self.out_format == MONO_L {
                    ileft.clone()
                } else {
                    iright.clone()
                };
                match self.in_format {
                    INTERLEAVE_ROWS_LR | INTERLEAVE_ROWS_RL => {
                        let o = &mut out;
                        for i in 0..self.nb_planes {
                            o.linesize[i] *= 2;
                        }
                        o.width = self.out_w;
                        o.height = self.out_h;
                        for i in 0..self.nb_planes {
                            o.data_offset[i] += self.in_off_left[i].max(0) as usize;
                        }
                    }
                    ABOVE_BELOW_LR | ABOVE_BELOW_RL | ABOVE_BELOW_2_LR | ABOVE_BELOW_2_RL
                    | SIDE_BY_SIDE_LR | SIDE_BY_SIDE_RL | SIDE_BY_SIDE_2_LR | SIDE_BY_SIDE_2_RL => {
                        let o = &mut out;
                        o.width = self.out_w;
                        o.height = self.out_h;
                        for i in 0..self.nb_planes {
                            o.data_offset[i] += self.in_off_left[i].max(0) as usize;
                        }
                    }
                    INTERLEAVE_COLS_LR | INTERLEAVE_COLS_RL => {
                        let o = &mut out;
                        for i in 0..self.nb_planes {
                            let d = i32::from((self.in_format & 1) != (self.out_format & 1));
                            self.interleave_cols_to_any(&out_off_right, i, &mono_src, o, d)?;
                        }
                    }
                    _ => {
                        let o = &mut out;
                        for i in 0..self.nb_planes {
                            let row_bytes = self.linesize[i].max(0) as usize;
                            let rows = self.pheight[i].max(0) as usize;
                            Self::copy_plane_off(
                                o,
                                i,
                                0,
                                1,
                                &mono_src,
                                i,
                                self.in_off_left[i].max(0) as usize,
                                self.input.row_step.max(0) as usize,
                                row_bytes,
                                rows,
                            )?;
                        }
                    }
                }
            }
            f if is_anaglyph_format(f) => {
                let o = &mut out;
                let m = self.ana_matrix;
                if self.in_format == INTERLEAVE_COLS_LR || self.in_format == INTERLEAVE_COLS_RL {
                    let d = self.in_format & 1;
                    let l_off = (self.in_off_left[0] + d * 3).max(0) as usize;
                    let r_off = (self.in_off_right[0] + (1 - d) * 3).max(0) as usize;
                    let dst_ls = o.linesize[0].max(0) as usize;
                    let l_ls = (ileft.linesize[0] * self.input.row_step).max(0) as usize;
                    let r_ls = (iright.linesize[0] * self.input.row_step).max(0) as usize;
                    Self::anaglyph_ic(
                        o.plane_mut(0),
                        dst_ls,
                        &ileft.plane(0)[l_off..],
                        l_ls,
                        &iright.plane(0)[r_off..],
                        r_ls,
                        self.out_w.max(0) as usize,
                        self.out_h.max(0) as usize,
                        &m[0],
                        &m[1],
                        &m[2],
                    )?;
                } else {
                    // One slice job (filter_threads 1).
                    let dst_ls = o.linesize[0].max(0) as usize;
                    let l_ls = (ileft.linesize[0] * self.input.row_step).max(0) as usize;
                    let r_ls = (iright.linesize[0] * self.input.row_step).max(0) as usize;
                    let l_off = self.in_off_left[0].max(0) as usize;
                    let r_off = self.in_off_right[0].max(0) as usize;
                    Self::anaglyph(
                        o.plane_mut(0),
                        dst_ls,
                        &ileft.plane(0)[l_off..],
                        l_ls,
                        &iright.plane(0)[r_off..],
                        r_ls,
                        self.out_w.max(0) as usize,
                        self.out_h.max(0) as usize,
                        &m[0],
                        &m[1],
                        &m[2],
                    )?;
                }
            }
            CHECKERBOARD_LR | CHECKERBOARD_RL => {
                let o = &mut out;
                for i in 0..self.nb_planes {
                    let step = self.pixstep[i].max(0) as usize;
                    let linesize = self.linesize[i].max(0) as usize;
                    let rows = self.pheight[i].max(0) as usize;
                    let dls = o.linesize[i].max(0) as usize;
                    let ils = ileft.linesize[i].max(0) as usize;
                    let rls = iright.linesize[i].max(0) as usize;
                    let d1 = i32::from(
                        (self.in_format == INTERLEAVE_COLS_LR
                            || self.in_format == INTERLEAVE_COLS_RL)
                            && (self.in_format & 1) != (self.out_format & 1),
                    );
                    let d2 = if self.in_format == INTERLEAVE_COLS_LR
                        || self.in_format == INTERLEAVE_COLS_RL
                    {
                        1 - d1
                    } else {
                        0
                    };
                    let m = 1 + i32::from(
                        self.in_format == INTERLEAVE_COLS_LR
                            || self.in_format == INTERLEAVE_COLS_RL,
                    );
                    let in_row_step = self.input.row_step.max(0) as usize;
                    let src_l = ileft.plane(i);
                    let src_r = iright.plane(i);
                    let dst = o.plane_mut(i);
                    for y in 0..rows {
                        let in_y = y / in_row_step * in_row_step;
                        let left_base =
                            in_y * ils + self.in_off_left[i].max(0) as usize + d1 as usize * step;
                        let right_base =
                            in_y * rls + self.in_off_right[i].max(0) as usize + d2 as usize * step;
                        let mut left = left_base;
                        let mut right = right_base;
                        if self.out_format == CHECKERBOARD_RL
                            && self.in_format != INTERLEAVE_COLS_LR
                            && self.in_format != INTERLEAVE_COLS_RL
                        {
                            std::mem::swap(&mut left, &mut right);
                        }
                        let drow = y * dls;
                        let mut x = 0usize;
                        let mut b = 0usize;
                        let mut p = 0usize;
                        while x < linesize * 2 {
                            let from_left = (b & 1) == (y & 1);
                            let src = if from_left { left } else { right };
                            let si = src + p * m as usize;
                            let sdata = if from_left { src_l } else { src_r };
                            if si + step > sdata.len() || drow + x + 2 * step > dst.len() {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let bytes: Vec<u8> = sdata[si..si + step].to_vec();
                            dst[drow + x..drow + x + step].copy_from_slice(&bytes);
                            let from_left2 = (b & 1) != (y & 1);
                            let src2 = if from_left2 { left } else { right };
                            let si2 = src2 + p * m as usize;
                            let sdata2 = if from_left2 { src_l } else { src_r };
                            if si2 + step > sdata2.len() {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let bytes2: Vec<u8> = sdata2[si2..si2 + step].to_vec();
                            dst[drow + x + step..drow + x + 2 * step].copy_from_slice(&bytes2);
                            x += 2 * step;
                            p += step;
                            b += 2;
                        }
                    }
                }
            }
            INTERLEAVE_COLS_LR | INTERLEAVE_COLS_RL => {
                let o = &mut out;
                let d = i32::from(
                    self.in_format == INTERLEAVE_COLS_LR || self.in_format == INTERLEAVE_COLS_RL,
                );
                let m = 1 + d;
                for i in 0..self.nb_planes {
                    let step = self.pixstep[i].max(0) as usize;
                    let linesize = self.linesize[i].max(0) as usize;
                    let rows = self.pheight[i].max(0) as usize;
                    let dls = o.linesize[i].max(0) as usize;
                    let ils = ileft.linesize[i].max(0) as usize;
                    let rls = iright.linesize[i].max(0) as usize;
                    let in_row_step = self.input.row_step.max(0) as usize;
                    let src_l = ileft.plane(i);
                    let src_r = iright.plane(i);
                    let dst = o.plane_mut(i);
                    for y in 0..rows {
                        let left_base = y * in_row_step * ils
                            + self.in_off_left[i].max(0) as usize
                            + d as usize * step;
                        let right_base =
                            y * in_row_step * rls + self.in_off_right[i].max(0) as usize;
                        let (mut left, mut right) = (left_base, right_base);
                        if self.out_format == INTERLEAVE_COLS_LR {
                            std::mem::swap(&mut left, &mut right);
                        }
                        let drow = y * dls;
                        let mut x = 0usize;
                        let mut b = 0usize;
                        let mut p = 0usize;
                        while x < linesize * 2 {
                            let first_left = b & 1 != 0;
                            let src = if first_left { left } else { right };
                            let si = src + p * m as usize;
                            let sdata = if first_left { src_l } else { src_r };
                            if si + step > sdata.len() || drow + x + 2 * step > dst.len() {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let bytes: Vec<u8> = sdata[si..si + step].to_vec();
                            dst[drow + x..drow + x + step].copy_from_slice(&bytes);
                            let second_left = b & 1 == 0;
                            let src = if second_left { left } else { right };
                            let si = src + p * m as usize;
                            let sdata = if second_left { src_l } else { src_r };
                            if si + step > sdata.len() {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let bytes: Vec<u8> = sdata[si..si + step].to_vec();
                            dst[drow + x + step..drow + x + 2 * step].copy_from_slice(&bytes);
                            x += 2 * step;
                            p += step;
                            b += 2;
                        }
                    }
                }
            }
            _ => {}
        }

        // Tail handling.
        let mut outputs = Vec::new();
        if split_out {
            let mut oright = oright.take().ok_or(EINVAL)?;
            if self.out_format == ALTERNATING_LR {
                std::mem::swap(&mut out, &mut oright);
            }
            let p = self.prev.as_ref().ok_or(EINVAL)?;
            oright.pts = p.pts * 2;
            outputs.push(oright);
            out.pts = p.pts + inpicref.pts;
            self.prev = Some(inpicref);
            outputs.push(out);
        } else if in_alt {
            let p = self.prev.as_ref().ok_or(EINVAL)?;
            out.pts = p.pts / 2;
            self.prev = None;
            outputs.push(out);
        } else {
            self.prev = None;
            outputs.push(out);
        }
        for o in &mut outputs {
            o.sample_aspect_ratio = self.aspect;
        }
        Ok(outputs)
    }
}

impl FilterInstance for Stereo3dFilter {
    fn name(&self) -> &str {
        "stereo3d"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        if is_anaglyph_format(self.out_format) {
            format_ids(&["rgb24", "bgr24"])
        } else {
            format_ids(STEREO3D_OTHER_FORMATS8)
        }
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h, link.time_base)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut v = self.process(frame)?;
        if v.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(v.remove(0))
        }
    }
}

impl StreamFilter for Stereo3dFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.process(frame)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // `prev` is dropped by uninit, exactly like upstream.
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

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "spp" => Ok(SppFilter::parse(args)? as Box<dyn FilterInstance>),
        "stereo3d" => Ok(Stereo3dFilter::parse(args)? as Box<dyn FilterInstance>),
        "swapuv" => Ok(SwapUvFilter::parse(args)? as Box<dyn FilterInstance>),
        "telecine" => Ok(TelecineFilter::parse(args)? as Box<dyn FilterInstance>),
        "thumbnail" => Ok(ThumbnailFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "spp" => Ok(SppFilter::parse(args)? as Box<dyn StreamFilter>),
        "stereo3d" => Ok(Stereo3dFilter::parse(args)? as Box<dyn StreamFilter>),
        "swapuv" => Ok(SwapUvFilter::parse(args)? as Box<dyn StreamFilter>),
        "telecine" => Ok(TelecineFilter::parse(args)? as Box<dyn StreamFilter>),
        "thumbnail" => Ok(ThumbnailFilter::parse(args)? as Box<dyn StreamFilter>),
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
    fn spp_options() {
        let f = SppFilter::parse("").unwrap();
        assert_eq!((f.log2_count, f.qp, f.mode), (3, 0, MODE_HARD));
        assert!(!f.use_bframe_qp);
        assert!(SppFilter::parse("quality=0").is_ok());
        assert!(SppFilter::parse("quality=6").is_ok());
        assert!(SppFilter::parse("quality=7").is_err());
        assert!(SppFilter::parse("qp=63").is_ok());
        assert!(SppFilter::parse("qp=64").is_err());
        let f = SppFilter::parse("1:2:soft:1").unwrap();
        assert_eq!((f.log2_count, f.qp, f.mode), (1, 2, MODE_SOFT));
        assert!(f.use_bframe_qp);
        // explicit option first: no more shorthand afterwards.
        assert!(SppFilter::parse("qp=2:3").is_err());
    }

    #[test]
    fn stereo3d_options() {
        let f = Stereo3dFilter::parse("").unwrap();
        assert_eq!(
            (f.in_format, f.out_format),
            (SIDE_BY_SIDE_LR, ANAGLYPH_RC_DUBOIS)
        );
        let f = Stereo3dFilter::parse("sbs2l:abl").unwrap();
        assert_eq!(
            (f.in_format, f.out_format),
            (SIDE_BY_SIDE_2_LR, ABOVE_BELOW_LR)
        );
        assert!(Stereo3dFilter::parse("in=ml").is_err()); // below the range
        assert!(Stereo3dFilter::parse("out=33").is_err());
        assert!(Stereo3dFilter::parse("in=hdmi").is_err()); // no hdmi constant in the `in` unit
        assert!(Stereo3dFilter::parse("in=icl:out=hdmi").is_ok());
        // sbs input requires an even width.
        let mut f = Stereo3dFilter::parse("sbsl:ml").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_YUV420P, 63, 48)).unwrap_err(),
            AVERROR_INVALIDDATA
        );
        // Anaglyph outputs only accept packed rgb24/bgr24.
        let mut f = Stereo3dFilter::parse("sbsl:arcg").unwrap();
        assert_eq!(
            f.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 48)).unwrap_err(),
            EINVAL
        );
        let mut f = Stereo3dFilter::parse("sbsl:arcg").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).is_ok());
        // ... while non-anaglyph outputs accept rgb24 as well.
        let mut f = Stereo3dFilter::parse("sbsl:ml").unwrap();
        assert!(f.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).is_ok());
    }

    #[test]
    fn telecine_options() {
        let f = TelecineFilter::parse("").unwrap();
        assert_eq!((f.first_field, f.pattern.as_str()), (0, "23"));
        assert_eq!(f.pts, AVRational::new(4, 5));
        assert_eq!(f.out_cnt, 2);
        let f = TelecineFilter::parse("bottom:5").unwrap();
        assert_eq!((f.first_field, f.pattern.as_str()), (1, "5"));
        assert_eq!(f.pts, AVRational::new(2, 5));
        assert_eq!(f.out_cnt, 3);
        assert!(TelecineFilter::parse("top:x").is_err());
        assert!(TelecineFilter::parse("first_field=2").is_err());
        // all-zero pattern: configured but never emits a frame.
        let mut f = TelecineFilter::parse("pattern=0").unwrap();
        f.frame_rate = AVRational::new(1, 1);
        let link = vlink(AV_PIX_FMT_YUV420P, 64, 48);
        f.configure(&link).unwrap();
        let mut fr = AVFrame::new();
        fr.width = 64;
        fr.height = 48;
        fr.format = AV_PIX_FMT_YUV420P;
        assert!(f.push_frame(&link, fr).unwrap().is_empty());
    }

    #[test]
    fn thumbnail_options() {
        let f = ThumbnailFilter::parse("").unwrap();
        assert_eq!((f.n_frames, f.loglevel), (100, AV_LOG_INFO));
        let f = ThumbnailFilter::parse("3:quiet").unwrap();
        assert_eq!((f.n_frames, f.loglevel), (3, AV_LOG_QUIET));
        assert!(ThumbnailFilter::parse("1").is_err());
        assert!(ThumbnailFilter::parse("2:verbose").is_ok());
        assert!(ThumbnailFilter::parse("n=2:log=nope").is_err());
    }

    #[test]
    fn swapuv_format_selection() {
        for name in [
            "yuv420p",
            "yuva420p",
            "yuvj420p",
            "yuv444p",
            "yuv422p",
            "yuv420p10le",
        ] {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let d = av_pix_fmt_desc_get(fmt).unwrap();
            assert!(is_planar_yuv(&d), "{name}");
        }
        for name in ["rgb24", "bgr24", "gbrp", "gray", "nv12", "pal8"] {
            let fmt = av_pix_fmt_from_name(name).unwrap();
            let d = av_pix_fmt_desc_get(fmt).unwrap();
            assert!(!is_planar_yuv(&d), "{name}");
        }
    }
}
