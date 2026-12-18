//! Filter batch 29: field, separatefields, dblur, tile and lumakey
//! (wave-85).
//!
//! Clean-room ports of `libavfilter/vf_field.c`,
//! `libavfilter/vf_separatefields.c`, `libavfilter/vf_dblur.c`,
//! `libavfilter/vf_tile.c` and `libavfilter/vf_lumakey.c` against FFmpeg
//! `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`field`, `separatefields`, `dblur`,
//! `tile`, `lumakey`). All are deterministic 8-bit filters.
//!
//! Rejected candidates from the wave pool: `vf_waveform.c` (the graticule
//! machinery is several times the size of this whole batch),
//! `vf_vmafmotion.c` (needs libvmaf), `vf_signature.c` (hash backends plus
//! MPEG-7 lookup state), `vf_deshake.c` (motion estimation over the
//! transform helpers), `vf_find_rect.c` (loads an image file,
//! metadata-only), `vf_tonemap.c` (float-only), `vf_pp.c` (libpostproc
//! dependency), `vf_grayworld.c` (GBRPF32-only), `vf_showpalette.c` (PAL8
//! input, which this crate's pixel-format set does not model),
//! `vf_pixdesctest.c` (exercises `av_read/write_image_line`, not a pixel
//! transform), `vf_ciescope.c` (huge constant tables), `vf_setparams.c`
//! (metadata-only) and the pathological `vf_datascope.c`/`vf_v360.c`.
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `field`:
//!   - `type` (int, default `top`=0, range 0..1, unit `field_type`):
//!     `top`=0, `bottom`=1.
//!   - Positional: `type`.
//! * `separatefields`: no options.
//! * `dblur`:
//!   - `angle` (float, default 45, range 0..360).
//!   - `radius` (float, default 5, range 0..8192).
//!   - `planes` (int, default 0xF, range 0..0xF).
//!   - Positional: `angle radius planes`.
//! * `tile`:
//!   - `layout` (image size, default `6x5`).
//!   - `nb_frames` (int, default 0 = w*h, range 0..INT_MAX).
//!   - `margin` (int, default 0, range 0..1024).
//!   - `padding` (int, default 0, range 0..1024).
//!   - `color` (color, default `black`).
//!   - `overlap` (int, default 0, range 0..INT_MAX).
//!   - `init_padding` (int, default 0, range 0..INT_MAX).
//!   - Positional: `layout nb_frames margin padding color overlap
//!     init_padding`.
//! * `lumakey`:
//!   - `threshold` (double, default 0, range 0..1).
//!   - `tolerance` (double, default 0.01, range 0..1).
//!   - `softness` (double, default 0, range 0..1).
//!   - Positional: `threshold tolerance softness`.
//!
//! # Pixel formats
//!
//! * `field`/`separatefields`: every format (upstream lists none); the port
//!   works on all non-hardware formats of this crate, at any depth (the
//!   transform is pure row/plane-pointer arithmetic).
//! * `dblur`: the 8-bit members of its `pix_fmts` list: `yuva444p yuv444p
//!   yuv440p yuvj444p yuvj440p yuva422p yuv422p yuva420p yuv420p yuvj422p
//!   yuvj420p yuvj411p yuv411p yuv410p gbrp gbrap gray`.
//! * `tile`: the formats accepted by `ff_draw_init2` (8-bit members of the
//!   descriptor set: non-BE, planar or packed, no PAL/bitstream/hwaccel).
//! * `lumakey`: the 8-bit members of its `pixel_fmts` list: `yuva444p
//!   yuva422p yuva420p`.
//!
//! # Port notes / limits
//!
//! * Only the 8-bit paths are implemented. Skipped template instantiations:
//!   `dblur`'s 9/10/12/14/16-bit and float (`GRAYF32`/`GBRPF32`/`GBRAPF32`)
//!   paths; `lumakey`'s `do_lumakey_slice16` and the 9/10/12/16-bit
//!   `YUVA*` formats; `tile`'s drawing path for >8-bit formats (upstream
//!   supports 8..16-bit). `field` and `separatefields` are depth-agnostic
//!   and ported literally.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting). `process_command` runtime updates and timeline
//!   `is_disabled` handling are not modelled by this crate's filter API:
//!   options apply at configure time.
//! * `separatefields`: the `activate` path's output-status pts bookkeeping
//!   (`ff_outlink_set_status` with the input status pts) is not part of the
//!   push API; `flush` therefore cannot add the EOF pts offset. Pixels are
//!   unaffected.
//! * `tile`: the input link frame rate (used for the output frame rate) is
//!   not part of this crate's [`Link`]; the output rate is not modelled.
//!   Colorspace and color range are read from the link upstream, so they
//!   are modelled by the public [`TileFilter::colorspace`] /
//!   [`TileFilter::color_range`] fields (default unspecified). The
//!   `ff_draw_init2` component checks are ported for one-byte components.
//!   `filter_frame` (the push API) returns `EAGAIN` when a frame produces
//!   no output yet; use the [`StreamFilter`] path for buffering.
//! * `field`/`separatefields` move plane data pointers by a linesize. This
//!   crate's frames are top-down (non-negative linesizes); a negative
//!   linesize is not representable in `data_offset` and is clamped.
//! * `dblur` uses `sinf`/`cosf`/`sqrtf`/`lrintf` exactly like the C. The
//!   scalar C reference is what `-cpuflags 0` selects.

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
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::frame_flag;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, av_frame_copy_props, av_image_fill_linesizes, av_pix_fmt_count_planes,
    av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
const AVCOL_RANGE_MPEG: i32 = 1;
const AVCOL_RANGE_JPEG: i32 = 2;

const AVCOL_SPC_RGB: i32 = 0;
const AVCOL_SPC_BT709: i32 = 1;
const AVCOL_SPC_UNSPECIFIED: i32 = 2;
const AVCOL_SPC_FCC: i32 = 4;
const AVCOL_SPC_BT470BG: i32 = 5;
const AVCOL_SPC_SMPTE170M: i32 = 6;
const AVCOL_SPC_SMPTE240M: i32 = 7;
const AVCOL_SPC_YCGCO: i32 = 8;
const AVCOL_SPC_BT2020_NCL: i32 = 9;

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

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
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

/// `av_parse_video_size` named abbreviations (`libavutil/parseutils.c`).
const VIDEO_SIZE_ABBRS: &[(&str, i32, i32)] = &[
    ("ntsc", 720, 480),
    ("pal", 720, 576),
    ("qntsc", 352, 240),
    ("qpal", 352, 288),
    ("sntsc", 640, 480),
    ("spal", 768, 576),
    ("film", 352, 240),
    ("ntsc-film", 352, 240),
    ("sqcif", 128, 96),
    ("qcif", 176, 144),
    ("cif", 352, 288),
    ("4cif", 704, 576),
    ("16cif", 1408, 1152),
    ("qqvga", 160, 120),
    ("qvga", 320, 240),
    ("vga", 640, 480),
    ("svga", 800, 600),
    ("xga", 1024, 768),
    ("uxga", 1600, 1200),
    ("qxga", 2048, 1536),
    ("sxga", 1280, 1024),
    ("qsxga", 2560, 2048),
    ("hsxga", 5120, 4096),
    ("wvga", 852, 480),
    ("wxga", 1366, 768),
    ("wsxga", 1600, 1024),
    ("wuxga", 1920, 1200),
    ("woxga", 2560, 1600),
    ("wqhd", 2560, 1440),
    ("wqsxga", 3200, 2048),
    ("wquxga", 3840, 2400),
    ("whsxga", 6400, 4096),
    ("whuxga", 7680, 4800),
    ("cga", 320, 200),
    ("ega", 640, 350),
    ("hd480", 852, 480),
    ("hd720", 1280, 720),
    ("hd1080", 1920, 1080),
    ("quadhd", 2560, 1440),
    ("2k", 2048, 1080),
    ("2kdci", 2048, 1080),
    ("2kflat", 1998, 1080),
    ("2kscope", 2048, 858),
    ("4k", 4096, 2160),
    ("4kdci", 4096, 2160),
    ("4kflat", 3996, 2160),
    ("4kscope", 4096, 1716),
    ("nhd", 640, 360),
    ("hqvga", 240, 160),
    ("wqvga", 400, 240),
    ("fwqvga", 432, 240),
    ("hvga", 480, 320),
    ("qhd", 960, 540),
    ("uhd2160", 3840, 2160),
    ("uhd4320", 7680, 4320),
];

/// `av_parse_video_size`: named abbreviation or `W<sep>H` via `strtol`.
fn parse_video_size(s: &str) -> Result<(i32, i32), i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    if let Some(&(_, w, h)) = VIDEO_SIZE_ABBRS.iter().find(|(n, _, _)| *n == text) {
        return Ok((w, h));
    }
    // strtol(str, &p, 10): leading whitespace, optional sign, digits.
    fn strtol_prefix(t: &str) -> (i64, usize) {
        let b = t.as_bytes();
        let mut i = 0usize;
        while i < b.len() && (b[i] as char).is_ascii_whitespace() {
            i += 1;
        }
        let mut sign = 1i64;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            if b[i] == b'-' {
                sign = -1;
            }
            i += 1;
        }
        let start = i;
        let mut v: i64 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
            i += 1;
        }
        if i == start { (0, 0) } else { (sign * v, i) }
    }
    let (w, n) = strtol_prefix(text);
    let mut p = n;
    if p < text.len() {
        // one separator character (any) is skipped
        p += 1;
    }
    let (h, n2) = strtol_prefix(&text[p..]);
    let consumed = p + n2;
    if consumed != text.len() {
        return Err(EINVAL);
    }
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    Ok((w as i32, h as i32))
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

/// `av_clip_uint8_c` (the negation wraps like the two's-complement C).
fn av_clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        ((a.wrapping_neg() >> 31) & 0xFF) as u8
    } else {
        a as u8
    }
}

/// x86 `cvttsd2si`: truncation toward zero, INT_MIN for NaN/out-of-range.
fn cvt_f64_i32(v: f64) -> i32 {
    if v.is_nan() || v >= 2147483648.0f64 || v < -2147483648.0f64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// C `lrintf` under the default round-to-nearest-even mode, truncated to the
/// C `int` parameter of `av_clip_uint8` (x86-64 long -> int keeps the low
/// 32 bits).
fn lrintf_i32(v: f32) -> i32 {
    let l = v.round_ties_even() as i64;
    (l & 0xFFFF_FFFF) as u32 as i32
}

/// `av_clip_uint8(lrintf(v))` for `dblur`.
fn av_clip_uint8_lrintf(v: f32) -> u8 {
    av_clip_uint8(lrintf_i32(v))
}

/// `data[i] += linesize[i]` for the C data-pointer arithmetic. The crate's
/// frames are top-down (non-negative linesizes); a negative linesize would
/// move the pointer before the buffer start and is not representable.
fn bump_data_offset(frame: &mut AVFrame, plane: usize, linesize: i32) {
    let off = frame.data_offset[plane] as i64 + i64::from(linesize);
    frame.data_offset[plane] = off.clamp(0, i64::MAX) as usize;
}

/// `extract_field` from `vf_separatefields.c`.
fn extract_field(frame: &mut AVFrame, nb_planes: usize, type_: i32) {
    for i in 0..nb_planes {
        if type_ != 0 {
            let ls = frame.linesize[i];
            bump_data_offset(frame, i, ls);
        }
        frame.linesize[i] = frame.linesize[i].wrapping_mul(2);
    }
}

fn copy_plane(dst: &mut [u8], dls: usize, src: &[u8], sls: usize, row: usize, h: usize) {
    for y in 0..h {
        let so = y * sls;
        let do_ = y * dls;
        let n = row
            .min(src.len().saturating_sub(so))
            .min(dst.len().saturating_sub(do_));
        if n == 0 {
            break;
        }
        dst[do_..do_ + n].copy_from_slice(&src[so..so + n]);
    }
}

// ============================================================== drawutils

/// `AVLumaCoefficients` as doubles (`av_q2d` of the `AVR` rationals in
/// `libavutil/csp.c`).
fn luma_coeffs(csp: i32) -> Option<[f64; 3]> {
    match csp {
        AVCOL_SPC_FCC => Some([0.30, 0.59, 0.11]),
        AVCOL_SPC_BT470BG | AVCOL_SPC_SMPTE170M => Some([0.299, 0.587, 0.114]),
        AVCOL_SPC_BT709 => Some([0.2126, 0.7152, 0.0722]),
        AVCOL_SPC_SMPTE240M => Some([0.212, 0.701, 0.087]),
        AVCOL_SPC_YCGCO => Some([0.25, 0.5, 0.25]),
        AVCOL_SPC_RGB => Some([1.0, 1.0, 1.0]),
        AVCOL_SPC_BT2020_NCL => Some([0.2627, 0.6780, 0.0593]),
        _ => None,
    }
}

/// `FFDrawContext` subset for one-byte components (`drawutils.c`).
#[derive(Clone)]
struct DrawContext {
    desc: rustmpeg_util::PixDesc,
    nb_planes: usize,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    range: i32,
    /// `ff_fill_rgb2yuv_table` matrix (identity-filled for RGB formats).
    rgb2yuv: [[f64; 3]; 3],
}

/// `FFDrawColor`: per-plane pattern bytes.
#[derive(Clone, Copy)]
struct DrawColor {
    comp: [[u8; 8]; 4],
}

impl DrawContext {
    /// `ff_draw_init2(format, csp, range, AVALPHA_MODE_UNSPECIFIED, 0)`
    /// restricted to 8-bit components.
    fn init(format: i32, csp_arg: i32, range_arg: i32) -> Result<Self, i32> {
        let desc = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
        if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        if desc.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0
        {
            return Err(EINVAL);
        }
        let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
        let csp = if csp_arg == AVCOL_SPC_UNSPECIFIED {
            if is_rgb {
                AVCOL_SPC_RGB
            } else {
                AVCOL_SPC_SMPTE170M
            }
        } else {
            csp_arg
        };
        let luma = if is_rgb { None } else { luma_coeffs(csp) };
        if !is_rgb && luma.is_none() {
            return Err(EINVAL);
        }
        let range = if range_arg == AVCOL_RANGE_UNSPECIFIED {
            if matches!(
                desc.name,
                "yuvj420p" | "yuvj422p" | "yuvj444p" | "yuvj411p" | "yuvj440p"
            ) || csp == AVCOL_SPC_RGB
            {
                AVCOL_RANGE_JPEG
            } else {
                AVCOL_RANGE_MPEG
            }
        } else {
            range_arg
        };
        if range != AVCOL_RANGE_JPEG && range != AVCOL_RANGE_MPEG {
            return Err(EINVAL);
        }
        let mut pixelstep = [0i32; 4];
        let mut nb_planes = 0usize;
        for i in 0..desc.nb_components.max(0) as usize {
            let c = &desc.comp[i];
            // Only one-byte components are ported (upstream: 8..16 bits).
            if c.depth != 8 {
                return Err(EINVAL);
            }
            if c.plane >= 4 {
                return Err(EINVAL);
            }
            // Data must be in the low bits of the byte for the 8-bit path.
            if c.shift != 0 {
                return Err(EINVAL);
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
        if let Some([cr, cg, cb]) = luma {
            // `ff_fill_rgb2yuv_table` (libavfilter/colorspace.c).
            if cr == 0.25 && cg == 0.5 && cb == 0.25 {
                rgb2yuv = [[0.25, 0.5, 0.25], [-0.25, 0.5, -0.25], [0.5, 0.0, -0.5]];
            } else if cr == 1.0 && cg == 1.0 && cb == 1.0 {
                rgb2yuv = [[0.0, 1.0, 0.0], [0.0, -0.5, 0.5], [0.5, -0.5, 0.0]];
            } else {
                let bscale = 0.5 / (cb - 1.0);
                let rscale = 0.5 / (cr - 1.0);
                rgb2yuv[0] = [cr, cg, cb];
                rgb2yuv[1] = [bscale * cr, bscale * cg, 0.5];
                rgb2yuv[2] = [0.5, rscale * cg, rscale * cb];
            }
        }
        Ok(Self {
            desc: *desc,
            nb_planes,
            pixelstep,
            hsub: [0, desc.log2_chroma_w, desc.log2_chroma_w, 0],
            vsub: [0, desc.log2_chroma_h, desc.log2_chroma_h, 0],
            range,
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
        if self.desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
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
            let chroma = self.desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && i > 0;
            if self.range == AVCOL_RANGE_MPEG {
                yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
                yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
            } else if chroma {
                yuvad[i] += 0.5;
            }
        }
        // Ensure we place the alpha appropriately for gray formats.
        if self.desc.nb_components <= 2 {
            yuvad[1] = yuvad[3];
        }
        for i in 0..self.desc.nb_components.max(0) as usize {
            let c = &self.desc.comp[i];
            let val = yuvad[i] * f64::from((1i32 << (c.depth + c.shift)) - 1) + 0.5;
            // C stores the double into a uint8_t (x86: cvttsd2si, low byte).
            color.comp[c.plane as usize][c.offset as usize] = cvt_f64_i32(val) as u8;
        }
        color
    }

    /// Byte offset of `(x, y)` in plane `plane` (`pointer_at`).
    fn pointer_at(&self, frame: &AVFrame, plane: usize, x: i32, y: i32) -> usize {
        let ls = frame.linesize[plane].max(0) as usize;
        (y >> self.vsub[plane]).max(0) as usize * ls
            + (x >> self.hsub[plane]).max(0) as usize * self.pixelstep[plane].max(0) as usize
    }

    /// `ff_copy_rectangle2` (one-byte components).
    fn copy_rectangle2(
        &self,
        dst: &mut AVFrame,
        src: &AVFrame,
        dst_x: i32,
        dst_y: i32,
        src_x: i32,
        src_y: i32,
        w: i32,
        h: i32,
    ) {
        for plane in 0..self.nb_planes {
            let wp = ceil_rshift(w, self.hsub[plane]).max(0) as usize
                * self.pixelstep[plane].max(0) as usize;
            let hp = ceil_rshift(h, self.vsub[plane]).max(0);
            if wp == 0 || hp == 0 {
                continue;
            }
            let sls = src.linesize[plane].max(0) as usize;
            let dls = dst.linesize[plane].max(0) as usize;
            let sp = self.pointer_at(src, plane, src_x, src_y);
            let dp = self.pointer_at(dst, plane, dst_x, dst_y);
            let s = src.plane(plane);
            let d = dst.plane_mut(plane);
            for y in 0..hp as usize {
                let so = sp + y * sls;
                let do_ = dp + y * dls;
                if so + wp > s.len() || do_ + wp > d.len() {
                    return;
                }
                d[do_..do_ + wp].copy_from_slice(&s[so..so + wp]);
            }
        }
    }

    /// `ff_fill_rectangle` (one-byte components).
    fn fill_rectangle(
        &self,
        color: &DrawColor,
        dst: &mut AVFrame,
        dst_x: i32,
        dst_y: i32,
        w: i32,
        h: i32,
    ) {
        for plane in 0..self.nb_planes {
            let step = self.pixelstep[plane].max(0) as usize;
            let wp = ceil_rshift(w, self.hsub[plane]).max(0) as usize;
            let hp = ceil_rshift(h, self.vsub[plane]).max(0);
            if hp == 0 {
                return;
            }
            if step == 0 {
                continue;
            }
            let ls = dst.linesize[plane].max(0) as usize;
            let p0 = self.pointer_at(dst, plane, dst_x, dst_y);
            let data = dst.plane_mut(plane);
            if p0 >= data.len() {
                continue;
            }
            // copy first line from color
            let mut p = p0;
            for _x in 0..wp {
                if p + step > data.len() {
                    break;
                }
                data[p..p + step].copy_from_slice(&color.comp[plane][..step]);
                p += step;
            }
            let row_bytes = wp * step;
            let mut q = p0 + ls;
            for _y in 1..hp {
                if q + row_bytes > data.len() {
                    break;
                }
                data.copy_within(p0..p0 + row_bytes, q);
                q += ls;
            }
        }
    }
}

// =================================================================== field

/// `vf_field.c` - extract a field from the input video.
pub struct FieldFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `type`: 0 = top, 1 = bottom.
    pub type_: i32,
    nb_planes: usize,
    h_in: i32,
    h_out: i32,
    configured: bool,
}

impl FieldFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            type_: 0,
            nb_planes: 0,
            h_in: 0,
            h_out: 0,
            configured: false,
        });
        walk_opts(args, &["type"], |k, v| {
            match k {
                "type" => {
                    s.type_ = parse_int_named(v, &[("top", 0), ("bottom", 1)], 0.0, 1.0)? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_props_output`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.h_in = in_link.h;
        // outlink->h = (inlink->h + (type == FIELD_TYPE_TOP)) / 2
        self.h_out = (in_link.h + i32::from(self.type_ == 0)) / 2;
        if self.type_ == 1
            && ceil_rshift(self.h_out, desc.log2_chroma_h)
                > ceil_rshift(in_link.h, desc.log2_chroma_h) / 2
        {
            return Err(EINVAL);
        }
        if self.h_out == 0 {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for FieldFilter {
    fn name(&self) -> &str {
        "field"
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

    /// `filter_frame`: the frame's height shrinks and every plane keeps the
    /// same buffer with a doubled linesize (bottom field starts one line in).
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        frame.height = self.h_out;
        frame.flags &= !frame_flag::INTERLACED;
        for i in 0..self.nb_planes {
            if self.type_ == 1 {
                let ls = frame.linesize[i];
                bump_data_offset(&mut frame, i, ls);
            }
            frame.linesize[i] = frame.linesize[i].wrapping_mul(2);
        }
        Ok(frame)
    }
}

impl StreamFilter for FieldFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ========================================================= separatefields

/// `vf_separatefields.c` - split each frame into its two fields.
pub struct SeparateFieldsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    nb_planes: usize,
    second: Option<AVFrame>,
    h_out: i32,
    configured: bool,
}

impl SeparateFieldsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        // No AVOptions: any non-empty argument is rejected by the C.
        if !args.trim().is_empty() {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            nb_planes: 0,
            second: None,
            h_out: 0,
            configured: false,
        }))
    }

    /// `config_props_output`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        if in_link.h & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ceil_rshift(in_link.h, desc.log2_chroma_h) & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.h_out = in_link.h / 2;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for SeparateFieldsFilter {
    fn name(&self) -> &str {
        "separatefields"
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

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_frame(link, frame)?;
        if out.is_empty() {
            return Err(EAGAIN);
        }
        Ok(out.remove(0))
    }
}

impl StreamFilter for SeparateFieldsFilter {
    /// `filter_frame`: emit the buffered frame's field first, then this
    /// frame's own field (the first frame only emits one field).
    fn push_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        frame.height = self.h_out;
        frame.flags &= !frame_flag::INTERLACED;
        if let Some(mut second) = self.second.take() {
            let tff = i32::from(second.flags & frame_flag::TOP_FIELD_FIRST != 0);
            extract_field(&mut second, self.nb_planes, tff);
            if second.pts != rustmpeg_util::AV_NOPTS_VALUE
                && frame.pts != rustmpeg_util::AV_NOPTS_VALUE
            {
                second.pts = second.pts.wrapping_add(frame.pts);
            } else {
                second.pts = rustmpeg_util::AV_NOPTS_VALUE;
            }
            out.push(second);
            self.second = Some(frame.clone());
        } else {
            self.second = Some(frame.clone());
        }
        let tff = i32::from(frame.flags & frame_flag::TOP_FIELD_FIRST != 0);
        extract_field(&mut frame, self.nb_planes, 1 - tff);
        if frame.pts != rustmpeg_util::AV_NOPTS_VALUE {
            frame.pts = frame.pts.wrapping_mul(2);
        }
        out.push(frame);
        Ok(out)
    }

    /// `flush_frame`: emit the last buffered field. The C also adds the input
    /// status pts to the frame's pts; the push API has no status pts.
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if let Some(mut second) = self.second.take() {
            let tff = i32::from(second.flags & frame_flag::TOP_FIELD_FIRST != 0);
            extract_field(&mut second, self.nb_planes, tff);
            Ok(vec![second])
        } else {
            Ok(Vec::new())
        }
    }
}

// ================================================================== dblur

/// 8-bit members of `vf_dblur.c`'s `pix_fmts` list.
pub const DBLUR_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_dblur.c` - directional blur (IIR approximation).
pub struct DBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub angle: f32,
    pub radius: f32,
    pub planes: i32,
    b0: f32,
    b1: f32,
    q: f32,
    c: f32,
    r3: f32,
    depth: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    buffer: Vec<f32>,
    nb_planes: usize,
    w: i32,
    h: i32,
    configured: bool,
}

/// `filter_horizontally` (the C name; the recursion is vertical).
#[allow(clippy::too_many_arguments)]
fn filter_horizontally(
    buf: &mut [f32],
    width: usize,
    height: usize,
    b0: f32,
    b1: f32,
    q: f32,
    c: f32,
    r3: f32,
) {
    if r3 > 0.0 {
        for y in 1..height {
            let mut g = q * buf[y * width] + c * buf[y * width];
            for x in 0..width {
                let i = y * width + x;
                buf[i] = b0 * buf[i] + b1 * buf[(y - 1) * width + x] + g;
                g = q * buf[i] + c * buf[(y - 1) * width + x];
            }
        }
        for y in (0..height.saturating_sub(1)).rev() {
            let mut g = q * buf[y * width + width - 1] + c * buf[y * width + width - 1];
            for x in (0..width).rev() {
                let i = y * width + x;
                buf[i] = b0 * buf[i] + b1 * buf[(y + 1) * width + x] + g;
                g = q * buf[i] + c * buf[(y + 1) * width + x];
            }
        }
    } else {
        for y in 1..height {
            let mut g = q * buf[y * width + width - 1] + c * buf[y * width + width - 1];
            for x in (0..width).rev() {
                let i = y * width + x;
                buf[i] = b0 * buf[i] + b1 * buf[(y - 1) * width + x] + g;
                g = q * buf[i] + c * buf[(y - 1) * width + x];
            }
        }
        for y in (0..height.saturating_sub(1)).rev() {
            let mut g = q * buf[y * width] + c * buf[y * width];
            for x in 0..width {
                let i = y * width + x;
                buf[i] = b0 * buf[i] + b1 * buf[(y + 1) * width + x] + g;
                g = q * buf[i] + c * buf[(y + 1) * width + x];
            }
        }
    }
}

impl DBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            angle: 45.0,
            radius: 5.0,
            planes: 0xF,
            b0: 0.0,
            b1: 0.0,
            q: 0.0,
            c: 0.0,
            r3: 0.0,
            depth: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            buffer: Vec::new(),
            nb_planes: 0,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["angle", "radius", "planes"], |k, v| {
            match k {
                "angle" => s.angle = parse_float_opt(v, 0.0, 360.0)?,
                "radius" => s.radius = parse_float_opt(v, 0.0, 8192.0)?,
                "planes" => s.planes = parse_int_opt(v, 0.0, 0xF as f64)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, DBLUR_FORMATS8) {
            return Err(EINVAL);
        }
        self.depth = desc.comp[0].depth;
        // Only the 8-bit template instantiation is ported.
        if self.depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.w = in_link.w;
        self.h = in_link.h;
        self.planewidth[1] = ceil_rshift(in_link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = in_link.w;
        self.planewidth[3] = in_link.w;
        self.planeheight[1] = ceil_rshift(in_link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = in_link.h;
        self.planeheight[3] = in_link.h;
        self.nb_planes = av_pix_fmt_count_planes(in_link.format).map_err(|_| EINVAL)? as usize;
        self.buffer = vec![0f32; (in_link.w as usize).max(1) * (in_link.h as usize).max(1)];
        self.configured = true;
        Ok(())
    }

    /// `set_params`.
    fn set_params(&mut self) {
        let angle = f64::from(self.angle) * std::f64::consts::PI / 180.0;
        let angle = angle as f32;
        let r = self.radius;
        let mu = angle.cos();
        let nu = angle.sin();
        let r1 = (mu * r) * (mu * r);
        let r2 = (nu * r) * (nu * r);
        self.r3 = mu * nu * r * r;
        let w1 = (0.25f32 + r1).sqrt();
        let w2 = (0.25f32 + r2).sqrt();
        let a0 = (w1 + 0.5f32) * (w2 + 0.5f32) - self.r3.abs();
        let a1 = 0.5f32 + w2 - a0;
        let a2 = 0.5f32 + w1 - a0;
        let a3 = a0 - w1 - w2;
        self.b0 = 1.0f32 / a0;
        self.b1 = -a2 / a0;
        self.q = -a1 / a0;
        self.c = -a3 / a0;
    }
}

impl FilterInstance for DBlurFilter {
    fn name(&self) -> &str {
        "dblur"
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

    /// `filter_frame`.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.set_params();
        let mut out = alloc_video_frame(frame.format, self.w, self.h)?;
        av_frame_copy_props(&mut out, &frame);
        for plane in 0..self.nb_planes {
            let width = self.planewidth[plane].max(0) as usize;
            let height = self.planeheight[plane].max(0) as usize;
            let sls = frame.linesize[plane].max(0) as usize;
            let dls = out.linesize[plane].max(0) as usize;
            if self.planes & (1 << plane) == 0 {
                let src = frame.plane(plane);
                let dst = out.plane_mut(plane);
                copy_plane(dst, dls, src, sls, width, height);
                continue;
            }
            // Load the plane into the float buffer.
            {
                let src = frame.plane(plane);
                for y in 0..height {
                    let so = y * sls;
                    if so + width > src.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for x in 0..width {
                        self.buffer[y * width + x] = f32::from(src[so + x]);
                    }
                }
            }
            filter_horizontally(
                &mut self.buffer,
                width,
                height,
                self.b0,
                self.b1,
                self.q,
                self.c,
                self.r3,
            );
            // Store it back, clipped.
            let dst = out.plane_mut(plane);
            for y in 0..height {
                let do_ = y * dls;
                if do_ + width > dst.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                for x in 0..width {
                    dst[do_ + x] = av_clip_uint8_lrintf(self.buffer[y * width + x]);
                }
            }
        }
        Ok(out)
    }
}

impl StreamFilter for DBlurFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =================================================================== tile

/// `vf_tile.c` - tile several successive frames together.
pub struct TileFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `layout` width (tiles per row).
    pub w: u32,
    /// `layout` height (rows).
    pub h: u32,
    /// `nb_frames` (0 means `w * h` after [`TileFilter::init`]).
    pub nb_frames: u32,
    pub margin: u32,
    pub padding: u32,
    pub overlap: u32,
    pub init_padding: u32,
    /// `color` as RGBA.
    pub rgba_color: [u8; 4],
    /// Link color range (`AVCOL_RANGE_*`) used by `ff_draw_init2`. This
    /// crate's [`Link`] does not model it; defaults to unspecified.
    pub color_range: i32,
    /// Link colorspace (`AVCOL_SPC_*`), same note.
    pub colorspace: i32,
    current: u32,
    draw: Option<DrawContext>,
    blank: DrawColor,
    out_ref: Option<AVFrame>,
    prev_out_ref: Option<AVFrame>,
    in_w: i32,
    in_h: i32,
    out_w: i32,
    out_h: i32,
    format: i32,
    configured: bool,
}

impl TileFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w: 6,
            h: 5,
            nb_frames: 0,
            margin: 0,
            padding: 0,
            overlap: 0,
            init_padding: 0,
            rgba_color: [0, 0, 0, 255],
            color_range: AVCOL_RANGE_UNSPECIFIED,
            colorspace: AVCOL_SPC_UNSPECIFIED,
            current: 0,
            draw: None,
            blank: DrawColor { comp: [[0; 8]; 4] },
            out_ref: None,
            prev_out_ref: None,
            in_w: 0,
            in_h: 0,
            out_w: 0,
            out_h: 0,
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "layout",
                "nb_frames",
                "margin",
                "padding",
                "color",
                "overlap",
                "init_padding",
            ],
            |k, v| {
                match k {
                    "layout" => {
                        let (w, h) = parse_video_size(v)?;
                        s.w = w as u32;
                        s.h = h as u32;
                    }
                    "nb_frames" => s.nb_frames = parse_int_opt(v, 0.0, i32::MAX as f64)? as u32,
                    "margin" => s.margin = parse_int_opt(v, 0.0, 1024.0)? as u32,
                    "padding" => s.padding = parse_int_opt(v, 0.0, 1024.0)? as u32,
                    "color" => s.rgba_color = parse_color_opt(v)?,
                    "overlap" => s.overlap = parse_int_opt(v, 0.0, i32::MAX as f64)? as u32,
                    "init_padding" => {
                        s.init_padding = parse_int_opt(v, 0.0, i32::MAX as f64)? as u32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        s.init()?;
        Ok(s)
    }

    /// `init`.
    pub fn init(&mut self) -> Result<(), i32> {
        if self.h != 0 && self.w > u32::MAX / self.h {
            return Err(EINVAL);
        }
        if self.padding != 0 {
            let room = u32::MAX.wrapping_sub(2u32.wrapping_mul(self.margin));
            if self.w.wrapping_sub(1) > room / self.padding
                || self.h.wrapping_sub(1) > room / self.padding
            {
                return Err(EINVAL);
            }
        }
        if self.nb_frames == 0 {
            self.nb_frames = self.w.wrapping_mul(self.h);
        } else if self.nb_frames > self.w.wrapping_mul(self.h) {
            return Err(EINVAL);
        }
        if self.overlap >= self.nb_frames {
            self.overlap = self.nb_frames.wrapping_sub(1);
        }
        if self.init_padding >= self.nb_frames {
            // The C logs a warning and leaves `current` at 0.
        } else {
            self.current = self.init_padding;
        }
        Ok(())
    }

    /// `config_props`.
    pub fn configure_output(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Err(EINVAL);
        }
        self.in_w = in_link.w;
        self.in_h = in_link.h;
        self.format = in_link.format;
        let total_margin_w = self
            .w
            .wrapping_sub(1)
            .wrapping_mul(self.padding)
            .wrapping_add(2u32.wrapping_mul(self.margin));
        let total_margin_h = self
            .h
            .wrapping_sub(1)
            .wrapping_mul(self.padding)
            .wrapping_add(2u32.wrapping_mul(self.margin));
        if (in_link.w as u32) > (i32::MAX as u32).wrapping_sub(total_margin_w) / self.w.max(1) {
            return Err(EINVAL);
        }
        if (in_link.h as u32) > (i32::MAX as u32).wrapping_sub(total_margin_h) / self.h.max(1) {
            return Err(EINVAL);
        }
        self.out_w = (self
            .w
            .wrapping_mul(in_link.w as u32)
            .wrapping_add(total_margin_w)) as i32;
        self.out_h = (self
            .h
            .wrapping_mul(in_link.h as u32)
            .wrapping_add(total_margin_h)) as i32;
        let draw = DrawContext::init(in_link.format, self.colorspace, self.color_range)?;
        self.blank = draw.color(self.rgba_color);
        self.draw = Some(draw);
        self.configured = true;
        Ok(())
    }

    /// Number of frames accumulated into the current tile (the C
    /// `tile->current`).
    pub fn current(&self) -> u32 {
        self.current
    }

    /// `get_tile_pos`.
    fn tile_pos(&self, current: u32) -> (i32, i32) {
        let tx = current % self.w;
        let ty = current / self.w;
        (
            (self.margin + (self.in_w as u32 + self.padding) * tx) as i32,
            (self.margin + (self.in_h as u32 + self.padding) * ty) as i32,
        )
    }

    /// `end_last_frame`.
    fn end_last_frame(&mut self) -> Result<AVFrame, i32> {
        while self.current < self.nb_frames {
            let (x0, y0) = self.tile_pos(self.current);
            {
                let draw = self.draw.as_ref().ok_or(EINVAL)?;
                let dst = self.out_ref.as_mut().ok_or(EINVAL)?;
                draw.fill_rectangle(&self.blank, dst, x0, y0, self.in_w, self.in_h);
            }
            self.current += 1;
        }
        self.current = self.overlap;
        if self.current != 0 {
            self.prev_out_ref = self.out_ref.clone();
        }
        self.out_ref.take().ok_or(EINVAL)
    }

    /// `filter_frame`.
    pub fn push_tile(&mut self, picref: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        if self.out_ref.is_none() {
            let mut f = alloc_video_frame(self.format, self.out_w, self.out_h)?;
            av_frame_copy_props(&mut f, &picref);
            f.width = self.out_w;
            f.height = self.out_h;
            if self.margin != 0 || self.padding != 0 || self.init_padding != 0 {
                let draw = self.draw.as_ref().ok_or(EINVAL)?;
                draw.fill_rectangle(&self.blank, &mut f, 0, 0, self.out_w, self.out_h);
            }
            self.init_padding = 0;
            self.out_ref = Some(f);
        }
        if self.prev_out_ref.is_some() {
            let prev = self.prev_out_ref.take().ok_or(EINVAL)?;
            for i in (self.nb_frames - self.overlap)..self.nb_frames {
                let (x1, y1) = self.tile_pos(i);
                let (x0, y0) = self.tile_pos(i - (self.nb_frames - self.overlap));
                let draw = self.draw.as_ref().ok_or(EINVAL)?;
                let dst = self.out_ref.as_mut().ok_or(EINVAL)?;
                draw.copy_rectangle2(dst, &prev, x0, y0, x1, y1, self.in_w, self.in_h);
            }
            self.prev_out_ref = Some(prev);
        }
        let (x0, y0) = self.tile_pos(self.current);
        {
            let draw = self.draw.as_ref().ok_or(EINVAL)?;
            let dst = self.out_ref.as_mut().ok_or(EINVAL)?;
            draw.copy_rectangle2(dst, &picref, x0, y0, 0, 0, self.in_w, self.in_h);
        }
        self.current += 1;
        if self.current == self.nb_frames {
            out.push(self.end_last_frame()?);
        }
        Ok(out)
    }
}

impl FilterInstance for TileFilter {
    fn name(&self) -> &str {
        "tile"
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

    /// A tile frame only emerges every `nb_frames` inputs; the one-frame
    /// push API cannot express "no output yet" and returns `EAGAIN`.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut out = self.push_tile(frame)?;
        if out.is_empty() {
            return Err(EAGAIN);
        }
        Ok(out.remove(0))
    }
}

impl StreamFilter for TileFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.push_tile(frame)
    }

    /// `request_frame` at EOF: finish a partial tile.
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.current != 0 && self.out_ref.is_some() {
            Ok(vec![self.end_last_frame()?])
        } else {
            Ok(Vec::new())
        }
    }
}

// ================================================================ lumakey

/// 8-bit members of `vf_lumakey.c`'s `pixel_fmts` list.
pub const LUMAKEY_FORMATS8: &[&str] = &["yuva444p", "yuva422p", "yuva420p"];

/// `vf_lumakey.c` - turn a certain luma range into transparency.
pub struct LumakeyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub threshold: f64,
    pub tolerance: f64,
    pub softness: f64,
    white: i32,
    black: i32,
    so: i32,
    configured: bool,
}

impl LumakeyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            threshold: 0.0,
            tolerance: 0.01,
            softness: 0.0,
            white: 0,
            black: 0,
            so: 0,
            configured: false,
        });
        walk_opts(args, &["threshold", "tolerance", "softness"], |k, v| {
            match k {
                "threshold" => s.threshold = parse_double_opt(v, 0.0, 1.0)?,
                "tolerance" => s.tolerance = parse_double_opt(v, 0.0, 1.0)?,
                "softness" => s.softness = parse_double_opt(v, 0.0, 1.0)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input`.
    pub fn configure_input(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(in_link.format).ok_or(EINVAL)?;
        if !named_in(&desc, LUMAKEY_FORMATS8) {
            return Err(EINVAL);
        }
        let depth = desc.comp[0].depth;
        // Only the 8-bit path is ported.
        if depth != 8 {
            return Err(EINVAL);
        }
        self.white = av_clip_uint8(cvt_f64_i32((self.threshold + self.tolerance) * 255.0)) as i32;
        self.black = av_clip_uint8(cvt_f64_i32((self.threshold - self.tolerance) * 255.0)) as i32;
        self.so = cvt_f64_i32(self.softness * 255.0);
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for LumakeyFilter {
    fn name(&self) -> &str {
        "lumakey"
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

    /// `do_lumakey_slice8` (single slice).
    fn filter_frame(&mut self, _link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let w = frame.width.max(0) as usize;
        let h = frame.height.max(0) as usize;
        if w == 0 || h == 0 {
            return Ok(frame);
        }
        let lls = frame.linesize[0].max(0) as usize;
        let als = frame.linesize[3].max(0) as usize;
        let so = self.so;
        let wh = self.white;
        let bl = self.black;
        for y in 0..h {
            let luma: Vec<u8> = {
                let p = frame.plane(0);
                let off = y * lls;
                p.get(off..off + w).unwrap_or(&[]).to_vec()
            };
            if luma.len() < w {
                break;
            }
            let alpha = frame.plane_mut(3);
            let aoff = y * als;
            if aoff + w > alpha.len() {
                break;
            }
            for x in 0..w {
                let l = i32::from(luma[x]);
                if l >= bl && l <= wh {
                    alpha[aoff + x] = 0;
                } else if l > bl - so && l < wh + so {
                    if l < bl {
                        alpha[aoff + x] = (255 - (l - bl + so) * 255 / so) as u8;
                    } else {
                        alpha[aoff + x] = ((l - wh) * 255 / so) as u8;
                    }
                }
            }
        }
        Ok(frame)
    }
}

impl StreamFilter for LumakeyFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }

    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}
