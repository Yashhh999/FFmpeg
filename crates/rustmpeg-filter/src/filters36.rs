//! Filter batch 36: pixdesctest, showinfo, signalstats, readeia608 and
//! dctdnoiz (wave-92).
//!
//! Clean-room ports of `libavfilter/vf_pixdesctest.c`,
//! `libavfilter/vf_showinfo.c`, `libavfilter/vf_signalstats.c`,
//! `libavfilter/vf_readeia608.c` and `libavfilter/vf_dctdnoiz.c` against
//! FFmpeg `release/9.1`. `pixdesctest` is a port of `av_read_image_line2`/
//! `av_write_image_line2` (`libavutil/pixdesc.c`) for the 8-bit path.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING (no libavfilter entry is IN_PROGRESS), and the system ffmpeg 9.1
//! on PATH exposes all five filters (`pixdesctest`, `showinfo`,
//! `signalstats`, `readeia608`, `dctdnoiz`). All are deterministic,
//! single-input filters with 8-bit paths. None is already implemented in
//! this crate.
//!
//! Rejected candidates from the PENDING pool: the documented rejects
//! (`vf_waveform.c`, `vf_vmafmotion.c`, `vf_signature.c`, `vf_deshake.c`,
//! `vf_find_rect.c`, `vf_tonemap.c`, `vf_ciescope.c`, `vf_datascope.c`,
//! `vf_grayworld.c`, `vf_exposure.c`, `vf_hsvkey.c`, `vf_hqx.c`, `vf_sab.c`,
//! `vf_pp.c`, `vf_palettegen.c`, `vf_paletteuse.c`, `vf_luk.c`, `vf_xfade.c`,
//! `vf_v360.c`, `vf_vaguedenoiser.c`, `vf_stack.c`, `vf_mergeplanes.c`,
//! `vf_framepack.c`, `vf_vif.c`, `vf_xpsnr.c`, `vf_psnr.c`, `vf_corr.c`,
//! `vf_identity.c`, `vf_uspp.c`, `vf_fspp.c`, `vf_pullup.c`,
//! `vf_fieldmatch.c`, `vf_idet.c`, `vf_mestimate.c`, `vf_multiply.c`);
//! multi-input filters (`vf_remap.c`, `vf_colormap.c`, `vf_alphamerge.c`,
//! `vf_displace.c`, `vf_convolve.c`, ...); external-library / GPU filters;
//! and filters whose 8-bit path needs large auxiliary subsystems
//! (`vf_bwdif.c` needs the yadif state machine plus bwdifdsp,
//! `vf_removelogo.c` needs the image loader + swscale, `vf_bm3d.c`/
//! `vf_fftdnoiz.c`/`vf_fftfilt.c` need the FFT, `vf_lut3d.c` is a huge
//! multi-format parser, `vf_latticepal.c` is float-heavy).
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `pixdesctest`: no options.
//! * `showinfo`:
//!   - `checksum` (bool, default 1, range 0..1).
//!   - `udu_sei_as_ascii` (bool, default 0, range 0..1).
//!   - Positional: `checksum udu_sei_as_ascii`.
//! * `signalstats`:
//!   - `stat` (flags, default 0, range 0..INT_MAX, unit `filters`):
//!     `tout`=1, `vrep`=2, `brng`=4.
//!   - `out` (int, default -1, range -1..2, unit `out`): `tout`=0,
//!     `vrep`=1, `brng`=2.
//!   - `c`/`color` (color, default "yellow").
//!   - Positional (unique offsets only): `stat out` (`c`/`color` share an
//!     offset and are therefore not shorthand-eligible).
//! * `readeia608`:
//!   - `scan_min` (int, default 0, range 0..INT_MAX).
//!   - `scan_max` (int, default 29, range 0..INT_MAX).
//!   - `spw` (float, default 0.27, range 0.1..0.7).
//!   - `chp` (bool, default 0, range 0..1).
//!   - `lp` (bool, default 1, range 0..1).
//!   - Positional: `scan_min scan_max spw chp lp`.
//! * `dctdnoiz`:
//!   - `sigma`/`s` (float, default 0, range 0..999).
//!   - `overlap` (int, default -1, range -1..15).
//!   - `expr`/`e` (string, default NULL).
//!   - `n` (int, default 3, range 3..4).
//!   - Positional (unique offsets only): `overlap n`.
//!
//! # Pixel formats
//!
//! * `pixdesctest`: no format list (any video format). The 8-bit, non-BE,
//!   shift-0 formats are ported; PAL8 also copies the 256-entry palette.
//! * `showinfo`: no format list (any video format); 8-bit sample statistics
//!   plus the generic checksum path.
//! * `signalstats`: the 8-bit members of its list: `yuv444p yuv422p
//!   yuv420p yuv411p yuv440p yuvj422p yuvj444p yuvj420p yuvj411p yuvj440p`.
//! * `readeia608`: the 8-bit members of its list: `gray8 yuv410p yuv411p
//!   yuv420p yuv422p yuv440p yuv444p yuvj420p yuvj422p yuvj440p yuvj444p
//!   yuvj411p yuva420p yuva422p yuva444p` (it reads `data[0]` only).
//! * `dctdnoiz`: `rgb24 bgr24 gbrp` (its whole upstream list is 8-bit).
//!
//! # Port notes / limits
//!
//! * Only 8-bit paths are implemented. Skipped template instantiations:
//!   `pixdesctest`'s 16/32-bit `av_read/write_image_line2` branches,
//!   `showinfo`'s 16-bit sample statistics, `signalstats`' 9..16-bit
//!   variants (`filter16_*`, `compute_sat_hue_metrics16`), `readeia608`'s
//!   9..16-bit `read_word` path (including its 16-bit pixel formats) and
//!   `dctdnoiz`'s 9..16/float input formats. Formats whose component depth
//!   is not 8 are rejected at configure time.
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): `signalstats`' `ff_filter_execute`, `readeia608`'s
//!   line scan, `dctdnoiz`'s per-plane slices and `pixdesctest`'s row loops
//!   all run sequentially in the same order as the C single-threaded run.
//!   `dctdnoiz` therefore allocates one expression instance and one slice
//!   buffer, exactly like `nb_threads == 1`.
//! * Metadata-only filters (`showinfo`, `signalstats`, `readeia608`)
//!   forward the input frame (apart from metadata / burned highlight
//!   pixels) and expose the exact log text through `report()` /
//!   `metadata()`. `showinfo`'s side-data dumpers (film grain, DOVI, HDR
//!   vivid, detection bboxes, ...) are not reproduced: the attached
//!   oracle fixtures carry no frame side data, and the generic per-frame
//!   pixel/checksum/color section is complete.
//! * `showinfo`'s `%g`-style numbers use a literal `printf` emulation
//!   (`fmt_g`); `link->frame_rate` is not part of [`Link`], so the config
//!   lines are produced by [`ShowInfoFilter::config_lines`] which takes
//!   both time bases / frame rates explicitly.
//! * `signalstats` only parses the YUV formats above; the saturation/hue
//!   metrics are computed with `hypotf`/`atan2f`/`floorf`/`fmodf` in single
//!   precision exactly like the C. Its metadata keys are stored on the
//!   output frame and returned in insertion order by
//!   [`SignalStatsFilter::metadata`].
//! * `readeia608` stores its `lavfi.readeia608.N.cc` / `.line` keys on the
//!   frame; [`ReadEia608Filter::metadata`] returns them. The C's
//!   `process_command` runtime updates are not modelled (options apply at
//!   configure time).
//! * `dctdnoiz` uses the exact float DCT factorisation and operation order
//!   of the C, so results are bit-identical on IEEE-754 single precision.
//!   The expression option uses this crate's `av_expr_parse`/`av_expr_eval`
//!   with `c` bound as upstream. The non-writable-input path (padding copy)
//!   is not exercised because frames handed to a filter in this harness are
//!   always owned; the direct path is the one implemented.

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
    clippy::semicolon_if_nothing_returned,
    clippy::while_let_on_iterator,
    clippy::mut_range_bound,
    clippy::redundant_clone,
    clippy::only_used_in_recursion,
    clippy::approx_constant,
    clippy::format_push_string,
    clippy::unnecessary_unwrap,
    clippy::uninlined_format_args,
    clippy::if_not_else,
    clippy::trivially_copy_pass_by_ref
)]

use crate::filters2::parse_color;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_adler32_update, av_clip_uint8, av_dict_set, av_dict_set_int, av_expr_eval, av_expr_parse,
    av_frame_clone, av_frame_copy_props, av_image_fill_linesizes, av_image_get_linesize,
    av_pix_fmt_desc_get, AVBuffer, AVExpr, AVFrame, AVRational, PixDesc, AVERROR_INVALIDDATA,
    AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;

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
    if !t.is_empty()
        && t.chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == '+')
    {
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
    for c in 0..d.nb_components.max(0) as usize {
        if d.comp[c].depth != 8 || d.comp[c].shift != 0 {
            return Err(EINVAL);
        }
    }
    if !is_8bit(d) {
        return Err(EINVAL);
    }
    Ok(())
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

/// C `printf("%g", v)` with the default precision 6.
fn fmt_g(v: f64) -> String {
    fmt_g_prec(v, 6)
}

/// C `printf("%.*g", prec, v)`.
fn fmt_g_prec(v: f64, prec: usize) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let p = if prec == 0 { 1 } else { prec };
    // Round to p significant digits first, then choose the style from the
    // rounded exponent (C's %g does the same).
    let sci = format!("{:.*e}", p - 1, v);
    let (mant, exp) = sci.split_once('e').expect("LowerExp");
    let exp: i32 = exp.parse().expect("exponent");
    if exp < -4 || exp >= p as i32 {
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.abs())
    } else {
        let decimals = (p as i32 - 1 - exp).max(0) as usize;
        let s = format!("{:.*}", decimals, v);
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }
}

/// `av_ts2str()` (`libavutil/timestamp.h`).
fn av_ts2str(ts: i64) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        format!("{ts}")
    }
}

/// `av_ts2timestr()`.
fn av_ts2timestr(ts: i64, tb: &AVRational) -> String {
    if ts == AV_NOPTS_VALUE {
        "NOPTS".to_string()
    } else {
        fmt_g(ts as f64 * f64::from(tb.num) / f64::from(tb.den))
    }
}

/// `av_get_picture_type_char()`.
fn picture_type_char(t: i32) -> char {
    match t {
        1 => 'I',
        2 => 'P',
        3 => 'B',
        4 => 'S',
        5 => 'S',
        6 => 'S',
        7 => 'B',
        _ => '?',
    }
}

/// `av_chroma_location_name()`.
fn chroma_location_name(loc: i32) -> &'static str {
    match loc {
        0 => "unspecified",
        1 => "left",
        2 => "center",
        3 => "topleft",
        4 => "top",
        5 => "bottomleft",
        6 => "bottom",
        7 => "reserved",
        _ => "unknown",
    }
}

/// `av_color_range_name()`.
fn color_range_name(v: i32) -> Option<&'static str> {
    match v {
        0 => Some("unknown"),
        1 => Some("tv"),
        2 => Some("pc"),
        _ => None,
    }
}

/// `av_color_space_name()`.
fn color_space_name(v: i32) -> Option<&'static str> {
    match v {
        0 => Some("gbr"),
        1 => Some("bt709"),
        2 => Some("unknown"),
        3 => Some("reserved"),
        4 => Some("fcc"),
        5 => Some("bt470bg"),
        6 => Some("smpte170m"),
        7 => Some("smpte240m"),
        8 => Some("ycgco"),
        9 => Some("bt2020nc"),
        10 => Some("bt2020c"),
        11 => Some("smpte2085"),
        12 => Some("chroma-derived-nc"),
        13 => Some("chroma-derived-c"),
        14 => Some("ictcp"),
        _ => None,
    }
}

/// `av_color_primaries_name()`.
fn color_primaries_name(v: i32) -> Option<&'static str> {
    match v {
        0 => Some("reserved"),
        1 => Some("bt709"),
        2 => Some("unknown"),
        3 => Some("reserved"),
        4 => Some("bt470m"),
        5 => Some("bt470bg"),
        6 => Some("smpte170m"),
        7 => Some("smpte240m"),
        8 => Some("film"),
        9 => Some("bt2020"),
        10 => Some("smpte428"),
        11 => Some("smpte431"),
        12 => Some("smpte432"),
        13 => Some("ebu3213"),
        22 => Some("jedec-p22"),
        _ => None,
    }
}

/// `av_color_transfer_name()`.
fn color_transfer_name(v: i32) -> Option<&'static str> {
    match v {
        0 => Some("reserved"),
        1 => Some("bt709"),
        2 => Some("unknown"),
        3 => Some("reserved"),
        4 => Some("gamma22"),
        5 => Some("gamma28"),
        6 => Some("smpte170m"),
        7 => Some("smpte240m"),
        8 => Some("linear"),
        9 => Some("log100"),
        10 => Some("log316"),
        11 => Some("iec61966-2-4"),
        12 => Some("bt1361e"),
        13 => Some("iec61966-2-1"),
        14 => Some("bt2020-10"),
        15 => Some("bt2020-12"),
        16 => Some("smpte2084"),
        17 => Some("smpte428"),
        18 => Some("arib-std-b67"),
        _ => None,
    }
}

/// `av_alpha_mode_name()`.
fn alpha_mode_name(v: i32) -> Option<&'static str> {
    match v {
        0 => Some("unspecified"),
        1 => Some("premultiplied"),
        2 => Some("straight"),
        _ => None,
    }
}

// ============================================================== pixdesctest

/// `vf_pixdesctest.c`: exercise `av_read/write_image_line` on every
/// component of the negotiated pixel format.
pub struct PixdescTestFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    configured: bool,
}

impl PixdescTestFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            configured: false,
        });
        walk_opts(args, &[], |_k, _v| Err(EINVAL))?;
        s.configured = false;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }

    /// `av_read_image_line2()` for one component of an 8-bit format
    /// (`dst_element_size == 4`, `read_pal_component == 0`).
    fn read_image_line(
        line: &mut [u32],
        data: &AVFrame,
        desc: &PixDesc,
        y: usize,
        c: usize,
        w: usize,
    ) {
        let comp = desc.comp[c];
        let plane = comp.plane as usize;
        let src = data.plane(plane);
        let linesize = data.linesize[plane].max(0) as usize;
        let step = comp.step as usize;
        let offset = comp.offset as usize;
        let base = y * linesize;
        for x in 0..w {
            line[x] = u32::from(src[base + x * step + offset]);
        }
    }

    /// `av_write_image_line2()` for one component of an 8-bit format
    /// (`src_element_size == 4`); the destination was zeroed beforehand.
    fn write_image_line(
        line: &[u32],
        data: &mut AVFrame,
        desc: &PixDesc,
        y: usize,
        c: usize,
        w: usize,
    ) {
        let comp = desc.comp[c];
        let plane = comp.plane as usize;
        let linesize = data.linesize[plane].max(0) as usize;
        let step = comp.step as usize;
        let offset = comp.offset as usize;
        let base = y * linesize;
        let dst = &mut data.plane_mut(plane);
        for x in 0..w {
            dst[base + x * step + offset] |= line[x] as u8;
        }
    }
}

impl FilterInstance for PixdescTestFilter {
    fn name(&self) -> &str {
        "pixdesctest"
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
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        check_depth8(&desc)?;
        let (w, h) = (frame.width.max(0) as usize, frame.height.max(0) as usize);
        let cw = ceil_rshift(frame.width, desc.log2_chroma_w).max(0) as usize;
        let ch = ceil_rshift(frame.height, desc.log2_chroma_h).max(0) as usize;
        let linesizes =
            av_image_fill_linesizes(frame.format, frame.width).map_err(|_| AVERROR_INVALIDDATA)?;
        let nplanes = plane_count(&desc).max(1);

        let mut out = AVFrame::new();
        out.width = frame.width;
        out.height = frame.height;
        out.format = frame.format;
        for i in 0..nplanes.min(8) {
            let h1 = if i == 1 || i == 2 { ch } else { h };
            let linesize = linesizes[i].max(0) as usize;
            out.linesize[i] = linesize as i32;
            out.buf[i] = Some(AVBuffer::from_bytes(&vec![0u8; linesize * h1]));
        }
        // copy palette
        if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0 {
            let pal = frame.plane(1);
            if pal.len() < 1024 {
                return Err(AVERROR_INVALIDDATA);
            }
            out.linesize[1] = 0;
            out.buf[1] = Some(AVBuffer::from_bytes(&pal[..1024]));
        }

        let mut line = vec![0u32; w.max(cw)];
        for c in 0..4 {
            if desc.comp[c].depth == 0 {
                continue;
            }
            let w1 = if c == 1 || c == 2 { cw } else { w };
            let h1 = if c == 1 || c == 2 { ch } else { h };
            for i in 0..h1 {
                Self::read_image_line(&mut line, &frame, &desc, i, c, w1);
                Self::write_image_line(&line, &mut out, &desc, i, c, w1);
            }
        }
        let _ = av_frame_copy_props(&mut out, &frame);
        Ok(out)
    }
}

// ================================================================= showinfo

/// `vf_showinfo.c`: print textual per-frame information.
pub struct ShowInfoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `checksum` (default 1).
    pub checksum: bool,
    /// `udu_sei_as_ascii` (default 0).
    pub udu_sei_as_ascii: bool,
    /// `AVFilterLink.frame_count_out` seen so far.
    pub frame_count_out: i64,
    report: Vec<String>,
    configured: bool,
}

impl ShowInfoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            checksum: true,
            udu_sei_as_ascii: false,
            frame_count_out: 0,
            report: Vec::new(),
            configured: false,
        });
        walk_opts(args, &["checksum", "udu_sei_as_ascii"], |k, v| {
            match k {
                "checksum" => s.checksum = parse_bool_opt(v)?,
                "udu_sei_as_ascii" => s.udu_sei_as_ascii = parse_bool_opt(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        if av_pix_fmt_desc_get(link.format).is_none() || link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }

    /// The exact lines `config_props` logs (`is_out` selects in/out).
    pub fn config_lines(
        in_tb: AVRational,
        in_fr: AVRational,
        out_tb: AVRational,
        out_fr: AVRational,
    ) -> Vec<String> {
        vec![
            format!(
                "config in time_base: {}/{}, frame_rate: {}/{}",
                in_tb.num, in_tb.den, in_fr.num, in_fr.den
            ),
            format!(
                "config out time_base: {}/{}, frame_rate: {}/{}",
                out_tb.num, out_tb.den, out_fr.num, out_fr.den
            ),
        ]
    }

    /// Lines logged by the last `filter_frame()` call (without the ffmpeg
    /// log prefix).
    pub fn report(&self) -> &[String] {
        &self.report
    }

    /// `update_sample_stats()` for the 8-bit path.
    fn update_sample_stats(src: &[u8], sum: &mut i64, sum2: &mut i64) {
        for &v in src {
            *sum += i64::from(v);
            *sum2 += i64::from(v) * i64::from(v);
        }
    }

    fn dump_color_property(frame: &AVFrame) -> String {
        let mut s = String::new();
        let range = color_range_name(frame.color_range);
        if range.is_none() || frame.color_range == 0 {
            s.push_str("color_range:unknown");
        } else {
            s.push_str(&format!("color_range:{}", range.unwrap()));
        }
        let space = color_space_name(frame.colorspace);
        if space.is_none() || frame.colorspace == 2 {
            s.push_str(" color_space:unknown");
        } else {
            s.push_str(&format!(" color_space:{}", space.unwrap()));
        }
        let prim = color_primaries_name(frame.color_primaries);
        if prim.is_none() || frame.color_primaries == 2 {
            s.push_str(" color_primaries:unknown");
        } else {
            s.push_str(&format!(" color_primaries:{}", prim.unwrap()));
        }
        let trc = color_transfer_name(frame.color_trc);
        if trc.is_none() || frame.color_trc == 2 {
            s.push_str(" color_trc:unknown");
        } else {
            s.push_str(&format!(" color_trc:{}", trc.unwrap()));
        }
        s
    }
}

impl FilterInstance for ShowInfoFilter {
    fn name(&self) -> &str {
        "showinfo"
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
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut plane_checksum = [0u32; 4];
        let mut checksum = 0u32;
        let mut sum = [0i64; 4];
        let mut sum2 = [0i64; 4];
        let mut pixelcount = [0i32; 4];
        let bitdepth = desc.comp[0].depth;
        let vsub = desc.log2_chroma_h;
        let calculate_checksums = self.checksum && (desc.flags & AV_PIX_FMT_FLAG_HWACCEL == 0);

        for plane in 0..4 {
            if !calculate_checksums || !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                break;
            }
            let mut data = frame.plane(plane);
            let h = if plane == 1 || plane == 2 {
                ceil_rshift(frame.height, vsub)
            } else {
                frame.height
            };
            let linesize = av_image_get_linesize(frame.format, frame.width, plane)
                .map_err(|_| AVERROR_INVALIDDATA)?;
            if linesize < 0 {
                return Err(linesize);
            }
            let width = linesize >> i32::from(bitdepth > 8);
            for _ in 0..h {
                if data.len() < linesize as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let row = &data[..linesize as usize];
                plane_checksum[plane] = av_adler32_update(plane_checksum[plane], row);
                checksum = av_adler32_update(checksum, row);
                if bitdepth <= 8 {
                    Self::update_sample_stats(row, &mut sum[plane], &mut sum2[plane]);
                }
                pixelcount[plane] += width;
                data = &data[linesize as usize..];
            }
        }

        let mut line = format!(
            "n:{:>4} pts:{:>7} pts_time:{:<7} duration:{:>7} duration_time:{:<7} fmt:{} cl:{} sar:{}/{} s:{}x{} i:{} iskey:{} type:{} ",
            self.frame_count_out,
            av_ts2str(frame.pts),
            av_ts2timestr(frame.pts, &link.time_base),
            frame.duration,
            av_ts2timestr(frame.duration, &link.time_base),
            desc.name,
            chroma_location_name(frame.chroma_location),
            frame.sample_aspect_ratio.num,
            frame.sample_aspect_ratio.den,
            frame.width,
            frame.height,
            if frame.flags & 4 == 0 { 'P' } else if frame.flags & 8 != 0 { 'T' } else { 'B' },
            i32::from(frame.flags & 1 != 0),
            picture_type_char(frame.pict_type),
        );

        if calculate_checksums {
            line.push_str(&format!(
                "checksum:{:08X} plane_checksum:[{:08X}",
                checksum, plane_checksum[0]
            ));
            for plane in 1..4 {
                if !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                    break;
                }
                line.push_str(&format!(" {:08X}", plane_checksum[plane]));
            }
            line.push_str("] mean:[");
            for plane in 0..4 {
                if !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                    break;
                }
                if plane > 0 {
                    line.push(' ');
                }
                line.push_str(&format!(
                    "{}",
                    (sum[plane] + i64::from(pixelcount[plane]) / 2) / i64::from(pixelcount[plane])
                ));
            }
            line.push_str("] stdev:[");
            for plane in 0..4 {
                if !frame.plane_exists(plane) || frame.linesize[plane] == 0 {
                    break;
                }
                if plane > 0 {
                    line.push(' ');
                }
                let pc = f64::from(pixelcount[plane]);
                let var = (sum2[plane] as f64 - sum[plane] as f64 * sum[plane] as f64 / pc) / pc;
                line.push_str(&format!("{:>3.1}", var.sqrt()));
            }
            line.push(']');
        }
        self.report.push(line);

        self.report.push(Self::dump_color_property(&frame));

        if desc.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            let alpha = alpha_mode_name(frame.alpha_mode);
            if alpha.is_none() || frame.alpha_mode == 0 {
                self.report.push("alpha_mode:unspecified".to_string());
            } else {
                self.report.push(format!("alpha_mode:{}", alpha.unwrap()));
            }
        }

        self.frame_count_out += 1;
        Ok(frame)
    }
}

// =============================================================== signalstats

/// 8-bit members of `vf_signalstats.c`'s `pix_fmts[]`.
pub const SIGNALSTATS_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv440p", "yuvj422p", "yuvj444p", "yuvj420p",
    "yuvj411p", "yuvj440p",
];

const FILTER_NONE: i32 = -1;
const FILTER_TOUT: i32 = 0;
const FILTER_VREP: i32 = 1;
const FILTER_BRNG: i32 = 2;
const FILT_NUMB: i32 = 3;

/// `vf_signalstats.c`: generate statistics from video analysis.
pub struct SignalStatsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `stat` flags (default 0).
    pub stat: i64,
    /// `out` (default -1).
    pub outfilter: i32,
    /// `c`/`color` (default yellow).
    pub rgba_color: [u8; 4],
    /// YUV highlight color derived in `init()`.
    pub yuv_color: [i32; 3],
    hsub: i32,
    vsub: i32,
    depth: i32,
    fs: i32,
    cfs: i32,
    chromaw: i32,
    chromah: i32,
    maxsize: usize,
    histy: [u32; 256],
    histu: [u32; 256],
    histv: [u32; 256],
    histsat: [u32; 256],
    frame_prev: Option<AVFrame>,
    frame_sat: Vec<u8>,
    frame_hue: Vec<i16>,
    metadata: Vec<(String, String)>,
    configured: bool,
}

impl SignalStatsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            stat: 0,
            outfilter: FILTER_NONE,
            rgba_color: [255, 255, 0, 255],
            yuv_color: [0; 3],
            hsub: 0,
            vsub: 0,
            depth: 0,
            fs: 0,
            cfs: 0,
            chromaw: 0,
            chromah: 0,
            maxsize: 0,
            histy: [0; 256],
            histu: [0; 256],
            histv: [0; 256],
            histsat: [0; 256],
            frame_prev: None,
            frame_sat: Vec::new(),
            frame_hue: Vec::new(),
            metadata: Vec::new(),
            configured: false,
        });
        walk_opts(args, &["stat", "out"], |k, v| {
            match k {
                "stat" => {
                    s.stat = parse_flags(
                        v,
                        &[("tout", 1), ("vrep", 2), ("brng", 4)],
                        0.0,
                        i32::MAX as f64,
                    )?
                }
                "out" => {
                    s.outfilter = parse_flags(
                        v,
                        &[("tout", 0), ("vrep", 1), ("brng", 2)],
                        -1.0,
                        (FILT_NUMB - 1) as f64,
                    )? as i32
                }
                "c" | "color" => s.rgba_color = parse_color(v)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init()
        if s.outfilter != FILTER_NONE {
            s.stat |= 1 << s.outfilter;
        }
        let [r, g, b] = [
            i32::from(s.rgba_color[0]),
            i32::from(s.rgba_color[1]),
            i32::from(s.rgba_color[2]),
        ];
        s.yuv_color[0] = ((66 * r + 129 * g + 25 * b + (1 << 7)) >> 8) + 16;
        s.yuv_color[1] = ((-38 * r + -74 * g + 112 * b + (1 << 7)) >> 8) + 128;
        s.yuv_color[2] = ((112 * r + -94 * g + -18 * b + (1 << 7)) >> 8) + 128;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, SIGNALSTATS_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.depth = d.comp[0].depth;
        self.maxsize = 1usize << self.depth;
        self.chromaw = ceil_rshift(link.w, self.hsub);
        self.chromah = ceil_rshift(link.h, self.vsub);
        self.fs = link.w * link.h;
        self.cfs = self.chromaw * self.chromah;
        self.frame_sat = vec![0u8; (link.w * link.h) as usize];
        self.frame_hue = vec![0i16; (link.w * link.h) as usize];
        self.configured = true;
        Ok(())
    }

    /// Metadata keys set by the last `filter_frame()` call, in insertion
    /// order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    fn burn_frame8(&self, f: &mut AVFrame, x: usize, y: usize) {
        let chromax = x >> self.hsub;
        let chromay = y >> self.vsub;
        let ls0 = f.linesize[0].max(0) as usize;
        let ls1 = f.linesize[1].max(0) as usize;
        let ls2 = f.linesize[2].max(0) as usize;
        f.plane_mut(0)[y * ls0 + x] = self.yuv_color[0] as u8;
        f.plane_mut(1)[chromay * ls1 + chromax] = self.yuv_color[1] as u8;
        f.plane_mut(2)[chromay * ls2 + chromax] = self.yuv_color[2] as u8;
    }

    /// `compute_sat_hue_metrics8()`.
    fn compute_sat_hue_metrics8(&mut self, src: &AVFrame) {
        let lsz_u = src.linesize[1].max(0) as usize;
        let lsz_v = src.linesize[2].max(0) as usize;
        let pu = src.plane(1);
        let pv = src.plane(2);
        let cw = self.chromaw as usize;
        let ch = self.chromah as usize;
        for j in 0..ch {
            for i in 0..cw {
                let yuvu = i32::from(pu[j * lsz_u + i]);
                let yuvv = i32::from(pv[j * lsz_v + i]);
                self.frame_sat[j * cw + i] = ((yuvu - 128) as f32).hypot((yuvv - 128) as f32) as u8;
                let hue = (180.0f32 / std::f32::consts::PI)
                    * ((yuvu - 128) as f32).atan2((yuvv - 128) as f32)
                    + 180.0;
                self.frame_hue[j * cw + i] = (hue.floor() % 360.0) as i16;
            }
        }
    }

    /// `filter_tout_outlier()`.
    fn tout_outlier(x: i32, y: i32, z: i32) -> bool {
        ((x - y).abs() + (z - y).abs()) / 2 - (z - x).abs() > 4
    }

    fn filter8_brng(&self, in_frame: &AVFrame, out: Option<&mut AVFrame>) -> i32 {
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        let mut score = 0;
        let mut out = out;
        for y in 0..h {
            let yc = y >> self.vsub;
            let pluma = in_frame.plane(0);
            let pchromau = in_frame.plane(1);
            let pchromav = in_frame.plane(2);
            let lw = in_frame.linesize[0].max(0) as usize;
            let cw = in_frame.linesize[1].max(0) as usize;
            let cv = in_frame.linesize[2].max(0) as usize;
            for x in 0..w {
                let xc = x >> self.hsub;
                let luma = i32::from(pluma[y * lw + x]);
                let chromau = i32::from(pchromau[yc * cw + xc]);
                let chromav = i32::from(pchromav[yc * cv + xc]);
                let filt = !(16..=235).contains(&luma)
                    || !(16..=240).contains(&chromau)
                    || !(16..=240).contains(&chromav);
                score += i32::from(filt);
                if filt {
                    if let Some(o) = out.as_deref_mut() {
                        self.burn_frame8(o, x, y);
                    }
                }
            }
        }
        score
    }

    fn filter8_tout(&self, in_frame: &AVFrame, out: Option<&mut AVFrame>) -> i32 {
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        let p = in_frame.plane(0);
        let lw = in_frame.linesize[0].max(0) as usize;
        let mut score = 0;
        let mut out = out;
        let get = |y: usize, x: usize| i32::from(p[y * lw + x]);
        let filter = |i: i32, j: i32, y: usize, x: usize| -> bool {
            let x = (x as i32 + i) as usize;
            Self::tout_outlier(get(y - j as usize, x), get(y, x), get(y + j as usize, x))
        };
        let filter3 = |j: i32, y: usize, x: usize| -> bool {
            filter(-1, j, y, x) && filter(0, j, y, x) && filter(1, j, y, x)
        };
        for y in 0..h {
            if y == 0 || y + 1 >= h {
                continue;
            }
            for x in 1..w.saturating_sub(1) {
                let filt = if y >= 2 && y + 2 < h {
                    filter3(2, y, x) && filter3(1, y, x)
                } else {
                    filter3(1, y, x)
                };
                score += i32::from(filt);
                if filt {
                    if let Some(o) = out.as_deref_mut() {
                        self.burn_frame8(o, x, y);
                    }
                }
            }
        }
        score
    }

    fn filter8_vrep(&self, in_frame: &AVFrame, out: Option<&mut AVFrame>) -> i32 {
        const VREP_START: usize = 4;
        let w = in_frame.width.max(0) as usize;
        let h = in_frame.height.max(0) as usize;
        let p = in_frame.plane(0);
        let lw = in_frame.linesize[0].max(0) as usize;
        let mut score = 0;
        let mut out = out;
        for y in VREP_START..h {
            let y2lw = (y - VREP_START) * lw;
            let ylw = y * lw;
            let mut totdiff = 0i64;
            for x in 0..w {
                totdiff += (i32::from(p[y2lw + x]) - i32::from(p[ylw + x])).abs() as i64;
            }
            let filt = totdiff < w as i64;
            score += i32::from(filt);
            if filt {
                if let Some(o) = out.as_deref_mut() {
                    for x in 0..w {
                        self.burn_frame8(o, x, y);
                    }
                }
            }
        }
        score * w as i32
    }

    /// Deep copy of the planes of `f` (the `av_frame_clone` +
    /// `ff_inlink_make_frame_writable` pair of the C `out` path).
    fn deep_copy_frame(f: &AVFrame) -> AVFrame {
        let mut o = f.clone();
        for p in 0..8 {
            if o.buf[p].is_some() {
                let data = f.plane(p).to_vec();
                o.buf[p] = Some(AVBuffer::from_bytes(&data));
                o.data_offset[p] = 0;
                o.linesize[p] = f.linesize[p];
            }
        }
        o
    }

    fn set_meta(out: &mut AVFrame, meta: &mut Vec<(String, String)>, key: &str, value: &str) {
        av_dict_set(&mut out.metadata, Some(key), Some(value), 0);
        meta.push((key.to_string(), value.to_string()));
    }

    fn filter_frame_impl(&mut self, link: &Link, in_frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        let desc = av_pix_fmt_desc_get(in_frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&desc, SIGNALSTATS_FORMATS8) {
            return Err(EINVAL);
        }
        self.metadata.clear();

        let mut out: Option<AVFrame> = if self.outfilter != FILTER_NONE {
            Some(Self::deep_copy_frame(&in_frame))
        } else {
            None
        };

        self.compute_sat_hue_metrics8(&in_frame);

        let prev = self
            .frame_prev
            .clone()
            .unwrap_or_else(|| av_frame_clone(&in_frame).unwrap_or_default());

        self.histy = [0; 256];
        self.histu = [0; 256];
        self.histv = [0; 256];
        self.histsat = [0; 256];
        let mut histhue = [0u32; 360];
        let mut toty = 0i64;
        let mut totu = 0i64;
        let mut totv = 0i64;
        let mut totsat = 0i64;
        let mut tothue = 0i64;
        let mut dify = 0i64;
        let mut difu = 0i64;
        let mut difv = 0i64;
        let mut masky = 0u16;
        let mut masku = 0u16;
        let mut maskv = 0u16;
        let mut filtot = [0i32; FILT_NUMB as usize];
        let mut miny: i32 = -1;
        let mut minu: i32 = -1;
        let mut minv: i32 = -1;
        let mut maxy: i32 = -1;
        let mut maxu: i32 = -1;
        let mut maxv: i32 = -1;
        let mut lowy: i32 = -1;
        let mut lowu: i32 = -1;
        let mut lowv: i32 = -1;
        let mut highy: i32 = -1;
        let mut highu: i32 = -1;
        let mut highv: i32 = -1;
        let mut minsat: i32 = -1;
        let mut maxsat: i32 = -1;
        let mut lowsat: i32 = -1;
        let mut highsat: i32 = -1;

        // Calculate luma histogram and difference with previous frame.
        let lw = in_frame.linesize[0].max(0) as usize;
        let pw = prev.linesize[0].max(0) as usize;
        let src = in_frame.plane(0);
        let prv = prev.plane(0);
        for j in 0..in_frame.height.max(0) as usize {
            for i in 0..in_frame.width.max(0) as usize {
                let yuv = i32::from(src[j * lw + i]);
                masky |= yuv as u16;
                self.histy[yuv as usize] += 1;
                dify += (yuv - i32::from(prv[j * pw + i])).abs() as i64;
            }
        }
        // Calculate chroma histogram and difference with previous frame.
        let cu = in_frame.linesize[1].max(0) as usize;
        let cv = in_frame.linesize[2].max(0) as usize;
        let cpu = prev.linesize[1].max(0) as usize;
        let cpv = prev.linesize[2].max(0) as usize;
        let p_u = in_frame.plane(1);
        let p_v = in_frame.plane(2);
        let pp_u = prev.plane(1);
        let pp_v = prev.plane(2);
        let cw = self.chromaw.max(0) as usize;
        let ch = self.chromah.max(0) as usize;
        for j in 0..ch {
            for i in 0..cw {
                let yuvu = i32::from(p_u[j * cu + i]);
                let yuvv = i32::from(p_v[j * cv + i]);
                masku |= yuvu as u16;
                maskv |= yuvv as u16;
                self.histu[yuvu as usize] += 1;
                difu += (yuvu - i32::from(pp_u[j * cpu + i])).abs() as i64;
                self.histv[yuvv as usize] += 1;
                difv += (yuvv - i32::from(pp_v[j * cpv + i])).abs() as i64;
                let sat = self.frame_sat[j * cw + i] as usize;
                self.histsat[sat] += 1;
                let hue = self.frame_hue[j * cw + i] as usize;
                histhue[hue] += 1;
            }
        }

        for fil in 0..FILT_NUMB {
            if self.stat & (1 << fil) != 0 {
                let burn = self.outfilter == fil;
                let score = {
                    let out_ref = if burn { out.as_mut() } else { None };
                    match fil {
                        FILTER_TOUT => self.filter8_tout(&in_frame, out_ref),
                        FILTER_VREP => self.filter8_vrep(&in_frame, out_ref),
                        FILTER_BRNG => self.filter8_brng(&in_frame, out_ref),
                        _ => 0,
                    }
                };
                filtot[fil as usize] += score;
            }
        }

        // find low / high based on histogram percentile
        let lowp = (f64::from(self.fs) * 10.0 / 100.0).round_ties_even() as i64;
        let highp = (f64::from(self.fs) * 90.0 / 100.0).round_ties_even() as i64;
        let clowp = (f64::from(self.cfs) * 10.0 / 100.0).round_ties_even() as i64;
        let chighp = (f64::from(self.cfs) * 90.0 / 100.0).round_ties_even() as i64;

        let mut accy = 0i64;
        let mut accu = 0i64;
        let mut accv = 0i64;
        let mut accsat = 0i64;
        for fil in 0..self.maxsize {
            if miny < 0 && self.histy[fil] != 0 {
                miny = fil as i32;
            }
            if minu < 0 && self.histu[fil] != 0 {
                minu = fil as i32;
            }
            if minv < 0 && self.histv[fil] != 0 {
                minv = fil as i32;
            }
            if minsat < 0 && self.histsat[fil] != 0 {
                minsat = fil as i32;
            }
            if self.histy[fil] != 0 {
                maxy = fil as i32;
            }
            if self.histu[fil] != 0 {
                maxu = fil as i32;
            }
            if self.histv[fil] != 0 {
                maxv = fil as i32;
            }
            if self.histsat[fil] != 0 {
                maxsat = fil as i32;
            }
            toty += u64::from(self.histy[fil]) as i64 * fil as i64;
            totu += u64::from(self.histu[fil]) as i64 * fil as i64;
            totv += u64::from(self.histv[fil]) as i64 * fil as i64;
            totsat += u64::from(self.histsat[fil]) as i64 * fil as i64;
            accy += i64::from(self.histy[fil]);
            accu += i64::from(self.histu[fil]);
            accv += i64::from(self.histv[fil]);
            accsat += i64::from(self.histsat[fil]);
            if lowy == -1 && accy >= lowp {
                lowy = fil as i32;
            }
            if lowu == -1 && accu >= clowp {
                lowu = fil as i32;
            }
            if lowv == -1 && accv >= clowp {
                lowv = fil as i32;
            }
            if lowsat == -1 && accsat >= clowp {
                lowsat = fil as i32;
            }
            if highy == -1 && accy >= highp {
                highy = fil as i32;
            }
            if highu == -1 && accu >= chighp {
                highu = fil as i32;
            }
            if highv == -1 && accv >= chighp {
                highv = fil as i32;
            }
            if highsat == -1 && accsat >= chighp {
                highsat = fil as i32;
            }
        }

        let mut maxhue = histhue[0];
        let mut medhue: i32 = -1;
        let mut acchue = 0i64;
        for fil in 0..360usize {
            tothue += u64::from(histhue[fil]) as i64 * fil as i64;
            acchue += i64::from(histhue[fil]);
            if medhue == -1 && acchue > i64::from(self.cfs) / 2 {
                medhue = fil as i32;
            }
            if histhue[fil] > maxhue {
                maxhue = histhue[fil];
            }
        }

        self.frame_prev = Some(av_frame_clone(&in_frame).unwrap_or_default());

        let mut target = out.take().unwrap_or_else(|| in_frame.clone());
        let meta = &mut self.metadata;
        fn meta_int(target: &mut AVFrame, meta: &mut Vec<(String, String)>, key: &str, val: i32) {
            av_dict_set_int(&mut target.metadata, Some(key), i64::from(val), 0);
            meta.push((key.to_string(), val.to_string()));
        }
        meta_int(&mut target, meta, "lavfi.signalstats.YMIN", miny);
        meta_int(&mut target, meta, "lavfi.signalstats.YLOW", lowy);
        let yavg = fmt_g(toty as f64 / f64::from(self.fs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.YAVG", &yavg);
        meta_int(&mut target, meta, "lavfi.signalstats.YHIGH", highy);
        meta_int(&mut target, meta, "lavfi.signalstats.YMAX", maxy);
        meta_int(&mut target, meta, "lavfi.signalstats.UMIN", minu);
        meta_int(&mut target, meta, "lavfi.signalstats.ULOW", lowu);
        let uavg = fmt_g(totu as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.UAVG", &uavg);
        meta_int(&mut target, meta, "lavfi.signalstats.UHIGH", highu);
        meta_int(&mut target, meta, "lavfi.signalstats.UMAX", maxu);
        meta_int(&mut target, meta, "lavfi.signalstats.VMIN", minv);
        meta_int(&mut target, meta, "lavfi.signalstats.VLOW", lowv);
        let vavg = fmt_g(totv as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.VAVG", &vavg);
        meta_int(&mut target, meta, "lavfi.signalstats.VHIGH", highv);
        meta_int(&mut target, meta, "lavfi.signalstats.VMAX", maxv);
        meta_int(&mut target, meta, "lavfi.signalstats.SATMIN", minsat);
        meta_int(&mut target, meta, "lavfi.signalstats.SATLOW", lowsat);
        let satavg = fmt_g(totsat as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.SATAVG", &satavg);
        meta_int(&mut target, meta, "lavfi.signalstats.SATHIGH", highsat);
        meta_int(&mut target, meta, "lavfi.signalstats.SATMAX", maxsat);
        meta_int(&mut target, meta, "lavfi.signalstats.HUEMED", medhue);
        let hueavg = fmt_g(tothue as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.HUEAVG", &hueavg);
        let ydif = fmt_g(dify as f64 / f64::from(self.fs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.YDIF", &ydif);
        let udif = fmt_g(difu as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.UDIF", &udif);
        let vdif = fmt_g(difv as f64 / f64::from(self.cfs));
        Self::set_meta(&mut target, meta, "lavfi.signalstats.VDIF", &vdif);
        meta_int(
            &mut target,
            meta,
            "lavfi.signalstats.YBITDEPTH",
            masky.count_ones() as i32,
        );
        meta_int(
            &mut target,
            meta,
            "lavfi.signalstats.UBITDEPTH",
            masku.count_ones() as i32,
        );
        meta_int(
            &mut target,
            meta,
            "lavfi.signalstats.VBITDEPTH",
            maskv.count_ones() as i32,
        );

        let names = ["TOUT", "VREP", "BRNG"];
        for fil in 0..FILT_NUMB as usize {
            if self.stat & (1 << fil) != 0 {
                let value = fmt_g(f64::from(filtot[fil]) / f64::from(self.fs));
                let key = format!("lavfi.signalstats.{}", names[fil]);
                Self::set_meta(&mut target, meta, &key, &value);
            }
        }
        Ok(target)
    }
}

impl FilterInstance for SignalStatsFilter {
    fn name(&self) -> &str {
        "signalstats"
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
        self.filter_frame_impl(link, frame)
    }
}

// =============================================================== readeia608

/// 8-bit members of `vf_readeia608.c`'s `pixel_fmts[]`.
pub const READEIA608_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
];

const EIA_LAG: usize = 25;

#[derive(Clone, Default)]
struct EiaLineItem {
    input: i32,
    output: i32,
    unfiltered: f32,
    filtered: f32,
    average: f32,
    deviation: f32,
}

#[derive(Clone, Copy, Default)]
struct EiaCodeItem {
    bit: u8,
    size: i32,
}

struct EiaScanItem {
    nb_line: i32,
    found: bool,
    white: i32,
    black: i32,
    histogram: Vec<u32>,
    byte: [u8; 2],
    code: Vec<EiaCodeItem>,
    line: Vec<EiaLineItem>,
}

impl EiaScanItem {
    fn new(max: usize, size: usize) -> Self {
        Self {
            nb_line: 0,
            found: false,
            white: 0,
            black: 0,
            histogram: vec![0; max + 1],
            byte: [0; 2],
            code: vec![EiaCodeItem::default(); size],
            line: vec![EiaLineItem::default(); size],
        }
    }
}

/// `vf_readeia608.c`: read EIA-608 closed caption codes from the luma plane.
pub struct ReadEia608Filter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `scan_min` (default 0).
    pub start: i32,
    /// `scan_max` (default 29).
    pub end: i32,
    /// `spw` (default 0.27).
    pub spw: f32,
    /// `chp` (default 0).
    pub chp: bool,
    /// `lp` (default 1).
    pub lp: bool,
    depth: i32,
    max: i32,
    scan: Vec<EiaScanItem>,
    metadata: Vec<(String, String)>,
    configured: bool,
}

impl ReadEia608Filter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            start: 0,
            end: 29,
            spw: 0.27,
            chp: false,
            lp: true,
            depth: 0,
            max: 0,
            scan: Vec::new(),
            metadata: Vec::new(),
            configured: false,
        });
        walk_opts(
            args,
            &["scan_min", "scan_max", "spw", "chp", "lp"],
            |k, v| {
                match k {
                    "scan_min" => s.start = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32,
                    "scan_max" => s.end = parse_int_opt(v, 0.0, i32::MAX as f64)? as i32,
                    "spw" => s.spw = parse_float_opt(v, 0.1, 0.7)?,
                    "chp" => s.chp = parse_bool_opt(v)?,
                    "lp" => s.lp = parse_bool_opt(v)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn configure_filter(&mut self, w: i32, h: i32, start: i32, end: i32) -> Result<(), i32> {
        let mut end = end;
        if end >= h {
            end = h - 1;
        }
        if start > end {
            return Err(EINVAL);
        }
        let size = (w + EIA_LAG as i32) as usize;
        self.scan = (0..=end - start)
            .map(|_| EiaScanItem::new(self.max as usize, size))
            .collect();
        self.start = start;
        self.end = end;
        Ok(())
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, READEIA608_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.max = (1 << self.depth) - 1;
        let (start, end) = (self.start, self.end);
        self.configure_filter(link.w, link.h, start, end)?;
        self.configured = true;
        Ok(())
    }

    /// Metadata keys set by the last `filter_frame()` call, in insertion
    /// order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    fn read_line(&self, frame: &AVFrame, nb_line: usize, line: &mut [EiaLineItem], w: usize) {
        let src = frame.plane(0);
        let linesize = frame.linesize[0].max(0) as usize;
        let row = &src[nb_line * linesize..];
        if self.lp {
            for i in 0..w {
                let a = i.saturating_sub(3);
                let b = i.saturating_sub(2);
                let c = i.saturating_sub(1);
                let d = (i + 3).min(w - 1);
                let e = (i + 2).min(w - 1);
                let f = (i + 1).min(w - 1);
                line[EIA_LAG + i].input = (i32::from(row[a])
                    + i32::from(row[b])
                    + i32::from(row[c])
                    + i32::from(row[i])
                    + i32::from(row[d])
                    + i32::from(row[e])
                    + i32::from(row[f])
                    + 6)
                    / 7;
            }
        } else {
            for i in 0..w {
                line[EIA_LAG + i].input = i32::from(row[i]);
            }
        }
    }

    fn build_histogram(histogram: &mut [u32], line: &[EiaLineItem], len: usize, max: i32) {
        for v in histogram.iter_mut() {
            *v = 0;
        }
        for i in EIA_LAG..len + EIA_LAG {
            let v = line[i].input.min(max).max(0) as usize;
            histogram[v] += 1;
        }
    }

    fn find_black_and_white(histogram: &[u32], max: i32) -> (i32, i32) {
        let max = max as usize;
        let mut start = 0usize;
        let mut end = 0usize;
        for i in 0..=max {
            if histogram[i] != 0 {
                start = i;
                break;
            }
        }
        for i in (0..=max).rev() {
            if histogram[i] != 0 {
                end = i;
                break;
            }
        }
        let middle = start + (end - start) / 2;
        let mut cnt = 0u32;
        let mut black = 0i32;
        for i in start..=middle {
            if histogram[i] > cnt {
                cnt = histogram[i];
                black = i as i32;
            }
        }
        cnt = 0;
        let mut white = 0i32;
        for i in (middle..=end).rev() {
            if histogram[i] > cnt {
                cnt = histogram[i];
                white = i as i32;
            }
        }
        (black, white)
    }

    fn meanf(line: &[EiaLineItem], len: usize) -> f32 {
        let mut sum = 0.0f32;
        for item in line.iter().take(len) {
            sum += item.filtered;
        }
        sum / len as f32
    }

    fn stddevf(line: &[EiaLineItem], len: usize) -> f32 {
        let m = Self::meanf(line, len);
        let mut sd = 0.0f32;
        for item in line.iter().take(len) {
            sd += (item.filtered - m) * (item.filtered - m);
        }
        (sd / (len as f32 - 1.0)).sqrt()
    }

    fn thresholding(
        &self,
        black: i32,
        white: i32,
        line: &mut [EiaLineItem],
        lag: usize,
        threshold: f32,
        influence: f32,
        len: usize,
    ) {
        for i in lag..len + lag {
            line[i].unfiltered = line[i].input as f32 / 255.0;
            line[i].filtered = line[i].unfiltered;
        }
        let mean_len = (len as f32 * self.spw) as usize;
        let m = Self::meanf(line, mean_len);
        for i in 0..lag {
            line[i].unfiltered = m;
            line[i].filtered = m;
        }
        line[lag - 1].average = Self::meanf(line, lag);
        line[lag - 1].deviation = Self::stddevf(line, lag);
        for i in lag..len + lag {
            if (line[i].unfiltered - line[i - 1].average).abs() > threshold * line[i - 1].deviation
            {
                if line[i].unfiltered > line[i - 1].average {
                    line[i].output = 255;
                } else {
                    line[i].output = 0;
                }
                line[i].filtered =
                    influence * line[i].unfiltered + (1.0 - influence) * line[i - 1].filtered;
            } else {
                let dist_black = (line[i].input - black).abs();
                let dist_white = (line[i].input - white).abs();
                line[i].output = if dist_black <= dist_white { 0 } else { 255 };
            }
            line[i].average = Self::meanf(&line[i - lag..], lag);
            line[i].deviation = Self::stddevf(&line[i - lag..], lag);
        }
    }

    fn periods(line: &[EiaLineItem], code: &mut [EiaCodeItem], len: usize) -> usize {
        let mut hold = line[EIA_LAG].output;
        let mut cnt = 0usize;
        let mut last = EIA_LAG;
        for c in code.iter_mut() {
            *c = EiaCodeItem::default();
        }
        for i in EIA_LAG + 1..len + EIA_LAG {
            if line[i].output != hold {
                code[cnt].size = (i - last) as i32;
                code[cnt].bit = hold as u8;
                hold = line[i].output;
                last = i;
                cnt += 1;
            }
        }
        code[cnt].size = (EIA_LAG + len - last) as i32;
        code[cnt].bit = hold as u8;
        cnt + 1
    }

    fn extract_line(&self, frame: &AVFrame, scan: &mut EiaScanItem, w: usize, nb_line: usize) {
        scan.line
            .iter_mut()
            .for_each(|l| *l = EiaLineItem::default());
        scan.byte = [0; 2];
        scan.found = false;

        self.read_line(frame, nb_line, &mut scan.line, w);
        Self::build_histogram(&mut scan.histogram, &scan.line, w, self.max);
        let (black, white) = Self::find_black_and_white(&scan.histogram, self.max);
        scan.black = black;
        scan.white = white;
        if scan.white - scan.black < 5 {
            return;
        }
        self.thresholding(black, white, &mut scan.line, EIA_LAG, 1.0, 0.0, w);
        let mut code = std::mem::take(&mut scan.code);
        let len = Self::periods(&scan.line, &mut code, w);
        scan.code = code;

        if len < 15
            || scan.code[14].bit != 0
            || (w as f32 / scan.code[14].size as f32) < 12.0
            || (w as f32 / scan.code[14].size as f32) > 15.0
        {
            return;
        }

        let mut bit_size = 0.0f32;
        for i in 14..len {
            bit_size += scan.code[i].size as f32;
        }
        bit_size /= 19.0;

        for i in 1..14 {
            let ratio = scan.code[i].size as f32 / bit_size;
            if ratio > 1.5 || ratio < 0.2 {
                return;
            }
        }

        if scan.code[15].size as f32 / bit_size < 0.45 {
            return;
        }

        let mut codes = [0u8; 19];
        let mut j = 0usize;
        for i in 14..len {
            let run = (scan.code[i].size as f32 / bit_size).round_ties_even() as i32;
            let bit = scan.code[i].bit;
            let mut k = 0;
            while j < 19 && k < run {
                codes[j] = bit;
                j += 1;
                k += 1;
            }
            if j >= 19 {
                break;
            }
        }

        for ch in 0..2usize {
            let mut parity = 0;
            for i in 0..8 {
                let mut b = codes[3 + ch * 8 + i];
                if b == 255 {
                    parity += 1;
                    b = 1;
                } else {
                    b = 0;
                }
                scan.byte[ch] |= b << i;
            }
            if self.chp && (parity & 1) == 0 {
                scan.byte[ch] = 0x7F;
            }
        }
        scan.nb_line = nb_line as i32;
        scan.found = true;
    }

    fn filter_frame_impl(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        self.metadata.clear();
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, READEIA608_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        let w = frame.width.max(0) as usize;
        let start = self.start;
        let end = self.end;
        for i in 0..=(end - start) as usize {
            let nb_line = (start as usize) + i;
            let mut scan = std::mem::replace(
                &mut self.scan[i],
                EiaScanItem::new(self.max as usize, w + EIA_LAG),
            );
            self.extract_line(&frame, &mut scan, w, nb_line);
            self.scan[i] = scan;
        }
        let mut nb_found = 0usize;
        for i in 0..=(end - start) as usize {
            let scan = &self.scan[i];
            if !scan.found {
                continue;
            }
            let key = format!("lavfi.readeia608.{nb_found}.cc");
            let value = format!("0x{:02X}{:02X}", scan.byte[0], scan.byte[1]);
            av_dict_set(&mut frame.metadata, Some(&key), Some(&value), 0);
            self.metadata.push((key, value));
            let key = format!("lavfi.readeia608.{nb_found}.line");
            let value = scan.nb_line.to_string();
            av_dict_set(&mut frame.metadata, Some(&key), Some(&value), 0);
            self.metadata.push((key, value));
            nb_found += 1;
        }
        Ok(frame)
    }
}

impl FilterInstance for ReadEia608Filter {
    fn name(&self) -> &str {
        "readeia608"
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
        self.filter_frame_impl(link, frame)
    }
}

// ================================================================ dctdnoiz

const DCT3X3_0_0: f32 = 0.5773502691896258;
const DCT3X3_0_1: f32 = 0.5773502691896258;
const DCT3X3_0_2: f32 = 0.5773502691896258;
const DCT3X3_1_0: f32 = 0.7071067811865475;
const DCT3X3_1_2: f32 = -0.7071067811865475;
const DCT3X3_2_0: f32 = 0.4082482904638631;
const DCT3X3_2_1: f32 = -0.8164965809277261;
const DCT3X3_2_2: f32 = 0.4082482904638631;

#[derive(Clone, Copy, PartialEq, Eq)]
enum DctColor {
    Rgb,
    Bgr,
    Gbrp,
}

fn fdct8_1d(
    dst: &mut [f32],
    dst_stridea: usize,
    dst_strideb: usize,
    src: &[f32],
    src_stridea: usize,
    src_strideb: usize,
) {
    for i in 0..8 {
        let s = |k: usize| src[k * src_stridea + i * src_strideb];
        let x00 = s(0) + s(7);
        let x01 = s(1) + s(6);
        let x02 = s(2) + s(5);
        let x03 = s(3) + s(4);
        let x04 = s(0) - s(7);
        let x05 = s(1) - s(6);
        let x06 = s(2) - s(5);
        let x07 = s(3) - s(4);
        let x08 = x00 + x03;
        let x09 = x01 + x02;
        let x0a = x00 - x03;
        let x0b = x01 - x02;
        let x0c = 1.38703984532215f32 * x04 + 0.275899379282943f32 * x07;
        let x0d = 1.17587560241936f32 * x05 + 0.785694958387102f32 * x06;
        let x0e = -0.785694958387102f32 * x05 + 1.17587560241936f32 * x06;
        let x0f = 0.275899379282943f32 * x04 - 1.38703984532215f32 * x07;
        let x10 = 0.353553390593274f32 * (x0c - x0d);
        let x11 = 0.353553390593274f32 * (x0e - x0f);
        let vals = [
            0.353553390593274f32 * (x08 + x09),
            0.353553390593274f32 * (x0c + x0d),
            0.461939766255643f32 * x0a + 0.191341716182545f32 * x0b,
            0.707106781186547f32 * (x10 - x11),
            0.353553390593274f32 * (x08 - x09),
            0.707106781186547f32 * (x10 + x11),
            0.191341716182545f32 * x0a - 0.461939766255643f32 * x0b,
            0.353553390593274f32 * (x0e + x0f),
        ];
        for (k, v) in vals.iter().enumerate() {
            dst[k * dst_stridea + i * dst_strideb] = *v;
        }
    }
}

fn idct8_1d(
    dst: &mut [f32],
    dst_stridea: usize,
    dst_strideb: usize,
    src: &[f32],
    src_stridea: usize,
    src_strideb: usize,
    add: bool,
) {
    for i in 0..8 {
        let s = |k: usize| src[k * src_stridea + i * src_strideb];
        let x00 = 1.4142135623731f32 * s(0);
        let x01 = 1.38703984532215f32 * s(1) + 0.275899379282943f32 * s(7);
        let x02 = 1.30656296487638f32 * s(2) + 0.541196100146197f32 * s(6);
        let x03 = 1.17587560241936f32 * s(3) + 0.785694958387102f32 * s(5);
        let x04 = 1.4142135623731f32 * s(4);
        let x05 = -0.785694958387102f32 * s(3) + 1.17587560241936f32 * s(5);
        let x06 = 0.541196100146197f32 * s(2) - 1.30656296487638f32 * s(6);
        let x07 = -0.275899379282943f32 * s(1) + 1.38703984532215f32 * s(7);
        let x09 = x00 + x04;
        let x0a = x01 + x03;
        let x0b = 1.4142135623731f32 * x02;
        let x0c = x00 - x04;
        let x0d = x01 - x03;
        let x0e = 0.353553390593274f32 * (x09 - x0b);
        let x0f = 0.353553390593274f32 * (x0c + x0d);
        let x10 = 0.353553390593274f32 * (x0c - x0d);
        let x11 = 1.4142135623731f32 * x06;
        let x12 = x05 + x07;
        let x13 = x05 - x07;
        let x14 = 0.353553390593274f32 * (x11 + x12);
        let x15 = 0.353553390593274f32 * (x11 - x12);
        let x16 = 0.5f32 * x13;
        let vals = [
            0.25f32 * (x09 + x0b) + 0.353553390593274f32 * x0a,
            0.707106781186547f32 * (x0f + x15),
            0.707106781186547f32 * (x0f - x15),
            0.707106781186547f32 * (x0e + x16),
            0.707106781186547f32 * (x0e - x16),
            0.707106781186547f32 * (x10 - x14),
            0.707106781186547f32 * (x10 + x14),
            0.25f32 * (x09 + x0b) - 0.353553390593274f32 * x0a,
        ];
        for (k, v) in vals.iter().enumerate() {
            let idx = k * dst_stridea + i * dst_strideb;
            dst[idx] = if k == 0 {
                (if add { dst[idx] } else { 0.0 })
                    + 0.25f32 * (x09 + x0b)
                    + 0.353553390593274f32 * x0a
            } else if k == 7 {
                (if add { dst[idx] } else { 0.0 }) + 0.25f32 * (x09 + x0b)
                    - 0.353553390593274f32 * x0a
            } else {
                (if add { dst[idx] } else { 0.0 }) + v
            };
        }
    }
}

fn fdct16_1d(
    dst: &mut [f32],
    dst_stridea: usize,
    dst_strideb: usize,
    src: &[f32],
    src_stridea: usize,
    src_strideb: usize,
) {
    for i in 0..16 {
        let s = |k: usize| src[k * src_stridea + i * src_strideb];
        let x00 = s(0) + s(15);
        let x01 = s(1) + s(14);
        let x02 = s(2) + s(13);
        let x03 = s(3) + s(12);
        let x04 = s(4) + s(11);
        let x05 = s(5) + s(10);
        let x06 = s(6) + s(9);
        let x07 = s(7) + s(8);
        let x08 = s(0) - s(15);
        let x09 = s(1) - s(14);
        let x0a = s(2) - s(13);
        let x0b = s(3) - s(12);
        let x0c = s(4) - s(11);
        let x0d = s(5) - s(10);
        let x0e = s(6) - s(9);
        let x0f = s(7) - s(8);
        let x10 = x00 + x07;
        let x11 = x01 + x06;
        let x12 = x02 + x05;
        let x13 = x03 + x04;
        let x14 = x00 - x07;
        let x15 = x01 - x06;
        let x16 = x02 - x05;
        let x17 = x03 - x04;
        let x18 = x10 + x13;
        let x19 = x11 + x12;
        let x1a = x10 - x13;
        let x1b = x11 - x12;
        let x1c = 1.38703984532215f32 * x14 + 0.275899379282943f32 * x17;
        let x1d = 1.17587560241936f32 * x15 + 0.785694958387102f32 * x16;
        let x1e = -0.785694958387102f32 * x15 + 1.17587560241936f32 * x16;
        let x1f = 0.275899379282943f32 * x14 - 1.38703984532215f32 * x17;
        let x20 = 0.25f32 * (x1c - x1d);
        let x21 = 0.25f32 * (x1e - x1f);
        let x22 = 1.40740373752638f32 * x08 + 0.138617169199091f32 * x0f;
        let x23 = 1.35331800117435f32 * x09 + 0.410524527522357f32 * x0e;
        let x24 = 1.24722501298667f32 * x0a + 0.666655658477747f32 * x0d;
        let x25 = 1.09320186700176f32 * x0b + 0.897167586342636f32 * x0c;
        let x26 = -0.897167586342636f32 * x0b + 1.09320186700176f32 * x0c;
        let x27 = 0.666655658477747f32 * x0a - 1.24722501298667f32 * x0d;
        let x28 = -0.410524527522357f32 * x09 + 1.35331800117435f32 * x0e;
        let x29 = 0.138617169199091f32 * x08 - 1.40740373752638f32 * x0f;
        let x2a = x22 + x25;
        let x2b = x23 + x24;
        let x2c = x22 - x25;
        let x2d = x23 - x24;
        let x2e = 0.25f32 * (x2a - x2b);
        let x2f = 0.326640741219094f32 * x2c + 0.135299025036549f32 * x2d;
        let x30 = 0.135299025036549f32 * x2c - 0.326640741219094f32 * x2d;
        let x31 = x26 + x29;
        let x32 = x27 + x28;
        let x33 = x26 - x29;
        let x34 = x27 - x28;
        let x35 = 0.25f32 * (x31 - x32);
        let x36 = 0.326640741219094f32 * x33 + 0.135299025036549f32 * x34;
        let x37 = 0.135299025036549f32 * x33 - 0.326640741219094f32 * x34;
        let vals = [
            0.25f32 * (x18 + x19),
            0.25f32 * (x2a + x2b),
            0.25f32 * (x1c + x1d),
            0.707106781186547f32 * (x2f - x37),
            0.326640741219094f32 * x1a + 0.135299025036549f32 * x1b,
            0.707106781186547f32 * (x2f + x37),
            0.707106781186547f32 * (x20 - x21),
            0.707106781186547f32 * (x2e + x35),
            0.25f32 * (x18 - x19),
            0.707106781186547f32 * (x2e - x35),
            0.707106781186547f32 * (x20 + x21),
            0.707106781186547f32 * (x30 - x36),
            0.135299025036549f32 * x1a - 0.326640741219094f32 * x1b,
            0.707106781186547f32 * (x30 + x36),
            0.25f32 * (x1e + x1f),
            0.25f32 * (x31 + x32),
        ];
        for (k, v) in vals.iter().enumerate() {
            dst[k * dst_stridea + i * dst_strideb] = *v;
        }
    }
}

fn idct16_1d(
    dst: &mut [f32],
    dst_stridea: usize,
    dst_strideb: usize,
    src: &[f32],
    src_stridea: usize,
    src_strideb: usize,
    add: bool,
) {
    for i in 0..16 {
        let s = |k: usize| src[k * src_stridea + i * src_strideb];
        let x00 = 1.4142135623731f32 * s(0);
        let x01 = 1.40740373752638f32 * s(1) + 0.138617169199091f32 * s(15);
        let x02 = 1.38703984532215f32 * s(2) + 0.275899379282943f32 * s(14);
        let x03 = 1.35331800117435f32 * s(3) + 0.410524527522357f32 * s(13);
        let x04 = 1.30656296487638f32 * s(4) + 0.541196100146197f32 * s(12);
        let x05 = 1.24722501298667f32 * s(5) + 0.666655658477747f32 * s(11);
        let x06 = 1.17587560241936f32 * s(6) + 0.785694958387102f32 * s(10);
        let x07 = 1.09320186700176f32 * s(7) + 0.897167586342636f32 * s(9);
        let x08 = 1.4142135623731f32 * s(8);
        let x09 = -0.897167586342636f32 * s(7) + 1.09320186700176f32 * s(9);
        let x0a = 0.785694958387102f32 * s(6) - 1.17587560241936f32 * s(10);
        let x0b = -0.666655658477747f32 * s(5) + 1.24722501298667f32 * s(11);
        let x0c = 0.541196100146197f32 * s(4) - 1.30656296487638f32 * s(12);
        let x0d = -0.410524527522357f32 * s(3) + 1.35331800117435f32 * s(13);
        let x0e = 0.275899379282943f32 * s(2) - 1.38703984532215f32 * s(14);
        let x0f = -0.138617169199091f32 * s(1) + 1.40740373752638f32 * s(15);
        let x12 = x00 + x08;
        let x13 = x01 + x07;
        let x14 = x02 + x06;
        let x15 = x03 + x05;
        let x16 = 1.4142135623731f32 * x04;
        let x17 = x00 - x08;
        let x18 = x01 - x07;
        let x19 = x02 - x06;
        let x1a = x03 - x05;
        let x1d = x12 + x16;
        let x1e = x13 + x15;
        let x1f = 1.4142135623731f32 * x14;
        let x20 = x12 - x16;
        let x21 = x13 - x15;
        let x22 = 0.25f32 * (x1d - x1f);
        let x23 = 0.25f32 * (x20 + x21);
        let x24 = 0.25f32 * (x20 - x21);
        let x25 = 1.4142135623731f32 * x17;
        let x26 = 1.30656296487638f32 * x18 + 0.541196100146197f32 * x1a;
        let x27 = 1.4142135623731f32 * x19;
        let x28 = -0.541196100146197f32 * x18 + 1.30656296487638f32 * x1a;
        let x29 = 0.176776695296637f32 * (x25 + x27) + 0.25f32 * x26;
        let x2a = 0.25f32 * (x25 - x27);
        let x2b = 0.176776695296637f32 * (x25 + x27) - 0.25f32 * x26;
        let x2c = 0.353553390593274f32 * x28;
        let x1b = 0.707106781186547f32 * (x2a - x2c);
        let x1c = 0.707106781186547f32 * (x2a + x2c);
        let x2d = 1.4142135623731f32 * x0c;
        let x2e = x0b + x0d;
        let x2f = x0a + x0e;
        let x30 = x09 + x0f;
        let x31 = x09 - x0f;
        let x32 = x0a - x0e;
        let x33 = x0b - x0d;
        let x37 = 1.4142135623731f32 * x2d;
        let x38 = 1.30656296487638f32 * x2e + 0.541196100146197f32 * x30;
        let x39 = 1.4142135623731f32 * x2f;
        let x3a = -0.541196100146197f32 * x2e + 1.30656296487638f32 * x30;
        let x3b = 0.176776695296637f32 * (x37 + x39) + 0.25f32 * x38;
        let x3c = 0.25f32 * (x37 - x39);
        let x3d = 0.176776695296637f32 * (x37 + x39) - 0.25f32 * x38;
        let x3e = 0.353553390593274f32 * x3a;
        let x34 = 0.707106781186547f32 * (x3c - x3e);
        let x35 = 0.707106781186547f32 * (x3c + x3e);
        let x3f = 1.4142135623731f32 * x32;
        let x40 = x31 + x33;
        let x41 = x31 - x33;
        let x42 = 0.25f32 * (x3f + x40);
        let x43 = 0.25f32 * (x3f - x40);
        let x44 = 0.353553390593274f32 * x41;
        let vals = [
            0.176776695296637f32 * (x1d + x1f) + 0.25f32 * x1e,
            0.707106781186547f32 * (x29 + x3d),
            0.707106781186547f32 * (x29 - x3d),
            0.707106781186547f32 * (x23 - x43),
            0.707106781186547f32 * (x23 + x43),
            0.707106781186547f32 * (x1b - x35),
            0.707106781186547f32 * (x1b + x35),
            0.707106781186547f32 * (x22 + x44),
            0.707106781186547f32 * (x22 - x44),
            0.707106781186547f32 * (x1c + x34),
            0.707106781186547f32 * (x1c - x34),
            0.707106781186547f32 * (x24 + x42),
            0.707106781186547f32 * (x24 - x42),
            0.707106781186547f32 * (x2b - x3b),
            0.707106781186547f32 * (x2b + x3b),
            0.176776695296637f32 * (x1d + x1f) - 0.25f32 * x1e,
        ];
        for (k, v) in vals.iter().enumerate() {
            let idx = k * dst_stridea + i * dst_strideb;
            dst[idx] = if k == 0 {
                (if add { dst[idx] } else { 0.0 })
                    + 0.176776695296637f32 * (x1d + x1f)
                    + 0.25f32 * x1e
            } else if k == 15 {
                (if add { dst[idx] } else { 0.0 }) + 0.176776695296637f32 * (x1d + x1f)
                    - 0.25f32 * x1e
            } else {
                (if add { dst[idx] } else { 0.0 }) + v
            };
        }
    }
}

/// `vf_dctdnoiz.c`: denoise frames using a 2D DCT.
pub struct DctDnoizFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `sigma`/`s` (default 0, range 0..999).
    pub sigma: f32,
    /// `overlap` (default -1, range -1..15).
    pub overlap: i32,
    /// `expr`/`e` (default NULL).
    pub expr_str: Option<String>,
    /// `n` (default 3, range 3..4).
    pub n: i32,
    bsize: usize,
    step: usize,
    th: f32,
    pr_width: usize,
    pr_height: usize,
    p_linesize: usize,
    color: DctColor,
    cbuf: [[Vec<f32>; 3]; 2],
    weights: Vec<f32>,
    slice: Vec<f32>,
    expr: Option<AVExpr>,
    configured: bool,
}

impl DctDnoizFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            sigma: 0.0,
            overlap: -1,
            expr_str: None,
            n: 3,
            bsize: 0,
            step: 0,
            th: 0.0,
            pr_width: 0,
            pr_height: 0,
            p_linesize: 0,
            color: DctColor::Rgb,
            cbuf: [
                [Vec::new(), Vec::new(), Vec::new()],
                [Vec::new(), Vec::new(), Vec::new()],
            ],
            weights: Vec::new(),
            slice: Vec::new(),
            expr: None,
            configured: false,
        });
        walk_opts(args, &["overlap", "n"], |k, v| {
            match k {
                "sigma" | "s" => s.sigma = parse_float_opt(v, 0.0, 999.0)?,
                "overlap" => s.overlap = parse_int_opt(v, -1.0, 15.0)? as i32,
                "expr" | "e" => s.expr_str = Some(strip_quotes(v)),
                "n" => s.n = parse_int_opt(v, 3.0, 4.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn configure_link(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        self.color = match d.name {
            "rgb24" => DctColor::Rgb,
            "bgr24" => DctColor::Bgr,
            "gbrp" => DctColor::Gbrp,
            _ => return Err(EINVAL),
        };
        check_depth8(&d)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.bsize = 1usize << self.n;
        if self.overlap == -1 {
            self.overlap = self.bsize as i32 - 1;
        }
        if self.overlap < 0 || self.overlap as usize > self.bsize - 1 {
            return Err(EINVAL);
        }
        self.th = (f64::from(self.sigma) * 3.0) as f32;
        self.step = self.bsize - self.overlap as usize;
        let bsize = self.bsize as i32;
        let step = self.step as i32;
        let (w, h) = (link.w, link.h);
        self.pr_width = (w - (w - bsize) % step) as usize;
        self.pr_height = (h - (h - bsize) % step) as usize;
        if self.pr_width == 0 || self.pr_height == 0 {
            return Err(EINVAL);
        }
        let max_slice_h = self.pr_height / ((self.bsize - 1) * 2);
        if max_slice_h == 0 {
            return Err(EINVAL);
        }
        // nb_threads = FFMIN3(MAX_THREADS, ff_filter_get_nb_threads(ctx), max_slice_h)
        // collapses to 1 with -filter_threads 1.
        self.p_linesize = (self.pr_width + 31) & !31;
        for i in 0..2 {
            for p in 0..3 {
                self.cbuf[i][p] = vec![0.0f32; self.p_linesize * self.pr_height];
            }
        }
        if let Some(e) = &self.expr_str {
            self.expr = Some(av_expr_parse(e, &["c"], &[], &[], &[], &[])?);
        }
        let slice_h = self.pr_height + (self.bsize - 1) * 2;
        self.slice = vec![0.0f32; self.p_linesize * slice_h];

        let linesize = self.p_linesize;
        self.weights = vec![0.0f32; self.pr_height * linesize];
        let mut iweights = vec![0usize; self.pr_height * linesize];
        if self.pr_height + 1 >= self.bsize && self.pr_width + 1 >= self.bsize {
            for y in (0..=self.pr_height - self.bsize).step_by(self.step) {
                for x in (0..=self.pr_width - self.bsize).step_by(self.step) {
                    for by in 0..self.bsize {
                        for bx in 0..self.bsize {
                            iweights[(y + by) * linesize + x + bx] += 1;
                        }
                    }
                }
            }
        }
        for y in 0..self.pr_height {
            for x in 0..self.pr_width {
                self.weights[y * linesize + x] =
                    (1.0f64 / iweights[y * linesize + x] as f64) as f32;
            }
        }
        self.configured = true;
        Ok(())
    }

    fn filter_freq_8(
        expr: Option<&mut AVExpr>,
        th: i32,
        src: &[f32],
        src_linesize: usize,
        dst: &mut [f32],
        dst_linesize: usize,
    ) {
        let mut t1 = [0.0f32; 64];
        let mut t2 = [0.0f32; 64];
        fdct8_1d(&mut t1, 1, 8, src, 1, src_linesize);
        fdct8_1d(&mut t2, 8, 1, &t1, 8, 1);
        let mut expr = expr;
        for i in 0..64 {
            let b = &mut t2[i];
            if let Some(e) = expr.as_deref_mut() {
                let vars = [f64::from(b.abs())];
                *b = (f64::from(*b) * av_expr_eval(e, &vars, &mut ())) as f32;
            } else if b.abs() < th as f32 {
                *b = 0.0;
            }
        }
        idct8_1d(&mut t1, 1, 8, &t2, 1, 8, false);
        idct8_1d(dst, dst_linesize, 1, &t1, 8, 1, true);
    }

    fn filter_freq_16(
        expr: Option<&mut AVExpr>,
        th: i32,
        src: &[f32],
        src_linesize: usize,
        dst: &mut [f32],
        dst_linesize: usize,
    ) {
        let mut t1 = [0.0f32; 256];
        let mut t2 = [0.0f32; 256];
        fdct16_1d(&mut t1, 1, 16, src, 1, src_linesize);
        fdct16_1d(&mut t2, 16, 1, &t1, 16, 1);
        let mut expr = expr;
        for i in 0..256 {
            let b = &mut t2[i];
            if let Some(e) = expr.as_deref_mut() {
                let vars = [f64::from(b.abs())];
                *b = (f64::from(*b) * av_expr_eval(e, &vars, &mut ())) as f32;
            } else if b.abs() < th as f32 {
                *b = 0.0;
            }
        }
        idct16_1d(&mut t1, 1, 16, &t2, 1, 16, false);
        idct16_1d(dst, dst_linesize, 1, &t1, 16, 1, true);
    }

    /// `filter_slice()` with a single job.
    fn filter_slice(&mut self, plane: usize) {
        let slice_start = 0usize;
        let slice_end = self.pr_height;
        let slice_start_ctx = 0usize;
        let slice_end_ctx = self.pr_height.min(self.pr_height - self.bsize + 1);
        let slice_h = slice_end_ctx - slice_start_ctx;
        let dst_linesize = self.p_linesize;
        let src_linesize = self.p_linesize;
        let slice_linesize = self.p_linesize;

        let src = std::mem::take(&mut self.cbuf[0][plane]);
        let mut slice = std::mem::take(&mut self.slice);

        let count = (slice_h + self.bsize - 1) * dst_linesize;
        for v in slice[..count].iter_mut() {
            *v = 0.0;
        }
        let w = self.pr_width;
        let mut src_off = 0usize;
        let mut slice_off = 0usize;
        let mut y = 0usize;
        while y < slice_h {
            if w + 1 >= self.bsize {
                let mut x = 0usize;
                while x <= w - self.bsize {
                    if self.n == 3 {
                        Self::filter_freq_8(
                            self.expr.as_mut(),
                            self.th as i32,
                            &src[src_off + x..],
                            src_linesize,
                            &mut slice[slice_off + x..],
                            dst_linesize,
                        );
                    } else {
                        Self::filter_freq_16(
                            self.expr.as_mut(),
                            self.th as i32,
                            &src[src_off + x..],
                            src_linesize,
                            &mut slice[slice_off + x..],
                            dst_linesize,
                        );
                    }
                    x += self.step;
                }
            }
            src_off += self.step * src_linesize;
            slice_off += self.step * slice_linesize;
            y += self.step;
        }

        // average blocks
        let weights = &self.weights;
        let dst = &mut self.cbuf[1][plane];
        for y in slice_start..slice_end {
            for x in 0..w {
                dst[y * dst_linesize + x] =
                    slice[y * dst_linesize + x] * weights[y * dst_linesize + x];
            }
        }
        self.cbuf[0][plane] = src;
        self.slice = slice;
    }

    fn color_decorrelation(&mut self, frame: &AVFrame) {
        let w = self.pr_width;
        let h = self.pr_height;
        let ds = self.p_linesize;
        match self.color {
            DctColor::Rgb | DctColor::Bgr => {
                let linesize = frame.linesize[0].max(0) as usize;
                let src = frame.plane(0);
                let (ro, go, bo) = if self.color == DctColor::Rgb {
                    (0usize, 1usize, 2usize)
                } else {
                    (2usize, 1usize, 0usize)
                };
                for y in 0..h {
                    for x in 0..w {
                        let p = y * linesize + x * 3;
                        let (r, g, b) = (src[p + ro], src[p + go], src[p + bo]);
                        self.cbuf[0][0][y * ds + x] = f32::from(r) * DCT3X3_0_0
                            + f32::from(g) * DCT3X3_0_1
                            + f32::from(b) * DCT3X3_0_2;
                        self.cbuf[0][1][y * ds + x] =
                            f32::from(r) * DCT3X3_1_0 + f32::from(b) * DCT3X3_1_2;
                        self.cbuf[0][2][y * ds + x] = f32::from(r) * DCT3X3_2_0
                            + f32::from(g) * DCT3X3_2_1
                            + f32::from(b) * DCT3X3_2_2;
                    }
                }
            }
            DctColor::Gbrp => {
                let linesize = frame.linesize[0].max(0) as usize;
                let sr = frame.plane(2);
                let sg = frame.plane(0);
                let sb = frame.plane(1);
                for y in 0..h {
                    for x in 0..w {
                        let i = y * linesize + x;
                        let (r, g, b) = (sr[i], sg[i], sb[i]);
                        self.cbuf[0][0][y * ds + x] = f32::from(r) * DCT3X3_0_0
                            + f32::from(g) * DCT3X3_0_1
                            + f32::from(b) * DCT3X3_0_2;
                        self.cbuf[0][1][y * ds + x] =
                            f32::from(r) * DCT3X3_1_0 + f32::from(b) * DCT3X3_1_2;
                        self.cbuf[0][2][y * ds + x] = f32::from(r) * DCT3X3_2_0
                            + f32::from(g) * DCT3X3_2_1
                            + f32::from(b) * DCT3X3_2_2;
                    }
                }
            }
        }
    }

    fn color_correlation(&mut self, frame: &mut AVFrame) {
        let w = self.pr_width;
        let h = self.pr_height;
        let ss = self.p_linesize;
        match self.color {
            DctColor::Rgb | DctColor::Bgr => {
                let linesize = frame.linesize[0].max(0) as usize;
                let (ro, go, bo) = if self.color == DctColor::Rgb {
                    (0usize, 1usize, 2usize)
                } else {
                    (2usize, 1usize, 0usize)
                };
                for y in 0..h {
                    for x in 0..w {
                        let p = y * linesize + x * 3;
                        let r = self.cbuf[1][0][y * ss + x];
                        let g = self.cbuf[1][1][y * ss + x];
                        let b = self.cbuf[1][2][y * ss + x];
                        let dst = &mut frame.plane_mut(0);
                        dst[p + ro] = av_clip_uint8(
                            (r * DCT3X3_0_0 + g * DCT3X3_1_0 + b * DCT3X3_2_0) as i32,
                        );
                        dst[p + go] = av_clip_uint8((r * DCT3X3_0_1 + b * DCT3X3_2_1) as i32);
                        dst[p + bo] = av_clip_uint8(
                            (r * DCT3X3_0_2 + g * DCT3X3_1_2 + b * DCT3X3_2_2) as i32,
                        );
                    }
                }
            }
            DctColor::Gbrp => {
                let linesize = frame.linesize[0].max(0) as usize;
                for y in 0..h {
                    for x in 0..w {
                        let i = y * linesize + x;
                        let r = self.cbuf[1][0][y * ss + x];
                        let g = self.cbuf[1][1][y * ss + x];
                        let b = self.cbuf[1][2][y * ss + x];
                        let (vr, vg, vb) = (
                            av_clip_uint8(
                                (r * DCT3X3_0_0 + g * DCT3X3_1_0 + b * DCT3X3_2_0) as i32,
                            ),
                            av_clip_uint8((r * DCT3X3_0_1 + b * DCT3X3_2_1) as i32),
                            av_clip_uint8(
                                (r * DCT3X3_0_2 + g * DCT3X3_1_2 + b * DCT3X3_2_2) as i32,
                            ),
                        );
                        frame.plane_mut(2)[i] = vr;
                        frame.plane_mut(0)[i] = vg;
                        frame.plane_mut(1)[i] = vb;
                    }
                }
            }
        }
    }

    fn filter_frame_impl(&mut self, link: &Link, mut frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure_link(link)?;
        }
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let matches = matches!(
            (d.name, self.color),
            ("rgb24", DctColor::Rgb) | ("bgr24", DctColor::Bgr) | ("gbrp", DctColor::Gbrp)
        );
        if !matches {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.color_decorrelation(&frame);
        for plane in 0..3 {
            self.filter_slice(plane);
        }
        self.color_correlation(&mut frame);
        Ok(frame)
    }
}

impl FilterInstance for DctDnoizFilter {
    fn name(&self) -> &str {
        "dctdnoiz"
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
        self.filter_frame_impl(link, frame)
    }
}
