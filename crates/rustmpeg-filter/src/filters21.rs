//! Filter batch 21: tinterlace, untile, w3fdif, xbr and yaepblur (wave-73).
//!
//! Clean-room ports of `libavfilter/vf_tinterlace.c` (which also defines the
//! legacy `interlace` filter), `libavfilter/vf_untile.c`,
//! `libavfilter/vf_w3fdif.c`, `libavfilter/vf_xbr.c` and
//! `libavfilter/vf_yaepblur.c` against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! The task named six candidate files: `vf_tinterlace.c`, `vf_transpose.c`
//! (with `vf_untile.c` as the fallback), `vf_vif.c` (with `vf_vignette.c` as
//! the fallback), `vf_w3fdif.c`, `vf_xbr.c` and `vf_yaepblur.c`. Checked
//! against `.rustmpeg/PROGRESS.json`:
//!
//! * `vf_transpose.c` is **DONE** (`rustmpeg-filter/src/filters2.rs`) and
//!   `vf_vignette.c` is **DONE** (`rustmpeg-filter/src/filters6.rs`), so the
//!   task's replacements apply: `vf_untile.c` is used.
//! * `vf_vif.c` is PENDING but is a two-input (`framesync`) *measurement*
//!   filter: it passes the reference frames through unchanged and its only
//!   result is a floating-point VIF score written to `av_log`. There is no
//!   pixel output to compare byte-exactly and this crate's graph model has
//!   no multi-input framesync support, so it was not selected.
//! * `vf_tinterlace.c`, `vf_untile.c`, `vf_w3fdif.c`, `vf_xbr.c` and
//!   `vf_yaepblur.c` are all PENDING and deterministic scalar filters.
//!
//! Final selection (exactly five): **tinterlace** (plus its `interlace`
//! alias from the same file), **untile**, **w3fdif**, **xbr**,
//! **yaepblur**.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `tinterlace`:
//!   - `mode` (int, default `merge` = 0, range 0..7 = `MODE_NB-1`, unit
//!     `mode`): `merge`=0, `drop_even`=1, `drop_odd`=2, `pad`=3,
//!     `interleave_top`=4, `interleave_bottom`=5, `interlacex2`=6,
//!     `mergex2`=7.
//!   - `flags` (flags, default 0, range 0..INT_MAX, unit `flags`):
//!     `low_pass_filter`/`vlpf`=1, `complex_filter`/`cvlpf`=2, `exact_tb`=4,
//!     `bypass_il`=8. `+`/`-` combine names (`vlpf+cvlpf`, `vlpf-cvlpf`).
//!   - Positional: `mode flags`.
//! * `interlace` (same `TInterlaceContext`):
//!   - `scan` (int, default `tff` = 0, range 0..1, unit `mode`): `tff`=0,
//!     `bff`=1.
//!   - `lowpass` (int, default `linear` = 1, range 0..2, unit `lowpass`):
//!     `off`=0, `linear`=1, `complex`=2.
//!   - Positional: `scan lowpass`.
//!   - `init()` maps `scan` to `mode += MODE_INTERLEAVE_TOP`, forces
//!     `bypass_il` and maps `lowpass` onto the `vlpf`/`cvlpf` flags.
//! * `untile`:
//!   - `layout` (image size, default `6x5`): tile grid, `av_parse_video_size`
//!     grammar (`WxH` or a named abbreviation such as `vga`, `hd1080`).
//!   - Positional: `layout`.
//! * `w3fdif`:
//!   - `filter` (int, default `complex` = 1, range 0..1, unit `filter`):
//!     `simple`=0, `complex`=1.
//!   - `mode` (int, default `field` = 1, range 0..1, unit `mode`):
//!     `frame`=0 (one output per input), `field`=1 (two outputs per input).
//!   - `parity` (int, default `auto` = -1, range -1..1, unit `parity`):
//!     `tff`=0, `bff`=1, `auto`=-1.
//!   - `deint` (int, default `all` = 0, range 0..1, unit `deint`):
//!     `all`=0, `interlaced`=1.
//!   - Positional: `filter mode parity deint`.
//! * `xbr`:
//!   - `n` (int, default 3, range 2..4): scale factor.
//!   - Positional: `n`.
//! * `yaepblur`:
//!   - `radius`/`r` (int, default 3, range 0..INT_MAX): window radius,
//!     clamped per frame to `AV_CEIL_RSHIFT(min(w, h), 1)`.
//!   - `planes`/`p` (int, default 1, range 0..0xF): plane bitmask.
//!   - `sigma`/`s` (int, default 128, range 1..INT_MAX): blur strength
//!     (parsed as `AV_OPT_TYPE_INT`, so `sigma=1.5` rounds to 2).
//!   - Positional: `radius planes sigma` (the `r`/`p`/`s` aliases are
//!     skipped by the shorthand, exactly like `avfilter.c:process_options`).
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `tinterlace`/`interlace`: `yuv410p yuv411p yuv420p yuv422p yuv440p
//!   yuv444p yuva420p yuva422p yuva444p gray yuvj420p yuvj422p yuvj444p
//!   yuvj440p` (the 8-bit members of `pix_fmts[]`; the 10/12-bit
//!   `yuv4xxp*`/`yuva4xxp*` members are rejected, see limits).
//! * `untile`: every format accepted by `ff_formats_pixdesc_filter(0,
//!   AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM |
//!   FF_PIX_FMT_FLAG_SW_FLAT_SUB)` - i.e. all descriptors without those
//!   flags. `FF_PIX_FMT_FLAG_SW_FLAT_SUB` is an internal flag absent from
//!   this crate's descriptor table, so the port rejects HWACCEL/BITSTREAM
//!   only.
//! * `w3fdif`: `yuv410p yuv411p yuv420p yuv422p yuv440p yuv444p yuvj444p
//!   yuvj440p yuvj422p yuvj420p yuvj411p yuva420p yuva422p yuva444p gbrp
//!   gbrap gray` (8-bit members of `pix_fmts[]`; the 9..16-bit members are
//!   rejected).
//! * `xbr`: a single format, `AV_PIX_FMT_0RGB32` (`0rgb`) - from
//!   `FILTER_SINGLE_PIXFMT`.
//! * `yaepblur`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray` (8-bit members of `pix_fmts[]`; the 9..16-bit members
//!   are rejected).
//!
//! # Port notes / limits
//!
//! * All five filters implement their 8-bit paths only. The 16-bit
//!   template paths (`lowpass_line_c_16`, `lowpass_line_complex_c_16` for
//!   tinterlace; `filter16_*`/`filter16_scale` for w3fdif;
//!   `pre_calculate_row_word`/`filter_slice_word` for yaepblur) are not
//!   ported; formats with a sample depth above 8 are rejected at configure
//!   time. `xbr` is natively 8-bit (`0rgb`).
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): `ff_slice_pos(total, 0, 1)` spans every row in
//!   w3fdif and yaepblur. `process_command` runtime option updates are not
//!   modelled by this crate's filter API; options apply at configure time.
//! * `tinterlace` buffers one frame (`cur`/`next`): the first input frame
//!   produces no output, and at EOF the last buffered frame is dropped
//!   (upstream has no `request_frame` drain). `pad` mode emits the *previous*
//!   frame padded with black on alternate lines. Multi-output/in-place
//!   behaviour is exposed through [`StreamFilter`]; the single-frame
//!   [`FilterInstance`] path returns the first output and
//!   `AVERROR(EAGAIN)` when the C filter would emit nothing.
//! * `tinterlace`'s `pad` black fill ports the relevant `drawutils.c` math
//!   for the 8-bit planar formats in `pix_fmts[]`: limited range fills
//!   Y=16, chroma=128; JPEG range fills Y=0, chroma=128; the alpha plane
//!   (yuva formats) is filled with 16 in both cases (the upstream
//!   `ff_draw_color` result for `rgba = {0,0,0,16}`). Both black buffers are
//!   always built (upstream only allocates the limited one for non-yuvj
//!   formats and would dereference NULL if a yuvj frame carried an
//!   explicit MPEG range tag).
//! * `tinterlace` reads `AVFilterLink.frame_rate`/`time_base` bookkeeping
//!   (`out->duration`, `preout_time_base`): [`Link`] carries no frame rate,
//!   so [`TInterlaceFilter`] exposes a public `frame_rate` field (default
//!   `0/1`) and the timestamp math is ported where possible; rawvideo
//!   output bytes do not depend on it.
//! * `tinterlace`'s `AVFrame.sample_aspect_ratio` update for merge/pad modes
//!   and the `out->duration` computation are ported (they need the public
//!   `frame_rate` field); the closed-caption FIFO is not modelled. The frame
//!   `color_range` tag is copied and read by `pad`.
//! * Option values use this crate's shared parser subset: plain numbers,
//!   unit-name constants and (for `tinterlace flags`) `+`/`-` combinations.
//!   `av_expr` arithmetic (`mode=1+2`) and the implicit `default`/`min`/
//!   `max`/`none`/`all` number aliases are not evaluated (the `flags` path
//!   does accept `none`/`all`/`default`/`min`/`max` like `write_number`).
//! * `untile` is a 1-to-N filter (`nb_frames = w * h` outputs per input).
//!   Its output frames are the input frame with shifted `data`/`data_offset`
//!   pointers and reduced width/height (no copy), exactly like upstream.
//!   [`Link`] has no `frame_rate`: [`UntileFilter`] exposes a public
//!   `frame_rate` field (default `0/1`), used for the output time-base and
//!   `dpts` computation only. `layout=none` is rejected: upstream parses it
//!   as `0x0` and then divides by zero in `init()`.
//! * `w3fdif` is a buffering filter with `prev`/`cur`/`next`: the first
//!   frame produces no output, and the upstream `request_frame` EOF drain
//!   (clone `next`, `pts = next->pts * 2 - cur->pts`, run one more cycle)
//!   is ported as [`StreamFilter::flush`]. In `field` mode two frames are
//!   emitted per input, in `frame` mode one. `deint=interlaced` reads
//!   `AV_FRAME_FLAG_INTERLACED` from the input frame flags.
//! * `xbr` builds the exact `rgbtoyuv[1 << 24]` lookup table of the C
//!   `init()` (64 MiB per filter instance) and uses the literal
//!   `FILT2`/`FILT3`/`FILT4` macro bodies translated to functions. Input
//!   rows are read with the upstream pointer index arithmetic (which never
//!   leaves the active row) instead of relying on frame padding.
//! * `yaepblur` always allocates the output frame (upstream reuses the input
//!   when it is writable; the result is byte-identical because every filtered
//!   plane is fully written). The summed-area tables are `u64` with C's
//!   wrapping arithmetic and the final store truncates to `u8` exactly like
//!   the C assignment (no clipping).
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
    av_gcd_q, av_image_fill_linesizes, av_mul_q, av_pix_fmt_count_planes, av_pix_fmt_desc_get,
    av_rescale_q, AVBuffer, AVFrame, AVRational, PixDesc, AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

const AVCOL_RANGE_JPEG: i32 = 2;

const AV_FRAME_FLAG_INTERLACED: i32 = rustmpeg_util::frame_flag::INTERLACED;
const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = rustmpeg_util::frame_flag::TOP_FIELD_FIRST;

const AV_TIME_BASE: i32 = 1_000_000;
const AV_TIME_BASE_Q: AVRational = AVRational {
    num: 1,
    den: AV_TIME_BASE,
};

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

/// `AV_OPT_TYPE_FLAGS` value parsing (`set_string_number` + `write_number`):
/// `+`/`-` prefixed names or numbers OR/AND-NOT into the accumulator. The C
/// validates each operand as an integral value in `[-1.5, 0xFFFFFFFF+0.5]`
/// (`llrint(d * 256) & 255 == 0`) instead of using the option's min/max and
/// stores the result in an `int` bit pattern.
fn parse_flags_opt(s: &str, names: &[(&str, i64)]) -> Result<i32, i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let mut acc: u32 = 0;
    let mut rest = text;
    while !rest.is_empty() {
        let bytes = rest.as_bytes();
        let cmd = if bytes[0] == b'+' || bytes[0] == b'-' {
            let c = bytes[0];
            rest = &rest[1..];
            Some(c)
        } else {
            None
        };
        let end = rest.find(['+', '-']).unwrap_or(rest.len());
        let tok = &rest[..end];
        let d: f64 = if let Some((_, v)) = names.iter().find(|(n, _)| *n == tok) {
            *v as f64
        } else {
            match tok {
                "none" => 0.0,
                "all" => -1.0,
                "default" => 0.0,
                "max" => f64::from(i32::MAX),
                "min" => 0.0,
                _ => tok.parse::<f64>().map_err(|_| EINVAL)?,
            }
        };
        if d < -1.5 || d > 4_294_967_295.5 || ((d * 256.0).round_ties_even() as i64) & 255 != 0 {
            return Err(EINVAL);
        }
        let operand = d.round_ties_even() as i64 as i32 as u32;
        match cmd {
            Some(b'+') => acc |= operand,
            Some(b'-') => acc &= !operand,
            _ => acc = operand,
        }
        rest = &rest[end..];
    }
    Ok(acc as i32)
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
        if i == start {
            (0, 0)
        } else {
            (sign * v, i)
        }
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

/// `av_clip(a, min, max)`.
fn av_clip(a: i32, min: i32, max: i32) -> i32 {
    if a < min {
        min
    } else if a > max {
        max
    } else {
        a
    }
}

/// `av_clip_uint8(a)` value (as `i32`, 0..255).
fn av_clip_uint8(a: i32) -> i32 {
    if a & !0xff != 0 {
        (!a) >> 31
    } else {
        a
    }
}

/// `ff_slice_pos(total, jobnr, nb_jobs)` (libavfilter/filters.h).
fn slice_pos(total: i32, jobnr: i32, nb_jobs: i32) -> i32 {
    (i64::from(total) * i64::from(jobnr) / i64::from(nb_jobs)) as i32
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

fn plane_need(ls: usize, w: usize, h: usize) -> usize {
    if h == 0 {
        0
    } else {
        (h - 1) * ls + w
    }
}

/// Allocate a zeroed video frame with tight linesizes.
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    if w <= 0 || h <= 0 {
        return Err(EINVAL);
    }
    let d = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
    let linesizes = av_image_fill_linesizes(fmt, w).map_err(|_| EINVAL)?;
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    for p in 0..plane_count(&d) {
        let (_, ph) = plane_dims(&d, w, h, p);
        let size = linesizes[p].max(0) as usize * ph;
        f.linesize[p] = linesizes[p];
        f.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; size]));
    }
    Ok(f)
}

/// `av_frame_copy_props` subset: timestamp/flag/colour bookkeeping.
fn copy_frame_props(dst: &mut AVFrame, src: &AVFrame) {
    dst.pts = src.pts;
    dst.pkt_dts = src.pkt_dts;
    dst.time_base = src.time_base;
    dst.sample_aspect_ratio = src.sample_aspect_ratio;
    dst.flags = src.flags;
    dst.color_range = src.color_range;
    dst.color_primaries = src.color_primaries;
    dst.color_trc = src.color_trc;
    dst.colorspace = src.colorspace;
    dst.chroma_location = src.chroma_location;
    dst.duration = src.duration;
    dst.best_effort_timestamp = src.best_effort_timestamp;
    dst.alpha_mode = src.alpha_mode;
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

/// Copy `rows` rows of `row_bytes` bytes between frame planes with
/// independent strides (`av_image_copy_plane`).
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
    if src_ls < row_bytes || dst_ls < row_bytes {
        return Err(AVERROR_INVALIDDATA);
    }
    let sdata = src.plane(sp);
    if sdata.len() < plane_need(src_ls, row_bytes, (rows - 1) * src_step + 1) + src_y0 * src_ls {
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

// ============================================================== tinterlace

const TINTERLACE_FLAG_VLPF: i32 = 1;
const TINTERLACE_FLAG_CVLPF: i32 = 2;
const TINTERLACE_FLAG_EXACT_TB: i32 = 4;
const TINTERLACE_FLAG_BYPASS_IL: i32 = 8;

const MODE_MERGE: i32 = 0;
const MODE_DROP_EVEN: i32 = 1;
const MODE_DROP_ODD: i32 = 2;
const MODE_PAD: i32 = 3;
const MODE_INTERLEAVE_TOP: i32 = 4;
const MODE_INTERLEAVE_BOTTOM: i32 = 5;
const MODE_INTERLACEX2: i32 = 6;
const MODE_MERGEX2: i32 = 7;
const MODE_NB: i32 = 8;

const VLPF_OFF: i32 = 0;
const VLPF_LIN: i32 = 1;
const VLPF_CMP: i32 = 2;

const FIELD_UPPER: i32 = 0;
const FIELD_LOWER: i32 = 1;
const FIELD_UPPER_AND_LOWER: i32 = 2;

const TINTERLACE_MODE_NAMES: &[(&str, i64)] = &[
    ("merge", MODE_MERGE as i64),
    ("drop_even", MODE_DROP_EVEN as i64),
    ("drop_odd", MODE_DROP_ODD as i64),
    ("pad", MODE_PAD as i64),
    ("interleave_top", MODE_INTERLEAVE_TOP as i64),
    ("interleave_bottom", MODE_INTERLEAVE_BOTTOM as i64),
    ("interlacex2", MODE_INTERLACEX2 as i64),
    ("mergex2", MODE_MERGEX2 as i64),
];

const INTERLACE_SCAN_NAMES: &[(&str, i64)] = &[("tff", 0), ("bff", 1)];
const INTERLACE_LOWPASS_NAMES: &[(&str, i64)] = &[
    ("off", VLPF_OFF as i64),
    ("linear", VLPF_LIN as i64),
    ("complex", VLPF_CMP as i64),
];

const TINTERLACE_FLAG_NAMES: &[(&str, i64)] = &[
    ("low_pass_filter", TINTERLACE_FLAG_VLPF as i64),
    ("vlpf", TINTERLACE_FLAG_VLPF as i64),
    ("complex_filter", TINTERLACE_FLAG_CVLPF as i64),
    ("cvlpf", TINTERLACE_FLAG_CVLPF as i64),
    ("exact_tb", TINTERLACE_FLAG_EXACT_TB as i64),
    ("bypass_il", TINTERLACE_FLAG_BYPASS_IL as i64),
];

/// `tinterlace`'s 8-bit pixel format list.
const TINTERLACE_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuva420p", "yuva422p",
    "yuva444p", "gray", "yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p",
];

/// Full-scale (JPEG range) formats: `FULL_SCALE_YUVJ_FORMATS`.
const FULL_SCALE_YUVJ_FORMATS: &[&str] = &["yuvj420p", "yuvj422p", "yuvj444p", "yuvj440p"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lowpass {
    Off,
    Linear,
    Complex,
}

/// `lowpass_line_c`: `0.5 * current + 0.25 * above + 0.25 * below`.
fn lowpass_line_c(
    dst: &mut [u8],
    width: usize,
    src: &[u8],
    src_off: usize,
    mref: isize,
    pref: isize,
) -> Result<(), i32> {
    let at = |i: usize, ref_off: isize| -> Result<u8, i32> {
        let idx = src_off as isize + i as isize + ref_off;
        if idx < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        src.get(idx as usize).copied().ok_or(AVERROR_INVALIDDATA)
    };
    for i in 0..width {
        let cur = at(i, 0)?;
        let a = at(i, mref)?;
        let b = at(i, pref)?;
        dst[i] = ((1 + u32::from(cur) + u32::from(cur) + u32::from(a) + u32::from(b)) >> 2) as u8;
    }
    Ok(())
}

/// `lowpass_line_complex_c`.
fn lowpass_line_complex_c(
    dst: &mut [u8],
    width: usize,
    src: &[u8],
    src_off: usize,
    mref: isize,
    pref: isize,
) -> Result<(), i32> {
    let at = |i: usize, ref_off: isize| -> Result<u8, i32> {
        let idx = src_off as isize + i as isize + ref_off;
        if idx < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        src.get(idx as usize).copied().ok_or(AVERROR_INVALIDDATA)
    };
    for i in 0..width {
        let cur = at(i, 0)?;
        let above = at(i, mref)?;
        let below = at(i, pref)?;
        let above2 = at(i, mref * 2)?;
        let below2 = at(i, pref * 2)?;
        let src_x = i32::from(cur) << 1;
        let src_ab = i32::from(above) + i32::from(below);
        let mut d = av_clip_uint8(
            (4 + ((i32::from(cur) + src_x + src_ab) << 1) - i32::from(above2) - i32::from(below2))
                >> 3,
        ) as u8;
        if src_ab > src_x {
            if d < cur {
                d = cur;
            }
        } else if d > cur {
            d = cur;
        }
        dst[i] = d;
    }
    Ok(())
}

/// `copy_picture_field` of `vf_tinterlace.c` (8-bit path).
#[allow(clippy::too_many_arguments)]
fn copy_picture_field(
    lowpass: Lowpass,
    dst: &mut AVFrame,
    dst_linesize: &[i32],
    src: &AVFrame,
    src_linesize: &[i32],
    format: i32,
    w: i32,
    src_h: i32,
    src_field: i32,
    interleave: bool,
    dst_field: i32,
) -> Result<(), i32> {
    let desc = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
    let hsub = desc.log2_chroma_w;
    let vsub = desc.log2_chroma_h;
    let k: i32 = if src_field == FIELD_UPPER_AND_LOWER {
        1
    } else {
        2
    };

    for plane in 0..desc.nb_components.max(0) as usize {
        let mut lines = if plane == 1 || plane == 2 {
            ceil_rshift(src_h, vsub)
        } else {
            src_h
        };
        let cols = if plane == 1 || plane == 2 {
            ceil_rshift(w, hsub)
        } else {
            w
        };
        if plane >= 4 {
            break;
        }
        let dst_ls = dst_linesize[plane];
        let src_ls = src_linesize[plane];
        if dst_ls < 0 || src_ls < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src_step = src_ls as usize * k as usize;
        let dst_step = dst_ls as usize * if interleave { 2 } else { 1 };
        lines = (lines + i32::from(src_field == FIELD_UPPER)) / k;
        if lines <= 0 || cols <= 0 {
            continue;
        }
        let src_row0 = usize::from(src_field == FIELD_LOWER);
        let dst_row0 = usize::from(interleave && dst_field == FIELD_LOWER);

        match lowpass {
            Lowpass::Off => {
                copy_plane_rows(
                    dst,
                    plane,
                    dst_row0,
                    if interleave { 2 } else { 1 },
                    src,
                    plane,
                    src_row0,
                    k as usize,
                    cols as usize,
                    lines as usize,
                )?;
            }
            lp => {
                let complex = lp == Lowpass::Complex;
                let x = i32::from(complex);
                let sdata = src.plane(plane);
                let ddata = dst.plane_mut(plane);
                let src_ls_u = src_ls as usize;
                let mut h = lines;
                let mut so = src_row0 * src_ls_u;
                let mut dofs = dst_row0 * dst_ls as usize;
                while h > 0 {
                    let mut pref = src_ls as isize;
                    let mut mref = -pref;
                    if h >= lines - x {
                        mref = 0;
                    } else if h <= 1 + x {
                        pref = 0;
                    }
                    if complex {
                        lowpass_line_complex_c(
                            &mut ddata[dofs..],
                            cols as usize,
                            sdata,
                            so,
                            mref,
                            pref,
                        )?;
                    } else {
                        lowpass_line_c(&mut ddata[dofs..], cols as usize, sdata, so, mref, pref)?;
                    }
                    dofs += dst_step;
                    so += src_step;
                    h -= 1;
                }
            }
        }
    }
    Ok(())
}

fn black_plane_value(desc: &PixDesc, plane: usize, full: bool) -> u8 {
    if plane == 0 {
        if full {
            0
        } else {
            16
        }
    } else if is_alpha_plane(desc, plane) {
        16
    } else {
        128
    }
}

/// `vf_tinterlace.c` (and the legacy `interlace` filter from the same file).
pub struct TInterlaceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub mode: i32,
    pub flags: i32,
    /// Legacy `interlace` options.
    pub scan: i32,
    pub lowpass: i32,
    /// Input link frame rate (`AVFilterLink.frame_rate`); [`Link`] does not
    /// carry it.
    pub frame_rate: AVRational,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
    frames_in: u64,
    frames_out: u64,
    format: i32,
    w: i32,
    h: i32,
    out_w: i32,
    out_h: i32,
    preout_time_base: AVRational,
    out_time_base: AVRational,
    out_frame_rate: AVRational,
    black: [Option<AVFrame>; 2],
    is_alias: bool,
    configured: bool,
}

impl TInterlaceFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, false)
    }

    /// The legacy `interlace` filter (`scan`/`lowpass` options).
    pub fn parse_interlace(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_impl(args, true)
    }

    fn new(is_alias: bool) -> Self {
        Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            flags: 0,
            scan: 0,
            lowpass: VLPF_LIN,
            frame_rate: AVRational::new(0, 1),
            cur: None,
            next: None,
            frames_in: 0,
            frames_out: 0,
            format: -1,
            w: 0,
            h: 0,
            out_w: 0,
            out_h: 0,
            preout_time_base: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            out_frame_rate: AVRational::new(0, 1),
            black: [None, None],
            is_alias,
            configured: false,
        }
    }

    fn parse_impl(args: &str, is_alias: bool) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self::new(is_alias));
        if is_alias {
            walk_opts(args, &["scan", "lowpass"], |key, val| {
                match key {
                    "scan" => {
                        s.scan = parse_int_named(val, INTERLACE_SCAN_NAMES, 0.0, 1.0)? as i32;
                    }
                    "lowpass" => {
                        s.lowpass = parse_int_named(val, INTERLACE_LOWPASS_NAMES, 0.0, 2.0)? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            })?;
            // init_interlace(): the `scan` option writes into `mode`.
            s.mode = s.scan;
            if s.mode <= 1 {
                s.mode += MODE_INTERLEAVE_TOP;
            }
            s.flags |= TINTERLACE_FLAG_BYPASS_IL;
            if s.lowpass == VLPF_LIN {
                s.flags |= TINTERLACE_FLAG_VLPF;
            }
            if s.lowpass == VLPF_CMP {
                s.flags |= TINTERLACE_FLAG_CVLPF;
            }
        } else {
            walk_opts(args, &["mode", "flags"], |key, val| {
                match key {
                    "mode" => {
                        s.mode =
                            parse_int_named(val, TINTERLACE_MODE_NAMES, 0.0, (MODE_NB - 1) as f64)?
                                as i32;
                    }
                    "flags" => {
                        s.flags = parse_flags_opt(val, TINTERLACE_FLAG_NAMES)?;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            })?;
        }
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, TINTERLACE_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.out_w = link.w;
        self.out_h = match self.mode {
            MODE_MERGE | MODE_PAD | MODE_MERGEX2 => link.h * 2,
            _ => link.h,
        };
        self.preout_time_base = link.time_base;
        self.out_time_base = link.time_base;
        if self.mode == MODE_INTERLACEX2 {
            self.preout_time_base.den *= 2;
            self.out_time_base = av_mul_q(link.time_base, AVRational::new(1, 2));
        } else if self.mode == MODE_MERGEX2 {
            self.out_time_base = link.time_base;
        } else if self.mode != MODE_PAD {
            self.out_time_base = av_mul_q(link.time_base, AVRational::new(2, 1));
        }
        self.out_frame_rate = match self.mode {
            MODE_INTERLACEX2 => av_mul_q(self.frame_rate, AVRational::new(2, 1)),
            MODE_MERGEX2 | MODE_PAD => self.frame_rate,
            _ => av_mul_q(self.frame_rate, AVRational::new(1, 2)),
        };
        // config_out_props(): low-pass flags only apply to interleave modes.
        if self.flags & (TINTERLACE_FLAG_VLPF | TINTERLACE_FLAG_CVLPF) != 0
            && !(self.mode == MODE_INTERLEAVE_TOP || self.mode == MODE_INTERLEAVE_BOTTOM)
        {
            self.flags &= !(TINTERLACE_FLAG_VLPF | TINTERLACE_FLAG_CVLPF);
        }
        // MODE_PAD: build both black frames (limited / full range).
        if self.mode == MODE_PAD {
            for full in 0..2usize {
                let mut bf = alloc_video_frame(self.format, self.out_w, self.out_h)?;
                let n = plane_count(&desc);
                for p in 0..n {
                    let v = black_plane_value(&desc, p, full == 1);
                    let data = bf.plane_mut(p);
                    data.fill(v);
                }
                self.black[full] = Some(bf);
            }
        }
        self.configured = true;
        Ok(())
    }

    fn lowpass_mode(&self) -> Lowpass {
        if self.flags & TINTERLACE_FLAG_CVLPF != 0 {
            Lowpass::Complex
        } else if self.flags & TINTERLACE_FLAG_VLPF != 0 {
            Lowpass::Linear
        } else {
            Lowpass::Off
        }
    }

    /// One `filter_frame()` step; returns the frames the C pushes.
    fn step(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        // frame_count_out as seen *inside* AVFilterPad.filter_frame: the
        // framework decrements it before the callback (0-based).
        let n_in = self.frames_in;
        self.frames_in += 1;
        self.cur = self.next.take();
        self.next = Some(frame);
        if self.cur.is_none() {
            return Ok(Vec::new());
        }
        let mode = self.mode;
        let lp = self.lowpass_mode();
        let flags = self.flags;
        let fmt = self.format;
        let w = self.w;
        let h = self.h;
        let out_w = self.out_w;
        let out_h = self.out_h;
        let desc = av_pix_fmt_desc_get(fmt).ok_or(EINVAL)?;
        let mut outs: Vec<AVFrame> = Vec::new();

        match mode {
            MODE_MERGEX2 | MODE_MERGE => {
                let mut out = alloc_video_frame(fmt, out_w, out_h)?;
                copy_frame_props(&mut out, self.cur.as_ref().unwrap());
                out.height = out_h;
                out.flags |= AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST;
                out.sample_aspect_ratio = av_mul_q(
                    self.cur.as_ref().unwrap().sample_aspect_ratio,
                    AVRational::new(2, 1),
                );
                let ls = out.linesize;
                let first_field = if mode == MODE_MERGEX2 {
                    if (1 + n_in) & 1 != 0 {
                        FIELD_LOWER
                    } else {
                        FIELD_UPPER
                    }
                } else {
                    FIELD_UPPER
                };
                let cur_ls = self.cur.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.cur.as_ref().unwrap(),
                    &cur_ls,
                    fmt,
                    w,
                    h,
                    FIELD_UPPER_AND_LOWER,
                    true,
                    first_field,
                )?;
                let second_field = if mode == MODE_MERGEX2 {
                    if (1 + n_in) & 1 != 0 {
                        FIELD_UPPER
                    } else {
                        FIELD_LOWER
                    }
                } else {
                    FIELD_LOWER
                };
                let next_ls = self.next.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.next.as_ref().unwrap(),
                    &next_ls,
                    fmt,
                    w,
                    h,
                    FIELD_UPPER_AND_LOWER,
                    true,
                    second_field,
                )?;
                if mode != MODE_MERGEX2 {
                    self.next = None;
                }
                outs.push(out);
            }
            MODE_DROP_ODD | MODE_DROP_EVEN => {
                let out = if mode == MODE_DROP_EVEN {
                    self.cur.as_ref().unwrap().clone_ref()
                } else {
                    self.next.as_ref().unwrap().clone_ref()
                };
                self.next = None;
                outs.push(out);
            }
            MODE_PAD => {
                let mut out = alloc_video_frame(fmt, out_w, out_h)?;
                copy_frame_props(&mut out, self.cur.as_ref().unwrap());
                out.height = out_h;
                out.sample_aspect_ratio = av_mul_q(
                    self.cur.as_ref().unwrap().sample_aspect_ratio,
                    AVRational::new(2, 1),
                );
                let field = if (1 + self.frames_out as i64) & 1 != 0 {
                    FIELD_UPPER
                } else {
                    FIELD_LOWER
                };
                let full = out.color_range == AVCOL_RANGE_JPEG
                    || FULL_SCALE_YUVJ_FORMATS.contains(&desc.name);
                let ls = out.linesize;
                let cur_ls = self.cur.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.cur.as_ref().unwrap(),
                    &cur_ls,
                    fmt,
                    w,
                    h,
                    FIELD_UPPER_AND_LOWER,
                    true,
                    field,
                )?;
                let bframe = self.black[usize::from(full)].as_ref().ok_or(EINVAL)?;
                let bls = bframe.linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    bframe,
                    &bls,
                    fmt,
                    w,
                    h,
                    FIELD_UPPER_AND_LOWER,
                    true,
                    if field == FIELD_UPPER {
                        FIELD_LOWER
                    } else {
                        FIELD_UPPER
                    },
                )?;
                outs.push(out);
            }
            MODE_INTERLEAVE_TOP | MODE_INTERLEAVE_BOTTOM => {
                if flags & TINTERLACE_FLAG_BYPASS_IL != 0
                    && self.cur.as_ref().unwrap().flags & AV_FRAME_FLAG_INTERLACED != 0
                {
                    let mut out = self.cur.as_ref().unwrap().clone_ref();
                    out.pts /= 2;
                    self.frames_out += 1;
                    return Ok(vec![out]);
                }
                let tff = mode == MODE_INTERLEAVE_TOP;
                let mut out = alloc_video_frame(fmt, out_w, out_h)?;
                copy_frame_props(&mut out, self.cur.as_ref().unwrap());
                out.flags |= AV_FRAME_FLAG_INTERLACED;
                if tff {
                    out.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
                } else {
                    out.flags &= !AV_FRAME_FLAG_TOP_FIELD_FIRST;
                }
                let ls = out.linesize;
                let cur_ls = self.cur.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.cur.as_ref().unwrap(),
                    &cur_ls,
                    fmt,
                    w,
                    h,
                    if tff { FIELD_UPPER } else { FIELD_LOWER },
                    true,
                    if tff { FIELD_UPPER } else { FIELD_LOWER },
                )?;
                let next_ls = self.next.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.next.as_ref().unwrap(),
                    &next_ls,
                    fmt,
                    w,
                    h,
                    if tff { FIELD_LOWER } else { FIELD_UPPER },
                    true,
                    if tff { FIELD_LOWER } else { FIELD_UPPER },
                )?;
                self.next = None;
                outs.push(out);
            }
            MODE_INTERLACEX2 => {
                // output current frame first
                let mut out = self.cur.as_ref().unwrap().clone_ref();
                out.flags |= AV_FRAME_FLAG_INTERLACED;
                if out.pts != AV_NOPTS_VALUE {
                    out.pts *= 2;
                }
                outs.push(out);

                // output mix of current and next frame
                let tff = self.next.as_ref().unwrap().flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0;
                let mut out = alloc_video_frame(fmt, out_w, out_h)?;
                copy_frame_props(&mut out, self.next.as_ref().unwrap());
                out.flags |= AV_FRAME_FLAG_INTERLACED;
                if tff {
                    out.flags &= !AV_FRAME_FLAG_TOP_FIELD_FIRST;
                } else {
                    out.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
                }
                let cur_pts = self.cur.as_ref().unwrap().pts;
                let next_pts = self.next.as_ref().unwrap().pts;
                out.pts = if next_pts != AV_NOPTS_VALUE && cur_pts != AV_NOPTS_VALUE {
                    cur_pts + next_pts
                } else {
                    AV_NOPTS_VALUE
                };
                let ls = out.linesize;
                let cur_ls = self.cur.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.cur.as_ref().unwrap(),
                    &cur_ls,
                    fmt,
                    w,
                    h,
                    if tff { FIELD_LOWER } else { FIELD_UPPER },
                    true,
                    if tff { FIELD_LOWER } else { FIELD_UPPER },
                )?;
                let next_ls = self.next.as_ref().unwrap().linesize;
                copy_picture_field(
                    lp,
                    &mut out,
                    &ls,
                    self.next.as_ref().unwrap(),
                    &next_ls,
                    fmt,
                    w,
                    h,
                    if tff { FIELD_UPPER } else { FIELD_LOWER },
                    true,
                    if tff { FIELD_UPPER } else { FIELD_LOWER },
                )?;
                outs.push(out);
            }
            _ => return Err(EINVAL),
        }

        let n_out = outs.len();
        for (idx, out) in outs.iter_mut().enumerate() {
            out.pts = av_rescale_q(out.pts, self.preout_time_base, self.out_time_base);
            // The C assigns duration to the last frame pushed by the switch.
            if idx + 1 == n_out {
                out.duration = av_rescale_q(
                    1,
                    AVRational::new(self.out_frame_rate.den, self.out_frame_rate.num),
                    self.out_time_base,
                );
            }
        }
        self.frames_out += outs.len() as u64;
        Ok(outs)
    }
}

impl FilterInstance for TInterlaceFilter {
    fn name(&self) -> &str {
        if self.is_alias {
            "interlace"
        } else {
            "tinterlace"
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(TINTERLACE_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = self.step(frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for TInterlaceFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.step(frame)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // vf_tinterlace.c has no request_frame drain.
        Ok(Vec::new())
    }
}

// ================================================================== untile

/// `vf_untile.c` - untile a frame into a sequence of frames.
pub struct UntileFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub layout_w: u32,
    pub layout_h: u32,
    current: u32,
    nb_frames: u32,
    frame: Option<AVFrame>,
    pts: i64,
    dpts: i64,
    max_step: [i32; 4],
    /// Input link frame rate (`AVFilterLink.frame_rate`); [`Link`] does not
    /// carry it.
    pub frame_rate: AVRational,
    out_time_base: AVRational,
    format: i32,
    out_w: i32,
    out_h: i32,
    configured: bool,
}

impl UntileFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            layout_w: 6,
            layout_h: 5,
            current: 0,
            nb_frames: 0,
            frame: None,
            pts: 0,
            dpts: 0,
            max_step: [0; 4],
            frame_rate: AVRational::new(0, 1),
            out_time_base: AVRational::new(0, 1),
            format: -1,
            out_w: 0,
            out_h: 0,
            configured: false,
        });
        walk_opts(args, &["layout"], |key, val| {
            match key {
                "layout" => {
                    let (w, h) = parse_video_size(val)?;
                    s.layout_w = w as u32;
                    s.layout_h = h as u32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init()
        if s.layout_h != 0 && s.layout_w > u32::MAX / s.layout_h {
            return Err(EINVAL);
        }
        s.nb_frames = s.layout_w.wrapping_mul(s.layout_h);
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if desc.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM) != 0 {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        let w = self.layout_w as i64;
        let h = self.layout_h as i64;
        if w == 0 || h == 0 {
            return Err(EINVAL);
        }
        if i64::from(link.w) % (w << desc.log2_chroma_w) != 0
            || i64::from(link.h) % (h << desc.log2_chroma_h) != 0
        {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.out_w = link.w / self.layout_w as i32;
        self.out_h = link.h / self.layout_h as i32;
        self.max_step = desc.max_step;

        // config_output() time-base bookkeeping.
        let in_tb = link.time_base;
        let out_frame_rate = av_mul_q(self.frame_rate, AVRational::new(self.nb_frames as i32, 1));
        let dt = if out_frame_rate.num != 0 {
            AVRational::new(out_frame_rate.den, out_frame_rate.num)
        } else {
            av_mul_q(in_tb, AVRational::new(1, self.nb_frames as i32))
        };
        self.out_time_base = av_gcd_q(in_tb, dt, AV_TIME_BASE / 2, AV_TIME_BASE_Q);
        self.dpts = av_rescale_q(1, dt, self.out_time_base);
        self.configured = true;
        Ok(())
    }

    fn step(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        if self.frame.is_none() {
            self.pts = av_rescale_q(frame.pts, link.time_base, self.out_time_base);
            self.frame = Some(frame);
        }
        let base = self.frame.as_ref().ok_or(EINVAL)?.clone_ref();
        let mut outs = Vec::with_capacity(self.nb_frames as usize);
        for _ in 0..self.nb_frames {
            let mut out = base.clone_ref();
            let x = self.out_w * (self.current % self.layout_w) as i32;
            let y = self.out_h * (self.current / self.layout_w) as i32;
            out.width = self.out_w;
            out.height = self.out_h;
            out.data_offset[0] +=
                y as usize * out.linesize[0] as usize + x as usize * self.max_step[0] as usize;
            let desc = av_pix_fmt_desc_get(self.format).ok_or(EINVAL)?;
            if desc.flags & AV_PIX_FMT_FLAG_PALETTE == 0 {
                for i in 1..3usize {
                    if out.plane_exists(i) {
                        out.data_offset[i] += (y >> desc.log2_chroma_h) as usize
                            * out.linesize[i] as usize
                            + (x >> desc.log2_chroma_w) as usize * self.max_step[i] as usize;
                    }
                }
            }
            if out.plane_exists(3) {
                out.data_offset[3] +=
                    y as usize * out.linesize[3] as usize + x as usize * self.max_step[3] as usize;
            }
            out.pts = self.pts;
            self.pts += self.dpts;
            self.current = if self.current + 1 == self.nb_frames {
                0
            } else {
                self.current + 1
            };
            outs.push(out);
        }
        self.frame = None;
        Ok(outs)
    }
}

impl FilterInstance for UntileFilter {
    fn name(&self) -> &str {
        "untile"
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
                if d.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM) == 0 {
                    out.push(fmt);
                }
            }
        }
        out
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = self.step(link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for UntileFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.step(link, frame)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================= w3fdif

const W3FDIF_FILTER_NAMES: &[(&str, i64)] = &[("simple", 0), ("complex", 1)];
const W3FDIF_MODE_NAMES: &[(&str, i64)] = &[("frame", 0), ("field", 1)];
const W3FDIF_PARITY_NAMES: &[(&str, i64)] = &[("tff", 0), ("bff", 1), ("auto", -1)];
const W3FDIF_DEINT_NAMES: &[(&str, i64)] = &[("all", 0), ("interlaced", 1)];

/// 8-bit members of `vf_w3fdif.c`'s `pix_fmts[]`.
const W3FDIF_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj444p", "yuvj440p",
    "yuvj422p", "yuvj420p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p", "gbrp", "gbrap",
    "gray",
];

const N_COEF_LF: [usize; 2] = [2, 4];
const COEF_LF: [[i16; 4]; 2] = [[16384, 16384, 0, 0], [-852, 17236, 17236, -852]];
const N_COEF_HF: [usize; 2] = [3, 5];
const COEF_HF: [[i16; 5]; 2] = [[-2048, 4096, -2048, 0, 0], [1016, -3801, 5570, -3801, 1016]];

/// `vf_w3fdif.c` - apply Martin Weston three field deinterlace.
pub struct W3fdifFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub filter: i32,
    pub mode: i32,
    pub parity: i32,
    pub deint: i32,
    field: i32,
    eof: bool,
    prev: Option<AVFrame>,
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
    linesize: [i32; 4],
    planeheight: [i32; 4],
    nb_planes: usize,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

fn filter_simple_low(work: &mut [i32], cur: &[&[u8]], coef: &[i16]) {
    for i in 0..work.len() {
        work[i] =
            i32::from(cur[0][i]) * i32::from(coef[0]) + i32::from(cur[1][i]) * i32::from(coef[1]);
    }
}

fn filter_complex_low(work: &mut [i32], cur: &[&[u8]], coef: &[i16]) {
    for i in 0..work.len() {
        work[i] = i32::from(cur[0][i]) * i32::from(coef[0])
            + i32::from(cur[1][i]) * i32::from(coef[1])
            + i32::from(cur[2][i]) * i32::from(coef[2])
            + i32::from(cur[3][i]) * i32::from(coef[3]);
    }
}

fn filter_simple_high(work: &mut [i32], cur: &[&[u8]], adj: &[&[u8]], coef: &[i16]) {
    for i in 0..work.len() {
        work[i] += i32::from(cur[0][i]) * i32::from(coef[0]);
        work[i] += i32::from(adj[0][i]) * i32::from(coef[0]);
        work[i] += i32::from(cur[1][i]) * i32::from(coef[1]);
        work[i] += i32::from(adj[1][i]) * i32::from(coef[1]);
        work[i] += i32::from(cur[2][i]) * i32::from(coef[2]);
        work[i] += i32::from(adj[2][i]) * i32::from(coef[2]);
    }
}

fn filter_complex_high(work: &mut [i32], cur: &[&[u8]], adj: &[&[u8]], coef: &[i16]) {
    for i in 0..work.len() {
        for j in 0..5 {
            work[i] += i32::from(cur[j][i]) * i32::from(coef[j]);
            work[i] += i32::from(adj[j][i]) * i32::from(coef[j]);
        }
    }
}

fn filter_scale(out: &mut [u8], work: &[i32]) {
    for j in 0..out.len() {
        out[j] = (av_clip(work[j], 0, 255 * 256 * 128) >> 15) as u8;
    }
}

impl W3fdifFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            filter: 1,
            mode: 1,
            parity: -1,
            deint: 0,
            field: 0,
            eof: false,
            prev: None,
            cur: None,
            next: None,
            linesize: [0; 4],
            planeheight: [0; 4],
            nb_planes: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["filter", "mode", "parity", "deint"], |key, val| {
            match key {
                "filter" => {
                    s.filter = parse_int_named(val, W3FDIF_FILTER_NAMES, 0.0, 1.0)? as i32;
                }
                "mode" => s.mode = parse_int_named(val, W3FDIF_MODE_NAMES, 0.0, 1.0)? as i32,
                "parity" => {
                    s.parity = parse_int_named(val, W3FDIF_PARITY_NAMES, -1.0, 1.0)? as i32;
                }
                "deint" => s.deint = parse_int_named(val, W3FDIF_DEINT_NAMES, 0.0, 1.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, W3FDIF_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if link.h < 3 {
            return Err(EINVAL);
        }
        let ls = av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.linesize = ls;
        self.planeheight[1] = ceil_rshift(link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        if self.planeheight[1] < 2 {
            return Err(EINVAL);
        }
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.configured = true;
        Ok(())
    }

    /// `deinterlace_plane_slice` for one plane with a single job.
    fn deinterlace_plane(
        &self,
        out: &mut AVFrame,
        cur: &AVFrame,
        adj: &AVFrame,
        plane: usize,
    ) -> Result<(), i32> {
        let linesize = self.linesize[plane].max(0) as usize;
        let height = self.planeheight[plane];
        let filter = self.filter as usize;
        let cur_ls = cur.linesize[plane].max(0) as usize;
        let adj_ls = adj.linesize[plane].max(0) as usize;
        let cur_data = cur.plane(plane);
        let adj_data = adj.plane(plane);
        let dst_data = out.plane_mut(plane);
        if height <= 0 || linesize == 0 {
            return Ok(());
        }
        let interlaced = cur.flags & AV_FRAME_FLAG_INTERLACED != 0;
        let rhs = if self.parity == -1 {
            if interlaced {
                i32::from(cur.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0)
            } else {
                1
            }
        } else {
            self.parity ^ 1
        };
        let tff = i32::from(self.field == rhs);

        // ff_filter_execute(..., FFMIN(planeheight[1], nb_threads)) with a
        // single thread: one job spanning the whole plane.
        let start = slice_pos(height, 0, 1);
        let end = slice_pos(height, 1, 1);

        // copy unchanged the lines of the field
        let mut y_out = start + (tff ^ (start & 1));
        while y_out < end {
            let so = y_out as usize * cur_ls;
            let dofs = y_out as usize * linesize;
            if so + linesize > cur_data.len() || dofs + linesize > dst_data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            dst_data[dofs..dofs + linesize].copy_from_slice(&cur_data[so..so + linesize]);
            y_out += 2;
        }

        // interpolate other lines of the field
        let mut y_out = start + ((1 - tff) ^ (start & 1));
        let n_lf = N_COEF_LF[filter];
        let n_hf = N_COEF_HF[filter];
        let mut work = vec![0i32; linesize];
        while y_out < end {
            let mut cur_rows: Vec<&[u8]> = Vec::with_capacity(5);
            for j in 0..n_lf {
                let mut y_in = (y_out + 1) + (j as i32 * 2) - n_lf as i32;
                while y_in < 0 {
                    y_in += 2;
                }
                while y_in >= height {
                    y_in -= 2;
                }
                let o = y_in as usize * cur_ls;
                if o + linesize > cur_data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                cur_rows.push(&cur_data[o..o + linesize]);
            }
            match n_lf {
                2 => filter_simple_low(&mut work, &cur_rows, &COEF_LF[filter]),
                4 => filter_complex_low(&mut work, &cur_rows, &COEF_LF[filter]),
                _ => return Err(EINVAL),
            }

            let mut cur_rows: Vec<&[u8]> = Vec::with_capacity(5);
            let mut adj_rows: Vec<&[u8]> = Vec::with_capacity(5);
            for j in 0..n_hf {
                let mut y_in = (y_out + 1) + (j as i32 * 2) - n_hf as i32;
                while y_in < 0 {
                    y_in += 2;
                }
                while y_in >= height {
                    y_in -= 2;
                }
                let o = y_in as usize * cur_ls;
                let ao = y_in as usize * adj_ls;
                if o + linesize > cur_data.len() || ao + linesize > adj_data.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                cur_rows.push(&cur_data[o..o + linesize]);
                adj_rows.push(&adj_data[ao..ao + linesize]);
            }
            match n_hf {
                3 => filter_simple_high(&mut work, &cur_rows, &adj_rows, &COEF_HF[filter]),
                5 => filter_complex_high(&mut work, &cur_rows, &adj_rows, &COEF_HF[filter]),
                _ => return Err(EINVAL),
            }

            let dofs = y_out as usize * linesize;
            if dofs + linesize > dst_data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            filter_scale(&mut dst_data[dofs..dofs + linesize], &work);
            y_out += 2;
        }
        Ok(())
    }

    /// `filter()` of `vf_w3fdif.c`.
    fn filter_one(&mut self, is_second: bool) -> Result<AVFrame, i32> {
        let cur = self.cur.as_ref().ok_or(EINVAL)?;
        let mut out = alloc_video_frame(cur.format, cur.width, cur.height)?;
        copy_frame_props(&mut out, cur);
        out.flags &= !AV_FRAME_FLAG_INTERLACED;
        if is_second {
            let cur_pts = cur.pts;
            let next_pts = self.next.as_ref().ok_or(EINVAL)?.pts;
            out.pts = if next_pts != AV_NOPTS_VALUE && cur_pts != AV_NOPTS_VALUE {
                cur_pts + next_pts
            } else {
                AV_NOPTS_VALUE
            };
        } else if out.pts != AV_NOPTS_VALUE {
            out.pts *= 2;
        }
        let adj = if self.field != 0 {
            self.next.as_ref()
        } else {
            self.prev.as_ref()
        }
        .ok_or(EINVAL)?;
        let cur = self.cur.as_ref().ok_or(EINVAL)?;
        for p in 0..self.nb_planes {
            self.deinterlace_plane(&mut out, cur, adj, p)?;
        }
        if self.mode != 0 {
            self.field = 1 - self.field;
        }
        Ok(out)
    }

    fn apply_frame(&mut self, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = Some(frame);
        if self.cur.is_none() {
            self.cur = Some(self.next.as_ref().unwrap().clone_ref());
        }
        if self.prev.is_none() {
            return Ok(Vec::new());
        }
        if self.deint != 0 && self.cur.as_ref().unwrap().flags & AV_FRAME_FLAG_INTERLACED == 0 {
            let mut out = self.cur.as_ref().unwrap().clone_ref();
            self.prev = None;
            if out.pts != AV_NOPTS_VALUE {
                out.pts *= 2;
            }
            return Ok(vec![out]);
        }
        let mut outs = vec![self.filter_one(false)?];
        if self.mode == 0 {
            return Ok(outs);
        }
        outs.push(self.filter_one(true)?);
        Ok(outs)
    }
}

impl FilterInstance for W3fdifFilter {
    fn name(&self) -> &str {
        "w3fdif"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(W3FDIF_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = self.apply_frame(frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for W3fdifFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.apply_frame(frame)
    }

    /// `request_frame` at EOF: clone `next`, give it the extrapolated
    /// timestamp and run one more `filter_frame`.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32> {
        if self.eof || self.cur.is_none() {
            return Ok(Vec::new());
        }
        let mut next = self.next.as_ref().ok_or(EINVAL)?.clone_ref();
        let next_pts = self.next.as_ref().map_or(AV_NOPTS_VALUE, |f| f.pts);
        let cur_pts = self.cur.as_ref().map_or(AV_NOPTS_VALUE, |f| f.pts);
        next.pts = next_pts.wrapping_mul(2).wrapping_sub(cur_pts);
        self.eof = true;
        self.push_frame(link, next)
    }
}

// ===================================================================== xbr

/// `AV_PIX_FMT_0RGB32` is `AV_PIX_FMT_NE(0RGB, BGR0)`.
const AV_PIX_FMT_BGR0: i32 = 121;
const AV_PIX_FMT_0RGB32: i32 = if cfg!(target_endian = "little") {
    AV_PIX_FMT_BGR0
} else {
    AV_PIX_FMT_0RGB
};

const LB_MASK: u32 = 0x00FE_FEFE;
const RED_BLUE_MASK: u32 = 0x00FF_00FF;
const GREEN_MASK: u32 = 0x0000_FF00;

fn alpha_blend_128_w(a: u32, b: u32) -> u32 {
    ((a & LB_MASK) >> 1) + ((b & LB_MASK) >> 1)
}

fn alpha_blend_base(a: u32, b: u32, m: u32, s: u32) -> u32 {
    let rb = RED_BLUE_MASK
        & (a & RED_BLUE_MASK).wrapping_add(
            ((b & RED_BLUE_MASK).wrapping_sub(a & RED_BLUE_MASK)).wrapping_mul(m) >> s,
        );
    let g = GREEN_MASK
        & (a & GREEN_MASK)
            .wrapping_add(((b & GREEN_MASK).wrapping_sub(a & GREEN_MASK)).wrapping_mul(m) >> s);
    rb | g
}

fn alpha_blend_32_w(a: u32, b: u32) -> u32 {
    alpha_blend_base(a, b, 1, 3)
}
fn alpha_blend_64_w(a: u32, b: u32) -> u32 {
    alpha_blend_base(a, b, 1, 2)
}
fn alpha_blend_192_w(a: u32, b: u32) -> u32 {
    alpha_blend_base(a, b, 3, 2)
}
fn alpha_blend_224_w(a: u32, b: u32) -> u32 {
    alpha_blend_base(a, b, 7, 3)
}

fn absdiff(a: u32, b: u32) -> u32 {
    (a as i32 - b as i32).unsigned_abs()
}

fn pixel_diff(x: u32, y: u32, r2y: &[u32]) -> u32 {
    let yuv1 = r2y[(x & 0x00ff_ffff) as usize];
    let yuv2 = r2y[(y & 0x00ff_ffff) as usize];
    (absdiff(yuv1 & 0x00ff_0000, yuv2 & 0x00ff_0000) >> 16)
        + (absdiff(yuv1 & 0x0000_ff00, yuv2 & 0x0000_ff00) >> 8)
        + absdiff(yuv1 & 0x0000_00ff, yuv2 & 0x0000_00ff)
}

/// `df(A, B)` / `eq(A, B)` of the C macros.
fn df(a: u32, b: u32, r2y: &[u32]) -> u32 {
    pixel_diff(a, b, r2y)
}
fn eq(a: u32, b: u32, r2y: &[u32]) -> bool {
    df(a, b, r2y) < 155
}

#[allow(clippy::too_many_arguments)]
fn filt2(
    e: &mut [u32],
    r2y: &[u32],
    pe: u32,
    pi: u32,
    ph: u32,
    pf: u32,
    pg: u32,
    pc: u32,
    pd: u32,
    pb: u32,
    pa: u32,
    g5: u32,
    c4: u32,
    g0: u32,
    d0: u32,
    c1: u32,
    b1: u32,
    f4: u32,
    i4: u32,
    h5: u32,
    i5: u32,
    a0: u32,
    a1: u32,
    n0: usize,
    n1: usize,
    n2: usize,
    n3: usize,
) {
    let _ = (pa, g5, c4, g0, d0, c1, b1, a0, a1, n0);
    if pe != ph && pe != pf {
        let e_val = df(pe, pc, r2y)
            + df(pe, pg, r2y)
            + df(pi, h5, r2y)
            + df(pi, f4, r2y)
            + (df(ph, pf, r2y) << 2);
        let i_val = df(ph, pd, r2y)
            + df(ph, i5, r2y)
            + df(pf, i4, r2y)
            + df(pf, pb, r2y)
            + (df(pe, pi, r2y) << 2);
        if e_val <= i_val {
            let px = if df(pe, pf, r2y) <= df(pe, ph, r2y) {
                pf
            } else {
                ph
            };
            if e_val < i_val
                && ((!eq(pf, pb, r2y) && !eq(ph, pd, r2y))
                    || (eq(pe, pi, r2y) && (!eq(pf, i4, r2y) && !eq(ph, i5, r2y)))
                    || eq(pe, pg, r2y)
                    || eq(pe, pc, r2y))
            {
                let ke = df(pf, pg, r2y);
                let ki = df(ph, pc, r2y);
                let left = ke << 1 <= ki && pe != pg && pd != pg;
                let up = ke >= ki << 1 && pe != pc && pb != pc;
                if left && up {
                    e[n3] = alpha_blend_224_w(e[n3], px);
                    e[n2] = alpha_blend_64_w(e[n2], px);
                    e[n1] = e[n2];
                } else if left {
                    e[n3] = alpha_blend_192_w(e[n3], px);
                    e[n2] = alpha_blend_64_w(e[n2], px);
                } else if up {
                    e[n3] = alpha_blend_192_w(e[n3], px);
                    e[n1] = alpha_blend_64_w(e[n1], px);
                } else {
                    e[n3] = alpha_blend_128_w(e[n3], px);
                }
            } else {
                e[n3] = alpha_blend_128_w(e[n3], px);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filt3(
    e: &mut [u32],
    r2y: &[u32],
    pe: u32,
    pi: u32,
    ph: u32,
    pf: u32,
    pg: u32,
    pc: u32,
    pd: u32,
    pb: u32,
    pa: u32,
    g5: u32,
    c4: u32,
    g0: u32,
    d0: u32,
    c1: u32,
    b1: u32,
    f4: u32,
    i4: u32,
    h5: u32,
    i5: u32,
    a0: u32,
    a1: u32,
    n0: usize,
    n1: usize,
    n2: usize,
    n3: usize,
    n4: usize,
    n5: usize,
    n6: usize,
    n7: usize,
    n8: usize,
) {
    let _ = (pa, g5, c4, g0, d0, c1, b1, a0, a1, n0, n1, n3, n4);
    if pe != ph && pe != pf {
        let e_val = df(pe, pc, r2y)
            + df(pe, pg, r2y)
            + df(pi, h5, r2y)
            + df(pi, f4, r2y)
            + (df(ph, pf, r2y) << 2);
        let i_val = df(ph, pd, r2y)
            + df(ph, i5, r2y)
            + df(pf, i4, r2y)
            + df(pf, pb, r2y)
            + (df(pe, pi, r2y) << 2);
        if e_val <= i_val {
            let px = if df(pe, pf, r2y) <= df(pe, ph, r2y) {
                pf
            } else {
                ph
            };
            if e_val < i_val
                && ((!eq(pf, pb, r2y) && !eq(pf, pc, r2y))
                    || (!eq(ph, pd, r2y) && !eq(ph, pg, r2y))
                    || (eq(pe, pi, r2y)
                        && ((!eq(pf, f4, r2y) && !eq(pf, i4, r2y))
                            || (!eq(ph, h5, r2y) && !eq(ph, i5, r2y))))
                    || eq(pe, pg, r2y)
                    || eq(pe, pc, r2y))
            {
                let ke = df(pf, pg, r2y);
                let ki = df(ph, pc, r2y);
                let left = ke << 1 <= ki && pe != pg && pd != pg;
                let up = ke >= ki << 1 && pe != pc && pb != pc;
                if left && up {
                    e[n7] = alpha_blend_192_w(e[n7], px);
                    e[n6] = alpha_blend_64_w(e[n6], px);
                    e[n5] = e[n7];
                    e[n2] = e[n6];
                    e[n8] = px;
                } else if left {
                    e[n7] = alpha_blend_192_w(e[n7], px);
                    e[n5] = alpha_blend_64_w(e[n5], px);
                    e[n6] = alpha_blend_64_w(e[n6], px);
                    e[n8] = px;
                } else if up {
                    e[n5] = alpha_blend_192_w(e[n5], px);
                    e[n7] = alpha_blend_64_w(e[n7], px);
                    e[n2] = alpha_blend_64_w(e[n2], px);
                    e[n8] = px;
                } else {
                    e[n8] = alpha_blend_224_w(e[n8], px);
                    e[n5] = alpha_blend_32_w(e[n5], px);
                    e[n7] = alpha_blend_32_w(e[n7], px);
                }
            } else {
                e[n8] = alpha_blend_128_w(e[n8], px);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filt4(
    e: &mut [u32],
    r2y: &[u32],
    pe: u32,
    pi: u32,
    ph: u32,
    pf: u32,
    pg: u32,
    pc: u32,
    pd: u32,
    pb: u32,
    pa: u32,
    g5: u32,
    c4: u32,
    g0: u32,
    d0: u32,
    c1: u32,
    b1: u32,
    f4: u32,
    i4: u32,
    h5: u32,
    i5: u32,
    a0: u32,
    a1: u32,
    n15: usize,
    n14: usize,
    n11: usize,
    n3: usize,
    n7: usize,
    n10: usize,
    n13: usize,
    n12: usize,
    n9: usize,
    n6: usize,
    n2: usize,
    n1: usize,
    n5: usize,
    n8: usize,
    n4: usize,
    n0: usize,
) {
    let _ = (
        pa, g5, c4, g0, d0, c1, b1, a0, a1, n9, n1, n4, n0, n2, n5, n6, n8,
    );
    if pe != ph && pe != pf {
        let e_val = df(pe, pc, r2y)
            + df(pe, pg, r2y)
            + df(pi, h5, r2y)
            + df(pi, f4, r2y)
            + (df(ph, pf, r2y) << 2);
        let i_val = df(ph, pd, r2y)
            + df(ph, i5, r2y)
            + df(pf, i4, r2y)
            + df(pf, pb, r2y)
            + (df(pe, pi, r2y) << 2);
        if e_val <= i_val {
            let px = if df(pe, pf, r2y) <= df(pe, ph, r2y) {
                pf
            } else {
                ph
            };
            if e_val < i_val
                && ((!eq(pf, pb, r2y) && !eq(ph, pd, r2y))
                    || (eq(pe, pi, r2y) && (!eq(pf, i4, r2y) && !eq(ph, i5, r2y)))
                    || eq(pe, pg, r2y)
                    || eq(pe, pc, r2y))
            {
                let ke = df(pf, pg, r2y);
                let ki = df(ph, pc, r2y);
                let left = ke << 1 <= ki && pe != pg && pd != pg;
                let up = ke >= ki << 1 && pe != pc && pb != pc;
                if left && up {
                    e[n13] = alpha_blend_192_w(e[n13], px);
                    e[n12] = alpha_blend_64_w(e[n12], px);
                    e[n15] = px;
                    e[n14] = px;
                    e[n11] = px;
                    e[n10] = e[n12];
                    e[n3] = e[n12];
                    e[n7] = e[n13];
                } else if left {
                    e[n11] = alpha_blend_192_w(e[n11], px);
                    e[n13] = alpha_blend_192_w(e[n13], px);
                    e[n10] = alpha_blend_64_w(e[n10], px);
                    e[n12] = alpha_blend_64_w(e[n12], px);
                    e[n14] = px;
                    e[n15] = px;
                } else if up {
                    e[n14] = alpha_blend_192_w(e[n14], px);
                    e[n7] = alpha_blend_192_w(e[n7], px);
                    e[n10] = alpha_blend_64_w(e[n10], px);
                    e[n3] = alpha_blend_64_w(e[n3], px);
                    e[n11] = px;
                    e[n15] = px;
                } else {
                    e[n11] = alpha_blend_128_w(e[n11], px);
                    e[n14] = alpha_blend_128_w(e[n14], px);
                    e[n15] = px;
                }
            } else {
                e[n15] = alpha_blend_128_w(e[n15], px);
            }
        }
    }
}

/// Build `rgbtoyuv[1 << 24]` exactly like `vf_xbr.c:init()`.
fn build_rgbtoyuv() -> Vec<u32> {
    let mut t = vec![0u32; 1 << 24];
    for bg in -255i32..=255 {
        for rg in -255i32..=255 {
            let u = (((-169 * rg + 500 * bg) / 1000) as u32).wrapping_add(128);
            let v = (((500 * rg - 81 * bg) / 1000) as u32).wrapping_add(128);
            let startg = (-bg).max(-rg).max(0);
            let endg = (255 - bg).min(255 - rg).min(255);
            let mut y = ((299 * rg + 1000 * startg + 114 * bg) / 1000) as u32;
            let mut c = (bg + rg * (1 << 16) + 0x010101 * startg) as u32;
            let mut g = startg;
            while g <= endg {
                t[c as usize] = (y << 16).wrapping_add(u << 8).wrapping_add(v);
                y += 1;
                c += 0x010101;
                g += 1;
            }
        }
    }
    t
}

/// `vf_xbr.c` - scale the input using the xBR algorithm.
pub struct XbrFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub n: i32,
    rgbtoyuv: Vec<u32>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl XbrFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            n: 3,
            rgbtoyuv: Vec::new(),
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["n"], |key, val| {
            match key {
                "n" => s.n = parse_int_opt(val, 2.0, 4.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): build the RGB->YUV table.
        s.rgbtoyuv = build_rgbtoyuv();
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        if link.format != AV_PIX_FMT_0RGB32 {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.configured = true;
        Ok(())
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured || self.w != frame.width || self.h != frame.height {
            self.setup(&Link {
                format: frame.format,
                w: frame.width,
                h: frame.height,
                ..Link::new(MEDIA_VIDEO)
            })?;
        }
        let w = self.w as usize;
        let h = self.h as usize;
        let in_ls = frame.linesize[0];
        if in_ls < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let in_ls = if in_ls == 0 { w * 4 } else { in_ls as usize };
        if in_ls < w * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src = frame.plane(0);
        if src.len() < plane_need(in_ls, w * 4, h) {
            return Err(AVERROR_INVALIDDATA);
        }
        let in_px = |y: usize, x: usize| -> u32 {
            let o = y * in_ls + x * 4;
            u32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]])
        };

        let n = self.n as usize;
        let out_w = w * n;
        let out_h = h * n;
        let nl = out_w;
        let nl1 = nl * 2;
        let nl2 = nl * 3;
        let mut image = vec![0u32; out_w * out_h];

        for y in 0..h {
            let ya0 = if y <= 1 { 0 } else { y - 2 };
            let ya1 = if y == 0 { 0 } else { y - 1 };
            let ya2 = y;
            let ya3 = if y >= h - 1 { h - 1 } else { y + 1 };
            let ya4 = if y >= h - 2 { h - 1 } else { y + 2 };

            let idx_prev = |x: usize| if x == 0 { 0 } else { x - 1 };
            let idx_prev2 = |x: usize| x.saturating_sub(2);
            let idx_next = |x: usize| if x == w - 1 { x } else { x + 1 };
            let idx_next2 = |x: usize| (x + 2).min(w - 1);

            let row = &mut image[y * n * nl..(y * n + n) * nl];
            for x in 0..w {
                let b1 = in_px(ya0, x);
                let pb = in_px(ya1, x);
                let pe = in_px(ya2, x);
                let ph = in_px(ya3, x);
                let h5 = in_px(ya4, x);

                let a1 = in_px(ya0, idx_prev(x));
                let pa = in_px(ya1, idx_prev(x));
                let pd = in_px(ya2, idx_prev(x));
                let pg = in_px(ya3, idx_prev(x));
                let g5 = in_px(ya4, idx_prev(x));

                let a0 = in_px(ya1, idx_prev2(x));
                let d0 = in_px(ya2, idx_prev2(x));
                let g0 = in_px(ya3, idx_prev2(x));

                let c1 = in_px(ya0, idx_next(x));
                let pc = in_px(ya1, idx_next(x));
                let pf = in_px(ya2, idx_next(x));
                let pi = in_px(ya3, idx_next(x));
                let i5 = in_px(ya4, idx_next(x));

                let c4 = in_px(ya1, idx_next2(x));
                let f4 = in_px(ya2, idx_next2(x));
                let i4 = in_px(ya3, idx_next2(x));

                // E is the n x n block of the current pixel (the C pointer
                // advances by n for every x).
                let e = &mut row[x * n..];
                if n == 2 {
                    e[0] = pe;
                    e[1] = pe;
                    e[nl] = pe;
                    e[nl + 1] = pe;
                    filt2(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pi,
                        ph,
                        pf,
                        pg,
                        pc,
                        pd,
                        pb,
                        pa,
                        g5,
                        c4,
                        g0,
                        d0,
                        c1,
                        b1,
                        f4,
                        i4,
                        h5,
                        i5,
                        a0,
                        a1,
                        0,
                        1,
                        nl,
                        nl + 1,
                    );
                    filt2(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pc,
                        pf,
                        pb,
                        pi,
                        pa,
                        ph,
                        pd,
                        pg,
                        i4,
                        a1,
                        i5,
                        h5,
                        a0,
                        d0,
                        b1,
                        c1,
                        f4,
                        c4,
                        g5,
                        g0,
                        nl,
                        0,
                        nl + 1,
                        1,
                    );
                    filt2(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pa,
                        pb,
                        pd,
                        pc,
                        pg,
                        pf,
                        ph,
                        pi,
                        c1,
                        g0,
                        c4,
                        f4,
                        g5,
                        h5,
                        d0,
                        a0,
                        b1,
                        a1,
                        i4,
                        i5,
                        nl + 1,
                        nl,
                        1,
                        0,
                    );
                    filt2(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pg,
                        pd,
                        ph,
                        pa,
                        pi,
                        pb,
                        pf,
                        pc,
                        a0,
                        i5,
                        a1,
                        b1,
                        i4,
                        f4,
                        h5,
                        g5,
                        d0,
                        g0,
                        c1,
                        c4,
                        1,
                        nl + 1,
                        0,
                        nl,
                    );
                } else if n == 3 {
                    for k in 0..3 {
                        e[k] = pe;
                        e[nl + k] = pe;
                        e[nl1 + k] = pe;
                    }
                    filt3(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pi,
                        ph,
                        pf,
                        pg,
                        pc,
                        pd,
                        pb,
                        pa,
                        g5,
                        c4,
                        g0,
                        d0,
                        c1,
                        b1,
                        f4,
                        i4,
                        h5,
                        i5,
                        a0,
                        a1,
                        0,
                        1,
                        2,
                        nl,
                        nl + 1,
                        nl + 2,
                        nl1,
                        nl1 + 1,
                        nl1 + 2,
                    );
                    filt3(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pc,
                        pf,
                        pb,
                        pi,
                        pa,
                        ph,
                        pd,
                        pg,
                        i4,
                        a1,
                        i5,
                        h5,
                        a0,
                        d0,
                        b1,
                        c1,
                        f4,
                        c4,
                        g5,
                        g0,
                        nl1,
                        nl,
                        0,
                        nl1 + 1,
                        nl + 1,
                        1,
                        nl1 + 2,
                        nl + 2,
                        2,
                    );
                    filt3(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pa,
                        pb,
                        pd,
                        pc,
                        pg,
                        pf,
                        ph,
                        pi,
                        c1,
                        g0,
                        c4,
                        f4,
                        g5,
                        h5,
                        d0,
                        a0,
                        b1,
                        a1,
                        i4,
                        i5,
                        nl1 + 2,
                        nl1 + 1,
                        nl1,
                        nl + 2,
                        nl + 1,
                        nl,
                        2,
                        1,
                        0,
                    );
                    filt3(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pg,
                        pd,
                        ph,
                        pa,
                        pi,
                        pb,
                        pf,
                        pc,
                        a0,
                        i5,
                        a1,
                        b1,
                        i4,
                        f4,
                        h5,
                        g5,
                        d0,
                        g0,
                        c1,
                        c4,
                        2,
                        nl + 2,
                        nl1 + 2,
                        1,
                        nl + 1,
                        nl1 + 1,
                        0,
                        nl,
                        nl1,
                    );
                } else {
                    for k in 0..4 {
                        e[k] = pe;
                        e[nl + k] = pe;
                        e[nl1 + k] = pe;
                        e[nl2 + k] = pe;
                    }
                    filt4(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pi,
                        ph,
                        pf,
                        pg,
                        pc,
                        pd,
                        pb,
                        pa,
                        g5,
                        c4,
                        g0,
                        d0,
                        c1,
                        b1,
                        f4,
                        i4,
                        h5,
                        i5,
                        a0,
                        a1,
                        nl2 + 3,
                        nl2 + 2,
                        nl1 + 3,
                        3,
                        nl + 3,
                        nl1 + 2,
                        nl2 + 1,
                        nl2,
                        nl1 + 1,
                        nl + 2,
                        2,
                        1,
                        nl + 1,
                        nl1,
                        nl,
                        0,
                    );
                    filt4(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pc,
                        pf,
                        pb,
                        pi,
                        pa,
                        ph,
                        pd,
                        pg,
                        i4,
                        a1,
                        i5,
                        h5,
                        a0,
                        d0,
                        b1,
                        c1,
                        f4,
                        c4,
                        g5,
                        g0,
                        3,
                        nl + 3,
                        2,
                        0,
                        1,
                        nl + 2,
                        nl1 + 3,
                        nl2 + 3,
                        nl1 + 2,
                        nl + 1,
                        nl,
                        nl1,
                        nl1 + 1,
                        nl2 + 2,
                        nl2 + 1,
                        nl2,
                    );
                    filt4(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pa,
                        pb,
                        pd,
                        pc,
                        pg,
                        pf,
                        ph,
                        pi,
                        c1,
                        g0,
                        c4,
                        f4,
                        g5,
                        h5,
                        d0,
                        a0,
                        b1,
                        a1,
                        i4,
                        i5,
                        0,
                        1,
                        nl,
                        nl2,
                        nl1,
                        nl + 1,
                        2,
                        3,
                        nl + 2,
                        nl1 + 1,
                        nl2 + 1,
                        nl2 + 2,
                        nl1 + 2,
                        nl + 3,
                        nl1 + 3,
                        nl2 + 3,
                    );
                    filt4(
                        e,
                        &self.rgbtoyuv,
                        pe,
                        pg,
                        pd,
                        ph,
                        pa,
                        pi,
                        pb,
                        pf,
                        pc,
                        a0,
                        i5,
                        a1,
                        b1,
                        i4,
                        f4,
                        h5,
                        g5,
                        d0,
                        g0,
                        c1,
                        c4,
                        nl2,
                        nl1,
                        nl2 + 1,
                        nl2 + 3,
                        nl2 + 2,
                        nl1 + 1,
                        nl,
                        0,
                        nl + 1,
                        nl1 + 2,
                        nl1 + 3,
                        nl + 3,
                        nl + 2,
                        1,
                        2,
                        3,
                    );
                }
            }
        }

        let mut out = alloc_video_frame(frame.format, out_w as i32, out_h as i32)?;
        copy_frame_props(&mut out, frame);
        let out_ls = out.linesize[0] as usize;
        let ddata = out.plane_mut(0);
        for yy in 0..out_h {
            for xx in 0..out_w {
                let v = image[yy * out_w + xx];
                let o = yy * out_ls + xx * 4;
                ddata[o..o + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        Ok(out)
    }
}

impl FilterInstance for XbrFilter {
    fn name(&self) -> &str {
        "xbr"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_PIX_FMT_0RGB32]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

impl StreamFilter for XbrFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ================================================================ yaepblur

const YAEPBLUR_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_yaepblur.c` - yet another edge preserving blur.
pub struct YaepblurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub radius: i32,
    pub sigma: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    depth: i32,
    sat: Vec<u64>,
    square_sat: Vec<u64>,
    sat_linesize: usize,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl YaepblurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 1,
            radius: 3,
            sigma: 128,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            depth: 8,
            sat: Vec::new(),
            square_sat: Vec::new(),
            sat_linesize: 0,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["radius", "planes", "sigma"], |key, val| {
            match key {
                "radius" | "r" => {
                    s.radius = parse_int_opt(val, 0.0, f64::from(i32::MAX))? as i32;
                }
                "planes" | "p" => s.planes = parse_int_opt(val, 0.0, 0xF as f64)? as i32,
                "sigma" | "s" => {
                    s.sigma = parse_int_opt(val, 1.0, f64::from(i32::MAX))? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, YAEPBLUR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.depth = desc.comp[0].depth;
        self.planewidth[1] = ceil_rshift(link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| EINVAL)? as usize;
        self.sat_linesize = link.w as usize + 1;
        self.sat = vec![0u64; (link.h as usize + 1) * self.sat_linesize];
        self.square_sat = vec![0u64; (link.h as usize + 1) * self.sat_linesize];
        self.format = link.format;
        self.w = link.w;
        self.h = link.h;
        self.configured = true;
        Ok(())
    }

    /// `pre_calculate_row_byte` + `pre_calculate_col` + `filter_slice_byte`
    /// for one plane with a single job.
    fn process_plane(
        &mut self,
        input: &AVFrame,
        out: &mut AVFrame,
        plane: usize,
    ) -> Result<(), i32> {
        let width = self.planewidth[plane];
        let height = self.planeheight[plane];
        if width <= 0 || height <= 0 {
            return Ok(());
        }
        let src_ls = input.linesize[plane].max(0) as usize;
        let dst_ls = out.linesize[plane].max(0) as usize;
        let sl = self.sat_linesize;
        let src = input.plane(plane);
        if src.len() < plane_need(src_ls, width as usize, height as usize) {
            return Err(AVERROR_INVALIDDATA);
        }

        // pre_calculate_row: horizontal prefix sums.
        for y in 0..height as usize {
            let row = y * src_ls;
            let sat_row = (y + 1) * sl;
            for x in 0..width as usize {
                self.sat[sat_row + x + 1] =
                    self.sat[sat_row + x].wrapping_add(u64::from(src[row + x]));
                self.square_sat[sat_row + x + 1] = self.square_sat[sat_row + x]
                    .wrapping_add(u64::from(src[row + x]) * u64::from(src[row + x]));
            }
        }

        // pre_calculate_col: vertical prefix sums.
        for x in 0..width as usize {
            for y in 0..height as usize {
                let i = (y + 1) * sl + x + 1;
                let above = y * sl + x + 1;
                self.sat[i] = self.sat[i].wrapping_add(self.sat[above]);
                self.square_sat[i] = self.square_sat[i].wrapping_add(self.square_sat[above]);
            }
        }

        // filter_slice_byte.
        let sigma = self.sigma as u64;
        let radius = self.radius;
        let ddata = out.plane_mut(plane);
        if ddata.len() < plane_need(dst_ls, width as usize, height as usize) {
            return Err(AVERROR_INVALIDDATA);
        }
        for y in 0..height {
            let lower_y = if y - radius < 0 { 0 } else { y - radius } as usize;
            let higher_y = if y + radius + 1 > height {
                height
            } else {
                y + radius + 1
            } as usize;
            let dist_y = (higher_y - lower_y) as u64;
            for x in 0..width {
                let lower_x = if x - radius < 0 { 0 } else { x - radius } as usize;
                let higher_x = if x + radius + 1 > width {
                    width
                } else {
                    x + radius + 1
                } as usize;
                let count = dist_y * (higher_x - lower_x) as u64;
                let sum = self.sat[higher_y * sl + higher_x]
                    .wrapping_sub(self.sat[higher_y * sl + lower_x])
                    .wrapping_sub(self.sat[lower_y * sl + higher_x])
                    .wrapping_add(self.sat[lower_y * sl + lower_x]);
                let square_sum = self.square_sat[higher_y * sl + higher_x]
                    .wrapping_sub(self.square_sat[higher_y * sl + lower_x])
                    .wrapping_sub(self.square_sat[lower_y * sl + higher_x])
                    .wrapping_add(self.square_sat[lower_y * sl + lower_x]);
                let mean = sum / count;
                let var = square_sum.wrapping_sub(sum.wrapping_mul(sum) / count) / count;
                let s = u64::from(src[y as usize * src_ls + x as usize]);
                ddata[y as usize * dst_ls + x as usize] =
                    ((sigma * mean + var * s) / (sigma + var)) as u8;
            }
        }
        Ok(())
    }

    fn process(&mut self, link: &Link, input: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link)?;
        }
        // s->radius = FFMIN(s->radius, AV_CEIL_RSHIFT(FFMIN(w, h), 1));
        self.radius = self.radius.min(ceil_rshift(self.w.min(self.h), 1));
        let mut out = alloc_video_frame(input.format, input.width, input.height)?;
        copy_frame_props(&mut out, input);
        for plane in 0..self.nb_planes {
            if self.radius == 0 || self.planes & (1 << plane) == 0 {
                copy_plane_rows(
                    &mut out,
                    plane,
                    0,
                    1,
                    input,
                    plane,
                    0,
                    1,
                    self.planewidth[plane] as usize * ((self.depth + 7) / 8) as usize,
                    self.planeheight[plane] as usize,
                )?;
                continue;
            }
            self.process_plane(input, &mut out, plane)?;
        }
        Ok(out)
    }
}

impl FilterInstance for YaepblurFilter {
    fn name(&self) -> &str {
        "yaepblur"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(YAEPBLUR_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(link, &frame)
    }
}

impl StreamFilter for YaepblurFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =============================================================== factories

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
        "tinterlace" => Ok(TInterlaceFilter::parse(args)? as Box<dyn FilterInstance>),
        "interlace" => Ok(TInterlaceFilter::parse_interlace(args)? as Box<dyn FilterInstance>),
        "untile" => Ok(UntileFilter::parse(args)? as Box<dyn FilterInstance>),
        "w3fdif" => Ok(W3fdifFilter::parse(args)? as Box<dyn FilterInstance>),
        "xbr" => Ok(XbrFilter::parse(args)? as Box<dyn FilterInstance>),
        "yaepblur" => Ok(YaepblurFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "tinterlace" => Ok(TInterlaceFilter::parse(args)? as Box<dyn StreamFilter>),
        "interlace" => Ok(TInterlaceFilter::parse_interlace(args)? as Box<dyn StreamFilter>),
        "untile" => Ok(UntileFilter::parse(args)? as Box<dyn StreamFilter>),
        "w3fdif" => Ok(W3fdifFilter::parse(args)? as Box<dyn StreamFilter>),
        "xbr" => Ok(XbrFilter::parse(args)? as Box<dyn StreamFilter>),
        "yaepblur" => Ok(YaepblurFilter::parse(args)? as Box<dyn StreamFilter>),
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
    fn option_defaults_and_ranges() {
        let t = TInterlaceFilter::parse("").unwrap();
        assert_eq!((t.mode, t.flags), (MODE_MERGE, 0));
        assert_eq!(TInterlaceFilter::parse("mode=pad").unwrap().mode, MODE_PAD);
        assert_eq!(
            TInterlaceFilter::parse("mode=7:flags=vlpf+cvlpf")
                .unwrap()
                .flags,
            TINTERLACE_FLAG_VLPF | TINTERLACE_FLAG_CVLPF
        );
        assert_eq!(
            TInterlaceFilter::parse("flags=vlpf+cvlpf-cvlpf")
                .unwrap()
                .flags,
            TINTERLACE_FLAG_VLPF
        );
        assert_eq!(TInterlaceFilter::parse("mode=8").err(), Some(EINVAL));
        assert_eq!(TInterlaceFilter::parse("mode=nope").err(), Some(EINVAL));
        assert_eq!(
            TInterlaceFilter::parse("flags=999999999999").err(),
            Some(EINVAL)
        );

        let i = TInterlaceFilter::parse_interlace("bff:complex").unwrap();
        assert_eq!(i.mode, MODE_INTERLEAVE_BOTTOM);
        assert_eq!(
            i.flags & TINTERLACE_FLAG_BYPASS_IL,
            TINTERLACE_FLAG_BYPASS_IL
        );
        assert_eq!(i.flags & TINTERLACE_FLAG_CVLPF, TINTERLACE_FLAG_CVLPF);

        let w = W3fdifFilter::parse("").unwrap();
        assert_eq!((w.filter, w.mode, w.parity, w.deint), (1, 1, -1, 0));
        assert_eq!(
            W3fdifFilter::parse("simple:frame:tff:interlaced")
                .unwrap()
                .filter,
            0
        );
        assert_eq!(W3fdifFilter::parse("parity=2").err(), Some(EINVAL));

        let u = UntileFilter::parse("").unwrap();
        assert_eq!((u.layout_w, u.layout_h, u.nb_frames), (6, 5, 30));
        let u = UntileFilter::parse("2x3").unwrap();
        assert_eq!((u.layout_w, u.layout_h, u.nb_frames), (2, 3, 6));
        let u = UntileFilter::parse("vga").unwrap();
        assert_eq!((u.layout_w, u.layout_h), (640, 480));
        assert_eq!(UntileFilter::parse("0x2").err(), Some(EINVAL));
        assert_eq!(UntileFilter::parse("2x2x2").err(), Some(EINVAL));

        let x = XbrFilter::parse("").unwrap();
        assert_eq!(x.n, 3);
        assert_eq!(XbrFilter::parse("n=1").err(), Some(EINVAL));
        assert_eq!(XbrFilter::parse("n=5").err(), Some(EINVAL));

        let y = YaepblurFilter::parse("").unwrap();
        assert_eq!((y.radius, y.planes, y.sigma), (3, 1, 128));
        let y = YaepblurFilter::parse("r=2:p=7:s=1.5").unwrap();
        assert_eq!((y.radius, y.planes, y.sigma), (2, 7, 2));
        assert_eq!(YaepblurFilter::parse("sigma=0").err(), Some(EINVAL));
        assert_eq!(YaepblurFilter::parse("planes=16").err(), Some(EINVAL));
    }

    #[test]
    fn format_rejections() {
        let mut t = TInterlaceFilter::parse("").unwrap();
        assert_eq!(
            t.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
        let mut t = TInterlaceFilter::parse("").unwrap();
        assert_eq!(
            t.configure(&vlink(AV_PIX_FMT_YUV420P10LE, 64, 48))
                .unwrap_err(),
            EINVAL
        );
        let mut w = W3fdifFilter::parse("").unwrap();
        assert_eq!(
            w.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
        let mut w = W3fdifFilter::parse("").unwrap();
        assert_eq!(
            w.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 2)).unwrap_err(),
            EINVAL
        );
        let mut y = YaepblurFilter::parse("").unwrap();
        assert_eq!(
            y.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
        let mut x = XbrFilter::parse("").unwrap();
        assert_eq!(
            x.configure(&vlink(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(),
            EINVAL
        );
        // default layout 6x5: 64 is not a multiple of 6 * 2 (chroma).
        let mut u = UntileFilter::parse("").unwrap();
        assert_eq!(
            u.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 48)).unwrap_err(),
            EINVAL
        );
        let mut u = UntileFilter::parse("2x2").unwrap();
        assert!(u.configure(&vlink(AV_PIX_FMT_YUV420P, 64, 40)).is_ok());
    }
}
