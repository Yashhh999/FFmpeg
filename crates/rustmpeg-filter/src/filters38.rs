//! Filter batch 38: hqx, fspp, idet, pullup and palettegen (wave-96).
//!
//! Clean-room ports of `libavfilter/vf_hqx.c`, `libavfilter/vf_fspp.c`
//! (with `vf_fsppdsp.c` / `vf_fsppdsp.h`), `libavfilter/vf_idet.c` (with
//! `vf_idetdsp.c` / `vf_idetdsp.h`), `libavfilter/vf_pullup.c` (with
//! `vf_pullup.h`) and `libavfilter/vf_palettegen.c` (with `palette.c` /
//! `palette.h`) against FFmpeg `release/9.1`.
//!
//! # Selection
//!
//! Checked against `.rustmpeg/PROGRESS.json`: all five upstream files are
//! PENDING and no libavfilter entry is IN_PROGRESS. Earlier batches had
//! deferred these five for effort-related reasons (large state machines,
//! RGB32-only input, fixed-point DSP); none needs a GPU, an external
//! library, a neural-network backend or a second video input, and all are
//! deterministic scalar C once `-cpuflags 0` disables SIMD. The system
//! ffmpeg 9.1 on PATH exposes all five filters (`hqx`, `fspp`, `idet`,
//! `pullup`, `palettegen`).
//!
//! `vf_detelecine.c` was evaluated first and dropped: its C output is
//! nondeterministic (repeated identical oracle runs produce different
//! bytes), so a byte-exact differential is impossible. `vf_fspp.c` was
//! substituted.
//!
//! The filters are exposed as public structs in this module (the module
//! itself is registered in `lib.rs`; the shared factory in `filters.rs` is
//! outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `hqx`:
//!   - `n` (int, default 3, range 2..4): scale factor.
//!   - Positional: `n`.
//! * `fspp`:
//!   - `quality` (int, default 4, range 4..MAX_LEVEL = 5).
//!   - `qp` (int, default 0, range 0..64): forced quantizer.
//!   - `strength` (int, default 0, range -15..32).
//!   - `use_bframe_qp` (bool, default 0, range 0..1).
//!   - Positional: `quality qp strength use_bframe_qp`.
//! * `idet`:
//!   - `intl_thres` (float, default 1.04, range -1..FLT_MAX).
//!   - `prog_thres` (float, default 1.5, range -1..FLT_MAX).
//!   - `rep_thres` (float, default 3.0, range -1..FLT_MAX).
//!   - `half_life` (float, default 0.0, range -1..INT_MAX).
//!   - `analyze_interlaced_flag` (int, default 0, range 0..INT_MAX).
//!   - Positional: `intl_thres prog_thres rep_thres half_life
//!     analyze_interlaced_flag`.
//! * `pullup`:
//!   - `jl` (int, default 1, range 0..INT_MAX): left junk size.
//!   - `jr` (int, default 1, range 0..INT_MAX): right junk size.
//!   - `jt` (int, default 4, range 1..INT_MAX): top junk size.
//!   - `jb` (int, default 4, range 1..INT_MAX): bottom junk size.
//!   - `sb` (bool, default 0, range -1..1): strict breaks.
//!   - `mp` (int, default `y` = 0, range 0..2, unit `mp`): metric plane;
//!     `y` = 0, `u` = 1, `v` = 2.
//!   - Positional: `jl jr jt jb sb mp`.
//! * `palettegen`:
//!   - `max_colors` (int, default 256, range 2..256).
//!   - `reserve_transparent` (bool, default 1, range 0..1).
//!   - `transparency_color` (color, default "lime").
//!   - `stats_mode` (int, default `full` = 0, range 0..2, unit `mode`):
//!     `full` = 0, `diff` = 1, `single` = 2.
//!   - Positional: `max_colors reserve_transparent transparency_color
//!     stats_mode`.
//!
//! # Pixel formats
//!
//! * `hqx`: `rgb32` only (on little-endian hosts that is `bgr0`). The C
//!   indexes the packed frame as native-endian 32-bit words.
//! * `fspp`: the 8-bit members of its list: `yuv444p yuv422p yuv420p
//!   yuv411p yuv410p yuv440p yuvj444p yuvj422p yuvj420p yuvj440p gbrp gray`.
//! * `idet`: the 8-bit members of its list: `yuv420p yuv422p yuv444p
//!   yuv410p yuv411p gray yuvj420p yuvj422p yuvj444p yuv440p yuvj440p
//!   yuva420p yuva422p yuva444p` (9..16-bit members are rejected at
//!   configure time).
//! * `pullup`: `yuvj444p yuvj440p yuvj422p yuvj420p yuv444p yuv440p
//!   yuv422p yuv420p yuv411p yuv410p yuvj411p gray`.
//! * `palettegen`: `rgb32` (`bgr0`) for both input and output; the output
//!   frame is 16x16.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only for `idet` (the 16-bit `ff_idet_filter_line_c_16bit`
//!   template is not ported) and single-byte-per-sample planar data.
//!   `hqx`, `fspp`, `pullup` and `palettegen` are 8-bit upstream too
//!   (`hqx`/`palettegen` are packed RGB32, `pullup` lists only 8-bit YUV).
//! * Slice threading collapses to one job (`-filter_threads 1` is the
//!   oracle setting): `hqx`'s per-row slices run sequentially.
//! * `fspp`'s QP-table path (`ff_qp_table_extract` from QP side data) is not
//!   modelled: without a `qp` option the filter passes frames through, which
//!   is exactly what the C does when the input carries no QP side data.
//!   With `quality=5` (step 1) the C reads uninitialised `p->src` padding
//!   beyond `width + 8` and its output is nondeterministic across runs; the
//!   oracle tests cover `quality=4`, and this port zero-initialises those
//!   bytes.
//! * `idet` delays every frame by one and duplicates the last frame at EOF
//!   (`request_frame`), exactly like the C. [`IdetFilter::flush`] performs
//!   the EOF step. Its per-frame metadata is attached to the output frame
//!   through `AVFrame::metadata` and mirrored in
//!   [`IdetFilter::metadata_log`]; the uninit summary counters are exposed
//!   through [`IdetFilter::summary_lines`]. In `analyze_interlaced_flag`
//!   mode the C emits two frames for one input; the second one is exposed
//!   through the [`StreamFilter`] path (`pending_extra`).
//! * `pullup` keeps the C's 10 fixed buffers, circular field queue and
//!   lock counters verbatim (index-based arena).
//! * `palettegen` buffers the histogram until EOF (`stats_mode=full/diff`)
//!   or emits one palette per non-empty frame (`stats_mode=single`);
//!   [`PaletteGenFilter::flush`] performs the EOF step. The OkLab helpers of
//!   `palette.c` are ported verbatim.
//! * `process_command` runtime updates and timeline `is_disabled` handling
//!   are not modelled by this crate's filter API: options apply at
//!   configure time.
//!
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
    clippy::redundant_clone
)]

use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::{
    AV_PIX_FMT_FLAG_BE, AVFrame, PixDesc, av_clip_uint8, av_dict_set, av_frame_clone,
    av_frame_copy_props, av_pix_fmt_desc_get, av_rescale,
};

/// `AV_PIX_FMT_BGR0` (121 in `libavutil/pixfmt.h`; `AV_PIX_FMT_RGB32` on
/// little-endian hosts). The constant is not re-exported by name in
/// `rustmpeg-util::pixfmt`, only its entry in the descriptor table.
pub const AV_PIX_FMT_BGR0: i32 = 121;

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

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

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked in double precision).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_INT` value parsing with a unit's named constants: a name is
/// looked up first, otherwise the numeric parse applies.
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

/// Number of distinct data planes (`av_pix_fmt_count_planes` for
/// non-paletted formats).
fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

/// Allocate a frame of the given format/dimensions (`ff_get_video_buffer`
/// equivalent: per-plane reference-counted buffers with the active linesize).
fn alloc_video_frame(fmt: i32, w: i32, h: i32) -> Result<AVFrame, i32> {
    let mut f = AVFrame::new();
    f.width = w;
    f.height = h;
    f.format = fmt;
    let ret = rustmpeg_util::av_frame_get_buffer(&mut f, 0);
    if ret < 0 {
        return Err(ret);
    }
    Ok(f)
}

/// `av_image_copy_plane(dst + dst_off, dst_ls, src + src_off, src_ls, w, h)`.
fn copy_plane(
    dst: &mut [u8],
    dst_off: usize,
    dst_ls: usize,
    src: &[u8],
    src_off: usize,
    src_ls: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        let d = dst_off + y * dst_ls;
        let s = src_off + y * src_ls;
        dst[d..d + w].copy_from_slice(&src[s..s + w]);
    }
}

// ===================================================================== hqx
//
// Port of `vf_hqx.c`. The x86 SIMD variants do not exist for hqx; the C code
// is used as-is with `-cpuflags 0`.

/// `rgbtoyuv` table shared by every hqx instance (the C builds one per
/// context in `init()`; the content is identical, so it is built once).
static RGBTOYUV: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();

fn rgbtoyuv_table() -> &'static [u32] {
    RGBTOYUV.get_or_init(|| {
        let mut table = vec![0u32; 1 << 24];
        for bg in -255i32..=255 {
            for rg in -255i32..=255 {
                let u = ((-169 * rg + 500 * bg) / 1000) as u32;
                let u = u.wrapping_add(128);
                let v = ((500 * rg - 81 * bg) / 1000) as u32;
                let v = v.wrapping_add(128);
                let startg = (-bg).max(-rg).max(0);
                let endg = (255 - bg).min(255 - rg).min(255);
                let mut y = ((299 * rg + 1000 * startg + 114 * bg) / 1000) as u32;
                let mut c = (bg + rg * (1 << 16) + 0x010101 * startg) as u32;
                let mut g = startg;
                while g <= endg {
                    table[c as usize] = (y << 16) + (u << 8) + v;
                    y = y.wrapping_add(1);
                    c = c.wrapping_add(0x010101);
                    g += 1;
                }
            }
        }
        table
    })
}

/// `rgb2yuv()`.
#[inline]
fn rgb2yuv(r2y: &[u32], c: u32) -> u32 {
    r2y[(c & 0xffffff) as usize]
}

/// `yuv_diff()`.
#[inline]
fn yuv_diff(yuv1: u32, yuv2: u32) -> i32 {
    const YMASK: u32 = 0xff0000;
    const UMASK: u32 = 0x00ff00;
    const VMASK: u32 = 0x0000ff;
    let absdiff = |a: u32, b: u32| (a as i32 - b as i32).abs();
    i32::from(
        absdiff(yuv1 & YMASK, yuv2 & YMASK) > (48 << 16)
            || absdiff(yuv1 & UMASK, yuv2 & UMASK) > (7 << 8)
            || absdiff(yuv1 & VMASK, yuv2 & VMASK) > 6,
    )
}

/// `interp_2px()`: `(c1*w1 + c2*w2) >> s`.
#[inline]
fn interp_2px(c1: u32, w1: i32, c2: u32, w2: i32, s: i32) -> u32 {
    let w1 = w1 as u32;
    let w2 = w2 as u32;
    let hi = ((((c1 & 0xff00ff00) >> 8)
        .wrapping_mul(w1)
        .wrapping_add(((c2 & 0xff00ff00) >> 8).wrapping_mul(w2)))
        << (8 - s))
        & 0xff00ff00;
    let lo = (((c1 & 0x00ff00ff)
        .wrapping_mul(w1)
        .wrapping_add((c2 & 0x00ff00ff).wrapping_mul(w2)))
        >> s)
        & 0x00ff00ff;
    hi | lo
}

/// `interp_3px()`: `(c1*w1 + c2*w2 + c3*w3) >> s`.
#[inline]
fn interp_3px(c1: u32, w1: i32, c2: u32, w2: i32, c3: u32, w3: i32, s: i32) -> u32 {
    let w1 = w1 as u32;
    let w2 = w2 as u32;
    let w3 = w3 as u32;
    let hi = ((((c1 & 0xff00ff00) >> 8)
        .wrapping_mul(w1)
        .wrapping_add(((c2 & 0xff00ff00) >> 8).wrapping_mul(w2))
        .wrapping_add(((c3 & 0xff00ff00) >> 8).wrapping_mul(w3)))
        << (8 - s))
        & 0xff00ff00;
    let lo = (((c1 & 0x00ff00ff)
        .wrapping_mul(w1)
        .wrapping_add((c2 & 0x00ff00ff).wrapping_mul(w2))
        .wrapping_add((c3 & 0x00ff00ff).wrapping_mul(w3)))
        >> s)
        & 0x00ff00ff;
    hi | lo
}

/// `P(m, r)`: `(k_shuffled & m) == r`.
#[inline]
fn pat(k_shuffled: i32, m: i32, r: i32) -> bool {
    (k_shuffled & m) == r
}

/// `DROP4(z)`.
#[inline]
fn drop4(z: usize) -> usize {
    if z > 4 { z - 1 } else { z }
}

/// `SHF(x, rot, n)` for a given `p##n`.
#[inline]
fn shf(x: i32, rot: bool, n: usize, pn: usize) -> i32 {
    let d = drop4(n);
    let shift = if rot { 7 - d } else { d };
    ((x >> shift) & 1) << drop4(pn)
}

/// `WDIFF(c1, c2)`.
#[inline]
fn wdiff(r2y: &[u32], c1: u32, c2: u32) -> i32 {
    yuv_diff(rgb2yuv(r2y, c1), rgb2yuv(r2y, c2))
}

/// `INTERP_BOOTSTRAP` return: `(k_shuffled, w0,w1,w3,w4,w5,w7)`.
#[inline]
#[allow(clippy::type_complexity)]
fn interp_bootstrap(
    r2y: &[u32],
    k: i32,
    w: &[u32; 9],
    p: &[usize; 9],
    rot: bool,
) -> (i32, [u32; 6]) {
    let _ = r2y;
    let k_shuffled = shf(k, rot, 0, p[0])
        | shf(k, rot, 1, p[1])
        | shf(k, rot, 2, p[2])
        | shf(k, rot, 3, p[3])
        | shf(k, rot, 5, p[5])
        | shf(k, rot, 6, p[6])
        | shf(k, rot, 7, p[7])
        | shf(k, rot, 8, p[8]);
    (
        k_shuffled,
        [w[p[0]], w[p[1]], w[p[3]], w[p[4]], w[p[5]], w[p[7]]],
    )
}

/// `hq2x_interp_1x1()`.
fn hq2x_interp_1x1(r2y: &[u32], k: i32, w: &[u32; 9], p: &[usize; 9]) -> u32 {
    let (ks, ww) = interp_bootstrap(r2y, k, w, p, false);
    let (w0, w1, w3, w4, w5, w7) = (ww[0], ww[1], ww[2], ww[3], ww[4], ww[5]);
    if (pat(ks, 0xbf, 0x37) || pat(ks, 0xdb, 0x13)) && wdiff(r2y, w1, w5) != 0 {
        return interp_2px(w4, 3, w3, 1, 2);
    }
    if (pat(ks, 0xdb, 0x49) || pat(ks, 0xef, 0x6d)) && wdiff(r2y, w7, w3) != 0 {
        return interp_2px(w4, 3, w1, 1, 2);
    }
    if (pat(ks, 0x0b, 0x0b) || pat(ks, 0xfe, 0x4a) || pat(ks, 0xfe, 0x1a))
        && wdiff(r2y, w3, w1) != 0
    {
        return w4;
    }
    if (pat(ks, 0x6f, 0x2a)
        || pat(ks, 0x5b, 0x0a)
        || pat(ks, 0xbf, 0x3a)
        || pat(ks, 0xdf, 0x5a)
        || pat(ks, 0x9f, 0x8a)
        || pat(ks, 0xcf, 0x8a)
        || pat(ks, 0xef, 0x4e)
        || pat(ks, 0x3f, 0x0e)
        || pat(ks, 0xfb, 0x5a)
        || pat(ks, 0xbb, 0x8a)
        || pat(ks, 0x7f, 0x5a)
        || pat(ks, 0xaf, 0x8a)
        || pat(ks, 0xeb, 0x8a))
        && wdiff(r2y, w3, w1) != 0
    {
        return interp_2px(w4, 3, w0, 1, 2);
    }
    if pat(ks, 0x0b, 0x08) {
        return interp_3px(w4, 2, w0, 1, w1, 1, 2);
    }
    if pat(ks, 0x0b, 0x02) {
        return interp_3px(w4, 2, w0, 1, w3, 1, 2);
    }
    if pat(ks, 0x2f, 0x2f) {
        return interp_3px(w4, 14, w3, 1, w1, 1, 4);
    }
    if pat(ks, 0xbf, 0x37) || pat(ks, 0xdb, 0x13) {
        return interp_3px(w4, 5, w1, 2, w3, 1, 3);
    }
    if pat(ks, 0xdb, 0x49) || pat(ks, 0xef, 0x6d) {
        return interp_3px(w4, 5, w3, 2, w1, 1, 3);
    }
    if pat(ks, 0x1b, 0x03) || pat(ks, 0x4f, 0x43) || pat(ks, 0x8b, 0x83) || pat(ks, 0x6b, 0x43) {
        return interp_2px(w4, 3, w3, 1, 2);
    }
    if pat(ks, 0x4b, 0x09) || pat(ks, 0x8b, 0x89) || pat(ks, 0x1f, 0x19) || pat(ks, 0x3b, 0x19) {
        return interp_2px(w4, 3, w1, 1, 2);
    }
    if pat(ks, 0x7e, 0x2a) || pat(ks, 0xef, 0xab) || pat(ks, 0xbf, 0x8f) || pat(ks, 0x7e, 0x0e) {
        return interp_3px(w4, 2, w3, 3, w1, 3, 3);
    }
    if pat(ks, 0xfb, 0x6a)
        || pat(ks, 0x6f, 0x6e)
        || pat(ks, 0x3f, 0x3e)
        || pat(ks, 0xfb, 0xfa)
        || pat(ks, 0xdf, 0xde)
        || pat(ks, 0xdf, 0x1e)
    {
        return interp_2px(w4, 3, w0, 1, 2);
    }
    if pat(ks, 0x0a, 0x00)
        || pat(ks, 0x4f, 0x4b)
        || pat(ks, 0x9f, 0x1b)
        || pat(ks, 0x2f, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0xee, 0x0a)
        || pat(ks, 0x7e, 0x0a)
        || pat(ks, 0xeb, 0x4b)
        || pat(ks, 0x3b, 0x1b)
    {
        return interp_3px(w4, 2, w3, 1, w1, 1, 2);
    }
    interp_3px(w4, 6, w3, 1, w1, 1, 3)
}

/// `hq3x_interp_2x1()`.
fn hq3x_interp_2x1(
    dst: &mut [u8],
    dst_linesize: usize,
    start_px: usize,
    r2y: &[u32],
    k: i32,
    w: &[u32; 9],
    pos00: usize,
    pos01: usize,
    p: &[usize; 9],
    rotate: bool,
) {
    let (ks, ww) = interp_bootstrap(r2y, k, w, p, rotate);
    let (w0, w1, w3, w4, w5, w7) = (ww[0], ww[1], ww[2], ww[3], ww[4], ww[5]);
    let d00 = start_px * 4 + dst_linesize * (pos00 >> 1) + (pos00 & 1) * 4;
    let d01 = start_px * 4 + dst_linesize * (pos01 >> 1) + (pos01 & 1) * 4;

    let v00 = if (pat(ks, 0xdb, 0x49) || pat(ks, 0xef, 0x6d)) && wdiff(r2y, w7, w3) != 0 {
        interp_2px(w4, 3, w1, 1, 2)
    } else if (pat(ks, 0xbf, 0x37) || pat(ks, 0xdb, 0x13)) && wdiff(r2y, w1, w5) != 0 {
        interp_2px(w4, 3, w3, 1, 2)
    } else if (pat(ks, 0x0b, 0x0b) || pat(ks, 0xfe, 0x4a) || pat(ks, 0xfe, 0x1a))
        && wdiff(r2y, w3, w1) != 0
    {
        w4
    } else if (pat(ks, 0x6f, 0x2a)
        || pat(ks, 0x5b, 0x0a)
        || pat(ks, 0xbf, 0x3a)
        || pat(ks, 0xdf, 0x5a)
        || pat(ks, 0x9f, 0x8a)
        || pat(ks, 0xcf, 0x8a)
        || pat(ks, 0xef, 0x4e)
        || pat(ks, 0x3f, 0x0e)
        || pat(ks, 0xfb, 0x5a)
        || pat(ks, 0xbb, 0x8a)
        || pat(ks, 0x7f, 0x5a)
        || pat(ks, 0xaf, 0x8a)
        || pat(ks, 0xeb, 0x8a))
        && wdiff(r2y, w3, w1) != 0
    {
        interp_2px(w4, 3, w0, 1, 2)
    } else if pat(ks, 0x4b, 0x09)
        || pat(ks, 0x8b, 0x89)
        || pat(ks, 0x1f, 0x19)
        || pat(ks, 0x3b, 0x19)
    {
        interp_2px(w4, 3, w1, 1, 2)
    } else if pat(ks, 0x1b, 0x03)
        || pat(ks, 0x4f, 0x43)
        || pat(ks, 0x8b, 0x83)
        || pat(ks, 0x6b, 0x43)
    {
        interp_2px(w4, 3, w3, 1, 2)
    } else if pat(ks, 0x7e, 0x2a)
        || pat(ks, 0xef, 0xab)
        || pat(ks, 0xbf, 0x8f)
        || pat(ks, 0x7e, 0x0e)
    {
        interp_2px(w3, 1, w1, 1, 1)
    } else if pat(ks, 0x4f, 0x4b)
        || pat(ks, 0x9f, 0x1b)
        || pat(ks, 0x2f, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0xee, 0x0a)
        || pat(ks, 0x7e, 0x0a)
        || pat(ks, 0xeb, 0x4b)
        || pat(ks, 0x3b, 0x1b)
    {
        interp_3px(w4, 2, w3, 7, w1, 7, 4)
    } else if pat(ks, 0x0b, 0x08)
        || pat(ks, 0xf9, 0x68)
        || pat(ks, 0xf3, 0x62)
        || pat(ks, 0x6d, 0x6c)
        || pat(ks, 0x67, 0x66)
        || pat(ks, 0x3d, 0x3c)
        || pat(ks, 0x37, 0x36)
        || pat(ks, 0xf9, 0xf8)
        || pat(ks, 0xdd, 0xdc)
        || pat(ks, 0xf3, 0xf2)
        || pat(ks, 0xd7, 0xd6)
        || pat(ks, 0xdd, 0x1c)
        || pat(ks, 0xd7, 0x16)
        || pat(ks, 0x0b, 0x02)
    {
        interp_2px(w4, 3, w0, 1, 2)
    } else {
        interp_3px(w4, 2, w3, 1, w1, 1, 2)
    };
    write_u32(dst, d00, v00);

    let v01 = if (pat(ks, 0xfe, 0xde)
        || pat(ks, 0x9e, 0x16)
        || pat(ks, 0xda, 0x12)
        || pat(ks, 0x17, 0x16)
        || pat(ks, 0x5b, 0x12)
        || pat(ks, 0xbb, 0x12))
        && wdiff(r2y, w1, w5) != 0
    {
        w4
    } else if (pat(ks, 0x0f, 0x0b)
        || pat(ks, 0x5e, 0x0a)
        || pat(ks, 0xfb, 0x7b)
        || pat(ks, 0x3b, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0x7a, 0x0a))
        && wdiff(r2y, w3, w1) != 0
    {
        w4
    } else if pat(ks, 0xbf, 0x8f)
        || pat(ks, 0x7e, 0x0e)
        || pat(ks, 0xbf, 0x37)
        || pat(ks, 0xdb, 0x13)
    {
        interp_2px(w1, 3, w4, 1, 2)
    } else if pat(ks, 0x02, 0x00)
        || pat(ks, 0x7c, 0x28)
        || pat(ks, 0xed, 0xa9)
        || pat(ks, 0xf5, 0xb4)
        || pat(ks, 0xd9, 0x90)
    {
        interp_2px(w4, 3, w1, 1, 2)
    } else if pat(ks, 0x4f, 0x4b)
        || pat(ks, 0xfb, 0x7b)
        || pat(ks, 0xfe, 0x7e)
        || pat(ks, 0x9f, 0x1b)
        || pat(ks, 0x2f, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0x7e, 0x0a)
        || pat(ks, 0xfb, 0x4b)
        || pat(ks, 0xfb, 0xdb)
        || pat(ks, 0xfe, 0xde)
        || pat(ks, 0xfe, 0x56)
        || pat(ks, 0x57, 0x56)
        || pat(ks, 0x97, 0x16)
        || pat(ks, 0x3f, 0x1e)
        || pat(ks, 0xdb, 0x12)
        || pat(ks, 0xbb, 0x12)
    {
        interp_2px(w4, 7, w1, 1, 3)
    } else {
        w4
    };
    write_u32(dst, d01, v01);
}

/// `hq4x_interp_2x2()`.
fn hq4x_interp_2x2(
    dst: &mut [u8],
    dst_linesize: usize,
    start_px: usize,
    r2y: &[u32],
    k: i32,
    w: &[u32; 9],
    pos00: usize,
    pos01: usize,
    pos10: usize,
    pos11: usize,
    p: &[usize; 9],
) {
    let (ks, ww) = interp_bootstrap(r2y, k, w, p, false);
    let (w0, w1, w3, w4, w5, w7) = (ww[0], ww[1], ww[2], ww[3], ww[4], ww[5]);
    let d00 = start_px * 4 + dst_linesize * (pos00 >> 1) + (pos00 & 1) * 4;
    let d01 = start_px * 4 + dst_linesize * (pos01 >> 1) + (pos01 & 1) * 4;
    let d10 = start_px * 4 + dst_linesize * (pos10 >> 1) + (pos10 & 1) * 4;
    let d11 = start_px * 4 + dst_linesize * (pos11 >> 1) + (pos11 & 1) * 4;

    let cond00 = (pat(ks, 0xbf, 0x37) || pat(ks, 0xdb, 0x13)) && wdiff(r2y, w1, w5) != 0;
    let cond01 = (pat(ks, 0xdb, 0x49) || pat(ks, 0xef, 0x6d)) && wdiff(r2y, w7, w3) != 0;
    let cond02 = (pat(ks, 0x6f, 0x2a)
        || pat(ks, 0x5b, 0x0a)
        || pat(ks, 0xbf, 0x3a)
        || pat(ks, 0xdf, 0x5a)
        || pat(ks, 0x9f, 0x8a)
        || pat(ks, 0xcf, 0x8a)
        || pat(ks, 0xef, 0x4e)
        || pat(ks, 0x3f, 0x0e)
        || pat(ks, 0xfb, 0x5a)
        || pat(ks, 0xbb, 0x8a)
        || pat(ks, 0x7f, 0x5a)
        || pat(ks, 0xaf, 0x8a)
        || pat(ks, 0xeb, 0x8a))
        && wdiff(r2y, w3, w1) != 0;
    let cond03 = pat(ks, 0xdb, 0x49) || pat(ks, 0xef, 0x6d);
    let cond04 = pat(ks, 0xbf, 0x37) || pat(ks, 0xdb, 0x13);
    let cond05 =
        pat(ks, 0x1b, 0x03) || pat(ks, 0x4f, 0x43) || pat(ks, 0x8b, 0x83) || pat(ks, 0x6b, 0x43);
    let cond06 =
        pat(ks, 0x4b, 0x09) || pat(ks, 0x8b, 0x89) || pat(ks, 0x1f, 0x19) || pat(ks, 0x3b, 0x19);
    let cond07 = pat(ks, 0x0b, 0x08)
        || pat(ks, 0xf9, 0x68)
        || pat(ks, 0xf3, 0x62)
        || pat(ks, 0x6d, 0x6c)
        || pat(ks, 0x67, 0x66)
        || pat(ks, 0x3d, 0x3c)
        || pat(ks, 0x37, 0x36)
        || pat(ks, 0xf9, 0xf8)
        || pat(ks, 0xdd, 0xdc)
        || pat(ks, 0xf3, 0xf2)
        || pat(ks, 0xd7, 0xd6)
        || pat(ks, 0xdd, 0x1c)
        || pat(ks, 0xd7, 0x16)
        || pat(ks, 0x0b, 0x02);
    let cond08 =
        (pat(ks, 0x0f, 0x0b) || pat(ks, 0x2b, 0x0b) || pat(ks, 0xfe, 0x4a) || pat(ks, 0xfe, 0x1a))
            && wdiff(r2y, w3, w1) != 0;
    let cond09 = pat(ks, 0x2f, 0x2f);
    let cond10 = pat(ks, 0x0a, 0x00);
    let cond11 = pat(ks, 0x0b, 0x09);
    let cond12 = pat(ks, 0x7e, 0x2a) || pat(ks, 0xef, 0xab);
    let cond13 = pat(ks, 0xbf, 0x8f) || pat(ks, 0x7e, 0x0e);
    let cond14 = pat(ks, 0x4f, 0x4b)
        || pat(ks, 0x9f, 0x1b)
        || pat(ks, 0x2f, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0xee, 0x0a)
        || pat(ks, 0x7e, 0x0a)
        || pat(ks, 0xeb, 0x4b)
        || pat(ks, 0x3b, 0x1b);
    let cond15 = pat(ks, 0x0b, 0x03);

    let v00 = if cond00 {
        interp_2px(w4, 5, w3, 3, 3)
    } else if cond01 {
        interp_2px(w4, 5, w1, 3, 3)
    } else if (pat(ks, 0x0b, 0x0b) || pat(ks, 0xfe, 0x4a) || pat(ks, 0xfe, 0x1a))
        && wdiff(r2y, w3, w1) != 0
    {
        w4
    } else if cond02 {
        interp_2px(w4, 5, w0, 3, 3)
    } else if cond03 {
        interp_2px(w4, 3, w3, 1, 2)
    } else if cond04 {
        interp_2px(w4, 3, w1, 1, 2)
    } else if cond05 {
        interp_2px(w4, 5, w3, 3, 3)
    } else if cond06 {
        interp_2px(w4, 5, w1, 3, 3)
    } else if pat(ks, 0x0f, 0x0b)
        || pat(ks, 0x5e, 0x0a)
        || pat(ks, 0x2b, 0x0b)
        || pat(ks, 0xbe, 0x0a)
        || pat(ks, 0x7a, 0x0a)
        || pat(ks, 0xee, 0x0a)
    {
        interp_2px(w1, 1, w3, 1, 1)
    } else if cond07 {
        interp_2px(w4, 5, w0, 3, 3)
    } else {
        interp_3px(w4, 2, w1, 1, w3, 1, 2)
    };
    write_u32(dst, d00, v00);

    let v01 = if cond00 {
        interp_2px(w4, 7, w3, 1, 3)
    } else if cond08 {
        w4
    } else if cond02 {
        interp_2px(w4, 3, w0, 1, 2)
    } else if cond09 {
        w4
    } else if cond10 {
        interp_3px(w4, 5, w1, 2, w3, 1, 3)
    } else if pat(ks, 0x0b, 0x08) {
        interp_3px(w4, 5, w1, 2, w0, 1, 3)
    } else if cond11 {
        interp_2px(w4, 5, w1, 3, 3)
    } else if cond04 {
        interp_2px(w1, 3, w4, 1, 2)
    } else if cond12 {
        interp_3px(w1, 2, w4, 1, w3, 1, 2)
    } else if cond13 {
        interp_2px(w1, 5, w3, 3, 3)
    } else if cond05 {
        interp_2px(w4, 7, w3, 1, 3)
    } else if pat(ks, 0xf3, 0x62)
        || pat(ks, 0x67, 0x66)
        || pat(ks, 0x37, 0x36)
        || pat(ks, 0xf3, 0xf2)
        || pat(ks, 0xd7, 0xd6)
        || pat(ks, 0xd7, 0x16)
        || pat(ks, 0x0b, 0x02)
    {
        interp_2px(w4, 3, w0, 1, 2)
    } else if cond14 {
        interp_2px(w1, 1, w4, 1, 1)
    } else {
        interp_2px(w4, 3, w1, 1, 2)
    };
    write_u32(dst, d01, v01);

    let v10 = if cond01 {
        interp_2px(w4, 7, w1, 1, 3)
    } else if cond08 {
        w4
    } else if cond02 {
        interp_2px(w4, 3, w0, 1, 2)
    } else if cond09 {
        w4
    } else if cond10 {
        interp_3px(w4, 5, w3, 2, w1, 1, 3)
    } else if pat(ks, 0x0b, 0x02) {
        interp_3px(w4, 5, w3, 2, w0, 1, 3)
    } else if cond15 {
        interp_2px(w4, 5, w3, 3, 3)
    } else if cond03 {
        interp_2px(w3, 3, w4, 1, 2)
    } else if cond13 {
        interp_3px(w3, 2, w4, 1, w1, 1, 2)
    } else if cond12 {
        interp_2px(w3, 5, w1, 3, 3)
    } else if cond06 {
        interp_2px(w4, 7, w1, 1, 3)
    } else if pat(ks, 0x0b, 0x08)
        || pat(ks, 0xf9, 0x68)
        || pat(ks, 0x6d, 0x6c)
        || pat(ks, 0x3d, 0x3c)
        || pat(ks, 0xf9, 0xf8)
        || pat(ks, 0xdd, 0xdc)
        || pat(ks, 0xdd, 0x1c)
    {
        interp_2px(w4, 3, w0, 1, 2)
    } else if cond14 {
        interp_2px(w3, 1, w4, 1, 1)
    } else {
        interp_2px(w4, 3, w3, 1, 2)
    };
    write_u32(dst, d10, v10);

    let v11 = if (pat(ks, 0x7f, 0x2b)
        || pat(ks, 0xef, 0xab)
        || pat(ks, 0xbf, 0x8f)
        || pat(ks, 0x7f, 0x0f))
        && wdiff(r2y, w3, w1) != 0
    {
        w4
    } else if cond02 {
        interp_2px(w4, 7, w0, 1, 3)
    } else if cond15 {
        interp_2px(w4, 7, w3, 1, 3)
    } else if cond11 {
        interp_2px(w4, 7, w1, 1, 3)
    } else if pat(ks, 0x0a, 0x00)
        || pat(ks, 0x7e, 0x2a)
        || pat(ks, 0xef, 0xab)
        || pat(ks, 0xbf, 0x8f)
        || pat(ks, 0x7e, 0x0e)
    {
        interp_3px(w4, 6, w3, 1, w1, 1, 3)
    } else if cond07 {
        interp_2px(w4, 7, w0, 1, 3)
    } else {
        w4
    };
    write_u32(dst, d11, v11);
}

#[inline]
fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline]
fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
}

/// The 3x3 neighbourhood of `hqx_filter()` (`w[9]`), with edge clamping.
fn hqx_get_w(src: &[u8], src_linesize: usize, x: i32, y: i32, width: i32, height: i32) -> [u32; 9] {
    let prevline: i32 = if y > 0 {
        -((src_linesize / 4) as i32)
    } else {
        0
    };
    let nextline: i32 = if y < height - 1 {
        (src_linesize / 4) as i32
    } else {
        0
    };
    let prevcol: i32 = -i32::from(x > 0);
    let nextcol: i32 = i32::from(x < width - 1);
    let base = (y as usize) * src_linesize + (x as usize) * 4;
    let idx = |off: i32| -> usize { (base as i64 + i64::from(off) * 4) as usize };
    [
        read_u32(src, idx(prevcol + prevline)),
        read_u32(src, idx(prevline)),
        read_u32(src, idx(prevline + nextcol)),
        read_u32(src, idx(prevcol)),
        read_u32(src, idx(0)),
        read_u32(src, idx(nextcol)),
        read_u32(src, idx(prevcol + nextline)),
        read_u32(src, idx(nextline)),
        read_u32(src, idx(nextline + nextcol)),
    ]
}

/// `vf_hqx.c` - hq2x/hq3x/hq4x magnification (RGB32 packed input).
pub struct HqxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `n` (2..4, default 3).
    pub n: i32,
    configured: bool,
}

impl HqxFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            n: 3,
            configured: false,
        });
        walk_opts(args, &["n"], |k, v| {
            match k {
                "n" => s.n = parse_int_opt(v, 2.0, 4.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output`: output dimensions.
    #[must_use]
    pub fn output_size(&self, w: i32, h: i32) -> (i32, i32) {
        (w * self.n, h * self.n)
    }
}

impl FilterInstance for HqxFilter {
    fn name(&self) -> &str {
        "hqx"
    }

    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }

    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_PIX_FMT_BGR0]
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        // AV_PIX_FMT_RGB32 = AV_PIX_FMT_NE(0RGB, BGR0).
        if d.name != "bgr0" && d.name != "0rgb" {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        // Build the 64 MiB lookup table at configure time like the C init().
        let _ = rgbtoyuv_table();
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, in_frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let n = self.n as usize;
        let mut out = alloc_video_frame(
            in_frame.format,
            in_frame.width * self.n,
            in_frame.height * self.n,
        )?;
        av_frame_copy_props(&mut out, &in_frame);
        out.width = in_frame.width * self.n;
        out.height = in_frame.height * self.n;
        let r2y = rgbtoyuv_table();
        let src = in_frame.plane(0);
        let src_linesize = in_frame.linesize[0] as usize;
        let dst_linesize = out.linesize[0] as usize;
        let height = in_frame.height;
        let width = in_frame.width;
        {
            let dst = out.plane_mut(0);
            for y in 0..height {
                for x in 0..width {
                    let w = hqx_get_w(src, src_linesize, x, y, width, height);
                    let yuv1 = rgb2yuv(r2y, w[4]);
                    let mut pattern = 0i32;
                    for j in 0..9usize {
                        if j == 4 {
                            continue;
                        }
                        if w[4] != w[j] && yuv_diff(yuv1, rgb2yuv(r2y, w[j])) != 0 {
                            pattern |= 1 << drop4(j);
                        }
                    }

                    let out_base = (y as usize) * n * dst_linesize + (x as usize) * n * 4;
                    let ob = out_base / 4;
                    let dst32_linesize = dst_linesize;
                    match n {
                        2 => {
                            let vals = [
                                hq2x_interp_1x1(r2y, pattern, &w, &[0, 1, 2, 3, 4, 5, 6, 7, 8]),
                                hq2x_interp_1x1(r2y, pattern, &w, &[2, 1, 0, 5, 4, 3, 8, 7, 6]),
                                hq2x_interp_1x1(r2y, pattern, &w, &[6, 7, 8, 3, 4, 5, 0, 1, 2]),
                                hq2x_interp_1x1(r2y, pattern, &w, &[8, 7, 6, 5, 4, 3, 2, 1, 0]),
                            ];
                            write_u32(dst, out_base, vals[0]);
                            write_u32(dst, out_base + 4, vals[1]);
                            write_u32(dst, out_base + dst32_linesize, vals[2]);
                            write_u32(dst, out_base + dst32_linesize + 4, vals[3]);
                        }
                        3 => {
                            hq3x_interp_2x1(
                                dst,
                                dst32_linesize,
                                ob,
                                r2y,
                                pattern,
                                &w,
                                0,
                                1,
                                &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                                false,
                            );

                            hq3x_interp_2x1(
                                dst,
                                dst32_linesize,
                                ob + 1,
                                r2y,
                                pattern,
                                &w,
                                1,
                                3,
                                &[2, 5, 8, 1, 4, 7, 0, 3, 6],
                                true,
                            );
                            hq3x_interp_2x1(
                                dst,
                                dst32_linesize,
                                ob + dst32_linesize / 4,
                                r2y,
                                pattern,
                                &w,
                                2,
                                0,
                                &[6, 3, 0, 7, 4, 1, 8, 5, 2],
                                true,
                            );
                            hq3x_interp_2x1(
                                dst,
                                dst32_linesize,
                                ob + dst32_linesize / 4 + 1,
                                r2y,
                                pattern,
                                &w,
                                3,
                                2,
                                &[8, 7, 6, 5, 4, 3, 2, 1, 0],
                                false,
                            );
                            write_u32(dst, out_base + dst32_linesize + 4, w[4]);
                        }
                        4 => {
                            hq4x_interp_2x2(
                                dst,
                                dst32_linesize,
                                ob,
                                r2y,
                                pattern,
                                &w,
                                0,
                                1,
                                2,
                                3,
                                &[0, 1, 2, 3, 4, 5, 6, 7, 8],
                            );
                            hq4x_interp_2x2(
                                dst,
                                dst32_linesize,
                                ob + 2,
                                r2y,
                                pattern,
                                &w,
                                1,
                                0,
                                3,
                                2,
                                &[2, 1, 0, 5, 4, 3, 8, 7, 6],
                            );
                            hq4x_interp_2x2(
                                dst,
                                dst32_linesize,
                                ob + dst32_linesize / 2,
                                r2y,
                                pattern,
                                &w,
                                2,
                                3,
                                0,
                                1,
                                &[6, 7, 8, 3, 4, 5, 0, 1, 2],
                            );
                            hq4x_interp_2x2(
                                dst,
                                dst32_linesize,
                                ob + dst32_linesize / 2 + 2,
                                r2y,
                                pattern,
                                &w,
                                3,
                                2,
                                1,
                                0,
                                &[8, 7, 6, 5, 4, 3, 2, 1, 0],
                            );
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        Ok(out)
    }
}

// ===================================================================== fspp
//
// Port of `vf_fspp.c` + `vf_fsppdsp.c` (the scalar C DSP that `-cpuflags 0`
// selects).

/// `ff_fspp_dither[8][8]`.
const FSPP_DITHER: [[u8; 8]; 8] = [
    [0, 48, 12, 60, 3, 51, 15, 63],
    [32, 16, 44, 28, 35, 19, 47, 31],
    [8, 56, 4, 52, 11, 59, 7, 55],
    [40, 24, 36, 20, 43, 27, 39, 23],
    [2, 50, 14, 62, 1, 49, 13, 61],
    [34, 18, 46, 30, 33, 17, 45, 29],
    [10, 58, 6, 54, 9, 57, 5, 53],
    [42, 26, 38, 22, 41, 25, 37, 21],
];

const FSPP_BLOCKSZ: usize = 12;
const FSPP_MAX_LEVEL: i32 = 5;

// FIX(x, s) = (int)(x * (1 << s) + 0.5), from vf_fsppdsp.c.
const FIX_0_382683433: i32 = 6270; // FIX(0.382683433, 14)
const FIX_0_541196100: i32 = 8867; // FIX(0.541196100, 14)
const FIX_0_707106781: i32 = 11585; // FIX(M_SQRT1_2, 14)
const FIX_1_306562965: i32 = 21407; // FIX(1.306562965, 14)
const FIX_1_414213562_A: i32 = 23170; // FIX(M_SQRT2, 14)
const FIX_1_847759065: i32 = 15137; // FIX(1.847759065, 13)
const FIX_2_613125930: i32 = -21406; // FIX(-2.613125930, 13)
const FIX_1_414213562: i32 = 11585; // FIX(M_SQRT2, 13)
const FIX_1_082392200: i32 = 8867; // FIX(1.082392200, 13)

/// `custom_threshold[64]` after the `REORDER()` macro.
const CUSTOM_THRESHOLD: [i16; 64] = [
    295, 38, 71, 71, 40, 237, 296, 19, 185, 53, 245, 102, 73, 121, 193, 27, 141, 50, 158, 97, 73,
    107, 129, 26, 109, 45, 102, 82, 66, 98, 116, 23, 95, 38, 71, 70, 56, 81, 94, 20, 74, 30, 56,
    56, 44, 66, 77, 15, 50, 21, 38, 38, 30, 45, 53, 11, 26, 11, 20, 20, 15, 23, 27, 5,
];

/// `MULTIPLY16H()`.
#[inline]
fn mult16h(x: i32, k: i32) -> i32 {
    x.wrapping_mul(k) >> 16
}

/// `DESCALE()`.
#[inline]
fn fspp_descale(x: i32, n: i32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// `THRESHOLD()`: `if (((unsigned)((x) + t)) >= t * 2) r = (x); else r = 0;`
macro_rules! threshold {
    ($r:ident, $x:expr, $t:expr) => {{
        let x = $x;
        let t = $t;
        $r = if x.wrapping_add(t) as u32 >= t.wrapping_mul(2) as u32 {
            x
        } else {
            0
        };
    }};
}

/// `ff_store_slice_c()`.
fn fspp_store_slice(
    dst: &mut [u8],
    mut dst_off: usize,
    dst_stride: usize,
    src: &mut [i16],
    mut src_base: usize,
    src_stride: usize,
    width: usize,
    height: usize,
    log2_scale: usize,
) {
    for y in 0..height {
        let d = &FSPP_DITHER[y];
        let mut x = 0;
        while x < width {
            for pos in 0..8 {
                let mut temp = (i32::from(src[src_base + x + pos])
                    + (i32::from(d[pos]) >> log2_scale))
                    >> (6 - log2_scale);
                src[src_base + x + pos] = 0;
                let idx = src_base as i64 + (x + pos) as i64 - 8 * src_stride as i64;
                src[idx as usize] = 0;
                temp = i32::from(av_clip_uint8(temp));
                dst[dst_off + x + pos] = temp as u8;
            }
            x += 8;
        }
        src_base += src_stride;
        dst_off += dst_stride;
    }
}

/// `ff_store_slice2_c()`.
fn fspp_store_slice2(
    dst: &mut [u8],
    mut dst_off: usize,
    dst_stride: usize,
    src: &mut [i16],
    mut src_base: usize,
    src_stride: usize,
    width: usize,
    height: usize,
    log2_scale: usize,
) {
    for y in 0..height {
        let d = &FSPP_DITHER[y];
        let mut x = 0;
        while x < width {
            for pos in 0..8 {
                let mut temp = (i32::from(src[src_base + x + pos])
                    + i32::from(src[src_base + x + pos + 16 * src_stride])
                    + (i32::from(d[pos]) >> log2_scale))
                    >> (6 - log2_scale);
                src[src_base + x + pos + 16 * src_stride] = 0;
                temp = i32::from(av_clip_uint8(temp));
                dst[dst_off + x + pos] = temp as u8;
            }
            x += 8;
        }
        src_base += src_stride;
        dst_off += dst_stride;
    }
}

/// `ff_mul_thrmat_c()`.
fn fspp_mul_thrmat(noq: &[i16; 64], thr: &mut [i16; 64], q: i32) {
    for a in 0..64 {
        thr[a] = (q * i32::from(noq[a])) as i16;
    }
}

/// `ff_column_fidct_c()`.
fn fspp_column_fidct(thr: &[i16; 64], data: &[i16], output: &mut [i16], cnt: i32) {
    let mut c = cnt;
    let mut outer = 0usize;
    while c > 0 {
        for ctr in 0..8usize {
            let di = outer * 16 + ctr;
            let d = |k: usize| i32::from(data[di + 8 * k]);
            let mut tmp0 = d(0).wrapping_add(d(7));
            let mut tmp7 = d(0).wrapping_sub(d(7));
            let mut tmp1 = d(1).wrapping_add(d(6));
            let mut tmp6 = d(1).wrapping_sub(d(6));
            let mut tmp2 = d(2).wrapping_add(d(5));
            let mut tmp5 = d(2).wrapping_sub(d(5));
            let mut tmp3 = d(3).wrapping_add(d(4));
            let mut tmp4 = d(3).wrapping_sub(d(4));

            // Even part of FDCT
            let tmp10 = tmp0.wrapping_add(tmp3);
            let tmp13 = tmp0.wrapping_sub(tmp3);
            let tmp11 = tmp1.wrapping_add(tmp2);
            let tmp12 = tmp1.wrapping_sub(tmp2);

            let d0 = tmp10.wrapping_add(tmp11);
            let d4 = tmp10.wrapping_sub(tmp11);

            let z1 = mult16h(tmp12.wrapping_add(tmp13), FIX_0_707106781 << 2);
            let d2 = tmp13.wrapping_add(z1);
            let d6 = tmp13.wrapping_sub(z1);

            // Even part of IDCT
            threshold!(tmp0, d0, i32::from(thr[ctr + 0 * 8]));
            threshold!(tmp1, d2, i32::from(thr[ctr + 2 * 8]));
            threshold!(tmp2, d4, i32::from(thr[ctr + 4 * 8]));
            threshold!(tmp3, d6, i32::from(thr[ctr + 6 * 8]));
            tmp0 = tmp0.wrapping_add(2);
            let tmp10 = tmp0.wrapping_add(tmp2) >> 2;
            let tmp11 = tmp0.wrapping_sub(tmp2) >> 2;

            let tmp13 = tmp1.wrapping_add(tmp3) >> 2;
            let tmp12 = mult16h(tmp1.wrapping_sub(tmp3), FIX_1_414213562_A).wrapping_sub(tmp13);

            let tmp0 = tmp10.wrapping_add(tmp13);
            let tmp3 = tmp10.wrapping_sub(tmp13);
            let tmp1 = tmp11.wrapping_add(tmp12);
            let tmp2 = tmp11.wrapping_sub(tmp12);

            // Odd part of FDCT
            let tmp10 = tmp4.wrapping_add(tmp5);
            let tmp11 = tmp5.wrapping_add(tmp6);
            let tmp12 = tmp6.wrapping_add(tmp7);

            let z5 = mult16h(tmp10.wrapping_sub(tmp12), FIX_0_382683433 << 2);
            let z2 = mult16h(tmp10, FIX_0_541196100 << 2).wrapping_add(z5);
            let z4 = mult16h(tmp12, FIX_1_306562965 << 2).wrapping_add(z5);
            let z3 = mult16h(tmp11, FIX_0_707106781 << 2);

            let z11 = tmp7.wrapping_add(z3);
            let z13 = tmp7.wrapping_sub(z3);

            let d5 = z13.wrapping_add(z2);
            let d3 = z13.wrapping_sub(z2);
            let d1 = z11.wrapping_add(z4);
            let d7 = z11.wrapping_sub(z4);

            // Odd part of IDCT
            threshold!(tmp4, d1, i32::from(thr[ctr + 1 * 8]));
            threshold!(tmp5, d3, i32::from(thr[ctr + 3 * 8]));
            threshold!(tmp6, d5, i32::from(thr[ctr + 5 * 8]));
            threshold!(tmp7, d7, i32::from(thr[ctr + 7 * 8]));

            // Simd version uses here a shortcut for the tmp5,tmp6,tmp7 == 0
            let z13 = tmp6.wrapping_add(tmp5);
            let z10 = tmp6.wrapping_sub(tmp5) * 2;
            let z11 = tmp4.wrapping_add(tmp7);
            let z12 = tmp4.wrapping_sub(tmp7) * 2;

            let tmp7 = z11.wrapping_add(z13) >> 2;
            let tmp11 = mult16h(z11.wrapping_sub(z13), FIX_1_414213562 << 1);
            let z5 = mult16h(z10.wrapping_add(z12), FIX_1_847759065);
            let tmp10 = mult16h(z12, FIX_1_082392200).wrapping_sub(z5);
            let tmp12 = mult16h(z10, FIX_2_613125930).wrapping_add(z5);

            let tmp6 = tmp12.wrapping_sub(tmp7);
            let tmp5 = tmp11.wrapping_sub(tmp6);
            let tmp4 = tmp10.wrapping_add(tmp5);

            let wi = outer * 16 + ctr;
            output[wi + 8 * 0] = output[wi + 8 * 0].wrapping_add((tmp0.wrapping_add(tmp7)) as i16);
            output[wi + 8 * 1] = output[wi + 8 * 1].wrapping_add((tmp1.wrapping_add(tmp6)) as i16);
            output[wi + 8 * 2] = output[wi + 8 * 2].wrapping_add((tmp2.wrapping_add(tmp5)) as i16);
            output[wi + 8 * 3] = output[wi + 8 * 3].wrapping_add((tmp3.wrapping_sub(tmp4)) as i16);
            output[wi + 8 * 4] = output[wi + 8 * 4].wrapping_add((tmp3.wrapping_add(tmp4)) as i16);
            output[wi + 8 * 5] = output[wi + 8 * 5].wrapping_add((tmp2.wrapping_sub(tmp5)) as i16);
            output[wi + 8 * 6] = tmp1.wrapping_sub(tmp6) as i16;
            output[wi + 8 * 7] = tmp0.wrapping_sub(tmp7) as i16;
        }
        outer += 1;
        c -= 2;
    }
}

/// `ff_row_idct_c()`.
fn fspp_row_idct(wsptr: &[i16], output: &mut [i16], output_stride: usize, cnt: i32) {
    let mut w = 0usize;
    let mut o = 0usize;
    for _ in 0..cnt * 4 {
        let s = |k: usize| i32::from(wsptr[w + k]);
        // Even part
        let tmp10 = s(2).wrapping_add(s(3));
        let tmp11 = s(2).wrapping_sub(s(3));

        let tmp13 = s(0).wrapping_add(s(1));
        let tmp12 = mult16h(s(0).wrapping_sub(s(1)), FIX_1_414213562_A)
            .wrapping_mul(4)
            .wrapping_sub(tmp13);

        let tmp0 = tmp10.wrapping_add(tmp13);
        let tmp3 = tmp10.wrapping_sub(tmp13);
        let tmp1 = tmp11.wrapping_add(tmp12);
        let tmp2 = tmp11.wrapping_sub(tmp12);

        // Odd part
        let z13 = s(4).wrapping_add(s(5));
        let z10 = s(4).wrapping_sub(s(5));
        let z11 = s(6).wrapping_add(s(7));
        let z12 = s(6).wrapping_sub(s(7));

        let tmp7 = z11.wrapping_add(z13);
        let tmp11 = mult16h(z11.wrapping_sub(z13), FIX_1_414213562);

        let z5 = mult16h(z10.wrapping_add(z12), FIX_1_847759065);
        let tmp10 = mult16h(z12, FIX_1_082392200).wrapping_sub(z5);
        let tmp12 = mult16h(z10, FIX_2_613125930).wrapping_add(z5);

        let tmp6 = tmp12.wrapping_mul(8).wrapping_sub(tmp7);
        let tmp5 = tmp11.wrapping_mul(8).wrapping_sub(tmp6);
        let tmp4 = tmp10.wrapping_mul(8).wrapping_add(tmp5);

        output[o + 0 * output_stride] =
            output[o + 0 * output_stride]
                .wrapping_add(fspp_descale(tmp0.wrapping_add(tmp7), 3) as i16);
        output[o + 1 * output_stride] =
            output[o + 1 * output_stride]
                .wrapping_add(fspp_descale(tmp1.wrapping_add(tmp6), 3) as i16);
        output[o + 2 * output_stride] =
            output[o + 2 * output_stride]
                .wrapping_add(fspp_descale(tmp2.wrapping_add(tmp5), 3) as i16);
        output[o + 3 * output_stride] =
            output[o + 3 * output_stride]
                .wrapping_add(fspp_descale(tmp3.wrapping_sub(tmp4), 3) as i16);
        output[o + 4 * output_stride] =
            output[o + 4 * output_stride]
                .wrapping_add(fspp_descale(tmp3.wrapping_add(tmp4), 3) as i16);
        output[o + 5 * output_stride] =
            output[o + 5 * output_stride]
                .wrapping_add(fspp_descale(tmp2.wrapping_sub(tmp5), 3) as i16);
        output[o + 6 * output_stride] =
            output[o + 6 * output_stride]
                .wrapping_add(fspp_descale(tmp1.wrapping_sub(tmp6), 3) as i16);
        output[o + 7 * output_stride] =
            output[o + 7 * output_stride]
                .wrapping_add(fspp_descale(tmp0.wrapping_sub(tmp7), 3) as i16);
        o += 1;
        w += 8;
    }
}

/// `ff_row_fdct_c()`.
fn fspp_row_fdct(data: &mut [i16], pixels: &[u8], pix_base: usize, line_size: usize, cnt: i32) {
    let mut d = 0usize;
    let mut p = pix_base;
    for _ in 0..cnt * 4 {
        let px = |k: usize| i32::from(pixels[p + k * line_size]);
        let tmp0 = px(0).wrapping_add(px(7));
        let tmp7 = px(0).wrapping_sub(px(7));
        let tmp1 = px(1).wrapping_add(px(6));
        let tmp6 = px(1).wrapping_sub(px(6));
        let tmp2 = px(2).wrapping_add(px(5));
        let tmp5 = px(2).wrapping_sub(px(5));
        let tmp3 = px(3).wrapping_add(px(4));
        let tmp4 = px(3).wrapping_sub(px(4));

        // Even part
        let tmp10 = tmp0.wrapping_add(tmp3);
        let tmp13 = tmp0.wrapping_sub(tmp3);
        let tmp11 = tmp1.wrapping_add(tmp2);
        let tmp12 = tmp1.wrapping_sub(tmp2);

        data[d + 2] = tmp10.wrapping_add(tmp11) as i16;
        data[d + 3] = tmp10.wrapping_sub(tmp11) as i16;

        let z1 = mult16h(tmp12.wrapping_add(tmp13), FIX_0_707106781 << 2);
        data[d + 0] = tmp13.wrapping_add(z1) as i16;
        data[d + 1] = tmp13.wrapping_sub(z1) as i16;

        // Odd part
        let tmp10 = tmp4.wrapping_add(tmp5);
        let tmp11 = tmp5.wrapping_add(tmp6);
        let tmp12 = tmp6.wrapping_add(tmp7);

        let z5 = mult16h(tmp10.wrapping_sub(tmp12), FIX_0_382683433 << 2);
        let z2 = mult16h(tmp10, FIX_0_541196100 << 2).wrapping_add(z5);
        let z4 = mult16h(tmp12, FIX_1_306562965 << 2).wrapping_add(z5);
        let z3 = mult16h(tmp11, FIX_0_707106781 << 2);

        let z11 = tmp7.wrapping_add(z3);
        let z13 = tmp7.wrapping_sub(z3);

        data[d + 4] = z13.wrapping_add(z2) as i16;
        data[d + 5] = z13.wrapping_sub(z2) as i16;
        data[d + 6] = z11.wrapping_add(z4) as i16;
        data[d + 7] = z11.wrapping_sub(z4) as i16;

        p += 1;
        d += 8;
    }
}

/// 8-bit members of `vf_fspp.c`'s `pix_fmts[]` (the whole list).
pub const FSPP_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv410p", "yuv440p", "yuvj444p", "yuvj422p",
    "yuvj420p", "yuvj440p", "gbrp", "gray",
];

/// `vf_fspp.c` - fast simple post-processing.
pub struct FsppFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `quality` (4..MAX_LEVEL, default 4): `log2_count`.
    pub log2_count: i32,
    /// `qp` (0..64, default 0): forced quantizer.
    pub qp: i32,
    /// `strength` (-15..32, default 0).
    pub strength: i32,
    /// `use_bframe_qp` (bool, default 0).
    pub use_bframe_qp: i32,
    hsub: i32,
    vsub: i32,
    temp_stride: usize,
    prev_q: i32,
    src: Vec<u8>,
    temp: Vec<i16>,
    threshold_mtx_noq: [i16; 64],
    threshold_mtx: [i16; 64],
    configured: bool,
}

impl FsppFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            log2_count: 4,
            qp: 0,
            strength: 0,
            use_bframe_qp: 0,
            hsub: 0,
            vsub: 0,
            temp_stride: 0,
            prev_q: 0,
            src: Vec::new(),
            temp: Vec::new(),
            threshold_mtx_noq: [0; 64],
            threshold_mtx: [0; 64],
            configured: false,
        });
        walk_opts(
            args,
            &["quality", "qp", "strength", "use_bframe_qp"],
            |k, v| {
                match k {
                    "quality" => {
                        s.log2_count = parse_int_opt(v, 4.0, f64::from(FSPP_MAX_LEVEL))? as i32;
                    }
                    "qp" => s.qp = parse_int_opt(v, 0.0, 64.0)? as i32,
                    "strength" => s.strength = parse_int_opt(v, -15.0, 32.0)? as i32,
                    "use_bframe_qp" => s.use_bframe_qp = parse_int_opt(v, 0.0, 1.0)? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    fn filter(
        &mut self,
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        width: usize,
        height: usize,
        is_luma: bool,
    ) {
        let temp_stride = self.temp_stride;
        let log2_count = self.log2_count;
        let stride = if is_luma { temp_stride } else { width + 16 };
        let step = 6 - log2_count;

        // C: if (!src || !dst) return; (planes beyond nb_planes are NULL)
        if src.is_empty() || dst.is_empty() {
            return;
        }

        let mut block_align = [0i16; 8 * 8 * FSPP_BLOCKSZ * 2];

        // memset(block3, 0, 4 * 8 * BLOCKSZ)
        for i in 0..(4 * 8 * FSPP_BLOCKSZ / 2) {
            block_align[8 * 8 * FSPP_BLOCKSZ + i] = 0;
        }

        for y in 0..height {
            let index = 8 + 8 * stride + y * stride;
            self.src[index..index + width]
                .copy_from_slice(&src[y * src_stride..y * src_stride + width]);
            for x in 0..8 {
                self.src[index - x - 1] = self.src[index + x];
                self.src[index + width + x] = self.src[index + width - x - 1];
            }
        }

        for y in 0..8 {
            let (d, s) = ((7 - y) * stride, (y + 8) * stride);
            self.src.copy_within(s..s + stride, d);
            let (d, s) = ((height + 8 + y) * stride, (height - y + 7) * stride);
            self.src.copy_within(s..s + stride, d);
        }

        for y in 8..24 {
            let off = 8 + y * stride;
            for i in 0..width {
                self.temp[off + i] = 0;
            }
        }

        let mut y = step as usize;
        while (y as i32) < height as i32 + 8 {
            let y1 = y as i32 - 8 + step;
            // qy (the qp-table row) is only needed for QP side data, which
            // this crate's harness does not model.

            fspp_row_fdct(
                &mut block_align[0..],
                &self.src,
                y * stride + 2 - (y & 1),
                stride,
                2,
            );

            let limit = width as i32 + 8 - 8 * (FSPP_BLOCKSZ as i32 - 1);
            let mut x0 = 0i32;
            while x0 < limit {
                let x0u = x0 as usize;
                fspp_row_fdct(
                    &mut block_align[8 * 8..],
                    &self.src,
                    y * stride + 8 + x0u + 2 - (y & 1),
                    stride,
                    2 * (FSPP_BLOCKSZ as i32 - 1),
                );

                // `p->qp` forces the threshold matrix; the qp_table path
                // needs QP side data that this crate does not model.
                {
                    let (block, block3) = block_align.split_at_mut(8 * 8 * FSPP_BLOCKSZ);
                    fspp_column_fidct(
                        &self.threshold_mtx,
                        block,
                        block3,
                        8 * (FSPP_BLOCKSZ as i32 - 1),
                    );
                }
                let roff = (y & 15) * stride + x0u + 2 - (y & 1);
                fspp_row_idct(
                    &block_align[8 * 8 * FSPP_BLOCKSZ..],
                    &mut self.temp[roff..],
                    stride,
                    2 * (FSPP_BLOCKSZ as i32 - 1),
                );
                block_align.copy_within((FSPP_BLOCKSZ - 1) * 64..(FSPP_BLOCKSZ - 1) * 64 + 64, 0);
                block_align.copy_within(
                    8 * 8 * FSPP_BLOCKSZ + (FSPP_BLOCKSZ - 1) * 64
                        ..8 * 8 * FSPP_BLOCKSZ + (FSPP_BLOCKSZ - 1) * 64 + 48,
                    8 * 8 * FSPP_BLOCKSZ,
                );
                x0 += 8 * (FSPP_BLOCKSZ as i32 - 1);
            }

            let es = width as i32 + 8 - x0;
            if es > 8 {
                fspp_row_fdct(
                    &mut block_align[8 * 8..],
                    &self.src,
                    y * stride + 8 + x0 as usize + 2 - (y & 1),
                    stride,
                    (es - 4) >> 2,
                );
            }
            {
                let (block, block3) = block_align.split_at_mut(8 * 8 * FSPP_BLOCKSZ);
                fspp_column_fidct(&self.threshold_mtx, block, block3, es & !1);
            }
            if es > 3 {
                let roff = (y & 15) * stride + x0 as usize + 2 - (y & 1);
                fspp_row_idct(
                    &block_align[8 * 8 * FSPP_BLOCKSZ..],
                    &mut self.temp[roff..],
                    stride,
                    es >> 2,
                );
            }

            if (y1 & 7) == 0 && y1 != 0 {
                if (y1 & 8) != 0 {
                    fspp_store_slice(
                        dst,
                        ((y1 - 8) & !7) as usize * dst_stride,
                        dst_stride,
                        &mut self.temp,
                        8 + 8 * stride,
                        stride,
                        width,
                        8,
                        (5 - log2_count) as usize,
                    );
                } else {
                    fspp_store_slice2(
                        dst,
                        ((y1 - 8) & !7) as usize * dst_stride,
                        dst_stride,
                        &mut self.temp,
                        8,
                        stride,
                        width,
                        8,
                        (5 - log2_count) as usize,
                    );
                }
            }
            y += step as usize;
        }

        let y = y as i32;
        if (y & 7) != 0 {
            let h = (y & 7) as usize;
            let off = (((y - 8) & !7) as usize) * dst_stride;
            if (y & 8) != 0 {
                fspp_store_slice(
                    dst,
                    off,
                    dst_stride,
                    &mut self.temp,
                    8 + 8 * stride,
                    stride,
                    width,
                    h,
                    (5 - log2_count) as usize,
                );
            } else {
                fspp_store_slice2(
                    dst,
                    off,
                    dst_stride,
                    &mut self.temp,
                    8,
                    stride,
                    width,
                    h,
                    (5 - log2_count) as usize,
                );
            }
        }
    }
}

impl FilterInstance for FsppFilter {
    fn name(&self) -> &str {
        "fspp"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format < 0 || link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, FSPP_FORMATS8) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.hsub = desc.log2_chroma_w;
        self.vsub = desc.log2_chroma_h;
        self.temp_stride = ((link.w + 16 + 15) & !15) as usize;
        let h = ((link.h + 16 + 15) & !15) as usize;
        self.src = vec![0u8; self.temp_stride * h];
        self.temp = vec![0i16; self.temp_stride * h];
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let bias = (1 << 4) + self.strength;
        for i in 0..64 {
            self.threshold_mtx_noq[i] =
                (f64::from(CUSTOM_THRESHOLD[i]) * (f64::from(bias) / 71.0) + 0.5) as i32 as i16;
        }
        if self.qp != 0 {
            self.prev_q = self.qp;
            let noq = self.threshold_mtx_noq;
            fspp_mul_thrmat(&noq, &mut self.threshold_mtx, self.qp);
        }

        // Without a QP table and without the `qp` option the C filter is a
        // passthrough. QP side-data extraction (`ff_qp_table_extract`) is not
        // modelled here.
        if self.log2_count == 0 || self.qp == 0 {
            return Ok(frame);
        }

        let aligned_w = (frame.width + 7) & !7;
        let aligned_h = (frame.height + 7) & !7;
        let mut out = alloc_video_frame(frame.format, aligned_w, aligned_h)?;
        av_frame_copy_props(&mut out, &frame);
        out.width = frame.width;
        out.height = frame.height;

        let hsub = self.hsub;
        let vsub = self.vsub;
        let cw = ceil_rshift(frame.width, hsub) as usize;
        let ch = ceil_rshift(frame.height, vsub) as usize;
        let w = frame.width as usize;
        let h = frame.height as usize;

        {
            let dst_ls = out.linesize[0] as usize;
            self.filter(
                out.plane_mut(0),
                dst_ls,
                frame.plane(0),
                frame.linesize[0] as usize,
                w,
                h,
                true,
            );
        }
        for p in 1..=2usize {
            let dst_ls = out.linesize[p] as usize;
            self.filter(
                out.plane_mut(p),
                dst_ls,
                frame.plane(p),
                frame.linesize[p] as usize,
                cw,
                ch,
                false,
            );
        }

        if frame.plane_exists(3) {
            let w = frame.width as usize;
            let h = frame.height as usize;
            let dls = out.linesize[3] as usize;
            let sls = frame.linesize[3] as usize;
            copy_plane(out.plane_mut(3), 0, dls, frame.plane(3), 0, sls, w, h);
        }

        Ok(out)
    }
}

// ===================================================================== idet
//
// Port of `vf_idet.c` + the 8-bit `ff_idet_filter_line_c()` of
// `vf_idetdsp.c`.

/// `Type`.
const IDET_TFF: u8 = 0;
const IDET_BFF: u8 = 1;
const IDET_PROGRESSIVE: u8 = 2;
const IDET_UNDETERMINED: u8 = 3;

/// `RepeatedField`.
const IDET_REPEAT_NONE: usize = 0;
const IDET_REPEAT_TOP: usize = 1;
const IDET_REPEAT_BOTTOM: usize = 2;

/// `PRECISION`.
const IDET_PRECISION: u64 = 1048576;
/// `HIST_SIZE`.
const IDET_HIST_SIZE: usize = 4;

fn idet_type2str(t: u8) -> &'static str {
    match t {
        IDET_TFF => "tff",
        IDET_BFF => "bff",
        IDET_PROGRESSIVE => "progressive",
        _ => "undetermined",
    }
}

fn idet_rep2str(r: usize) -> &'static str {
    match r {
        IDET_REPEAT_NONE => "neither",
        IDET_REPEAT_TOP => "top",
        _ => "bottom",
    }
}

/// `uintpow()`.
fn idet_uintpow(b: u64, e: u32) -> u64 {
    let mut r = 1u64;
    for _ in 0..e {
        r = r.wrapping_mul(b);
    }
    r
}

/// `av_dict_set_fxp()` (the `%0*d` fraction format of the C).
fn idet_dict_set_fxp(meta: &mut Vec<(String, String)>, key: &str, value: u64, digits: u32) {
    let print_precision = idet_uintpow(10, digits);
    let v = av_rescale(value as i64, print_precision as i64, IDET_PRECISION as i64);
    let s = format!(
        "{}.{:0width$}",
        v / print_precision as i64,
        v % print_precision as i64,
        width = digits as usize
    );
    meta.push((key.to_string(), s));
}

/// `ff_idet_filter_line_c()` (8-bit).
fn idet_filter_line8(a: &[u8], b: &[u8], c: &[u8], w: usize) -> i32 {
    let mut ret = 0i32;
    for x in 0..w {
        let v = (i32::from(a[x]) + i32::from(c[x])) - 2 * i32::from(b[x]);
        ret = ret.wrapping_add(v.abs());
    }
    ret
}

/// `vf_idet.c` - interlace detection (metadata only).
pub struct IdetFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `intl_thres` (default 1.04).
    pub intl_thres: f32,
    /// `prog_thres` (default 1.5).
    pub prog_thres: f32,
    /// `rep_thres` (default 3.0).
    pub rep_thres: f32,
    /// `half_life` (default 0).
    pub half_life: f32,
    /// `analyze_interlaced_flag` (default 0).
    pub analyze_interlaced_flag: i32,
    decay_coefficient: u64,
    last_type: u8,
    history: [u8; IDET_HIST_SIZE],
    repeats: [u64; 3],
    prestat: [u64; 4],
    poststat: [u64; 4],
    /// Totals printed by the C `uninit()`.
    pub total_repeats: [u64; 3],
    pub total_prestat: [u64; 4],
    pub total_poststat: [u64; 4],
    cur: Option<AVFrame>,
    next: Option<AVFrame>,
    prev: Option<AVFrame>,
    interlaced_flag_accuracy: i32,
    analyze_interlaced_flag_done: bool,
    eof: bool,
    w: i32,
    h: i32,
    format: i32,
    /// The `lavfi.idet.*` metadata of every output frame, in upstream order.
    pub metadata_log: Vec<Vec<(String, String)>>,
    pending_extra: Vec<AVFrame>,
    configured: bool,
}

impl IdetFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            intl_thres: 1.04,
            prog_thres: 1.5,
            rep_thres: 3.0,
            half_life: 0.0,
            analyze_interlaced_flag: 0,
            decay_coefficient: IDET_PRECISION,
            last_type: IDET_UNDETERMINED,
            history: [IDET_UNDETERMINED; IDET_HIST_SIZE],
            repeats: [0; 3],
            prestat: [0; 4],
            poststat: [0; 4],
            total_repeats: [0; 3],
            total_prestat: [0; 4],
            total_poststat: [0; 4],
            cur: None,
            next: None,
            prev: None,
            interlaced_flag_accuracy: 0,
            analyze_interlaced_flag_done: false,
            eof: false,
            w: 0,
            h: 0,
            format: -1,
            metadata_log: Vec::new(),
            pending_extra: Vec::new(),
            configured: false,
        });
        walk_opts(
            args,
            &[
                "intl_thres",
                "prog_thres",
                "rep_thres",
                "half_life",
                "analyze_interlaced_flag",
            ],
            |k, v| {
                match k {
                    "intl_thres" => {
                        s.intl_thres = parse_float_opt(v, -1.0, f64::from(f32::MAX))?;
                    }
                    "prog_thres" => {
                        s.prog_thres = parse_float_opt(v, -1.0, f64::from(f32::MAX))?;
                    }
                    "rep_thres" => {
                        s.rep_thres = parse_float_opt(v, -1.0, f64::from(f32::MAX))?;
                    }
                    "half_life" => {
                        s.half_life = parse_float_opt(v, -1.0, f64::from(i32::MAX))?;
                    }
                    "analyze_interlaced_flag" => {
                        s.analyze_interlaced_flag =
                            parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        s.eof = false;
        s.last_type = IDET_UNDETERMINED;
        s.history = [IDET_UNDETERMINED; IDET_HIST_SIZE];
        s.decay_coefficient = if s.half_life > 0.0 {
            let v = f64::from(IDET_PRECISION as u32) * 2f64.powf(-1.0 / f64::from(s.half_life));
            v.round_ties_even() as u64
        } else {
            IDET_PRECISION
        };
        Ok(s)
    }

    /// The `filter()` function of the C: computes the type/repeat decisions
    /// and updates the statistics and the current frame's metadata.
    fn process(&mut self) {
        let mut cur = self.cur.take().unwrap();
        let prev = self.prev.take().unwrap();
        let next = self.next.take().unwrap();
        let desc = av_pix_fmt_desc_get(cur.format).unwrap();

        let mut alpha = [0i64; 2];
        let mut delta = 0i64;
        let mut gamma = [0i64; 2];

        for i in 0..desc.nb_components.max(0) as usize {
            let mut w = cur.width;
            let mut h = cur.height;
            if i > 0 && i < 3 {
                w = ceil_rshift(w, desc.log2_chroma_w);
                h = ceil_rshift(h, desc.log2_chroma_h);
            }
            if w <= 0 || h <= 0 {
                continue;
            }
            let refs = cur.linesize[i] as usize;
            let pls = prev.linesize[i] as usize;
            let nls = next.linesize[i] as usize;
            let cp = cur.plane(i);
            let pp = prev.plane(i);
            let np = next.plane(i);
            for y in 2..h - 2 {
                let y = y as usize;
                let above = &cp[(y - 1) * refs..];
                let row = &cp[y * refs..];
                let below = &cp[(y + 1) * refs..];
                let prow = &pp[y * pls..];
                let nrow = &np[y * nls..];
                let w = w as usize;
                alpha[y & 1] += i64::from(idet_filter_line8(above, prow, below, w));
                alpha[(y ^ 1) & 1] += i64::from(idet_filter_line8(above, nrow, below, w));
                delta += i64::from(idet_filter_line8(above, row, below, w));
                gamma[(y ^ 1) & 1] += i64::from(idet_filter_line8(row, prow, row, w));
            }
        }

        let it = self.intl_thres;
        let pt = self.prog_thres;
        let rt = self.rep_thres;
        let ty = if (alpha[0] as f32) > it * (alpha[1] as f32) {
            IDET_TFF
        } else if (alpha[1] as f32) > it * (alpha[0] as f32) {
            IDET_BFF
        } else if (alpha[1] as f32) > pt * (delta as f32) {
            IDET_PROGRESSIVE
        } else {
            IDET_UNDETERMINED
        };
        let repeat = if (gamma[0] as f32) > rt * (gamma[1] as f32) {
            IDET_REPEAT_TOP
        } else if (gamma[1] as f32) > rt * (gamma[0] as f32) {
            IDET_REPEAT_BOTTOM
        } else {
            IDET_REPEAT_NONE
        };

        self.history.copy_within(0..IDET_HIST_SIZE - 1, 1);
        self.history[0] = ty;
        let mut best_type = IDET_UNDETERMINED;
        let mut m = 0;
        for i in 0..IDET_HIST_SIZE {
            if self.history[i] != IDET_UNDETERMINED {
                if best_type == IDET_UNDETERMINED {
                    best_type = self.history[i];
                }
                if self.history[i] == best_type {
                    m += 1;
                } else {
                    m = 0;
                    break;
                }
            }
        }
        if self.last_type == IDET_UNDETERMINED {
            if m != 0 {
                self.last_type = best_type;
            }
        } else if m > 2 {
            self.last_type = best_type;
        }

        if self.last_type == IDET_TFF {
            cur.flags |= rustmpeg_util::frame::frame_flag::INTERLACED
                | rustmpeg_util::frame::frame_flag::TOP_FIELD_FIRST;
        } else if self.last_type == IDET_BFF {
            cur.flags &= !rustmpeg_util::frame::frame_flag::TOP_FIELD_FIRST;
            cur.flags |= rustmpeg_util::frame::frame_flag::INTERLACED;
        } else if self.last_type == IDET_PROGRESSIVE {
            cur.flags &= !rustmpeg_util::frame::frame_flag::INTERLACED;
        }

        for i in 0..3 {
            self.repeats[i] = av_rescale(
                self.repeats[i] as i64,
                self.decay_coefficient as i64,
                IDET_PRECISION as i64,
            ) as u64;
        }
        for i in 0..4 {
            self.prestat[i] = av_rescale(
                self.prestat[i] as i64,
                self.decay_coefficient as i64,
                IDET_PRECISION as i64,
            ) as u64;
            self.poststat[i] = av_rescale(
                self.poststat[i] as i64,
                self.decay_coefficient as i64,
                IDET_PRECISION as i64,
            ) as u64;
        }

        self.total_repeats[repeat] += 1;
        self.repeats[repeat] += IDET_PRECISION;

        self.total_prestat[ty as usize] += 1;
        self.prestat[ty as usize] += IDET_PRECISION;

        self.total_poststat[self.last_type as usize] += 1;
        self.poststat[self.last_type as usize] += IDET_PRECISION;

        let mut meta: Vec<(String, String)> = Vec::new();
        meta.push((
            "lavfi.idet.repeated.current_frame".to_string(),
            idet_rep2str(repeat).to_string(),
        ));
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.repeated.neither",
            self.repeats[IDET_REPEAT_NONE],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.repeated.top",
            self.repeats[IDET_REPEAT_TOP],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.repeated.bottom",
            self.repeats[IDET_REPEAT_BOTTOM],
            2,
        );
        meta.push((
            "lavfi.idet.single.current_frame".to_string(),
            idet_type2str(ty).to_string(),
        ));
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.single.tff",
            self.prestat[IDET_TFF as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.single.bff",
            self.prestat[IDET_BFF as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.single.progressive",
            self.prestat[IDET_PROGRESSIVE as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.single.undetermined",
            self.prestat[IDET_UNDETERMINED as usize],
            2,
        );
        meta.push((
            "lavfi.idet.multiple.current_frame".to_string(),
            idet_type2str(self.last_type).to_string(),
        ));
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.multiple.tff",
            self.poststat[IDET_TFF as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.multiple.bff",
            self.poststat[IDET_BFF as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.multiple.progressive",
            self.poststat[IDET_PROGRESSIVE as usize],
            2,
        );
        idet_dict_set_fxp(
            &mut meta,
            "lavfi.idet.multiple.undetermined",
            self.poststat[IDET_UNDETERMINED as usize],
            2,
        );

        for (k, v) in &meta {
            rustmpeg_util::av_dict_set(&mut cur.metadata, Some(k), Some(v), 0);
        }
        self.metadata_log.push(meta);

        self.cur = Some(cur);
        self.prev = Some(prev);
        self.next = Some(next);
    }

    fn filter_frame_inner(&mut self, picref: AVFrame) -> Result<AVFrame, i32> {
        use rustmpeg_util::frame::frame_flag;

        // initial frame(s) and not interlaced, just pass through for
        // the analyze_interlaced_flag mode
        if self.analyze_interlaced_flag != 0
            && (picref.flags & frame_flag::INTERLACED) == 0
            && self.next.is_none()
        {
            return Ok(picref);
        }
        if self.analyze_interlaced_flag_done {
            let mut picref = picref;
            if (picref.flags & frame_flag::INTERLACED) != 0 && self.interlaced_flag_accuracy < 0 {
                picref.flags &= !frame_flag::INTERLACED;
            }
            return Ok(picref);
        }

        self.prev = None;

        if picref.width != self.w || picref.height != self.h || picref.format != self.format {
            self.w = picref.width;
            self.h = picref.height;
            self.format = picref.format;
            self.cur = None;
            self.next = None;
        }

        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = Some(picref);

        if self.cur.is_none() {
            self.cur = match av_frame_clone(self.next.as_ref().unwrap()) {
                Some(f) => Some(f),
                None => return Err(-12),
            };
        }
        if self.prev.is_none() {
            return Err(EAGAIN);
        }

        if self.analyze_interlaced_flag != 0 {
            if (self.cur.as_ref().unwrap().flags & frame_flag::INTERLACED) != 0 {
                self.cur.as_mut().unwrap().flags &= !frame_flag::INTERLACED;
                self.process();
                if self.last_type == IDET_PROGRESSIVE {
                    self.interlaced_flag_accuracy -= 1;
                    self.analyze_interlaced_flag -= 1;
                } else if self.last_type != IDET_UNDETERMINED {
                    self.interlaced_flag_accuracy += 1;
                    self.analyze_interlaced_flag -= 1;
                }
                if self.analyze_interlaced_flag == 1 {
                    let cur = av_frame_clone(self.cur.as_ref().unwrap()).ok_or(-12)?;
                    let next = self.next.as_ref().unwrap();
                    if (next.flags & frame_flag::INTERLACED) != 0
                        && self.interlaced_flag_accuracy < 0
                    {
                        self.next.as_mut().unwrap().flags &= !frame_flag::INTERLACED;
                    }
                    self.analyze_interlaced_flag_done = true;
                    // In the C both frames are forwarded; the second is
                    // dropped here and returned by `flush()`.
                    self.pending_extra
                        .push(av_frame_clone(self.next.as_ref().unwrap()).ok_or(-12)?);
                    return Ok(cur);
                }
            }
        } else {
            self.process();
        }

        av_frame_clone(self.cur.as_ref().unwrap()).ok_or(-12)
    }

    /// The three `uninit()` summary lines of the C, formatted `%6` like it.
    #[must_use]
    pub fn summary_lines(&self) -> Vec<String> {
        vec![
            format!(
                "Repeated Fields: Neither:{:6} Top:{:6} Bottom:{:6}",
                self.total_repeats[0], self.total_repeats[1], self.total_repeats[2]
            ),
            format!(
                "Single frame detection: TFF:{:6} BFF:{:6} Progressive:{:6} Undetermined:{:6}",
                self.total_prestat[0],
                self.total_prestat[1],
                self.total_prestat[2],
                self.total_prestat[3]
            ),
            format!(
                "Multi frame detection: TFF:{:6} BFF:{:6} Progressive:{:6} Undetermined:{:6}",
                self.total_poststat[0],
                self.total_poststat[1],
                self.total_poststat[2],
                self.total_poststat[3]
            ),
        ]
    }

    /// `request_frame()` at EOF: feed one last clone of `next` and return
    /// the frame `filter_frame()` emits.
    pub fn flush_frame(&mut self) -> Result<Option<AVFrame>, i32> {
        if let Some(f) = self.pending_extra.pop() {
            return Ok(Some(f));
        }
        if self.eof {
            return Ok(None);
        }
        if self.cur.is_some() && !self.analyze_interlaced_flag_done {
            let next = match self.next.as_ref().and_then(av_frame_clone) {
                Some(n) => n,
                None => return Ok(None),
            };
            self.eof = true;
            let out = self.filter_frame_inner(next)?;
            return Ok(Some(out));
        }
        Ok(None)
    }
}

/// 8-bit members of `vf_idet.c`'s `pix_fmts[]`.
pub const IDET_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuv410p", "yuv411p", "gray", "yuvj420p", "yuvj422p",
    "yuvj444p", "yuv440p", "yuvj440p", "yuva420p", "yuva422p", "yuva444p",
];

impl FilterInstance for IdetFilter {
    fn name(&self) -> &str {
        "idet"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format < 0 || link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, IDET_FORMATS8) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.w = link.w;
        self.h = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        self.filter_frame_inner(frame)
    }
}

impl StreamFilter for IdetFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        match self.filter_frame(link, frame) {
            Ok(f) => {
                let mut v = vec![f];
                if let Some(extra) = self.pending_extra.pop() {
                    v.push(extra);
                }
                Ok(v)
            }
            Err(EAGAIN) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        match self.flush_frame()? {
            Some(f) => Ok(vec![f]),
            None => Ok(Vec::new()),
        }
    }
}

// =================================================================== pullup
//
// Port of `vf_pullup.c` + `vf_pullup.h`. The C's circular doubly linked list
// of fields and its 10 fixed buffers are kept verbatim: fields live in a
// growable arena and link each other by index, buffers are indices into a
// fixed array with the same lock counters.

const F_HAVE_BREAKS: u32 = 1;
const F_HAVE_AFFINITY: u32 = 2;

const BREAK_LEFT: i32 = 1;
const BREAK_RIGHT: i32 = 2;

const PULLUP_NB_BUFFERS: usize = 10;

#[derive(Clone, Default)]
struct PullupBuffer {
    lock: [i32; 2],
    planes: [Vec<u8>; 4],
}

struct PullupField {
    parity: i32,
    buffer: Option<usize>,
    flags: u32,
    breaks: i32,
    affinity: i32,
    diffs: Vec<i32>,
    combs: Vec<i32>,
    vars: Vec<i32>,
    prev: usize,
    next: usize,
}

#[derive(Default)]
struct PullupFrame {
    lock: i32,
    length: i32,
    parity: i32,
    ifields: [Option<usize>; 4],
    ofields: [Option<usize>; 2],
    buffer: Option<usize>,
}

/// `ABS()`.
#[inline]
fn pullup_abs(a: i32) -> i32 {
    (a ^ (a >> 31)) - (a >> 31)
}

/// `diff_c()`.
fn pullup_diff(a: &[u8], mut ai: usize, b: &[u8], mut bi: usize, s: usize) -> i32 {
    let mut diff = 0i32;
    for _ in 0..4 {
        for j in 0..8 {
            diff += pullup_abs(i32::from(a[ai + j]) - i32::from(b[bi + j]));
        }
        ai += s;
        bi += s;
    }
    diff
}

/// `comb_c()`.
fn pullup_comb(a: &[u8], mut ai: usize, b: &[u8], mut bi: usize, s: usize) -> i32 {
    let mut comb = 0i32;
    for _ in 0..4 {
        for j in 0..8 {
            comb += pullup_abs(
                (i32::from(a[ai + j]) << 1) - i32::from(b[bi + j - s]) - i32::from(b[bi + j]),
            );
            comb += pullup_abs(
                (i32::from(b[bi + j]) << 1) - i32::from(a[ai + j]) - i32::from(a[ai + j + s]),
            );
        }
        ai += s;
        bi += s;
    }
    comb
}

/// `var_c()`.
fn pullup_var(a: &[u8], mut ai: usize, _b: &[u8], _bi: usize, s: usize) -> i32 {
    let mut var = 0i32;
    for _ in 0..3 {
        for j in 0..8 {
            var += pullup_abs(i32::from(a[ai + j]) - i32::from(a[ai + j + s]));
        }
        ai += s;
    }
    4 * var
}

/// 8-bit members of `vf_pullup.c`'s `pix_fmts[]`.
pub const PULLUP_FORMATS: &[&str] = &[
    "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuv444p", "yuv440p", "yuv422p", "yuv420p",
    "yuv411p", "yuv410p", "yuvj411p", "gray",
];

/// `vf_pullup.c` - pullup from field sequence to frames.
pub struct PullupFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `jl` (default 1).
    pub junk_left: i32,
    /// `jr` (default 1).
    pub junk_right: i32,
    /// `jt` (default 4).
    pub junk_top: i32,
    /// `jb` (default 4).
    pub junk_bottom: i32,
    /// `sb` (bool, default 0, range -1..1).
    pub strict_breaks: i32,
    /// `mp` (default y = 0).
    pub metric_plane: i32,
    strict_pairs: i32,
    metric_w: i32,
    metric_h: i32,
    metric_length: i32,
    metric_offset: i32,
    nb_planes: usize,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    fields: Vec<PullupField>,
    first: Option<usize>,
    last: Option<usize>,
    head: usize,
    buffers: Vec<PullupBuffer>,
    frame: PullupFrame,
    w: i32,
    h: i32,
    format: i32,
    configured: bool,
}

impl PullupFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            junk_left: 1,
            junk_right: 1,
            junk_top: 4,
            junk_bottom: 4,
            strict_breaks: 0,
            metric_plane: 0,
            strict_pairs: 0,
            metric_w: 0,
            metric_h: 0,
            metric_length: 0,
            metric_offset: 0,
            nb_planes: 0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            fields: Vec::new(),
            first: None,
            last: None,
            head: 0,
            buffers: vec![PullupBuffer::default(); PULLUP_NB_BUFFERS],
            frame: PullupFrame::default(),
            w: 0,
            h: 0,
            format: -1,
            configured: false,
        });
        walk_opts(args, &["jl", "jr", "jt", "jb", "sb", "mp"], |k, v| {
            match k {
                "jl" => s.junk_left = parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32,
                "jr" => s.junk_right = parse_int_opt(v, 0.0, f64::from(i32::MAX))? as i32,
                "jt" => s.junk_top = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32,
                "jb" => s.junk_bottom = parse_int_opt(v, 1.0, f64::from(i32::MAX))? as i32,
                "sb" => s.strict_breaks = parse_int_opt(v, -1.0, 1.0)? as i32,
                "mp" => {
                    s.metric_plane =
                        parse_int_named(v, &[("y", 0), ("u", 1), ("v", 2)], 0.0, 2.0)? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn field(&self, i: usize) -> &PullupField {
        &self.fields[i]
    }

    // ------------------------------------------------------------ buffers

    fn alloc_buffer(&mut self, b: usize) {
        if !self.buffers[b].planes[0].is_empty() {
            return;
        }
        for i in 0..self.nb_planes {
            self.buffers[b].planes[i] =
                vec![0u8; (self.planeheight[i] * self.planewidth[i]).max(0) as usize];
        }
        if self.nb_planes == 1 {
            self.buffers[b].planes[1] = vec![0u8; 4 * 256];
        }
    }

    fn lock_buffer(&mut self, b: Option<usize>, parity: i32) -> Option<usize> {
        let b = b?;
        if (parity + 1) & 1 != 0 {
            self.buffers[b].lock[0] += 1;
        }
        if (parity + 1) & 2 != 0 {
            self.buffers[b].lock[1] += 1;
        }
        Some(b)
    }

    fn release_buffer(&mut self, b: Option<usize>, parity: i32) {
        let Some(b) = b else { return };
        if (parity + 1) & 1 != 0 {
            self.buffers[b].lock[0] -= 1;
        }
        if (parity + 1) & 2 != 0 {
            self.buffers[b].lock[1] -= 1;
        }
    }

    fn get_buffer(&mut self, parity: i32) -> Option<usize> {
        if parity < 2 && self.last.is_some() {
            let last = self.last.unwrap();
            if parity != self.fields[last].parity {
                if let Some(lb) = self.fields[last].buffer {
                    if self.buffers[lb].lock[parity as usize] == 0 {
                        self.alloc_buffer(lb);
                        return self.lock_buffer(Some(lb), parity);
                    }
                }
            }
        }
        for i in 0..PULLUP_NB_BUFFERS {
            if self.buffers[i].lock[0] != 0 {
                continue;
            }
            if self.buffers[i].lock[1] != 0 {
                continue;
            }
            self.alloc_buffer(i);
            return self.lock_buffer(Some(i), parity);
        }
        if parity == 2 {
            return None;
        }
        for i in 0..PULLUP_NB_BUFFERS {
            if ((parity + 1) & 1) != 0 && self.buffers[i].lock[0] != 0 {
                continue;
            }
            if ((parity + 1) & 2) != 0 && self.buffers[i].lock[1] != 0 {
                continue;
            }
            self.alloc_buffer(i);
            return self.lock_buffer(Some(i), parity);
        }
        None
    }

    // --------------------------------------------------------------- ring

    fn new_field(&mut self, prev: usize, next: usize, metric_length: usize) -> usize {
        let idx = self.fields.len();
        self.fields.push(PullupField {
            parity: 0,
            buffer: None,
            flags: 0,
            breaks: 0,
            affinity: 0,
            diffs: vec![0i32; metric_length],
            combs: vec![0i32; metric_length],
            vars: vec![0i32; metric_length],
            prev,
            next,
        });
        idx
    }

    /// `make_field_queue(s, 8)`.
    fn make_field_queue(&mut self) {
        let len = self.metric_length.max(0) as usize;
        self.fields.clear();
        self.head = self.new_field(0, 0, len);
        let head = self.head;
        let mut prev = head;
        for _ in 0..8 {
            let f = self.new_field(prev, head, len);
            self.fields[prev].next = f;
            prev = f;
        }
        self.fields[head].prev = prev;
        self.fields[prev].next = head;
        self.first = None;
        self.last = None;
    }

    /// `check_field_queue()`: grow the ring when full.
    fn check_field_queue(&mut self) {
        let head = self.head;
        let Some(first) = self.first else { return };
        if self.fields[head].next == first {
            let len = self.metric_length.max(0) as usize;
            let f = self.new_field(head, first, len);
            self.fields[head].next = f;
            self.fields[first].prev = f;
        }
    }

    // ------------------------------------------------------------ metrics

    #[allow(clippy::too_many_arguments)]
    fn compute_metric(&self, dest: &mut [i32], fa: usize, pa: i32, fb: usize, pb: i32, func: u8) {
        let mp = self.metric_plane as usize;
        let xstep = 8usize;
        let pw = self.planewidth[mp] as usize;
        let ystep = pw << 3;
        let stride = pw << 1;
        let w = self.metric_w * 8;
        let (Some(ab), Some(bb)) = (self.fields[fa].buffer, self.fields[fb].buffer) else {
            return;
        };
        if ab == bb && pa == pb {
            for v in dest.iter_mut().take(self.metric_length.max(0) as usize) {
                *v = 0;
            }
            return;
        }
        let a = &self.buffers[ab].planes[mp];
        let b = &self.buffers[bb].planes[mp];
        let mut ai = (pa * self.planewidth[mp] + self.metric_offset) as isize;
        let mut bi = (pb * self.planewidth[mp] + self.metric_offset) as isize;
        let mut k = 0usize;
        for _y in 0..self.metric_h.max(0) {
            let mut x = 0i32;
            while x < w {
                let ax = (ai + x as isize) as usize;
                let bx = (bi + x as isize) as usize;
                dest[k] = match func {
                    0 => pullup_diff(a, ax, b, bx, stride),
                    1 => pullup_comb(a, ax, b, bx, stride),
                    _ => pullup_var(a, ax, b, bx, stride),
                };
                k += 1;
                x += xstep as i32;
            }
            ai += ystep as isize;
            bi += ystep as isize;
        }
    }

    fn submit_field(&mut self, b: usize, parity: i32) {
        self.check_field_queue();
        if self.last.is_some() && self.field(self.last.unwrap()).parity == parity {
            return;
        }
        let head = self.head;
        let buf = self.lock_buffer(Some(b), parity);
        {
            let f = &mut self.fields[head];
            f.parity = parity;
            f.buffer = buf;
            f.flags = 0;
            f.breaks = 0;
            f.affinity = 0;
        }
        let pp = self.fields[self.fields[head].prev].prev;
        let mut diffs = std::mem::take(&mut self.fields[head].diffs);
        self.compute_metric(&mut diffs, head, parity, pp, parity, 0);
        self.fields[head].diffs = diffs;

        let (fa, pa, fb, pb) = if parity != 0 {
            (self.fields[head].prev, 0, head, 1)
        } else {
            (head, 0, self.fields[head].prev, 1)
        };
        let mut combs = std::mem::take(&mut self.fields[head].combs);
        self.compute_metric(&mut combs, fa, pa, fb, pb, 1);
        self.fields[head].combs = combs;

        let mut vars = std::mem::take(&mut self.fields[head].vars);
        self.compute_metric(&mut vars, head, parity, head, -1, 2);
        self.fields[head].vars = vars;

        if self.first.is_none() {
            self.first = Some(head);
        }
        self.last = Some(head);
        self.head = self.fields[head].next;
    }

    // ------------------------------------------------------- field logic

    fn queue_length(&self, begin: Option<usize>, end: Option<usize>) -> i32 {
        let (Some(mut f), Some(end)) = (begin, end) else {
            return 0;
        };
        let mut count = 1;
        while f != end {
            f = self.fields[f].next;
            count += 1;
        }
        count
    }

    fn find_first_break(&self, mut f: usize, max: i32) -> i32 {
        for i in 0..max {
            if self.fields[f].breaks & BREAK_RIGHT != 0
                || self.fields[self.fields[f].next].breaks & BREAK_LEFT != 0
            {
                return i + 1;
            }
            f = self.fields[f].next;
        }
        0
    }

    fn compute_breaks(&mut self, f0: usize) {
        let f1 = self.fields[f0].next;
        let f2 = self.fields[f1].next;
        let f3 = self.fields[f2].next;
        let (mut max_l, mut max_r) = (0i32, 0i32);

        if self.fields[f0].flags & F_HAVE_BREAKS != 0 {
            return;
        }
        self.fields[f0].flags |= F_HAVE_BREAKS;

        if self.fields[f0].buffer == self.fields[f2].buffer
            && self.fields[f1].buffer != self.fields[f3].buffer
        {
            self.fields[f2].breaks |= BREAK_RIGHT;
            return;
        }
        if self.fields[f0].buffer != self.fields[f2].buffer
            && self.fields[f1].buffer == self.fields[f3].buffer
        {
            self.fields[f1].breaks |= BREAK_LEFT;
            return;
        }

        for i in 0..self.metric_length.max(0) as usize {
            let l = self.fields[f2].diffs[i] - self.fields[f3].diffs[i];
            if l > max_l {
                max_l = l;
            }
            if -l > max_r {
                max_r = -l;
            }
        }

        // Don't get tripped up when differences are mostly quant error
        if max_l + max_r < 128 {
            return;
        }
        if max_l > 4 * max_r {
            self.fields[f1].breaks |= BREAK_LEFT;
        }
        if max_r > 4 * max_l {
            self.fields[f2].breaks |= BREAK_RIGHT;
        }
    }

    fn compute_affinity(&mut self, f: usize) {
        if self.fields[f].flags & F_HAVE_AFFINITY != 0 {
            return;
        }
        self.fields[f].flags |= F_HAVE_AFFINITY;

        let n1 = self.fields[f].next;
        let n2 = self.fields[self.fields[f].next].next;
        if self.fields[f].buffer == self.fields[n2].buffer {
            self.fields[f].affinity = 1;
            self.fields[n1].affinity = 0;
            self.fields[n2].affinity = -1;
            self.fields[n1].flags |= F_HAVE_AFFINITY;
            self.fields[n2].flags |= F_HAVE_AFFINITY;
            return;
        }

        let (mut max_l, mut max_r) = (0i32, 0i32);
        for i in 0..self.metric_length.max(0) as usize {
            let v = self.fields[f].vars[i];
            let lv = self.fields[self.fields[f].prev].vars[i];
            let rv = self.fields[self.fields[f].next].vars[i];
            let mut lc = self.fields[f].combs[i] - 2 * if v < lv { v } else { lv };
            let mut rc =
                self.fields[self.fields[f].next].combs[i] - 2 * if v < rv { v } else { rv };
            lc = lc.max(0);
            rc = rc.max(0);
            let l = lc - rc;
            if l > max_l {
                max_l = l;
            }
            if -l > max_r {
                max_r = -l;
            }
        }
        if max_l + max_r < 64 {
            return;
        }
        if max_r > 6 * max_l {
            self.fields[f].affinity = -1;
        } else if max_l > 6 * max_r {
            self.fields[f].affinity = 1;
        }
    }

    fn decide_frame_length(&mut self) -> i32 {
        if self.queue_length(self.first, self.last) < 4 {
            return 0;
        }
        let f0 = self.first.unwrap();
        let f1 = self.fields[f0].next;
        let f2 = self.fields[f1].next;
        let n = self.queue_length(Some(f0), self.last);
        let mut f = f0;
        for i in 0..n - 1 {
            if i < n - 3 {
                self.compute_breaks(f);
            }
            self.compute_affinity(f);
            f = self.fields[f].next;
        }
        if self.fields[f0].affinity == -1 {
            return 1;
        }
        let mut l = self.find_first_break(f0, 3);
        if l == 1 && self.strict_breaks < 0 {
            l = 0;
        }
        match l {
            1 => {
                1 + i32::from(
                    self.strict_breaks < 1
                        && self.fields[f0].affinity == 1
                        && self.fields[f1].affinity == -1,
                )
            }
            2 => {
                if self.strict_pairs != 0
                    && (self.fields[self.fields[f0].prev].breaks & BREAK_RIGHT) != 0
                    && (self.fields[f2].breaks & BREAK_LEFT) != 0
                    && (self.fields[f0].affinity != 1 || self.fields[f1].affinity != -1)
                {
                    return 1;
                }
                1 + i32::from(self.fields[f1].affinity != 1)
            }
            3 => 2 + i32::from(self.fields[f2].affinity != 1),
            _ => {
                if self.fields[f1].affinity == 1 {
                    1
                } else if self.fields[f1].affinity == -1 {
                    2
                } else if self.fields[f2].affinity == -1 {
                    if self.fields[f0].affinity == 1 { 3 } else { 1 }
                } else {
                    2
                }
            }
        }
    }

    fn get_frame(&mut self) -> Option<()> {
        let n = self.decide_frame_length();
        let first = self.first.unwrap();
        let aff0 = self.fields[self.fields[first].next].affinity;
        if n == 0 || self.frame.lock != 0 {
            return None;
        }

        self.frame.lock += 1;
        self.frame.length = n;
        self.frame.parity = self.fields[first].parity;
        self.frame.buffer = None;
        for i in 0..n as usize {
            let f = self.first.unwrap();
            self.frame.ifields[i] = self.fields[f].buffer;
            self.fields[f].buffer = None;
            self.first = Some(self.fields[f].next);
        }
        let parity = self.frame.parity as usize;
        if n == 1 {
            self.frame.ofields[parity] = self.frame.ifields[0];
            self.frame.ofields[parity ^ 1] = None;
        } else if n == 2 {
            self.frame.ofields[parity] = self.frame.ifields[0];
            self.frame.ofields[parity ^ 1] = self.frame.ifields[1];
        } else if n == 3 {
            let mut aff = aff0;
            if aff == 0 {
                aff = if self.frame.ifields[0] == self.frame.ifields[1] {
                    -1
                } else {
                    1
                };
            }
            self.frame.ofields[parity] = self.frame.ifields[(1 + aff) as usize];
            self.frame.ofields[parity ^ 1] = self.frame.ifields[1];
        }
        let o0 = self.frame.ofields[0];
        let o1 = self.frame.ofields[1];
        self.lock_buffer(o0, 0);
        self.lock_buffer(o1, 1);
        if o0 == o1 {
            self.frame.buffer = o0;
            self.lock_buffer(self.frame.buffer, 2);
        }
        Some(())
    }

    fn release_frame(&mut self) {
        for i in 0..self.frame.length as usize {
            let b = self.frame.ifields[i];
            let parity = self.frame.parity ^ (i as i32 & 1);
            self.release_buffer(b, parity);
        }
        let o0 = self.frame.ofields[0];
        let o1 = self.frame.ofields[1];
        self.release_buffer(o0, 0);
        self.release_buffer(o1, 1);
        if self.frame.buffer.is_some() {
            let b = self.frame.buffer;
            self.release_buffer(b, 2);
        }
        self.frame.lock -= 1;
    }

    fn copy_field(&mut self, dst: usize, src: usize, parity: i32) {
        let nb_planes = self.nb_planes;
        let (db, sb) = if dst < src {
            let (lo, hi) = self.buffers.split_at_mut(src);
            (&mut lo[dst], &hi[0])
        } else if dst > src {
            let (lo, hi) = self.buffers.split_at_mut(dst);
            (&mut hi[0], &lo[src])
        } else {
            return;
        };
        for i in 0..nb_planes {
            let pw = self.planewidth[i] as usize;
            let ph = self.planeheight[i] as usize;
            let off = parity as usize * pw;
            copy_plane(
                &mut db.planes[i],
                off,
                pw * 2,
                &sb.planes[i],
                off,
                pw * 2,
                pw,
                ph >> 1,
            );
        }
    }

    fn pack_frame(&mut self) {
        if self.frame.buffer.is_some() {
            return;
        }
        if self.frame.length < 2 {
            return;
        }
        for i in 0..2usize {
            let of = self.frame.ofields[i].unwrap();
            if self.buffers[of].lock[i ^ 1] != 0 {
                continue;
            }
            self.frame.buffer = Some(of);
            self.lock_buffer(self.frame.buffer, 2);
            let other = self.frame.ofields[i ^ 1].unwrap();
            self.copy_field(of, other, (i ^ 1) as i32);
            return;
        }
        let b = self.get_buffer(2);
        self.frame.buffer = b;
        let b = b.unwrap();
        let o0 = self.frame.ofields[0].unwrap();
        let o1 = self.frame.ofields[1].unwrap();
        self.copy_field(b, o0, 0);
        self.copy_field(b, o1, 1);
    }

    fn copy_frame_to_buffer(&mut self, b: usize, frame: &AVFrame) {
        for p in 0..self.nb_planes {
            let pw = self.planewidth[p] as usize;
            let ph = self.planeheight[p] as usize;
            let sls = frame.linesize[p] as usize;
            copy_plane(
                &mut self.buffers[b].planes[p],
                0,
                pw,
                frame.plane(p),
                0,
                sls,
                pw,
                ph,
            );
        }
    }

    fn process_frame(&mut self, frame: &AVFrame) -> Option<AVFrame> {
        let b = match self.get_buffer(2) {
            Some(b) => b,
            None => {
                if self.get_frame().is_some() {
                    self.release_frame();
                }
                return None;
            }
        };
        self.copy_frame_to_buffer(b, frame);
        let p = if frame.flags & rustmpeg_util::frame::frame_flag::INTERLACED != 0 {
            i32::from(frame.flags & rustmpeg_util::frame::frame_flag::TOP_FIELD_FIRST == 0)
        } else {
            0
        };
        self.submit_field(b, p);
        self.submit_field(b, p ^ 1);
        if frame.repeat_pict != 0 {
            self.submit_field(b, p);
        }
        self.release_buffer(Some(b), 2);

        if self.get_frame().is_none() {
            return None;
        }
        if self.frame.length < 2 {
            self.release_frame();
            if self.get_frame().is_none() {
                return None;
            }
            if self.frame.length < 2 {
                self.release_frame();
                if frame.repeat_pict == 0 {
                    return None;
                }
                if self.get_frame().is_none() {
                    return None;
                }
                if self.frame.length < 2 {
                    self.release_frame();
                    return None;
                }
            }
        }

        if self.frame.buffer.is_none() {
            self.pack_frame();
        }

        let mut out = match alloc_video_frame(self.format, self.w, self.h) {
            Ok(f) => f,
            Err(_) => return None,
        };
        av_frame_copy_props(&mut out, frame);
        let fb = self.frame.buffer.unwrap();
        for p in 0..self.nb_planes {
            let pw = self.planewidth[p] as usize;
            let ph = self.planeheight[p] as usize;
            let dls = out.linesize[p] as usize;
            copy_plane(
                out.plane_mut(p),
                0,
                dls,
                &self.buffers[fb].planes[p],
                0,
                pw,
                pw,
                ph,
            );
        }
        self.release_frame();
        Some(out)
    }
}

impl FilterInstance for PullupFilter {
    fn name(&self) -> &str {
        "pullup"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.format < 0 || link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        if !named_in(&desc, PULLUP_FORMATS) {
            return Err(EINVAL);
        }
        if desc.comp[0].depth != 8 || desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        self.w = link.w;
        self.h = link.h;
        self.format = link.format;
        self.nb_planes = plane_count(&desc);
        self.planeheight[1] = ceil_rshift(link.h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;

        let mp = self.metric_plane as usize;
        if mp + 1 > self.nb_planes {
            return Err(EINVAL);
        }
        self.metric_w = (self.planewidth[mp] - ((self.junk_left + self.junk_right) << 3)) >> 3;
        self.metric_h = (self.planeheight[mp] - ((self.junk_top + self.junk_bottom) << 1)) >> 3;
        self.metric_offset = (self.junk_left << 3) + (self.junk_top << 1) * self.planewidth[mp];
        self.metric_length = self.metric_w * self.metric_h;
        self.make_field_queue();
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        match self.process_frame(&frame) {
            Some(f) => Ok(f),
            None => Err(EAGAIN),
        }
    }
}

impl StreamFilter for PullupFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        Ok(self.process_frame(&frame).into_iter().collect())
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // No request_frame drain upstream (only fields already queued).
        Ok(Vec::new())
    }
}

// ================================================================ palettegen
//
// Port of `vf_palettegen.c` + `palette.c`.

/// `K`.
const PAL_K: i32 = (1 << 16) - 1;
/// `K2`.
const PAL_K2: i64 = PAL_K as i64 * PAL_K as i64;
/// `P`.
const PAL_P: usize = (1 << 9) - 1;

/// `srgb2linear[256]` of `palette.c`.
const SRGB2LINEAR: [u16; 256] = [
    0x0000, 0x0014, 0x0028, 0x003c, 0x0050, 0x0063, 0x0077, 0x008b, 0x009f, 0x00b3, 0x00c7, 0x00db,
    0x00f1, 0x0108, 0x0120, 0x0139, 0x0154, 0x016f, 0x018c, 0x01ab, 0x01ca, 0x01eb, 0x020e, 0x0232,
    0x0257, 0x027d, 0x02a5, 0x02ce, 0x02f9, 0x0325, 0x0353, 0x0382, 0x03b3, 0x03e5, 0x0418, 0x044d,
    0x0484, 0x04bc, 0x04f6, 0x0532, 0x056f, 0x05ad, 0x05ed, 0x062f, 0x0673, 0x06b8, 0x06fe, 0x0747,
    0x0791, 0x07dd, 0x082a, 0x087a, 0x08ca, 0x091d, 0x0972, 0x09c8, 0x0a20, 0x0a79, 0x0ad5, 0x0b32,
    0x0b91, 0x0bf2, 0x0c55, 0x0cba, 0x0d20, 0x0d88, 0x0df2, 0x0e5e, 0x0ecc, 0x0f3c, 0x0fae, 0x1021,
    0x1097, 0x110e, 0x1188, 0x1203, 0x1280, 0x1300, 0x1381, 0x1404, 0x1489, 0x1510, 0x159a, 0x1625,
    0x16b2, 0x1741, 0x17d3, 0x1866, 0x18fb, 0x1993, 0x1a2c, 0x1ac8, 0x1b66, 0x1c06, 0x1ca7, 0x1d4c,
    0x1df2, 0x1e9a, 0x1f44, 0x1ff1, 0x20a0, 0x2150, 0x2204, 0x22b9, 0x2370, 0x242a, 0x24e5, 0x25a3,
    0x2664, 0x2726, 0x27eb, 0x28b1, 0x297b, 0x2a46, 0x2b14, 0x2be3, 0x2cb6, 0x2d8a, 0x2e61, 0x2f3a,
    0x3015, 0x30f2, 0x31d2, 0x32b4, 0x3399, 0x3480, 0x3569, 0x3655, 0x3742, 0x3833, 0x3925, 0x3a1a,
    0x3b12, 0x3c0b, 0x3d07, 0x3e06, 0x3f07, 0x400a, 0x4110, 0x4218, 0x4323, 0x4430, 0x453f, 0x4651,
    0x4765, 0x487c, 0x4995, 0x4ab1, 0x4bcf, 0x4cf0, 0x4e13, 0x4f39, 0x5061, 0x518c, 0x52b9, 0x53e9,
    0x551b, 0x5650, 0x5787, 0x58c1, 0x59fe, 0x5b3d, 0x5c7e, 0x5dc2, 0x5f09, 0x6052, 0x619e, 0x62ed,
    0x643e, 0x6591, 0x66e8, 0x6840, 0x699c, 0x6afa, 0x6c5b, 0x6dbe, 0x6f24, 0x708d, 0x71f8, 0x7366,
    0x74d7, 0x764a, 0x77c0, 0x7939, 0x7ab4, 0x7c32, 0x7db3, 0x7f37, 0x80bd, 0x8246, 0x83d1, 0x855f,
    0x86f0, 0x8884, 0x8a1b, 0x8bb4, 0x8d50, 0x8eef, 0x9090, 0x9235, 0x93dc, 0x9586, 0x9732, 0x98e2,
    0x9a94, 0x9c49, 0x9e01, 0x9fbb, 0xa179, 0xa339, 0xa4fc, 0xa6c2, 0xa88b, 0xaa56, 0xac25, 0xadf6,
    0xafca, 0xb1a1, 0xb37b, 0xb557, 0xb737, 0xb919, 0xbaff, 0xbce7, 0xbed2, 0xc0c0, 0xc2b1, 0xc4a5,
    0xc69c, 0xc895, 0xca92, 0xcc91, 0xce94, 0xd099, 0xd2a1, 0xd4ad, 0xd6bb, 0xd8cc, 0xdae0, 0xdcf7,
    0xdf11, 0xe12e, 0xe34e, 0xe571, 0xe797, 0xe9c0, 0xebec, 0xee1b, 0xf04d, 0xf282, 0xf4ba, 0xf6f5,
    0xf933, 0xfb74, 0xfdb8, 0xffff,
];

/// `linear2srgb[P + 1]` of `palette.c`.
const LINEAR2SRGB: [u8; PAL_P + 1] = [
    0x00, 0x06, 0x0d, 0x12, 0x16, 0x19, 0x1c, 0x1f, 0x22, 0x24, 0x26, 0x28, 0x2a, 0x2c, 0x2e, 0x30,
    0x32, 0x33, 0x35, 0x36, 0x38, 0x39, 0x3b, 0x3c, 0x3d, 0x3e, 0x40, 0x41, 0x42, 0x43, 0x45, 0x46,
    0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56,
    0x56, 0x57, 0x58, 0x59, 0x5a, 0x5b, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x5f, 0x60, 0x61, 0x62, 0x62,
    0x63, 0x64, 0x65, 0x65, 0x66, 0x67, 0x67, 0x68, 0x69, 0x6a, 0x6a, 0x6b, 0x6c, 0x6c, 0x6d, 0x6e,
    0x6e, 0x6f, 0x6f, 0x70, 0x71, 0x71, 0x72, 0x73, 0x73, 0x74, 0x74, 0x75, 0x76, 0x76, 0x77, 0x77,
    0x78, 0x79, 0x79, 0x7a, 0x7a, 0x7b, 0x7b, 0x7c, 0x7d, 0x7d, 0x7e, 0x7e, 0x7f, 0x7f, 0x80, 0x80,
    0x81, 0x81, 0x82, 0x82, 0x83, 0x84, 0x84, 0x85, 0x85, 0x86, 0x86, 0x87, 0x87, 0x88, 0x88, 0x89,
    0x89, 0x8a, 0x8a, 0x8b, 0x8b, 0x8c, 0x8c, 0x8c, 0x8d, 0x8d, 0x8e, 0x8e, 0x8f, 0x8f, 0x90, 0x90,
    0x91, 0x91, 0x92, 0x92, 0x93, 0x93, 0x93, 0x94, 0x94, 0x95, 0x95, 0x96, 0x96, 0x97, 0x97, 0x97,
    0x98, 0x98, 0x99, 0x99, 0x9a, 0x9a, 0x9a, 0x9b, 0x9b, 0x9c, 0x9c, 0x9c, 0x9d, 0x9d, 0x9e, 0x9e,
    0x9f, 0x9f, 0x9f, 0xa0, 0xa0, 0xa1, 0xa1, 0xa1, 0xa2, 0xa2, 0xa3, 0xa3, 0xa3, 0xa4, 0xa4, 0xa5,
    0xa5, 0xa5, 0xa6, 0xa6, 0xa6, 0xa7, 0xa7, 0xa8, 0xa8, 0xa8, 0xa9, 0xa9, 0xa9, 0xaa, 0xaa, 0xab,
    0xab, 0xab, 0xac, 0xac, 0xac, 0xad, 0xad, 0xae, 0xae, 0xae, 0xaf, 0xaf, 0xaf, 0xb0, 0xb0, 0xb0,
    0xb1, 0xb1, 0xb1, 0xb2, 0xb2, 0xb3, 0xb3, 0xb3, 0xb4, 0xb4, 0xb4, 0xb5, 0xb5, 0xb5, 0xb6, 0xb6,
    0xb6, 0xb7, 0xb7, 0xb7, 0xb8, 0xb8, 0xb8, 0xb9, 0xb9, 0xb9, 0xba, 0xba, 0xba, 0xbb, 0xbb, 0xbb,
    0xbc, 0xbc, 0xbc, 0xbd, 0xbd, 0xbd, 0xbe, 0xbe, 0xbe, 0xbf, 0xbf, 0xbf, 0xc0, 0xc0, 0xc0, 0xc1,
    0xc1, 0xc1, 0xc1, 0xc2, 0xc2, 0xc2, 0xc3, 0xc3, 0xc3, 0xc4, 0xc4, 0xc4, 0xc5, 0xc5, 0xc5, 0xc6,
    0xc6, 0xc6, 0xc6, 0xc7, 0xc7, 0xc7, 0xc8, 0xc8, 0xc8, 0xc9, 0xc9, 0xc9, 0xc9, 0xca, 0xca, 0xca,
    0xcb, 0xcb, 0xcb, 0xcc, 0xcc, 0xcc, 0xcc, 0xcd, 0xcd, 0xcd, 0xce, 0xce, 0xce, 0xce, 0xcf, 0xcf,
    0xcf, 0xd0, 0xd0, 0xd0, 0xd0, 0xd1, 0xd1, 0xd1, 0xd2, 0xd2, 0xd2, 0xd2, 0xd3, 0xd3, 0xd3, 0xd4,
    0xd4, 0xd4, 0xd4, 0xd5, 0xd5, 0xd5, 0xd6, 0xd6, 0xd6, 0xd6, 0xd7, 0xd7, 0xd7, 0xd7, 0xd8, 0xd8,
    0xd8, 0xd9, 0xd9, 0xd9, 0xd9, 0xda, 0xda, 0xda, 0xda, 0xdb, 0xdb, 0xdb, 0xdc, 0xdc, 0xdc, 0xdc,
    0xdd, 0xdd, 0xdd, 0xdd, 0xde, 0xde, 0xde, 0xde, 0xdf, 0xdf, 0xdf, 0xe0, 0xe0, 0xe0, 0xe0, 0xe1,
    0xe1, 0xe1, 0xe1, 0xe2, 0xe2, 0xe2, 0xe2, 0xe3, 0xe3, 0xe3, 0xe3, 0xe4, 0xe4, 0xe4, 0xe4, 0xe5,
    0xe5, 0xe5, 0xe5, 0xe6, 0xe6, 0xe6, 0xe6, 0xe7, 0xe7, 0xe7, 0xe7, 0xe8, 0xe8, 0xe8, 0xe8, 0xe9,
    0xe9, 0xe9, 0xe9, 0xea, 0xea, 0xea, 0xea, 0xeb, 0xeb, 0xeb, 0xeb, 0xec, 0xec, 0xec, 0xec, 0xed,
    0xed, 0xed, 0xed, 0xee, 0xee, 0xee, 0xee, 0xef, 0xef, 0xef, 0xef, 0xef, 0xf0, 0xf0, 0xf0, 0xf0,
    0xf1, 0xf1, 0xf1, 0xf1, 0xf2, 0xf2, 0xf2, 0xf2, 0xf3, 0xf3, 0xf3, 0xf3, 0xf3, 0xf4, 0xf4, 0xf4,
    0xf4, 0xf5, 0xf5, 0xf5, 0xf5, 0xf6, 0xf6, 0xf6, 0xf6, 0xf6, 0xf7, 0xf7, 0xf7, 0xf7, 0xf8, 0xf8,
    0xf8, 0xf8, 0xf9, 0xf9, 0xf9, 0xf9, 0xf9, 0xfa, 0xfa, 0xfa, 0xfa, 0xfb, 0xfb, 0xfb, 0xfb, 0xfb,
    0xfc, 0xfc, 0xfc, 0xfc, 0xfd, 0xfd, 0xfd, 0xfd, 0xfd, 0xfe, 0xfe, 0xfe, 0xfe, 0xff, 0xff, 0xff,
];

/// `struct Lab`.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Lab {
    l: i32,
    a: i32,
    b: i32,
}

/// `ff_linear_int_to_srgb_u8()`.
fn ff_linear_int_to_srgb_u8(x: i32) -> u8 {
    if x <= 0 {
        0
    } else if x >= PAL_K {
        0xff
    } else {
        let xp = x * PAL_P as i32;
        let i = xp / PAL_K;
        let m = xp % PAL_K;
        let y0 = i32::from(LINEAR2SRGB[i as usize]);
        let y1 = i32::from(LINEAR2SRGB[i as usize + 1]);
        ((m * (y1 - y0) + PAL_K / 2) / PAL_K + y0) as u8
    }
}

/// `cbrt01_int()`.
fn cbrt01_int(x: i32) -> i32 {
    let mut u: i64;
    if x <= 0 {
        return 0;
    }
    if x >= PAL_K {
        return PAL_K;
    }
    u = i64::from(x) * (i64::from(x) * (i64::from(x) + -144107) / i64::from(PAL_K) + 132114)
        / i64::from(PAL_K)
        + 14379;
    for _ in 0..2 {
        let u3 = u * u * u;
        let den = i64::from(x) + (2 * u3 + PAL_K2 / 2) / PAL_K2;
        u = (u * (2 * i64::from(x) + (u3 + PAL_K2 / 2) / PAL_K2) + den / 2) / den;
    }
    u as i32
}

/// `div_round64()`.
fn div_round64(a: i64, b: i64) -> i64 {
    if (a ^ b) < 0 {
        (a - b / 2) / b
    } else {
        (a + b / 2) / b
    }
}

/// `ff_srgb_u8_to_oklab_int()`.
fn ff_srgb_u8_to_oklab_int(srgb: u32) -> Lab {
    let r = i32::from(SRGB2LINEAR[(srgb >> 16 & 0xff) as usize]);
    let g = i32::from(SRGB2LINEAR[(srgb >> 8 & 0xff) as usize]);
    let b = i32::from(SRGB2LINEAR[(srgb & 0xff) as usize]);

    let k = i64::from(PAL_K);
    let l = (27015 * i64::from(r) + 35149 * i64::from(g) + 3372 * i64::from(b) + k / 2) / k;
    let m = (13887 * i64::from(r) + 44610 * i64::from(g) + 7038 * i64::from(b) + k / 2) / k;
    let s = (5787 * i64::from(r) + 18462 * i64::from(g) + 41286 * i64::from(b) + k / 2) / k;

    let l_ = cbrt01_int(l as i32);
    let m_ = cbrt01_int(m as i32);
    let s_ = cbrt01_int(s as i32);

    Lab {
        l: div_round64(
            13792 * i64::from(l_) + 52010 * i64::from(m_) - 267 * i64::from(s_),
            k,
        ) as i32,
        a: div_round64(
            129628 * i64::from(l_) - 159158 * i64::from(m_) + 29530 * i64::from(s_),
            k,
        ) as i32,
        b: div_round64(
            1698 * i64::from(l_) + 51299 * i64::from(m_) - 52997 * i64::from(s_),
            k,
        ) as i32,
    }
}

/// `ff_oklab_int_to_srgb_u8()`.
fn ff_oklab_int_to_srgb_u8(c: Lab) -> u32 {
    let k = i64::from(PAL_K);
    let l_ = i64::from(c.l)
        + div_round64(25974 * i64::from(c.a), k)
        + div_round64(14143 * i64::from(c.b), k);
    let m_ = i64::from(c.l)
        + div_round64(-6918 * i64::from(c.a), k)
        + div_round64(-4185 * i64::from(c.b), k);
    let s_ = i64::from(c.l)
        + div_round64(-5864 * i64::from(c.a), k)
        + div_round64(-84638 * i64::from(c.b), k);

    let l = (l_ * l_ * l_ / PAL_K2) as i32;
    let m = (m_ * m_ * m_ / PAL_K2) as i32;
    let s = (s_ * s_ * s_ / PAL_K2) as i32;

    let r = ff_linear_int_to_srgb_u8(
        ((267169 * i64::from(l) + -216771 * i64::from(m) + 15137 * i64::from(s) + k / 2) / k)
            as i32,
    );
    let g = ff_linear_int_to_srgb_u8(
        ((-83127 * i64::from(l) + 171030 * i64::from(m) + -22368 * i64::from(s) + k / 2) / k)
            as i32,
    );
    let b = ff_linear_int_to_srgb_u8(
        ((-275 * i64::from(l) + -46099 * i64::from(m) + 111909 * i64::from(s) + k / 2) / k) as i32,
    );
    u32::from(r) << 16 | u32::from(g) << 8 | u32::from(b)
}

/// `ff_lowbias32()`.
fn ff_lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// `struct color_ref`.
#[derive(Clone, Copy, Default)]
struct ColorRef {
    color: u32,
    lab: Lab,
    count: i64,
}

/// `struct range_box`.
#[derive(Clone, Copy, Default)]
struct RangeBox {
    color: u32,
    avg: Lab,
    major_axis: usize,
    weight: i64,
    cut_score: i64,
    start: usize,
    len: usize,
    sorted_by: i32,
}

/// `HIST_SIZE`.
const PAL_HIST_SIZE: usize = 1 << 15;

/// `STATS_MODE_*`.
const STATS_MODE_ALL_FRAMES: i32 = 0;
const STATS_MODE_DIFF_FRAMES: i32 = 1;
const STATS_MODE_SINGLE_FRAMES: i32 = 2;

/// `sort3id()`.
fn sort3id(x: i64, y: i64, z: i64) -> usize {
    if x >= y {
        if y >= z {
            return 0; // ID_XYZ
        }
        if x >= z {
            return 1; // ID_XZY
        }
        return 2; // ID_ZXY
    }
    if x >= z {
        return 3; // ID_YXZ
    }
    if y >= z {
        return 5; // ID_YZX
    }
    4 // ID_ZYX
}

/// Compare two colors along the OkLab axis order selected by `axis`.
fn palette_cmp(l1: Lab, l2: Lab, axis: usize) -> std::cmp::Ordering {
    let order: [usize; 3] = match axis {
        0 => [0, 1, 2], // Lab
        1 => [0, 2, 1], // Lba
        2 => [2, 0, 1], // bLa
        3 => [1, 0, 2], // aLb
        4 => [2, 1, 0], // baL
        _ => [1, 2, 0], // abL
    };
    for c in order {
        let (a, b) = match c {
            0 => (l1.l, l2.l),
            1 => (l1.a, l2.a),
            _ => (l1.b, l2.b),
        };
        let d = i32::from(a > b) - i32::from(a < b);
        if d != 0 {
            return d.cmp(&0);
        }
    }
    std::cmp::Ordering::Equal
}

/// `compute_box_stats()`.
fn compute_box_stats(colors: &[ColorRef], refs: &[usize], box_: &mut RangeBox) {
    let mut er2 = [0i64; 3];
    let mut sl = 0i64;
    let mut sa = 0i64;
    let mut sb = 0i64;
    box_.weight = 0;
    for i in box_.start..box_.start + box_.len {
        let r = &colors[refs[i]];
        sl += i64::from(r.lab.l) * r.count;
        sa += i64::from(r.lab.a) * r.count;
        sb += i64::from(r.lab.b) * r.count;
        box_.weight += r.count;
    }
    box_.avg.l = (sl / box_.weight) as i32;
    box_.avg.a = (sa / box_.weight) as i32;
    box_.avg.b = (sb / box_.weight) as i32;

    for i in box_.start..box_.start + box_.len {
        let r = &colors[refs[i]];
        let dl = i64::from(r.lab.l - box_.avg.l);
        let da = i64::from(r.lab.a - box_.avg.a);
        let db = i64::from(r.lab.b - box_.avg.b);
        er2[0] += dl * dl * r.count;
        er2[1] += da * da * r.count;
        er2[2] += db * db * r.count;
    }

    box_.major_axis = sort3id(er2[0], er2[1], er2[2]);
    box_.cut_score = er2[0].max(er2[1]).max(er2[2]);
}

/// `vf_palettegen.c` - generate one palette for a whole video stream.
pub struct PaletteGenFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `max_colors` (2..256, default 256).
    pub max_colors: i32,
    /// `reserve_transparent` (bool, default 1).
    pub reserve_transparent: i32,
    /// `transparency_color` (default "lime").
    pub transparency_color: [u8; 4],
    /// `stats_mode` (0 full, 1 diff, 2 single).
    pub stats_mode: i32,
    prev_frame: Option<AVFrame>,
    histogram: Vec<Vec<usize>>,
    colors: Vec<ColorRef>,
    refs: Vec<usize>,
    nb_refs: i32,
    boxes: [RangeBox; 256],
    nb_boxes: i32,
    palette_pushed: bool,
    /// Last `lavfi.color_quant_ratio` value written.
    pub color_quant_ratio: Option<f64>,
    configured: bool,
}

impl PaletteGenFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            max_colors: 256,
            reserve_transparent: 1,
            transparency_color: [0, 255, 0, 255],
            stats_mode: STATS_MODE_ALL_FRAMES,
            prev_frame: None,
            histogram: vec![Vec::new(); PAL_HIST_SIZE],
            colors: Vec::new(),
            refs: Vec::new(),
            nb_refs: 0,
            boxes: [RangeBox::default(); 256],
            nb_boxes: 0,
            palette_pushed: false,
            color_quant_ratio: None,
            configured: false,
        });
        walk_opts(
            args,
            &[
                "max_colors",
                "reserve_transparent",
                "transparency_color",
                "stats_mode",
            ],
            |k, v| {
                match k {
                    "max_colors" => s.max_colors = parse_int_opt(v, 2.0, 256.0)? as i32,
                    "reserve_transparent" => {
                        s.reserve_transparent = parse_int_opt(v, 0.0, 1.0)? as i32;
                    }
                    "transparency_color" => {
                        s.transparency_color = crate::filters2::parse_color(&strip_quotes(v))?;
                    }
                    "stats_mode" => {
                        s.stats_mode = parse_int_named(
                            v,
                            &[
                                ("full", i64::from(STATS_MODE_ALL_FRAMES)),
                                ("diff", i64::from(STATS_MODE_DIFF_FRAMES)),
                                ("single", i64::from(STATS_MODE_SINGLE_FRAMES)),
                            ],
                            0.0,
                            2.0,
                        )? as i32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init()
        if s.max_colors - s.reserve_transparent < 2 {
            return Err(EINVAL);
        }
        Ok(s)
    }

    /// `color_inc()`: returns 1 for a new color, 0 for an existing one.
    fn color_inc(&mut self, color: u32) -> i32 {
        let hash = ff_lowbias32(color) as usize & (PAL_HIST_SIZE - 1);
        for &idx in &self.histogram[hash] {
            if self.colors[idx].color == color {
                self.colors[idx].count += 1;
                return 0;
            }
        }
        let idx = self.colors.len();
        self.colors.push(ColorRef {
            color,
            lab: ff_srgb_u8_to_oklab_int(color),
            count: 1,
        });
        self.histogram[hash].push(idx);
        1
    }

    /// `update_histogram_frame()`.
    fn update_histogram_frame(&mut self, f: &AVFrame) -> i32 {
        let mut nb_diff_colors = 0;
        let ls = f.linesize[0] as usize;
        let data = f.plane(0);
        for y in 0..f.height as usize {
            for x in 0..f.width as usize {
                let color = read_u32(data, y * ls + x * 4);
                nb_diff_colors += self.color_inc(color);
            }
        }
        nb_diff_colors
    }

    /// `update_histogram_diff()`: note the C counts the colors of the
    /// PREVIOUS frame at positions where the two frames differ.
    fn update_histogram_diff(&mut self, f1: &AVFrame, f2: &AVFrame) -> i32 {
        let mut nb_diff_colors = 0;
        let ls1 = f1.linesize[0] as usize;
        let ls2 = f2.linesize[0] as usize;
        let d1 = f1.plane(0);
        let d2 = f2.plane(0);
        for y in 0..f1.height as usize {
            for x in 0..f1.width as usize {
                let p = read_u32(d1, y * ls1 + x * 4);
                let q = read_u32(d2, y * ls2 + x * 4);
                if p == q {
                    continue;
                }
                nb_diff_colors += self.color_inc(p);
            }
        }
        nb_diff_colors
    }

    /// `get_next_box_id_to_split()`.
    fn get_next_box_id_to_split(&self) -> i32 {
        if self.nb_boxes == self.max_colors - self.reserve_transparent {
            return -1;
        }
        let mut best_box_id = -1i32;
        let mut max_score = -1i64;
        for box_id in 0..self.nb_boxes as usize {
            let bx = &self.boxes[box_id];
            if bx.len >= 2 && bx.cut_score > max_score {
                best_box_id = box_id as i32;
                max_score = bx.cut_score;
            }
        }
        best_box_id
    }

    /// `split_box()`.
    fn split_box(&mut self, box_idx: usize, n: usize) {
        let new_idx = self.nb_boxes as usize;
        self.nb_boxes += 1;
        let box_start = self.boxes[box_idx].start;
        let box_len = self.boxes[box_idx].len;
        self.boxes[new_idx].start = n + 1;
        self.boxes[new_idx].len = box_start + box_len - self.boxes[new_idx].start;
        self.boxes[new_idx].sorted_by = self.boxes[box_idx].sorted_by;
        self.boxes[box_idx].len -= self.boxes[new_idx].len;

        let colors = &self.colors;
        let refs = &self.refs;
        compute_box_stats(colors, refs, &mut self.boxes[box_idx]);
        compute_box_stats(colors, refs, &mut self.boxes[new_idx]);
    }

    /// `write_palette()`.
    fn write_palette(&self, out: &mut AVFrame) {
        let mut box_id = 0usize;
        let pal_linesize = out.linesize[0] as usize >> 2;
        let mut last_color = 0u32;
        let out_w = out.width as usize;
        let out_h = out.height as usize;
        let plane = out.plane_mut(0);
        for y in 0..out_h {
            for x in 0..out_w {
                let off = (y * pal_linesize + x) * 4;
                if box_id < self.nb_boxes as usize {
                    let c = self.boxes[box_id].color;
                    box_id += 1;
                    last_color = c;
                    write_u32(plane, off, c);
                } else {
                    write_u32(plane, off, last_color);
                }
            }
        }
        if self.reserve_transparent != 0 {
            // C: pal[out->width - pal_linesize - 1] with pal on the last row.
            // `pal` is one past the last row after the loop above.
            let idx = (out_h * pal_linesize) as isize + out_w as isize - pal_linesize as isize - 1;
            let tc = self.transparency_color;
            let v = (u32::from(tc[0]) << 16) | (u32::from(tc[1]) << 8) | u32::from(tc[2]);
            write_u32(plane, idx as usize * 4, v);
        }
    }

    /// `get_palette_frame()`.
    fn get_palette_frame(&mut self) -> Result<AVFrame, i32> {
        // reference only the used colors from the histogram
        self.refs.clear();
        for node in &self.histogram {
            self.refs.extend_from_slice(node);
        }

        let mut out = alloc_video_frame(AV_PIX_FMT_BGR0, 16, 16)?;
        out.width = 16;
        out.height = 16;
        out.pts = 0;

        let box_idx = 0usize;
        self.boxes[box_idx].len = self.nb_refs as usize;
        self.boxes[box_idx].sorted_by = -1;
        {
            let colors = &self.colors;
            let refs = &self.refs;
            compute_box_stats(colors, refs, &mut self.boxes[box_idx]);
        }
        self.nb_boxes = 1;

        let mut box_id = 0i32;
        loop {
            if self.boxes[box_id as usize].len <= 1 {
                break;
            }
            let major_axis = self.boxes[box_id as usize].major_axis;
            if self.boxes[box_id as usize].sorted_by != major_axis as i32 {
                let start = self.boxes[box_id as usize].start;
                let len = self.boxes[box_id as usize].len;
                let Self { refs, colors, .. } = self;
                refs[start..start + len]
                    .sort_by(|&a, &b| palette_cmp(colors[a].lab, colors[b].lab, major_axis));
                self.boxes[box_id as usize].sorted_by = major_axis as i32;
            }

            let median = (self.boxes[box_id as usize].weight + 1) >> 1;
            let mut weight = 0i64;
            let start = self.boxes[box_id as usize].start;
            let len = self.boxes[box_id as usize].len;
            let mut i = start;
            while i < start + len - 2 {
                weight += self.colors[self.refs[i]].count;
                if weight > median {
                    break;
                }
                i += 1;
            }
            // C's for loop leaves i at start+len-2 if it never breaks
            self.split_box(box_id as usize, i);
            box_id = self.get_next_box_id_to_split();
            if box_id < 0 {
                break;
            }
        }

        let ratio = (self.nb_boxes as f64) / (self.nb_refs as f64);
        self.color_quant_ratio = Some(ratio);
        let ratio_str = format!("{ratio:.6}");
        av_dict_set(
            &mut out.metadata,
            Some("lavfi.color_quant_ratio"),
            Some(&ratio_str),
            0,
        );

        for i in 0..self.nb_boxes as usize {
            self.boxes[i].color = 0xffu32 << 24 | ff_oklab_int_to_srgb_u8(self.boxes[i].avg);
        }
        self.boxes[..self.nb_boxes as usize].sort_by_key(|b| b.color);

        self.write_palette(&mut out);
        Ok(out)
    }

    /// `request_frame()` at EOF: push the accumulated palette.
    pub fn flush_frame(&mut self) -> Result<Option<AVFrame>, i32> {
        if !self.palette_pushed && self.nb_refs != 0 && self.stats_mode != STATS_MODE_SINGLE_FRAMES
        {
            let out = self.get_palette_frame()?;
            self.palette_pushed = true;
            return Ok(Some(out));
        }
        Ok(None)
    }
}

impl FilterInstance for PaletteGenFilter {
    fn name(&self) -> &str {
        "palettegen"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        vec![AV_PIX_FMT_BGR0]
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(link.format).ok_or(EINVAL)?;
        // AV_PIX_FMT_RGB32 = AV_PIX_FMT_NE(0RGB, BGR0).
        if desc.name != "bgr0" && desc.name != "0rgb" {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let ret = match &self.prev_frame {
            Some(prev) => {
                let prev = prev.clone();
                self.update_histogram_diff(&prev, &frame)
            }
            None => self.update_histogram_frame(&frame),
        };
        if ret > 0 {
            self.nb_refs += ret;
        }
        if self.stats_mode == STATS_MODE_DIFF_FRAMES {
            self.prev_frame = Some(frame);
            Err(EAGAIN)
        } else if self.stats_mode == STATS_MODE_SINGLE_FRAMES && self.nb_refs > 0 {
            let mut out = self.get_palette_frame()?;
            out.pts = frame.pts;
            self.histogram = vec![Vec::new(); PAL_HIST_SIZE];
            self.colors.clear();
            self.refs.clear();
            self.nb_refs = 0;
            self.nb_boxes = 0;
            self.boxes = [RangeBox::default(); 256];
            Ok(out)
        } else {
            Err(EAGAIN)
        }
    }
}

impl StreamFilter for PaletteGenFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        match self.filter_frame(link, frame) {
            Ok(f) => Ok(vec![f]),
            Err(EAGAIN) => Ok(Vec::new()),
            Err(e) => Err(e),
        }
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        match self.flush_frame()? {
            Some(f) => Ok(vec![f]),
            None => Ok(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_uniform_is_identity() {
        let c = 0xFF7F00FEu32;
        assert_eq!(interp_2px(c, 3, c, 1, 2), c);
        assert_eq!(interp_3px(c, 2, c, 1, c, 1, 2), c);
        assert_eq!(interp_3px(c, 6, c, 1, c, 1, 3), c);
        assert_eq!(interp_3px(c, 5, c, 2, c, 1, 3), c);
    }

    #[test]
    fn hqx_neighbourhood_offsets() {
        let (w, h) = (4i32, 4i32);
        let ls = (w as usize) * 4;
        let mut bytes = vec![0u8; ls * h as usize];
        for y in 0..h {
            for x in 0..w {
                let v = (x + y * 10) as u32;
                let off = y as usize * ls + x as usize * 4;
                bytes[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        assert_eq!(
            hqx_get_w(&bytes, ls, 1, 1, w, h),
            [0, 1, 2, 10, 11, 12, 20, 21, 22]
        );
        assert_eq!(
            hqx_get_w(&bytes, ls, 0, 0, w, h),
            [0, 0, 1, 0, 0, 1, 10, 10, 11]
        );
        assert_eq!(
            hqx_get_w(&bytes, ls, 3, 3, w, h),
            [22, 23, 23, 32, 33, 33, 32, 33, 33]
        );
    }

    #[test]
    fn hqx_uniform_frame_is_identity() {
        let c = 0xFF7F00FEu32;
        let (w, h) = (8i32, 6i32);
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_BGR0;
        let row = (w as usize) * 4;
        let mut bytes = vec![0u8; row * h as usize];
        for px in bytes.chunks_mut(4) {
            px.copy_from_slice(&c.to_ne_bytes());
        }
        f.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&bytes));
        f.linesize[0] = row as i32;
        let mut flt = HqxFilter::parse("n=2").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_BGR0;
        link.w = w;
        link.h = h;
        flt.configure(&link).unwrap();
        let out = flt.filter_frame(&link, f).unwrap();
        let plane = out.plane(0);
        for y in 0..(h as usize * 2) {
            for x in 0..(w as usize * 2) {
                assert_eq!(
                    read_u32(plane, y * out.linesize[0] as usize + x * 4),
                    c,
                    "at {x},{y}"
                );
            }
        }
    }
}
