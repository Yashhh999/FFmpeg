//! Filter batch 19: random, repeatfields, shear, shuffleframes and
//! shuffleplanes (wave-71).
//!
//! Clean-room ports of `libavfilter/vf_random.c`,
//! `libavfilter/vf_repeatfields.c`, `libavfilter/vf_shear.c`,
//! `libavfilter/vf_shuffleframes.c` and `libavfilter/vf_shuffleplanes.c`
//! against FFmpeg `release/9.1`, with the `libavfilter/drawutils.c` helpers
//! (`ff_draw_init2`, `ff_draw_color`, `ff_fill_rectangle`) and the
//! `ff_fill_rgb2yuv_table` matrix of `libavfilter/colorspace.c` inlined for
//! `shear`.
//!
//! All five files exist as filters in `release/9.1` (checked against a
//! checkout of the tag): `vf_random.c`, `vf_repeatfields.c`, `vf_shear.c`,
//! `vf_shuffleframes.c`, `vf_shuffleplanes.c`. `vf_rotate.c` was already
//! ported in another batch, so the task's documented fallback `vf_shear.c`
//! is the one used here. No other substitution was needed.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `random`:
//!   - `frames` (int, default 30, range 2..512 = `MAX_FRAMES`) - number of
//!     frames in the cache.
//!   - `seed` (int64, default -1, range -1..UINT32_MAX) - `-1` draws a
//!     non-reproducible seed (see limits); any other value is truncated to
//!     `uint32_t` and fed to `av_lfg_init`.
//!   - Positional: `frames seed`.
//! * `repeatfields`: no options.
//! * `shear`:
//!   - `shx` (float, default 0, range -2..2) - x shear factor.
//!   - `shy` (float, default 0, range -2..2) - y shear factor.
//!   - `fillcolor` / `c` (string, default `black`) - background fill colour,
//!     `none` disables the fill.
//!   - `interp` (int, default `bilinear` = 1, range 0..1, unit `interp`:
//!     `nearest`=0, `bilinear`=1).
//!   - Positional: `shx shy fillcolor interp` (`c` shares `fillcolor`'s
//!     AVOption offset and is skipped by the shorthand, exactly like
//!     `avfilter.c:process_options`).
//! * `shuffleframes`:
//!   - `mapping` (string, default `0`) - `|` or space separated destination
//!     indexes of the buffered input frames; `-1` drops an output frame;
//!     duplicates are allowed (frames are cloned).
//!   - Positional: `mapping`.
//! * `shuffleplanes`:
//!   - `map0`..`map3` (int, defaults 0/1/2/3, range 0..3) - input plane used
//!     as output plane `i`.
//!   - Positional: `map0 map1 map2 map3`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `random`, `shuffleframes`: no format list (any video format).
//! * `repeatfields`: `gray yuv410p yuv411p yuv420p yuv422p yuv444p` (the
//!   complete `pixel_fmts_eq[]` list; all 8-bit, `yuvj*` variants are
//!   distinct formats and are not accepted).
//! * `shear`: the 8-bit members of its `pix_fmts[]` list - `gray yuv410p
//!   yuv411p yuv420p yuv422p yuv440p yuv444p yuvj420p yuvj422p yuvj440p
//!   yuvj444p yuvj411p gbrp yuva420p yuva422p yuva444p gbrap`; the 9..16-bit
//!   members (`gray9..16`, `yuv4xxp9..16`, `gbrap*`, `yuva*P9..16`, ...) are
//!   rejected here (see limits).
//! * `shuffleplanes`: every format `query_formats` accepts (all registered
//!   formats that are not paletted or hwaccel and whose plane layout is
//!   compatible with the map, see below). Note that with the default map
//!   (`0 1 2 3`) only 4-plane formats negotiate; for subsampled formats
//!   planes 1/2 must map to chroma planes (the upstream `query_formats`
//!   condition is ported literally).
//!
//! # Port notes / limits
//!
//! * `shear` implements the 8-bit path only: `filter_slice_nn8` /
//!   `filter_slice_bl8`. The `uint16_t` templates (`filter_slice_nn16`,
//!   `filter_slice_bl16`) for 9..16-bit formats are rejected at configure
//!   time.
//! * `shear` slice threading collapses to one job (`-filter_threads 1`);
//!   `ff_slice_pos` is implemented for completeness but only job 0 of 1 is
//!   ever scheduled. `process_command` (runtime `shx`/`shy`/`fillcolor`
//!   updates) is not modelled by this crate's filter API; options apply at
//!   configure time.
//! * `shear`'s `ff_draw_init_from_link` reads `AVFilterLink.colorspace`,
//!   `color_range` and `alpha_mode`. [`Link`] carries none of them, so
//!   [`ShearFilter`] exposes public `color_range` and `alpha_mode` fields
//!   (`AVCOL_RANGE_*` / `AVALPHA_MODE_*`, default unspecified) modelling the
//!   link tags, and the default `AVCOL_SPC_SMPTE170M` matrix is used for
//!   non-RGB formats (upstream's default with an unspecified colorspace).
//! * `shear` with `fillcolor=none` leaves the untouched output pixels
//!   unwritten. Upstream reads uninitialized frame memory there (the
//!   output is non-deterministic); this port zero-fills the plane, so only
//!   the written pixels match.
//! * `repeatfields` needs `AVFrame.repeat_pict`, which [`AVFrame`] does not
//!   carry: [`RepeatFieldsFilter::push_frame_ext`] takes it per frame and
//!   the `StreamFilter` entry point uses `0`. The `AV_FRAME_FLAG_TOP_FIELD_FIRST`
//!   bit of `AVFrame.flags` is read directly. `update_pts` also reads the
//!   output link's frame rate, absent from [`Link`]: [`RepeatFieldsFilter`]
//!   exposes a public `frame_rate` field (default `0/1`).
//! * `random`'s `seed=-1` uses a non-reproducible stand-in for
//!   `av_get_random_seed()` (clock/pid mixed, like `filters14::av_get_random_seed`);
//!   tests always pass an explicit seed. `random`'s `request_frame` drain
//!   is modelled by [`StreamFilter::flush`], which emits the cached frames
//!   in the upstream order (highest slot first) with the queued timestamps.
//! * `random`, `repeatfields` and `shuffleframes` are buffering filters:
//!   their exact multi-output behaviour is exposed through [`StreamFilter`];
//!   the single-frame [`FilterInstance`] path returns the first output and
//!   `AVERROR(EAGAIN)` when the C filter would emit nothing (frames after
//!   the first are only reachable through the streaming API).
//! * Timeline support (`AVFILTER_FLAG_SUPPORT_TIMELINE_GENERIC`,
//!   `ctx->is_disabled`) and dynamic frame parameters are not modelled by
//!   this crate's filter API.
//! * `shuffleframes`' `mapping` string is tokenized exactly like
//!   `av_strtok(mapping, " |")`: the item count is derived from the number
//!   of separators, so `"0| 2"` counts three items but yields two tokens and
//!   is rejected (EINVAL), matching upstream.
//! * `shuffleframes` drops any frames buffered when the input ends (upstream
//!   `uninit` frees them without output); `flush` returns nothing.
//! * `shuffleplanes`' options are single integers: `shuffleplanes=0|2|1`
//!   is an upstream parse error too (`|` is not an eval operator; the
//!   expression parser rejects it), `|` only separates `shuffleframes`'
//!   `mapping` string. Because `map3` defaults to 3, a 3-value shorthand
//!   like `0:2:1` still rejects 3-plane formats; pass all four values
//!   (e.g. `0:2:1:0`).
//! * `shuffleplanes` reorders plane references (no copy) unless a plane is
//!   used twice, in which case each output plane is copied. Where the C
//!   mapping points an output plane at a smaller source plane (out-of-bounds
//!   `av_frame_copy` read), this port returns `AVERROR_INVALIDDATA` instead
//!   of reading out of bounds.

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
    clippy::needless_pass_by_value
)]

use crate::filters14::AvLfg;
use crate::filters15::StreamFilter;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_cmp_q, av_image_fill_linesizes, av_pix_fmt_count_planes, av_pix_fmt_desc_get, av_rescale_q,
    AVFrame, AVRational, PixDesc, AV_NOPTS_VALUE,
};

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EAGAIN: i32 = -11;

/// `AV_FRAME_FLAG_TOP_FIELD_FIRST` (libavutil/frame.h, release/9.1: `1 << 4`).
pub const AV_FRAME_FLAG_TOP_FIELD_FIRST: i32 = 1 << 4;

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

/// `AV_OPT_TYPE_FLOAT` value parsing (range checked on the double, stored
/// as float).
fn parse_float_opt(s: &str, min: f64, max: f64) -> Result<f32, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v as f32)
}

/// `AV_OPT_TYPE_COLOR` value parsing (`av_parse_color`): the color body is
/// parsed by the shared `parse_color`, while the `@alpha` suffix keeps the
/// C's truncation (`rgba[3] = 255 * norm_alpha`, a double stored into a
/// uint8_t) instead of rounding.
fn parse_color_opt(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    let (body, alpha) = match text.split_once('@') {
        Some((b, a)) => (b, Some(a.trim())),
        None => (text, None),
    };
    let mut rgba = crate::filters2::parse_color(body)?;
    if let Some(a) = alpha {
        let alpha_val: f64 = if let Some(hex) = a.strip_prefix("0x") {
            u64::from_str_radix(hex, 16).map_err(|_| EINVAL)? as f64
        } else {
            let v: f64 = a.parse().map_err(|_| EINVAL)?;
            if v < 0.0 || v > 1.0 {
                256.0
            } else {
                255.0 * v
            }
        };
        if !(0.0..=255.0).contains(&alpha_val) {
            return Err(EINVAL);
        }
        rgba[3] = alpha_val as u8;
    }
    Ok(rgba)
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

/// `av_clip_uintp2_c(a, p)`.
fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) & ((1i32 << p) - 1)
    } else {
        a
    }
}

/// `lrintf(x)` under the default `FE_TONEAREST` rounding mode.
fn lrintf(x: f32) -> i32 {
    x.round_ties_even() as i32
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

/// Bytes needed to address a `w x h` region with stride `ls`.
fn plane_need(ls: usize, w: usize, h: usize) -> usize {
    if h == 0 {
        0
    } else {
        (h - 1) * ls + w
    }
}

/// Validated view of one frame plane: data and stride.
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
    out.pts = src.pts;
    out.pkt_duration = src.pkt_duration;
    out.time_base = src.time_base;
    out.flags = src.flags;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.channels = src.channels;
    out.nb_samples = src.nb_samples;
    for (i, buf) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(rustmpeg_util::AVBuffer::from_bytes(&buf));
    }
    out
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

// ================================================================== random

/// `MAX_FRAMES` of `vf_random.c`.
pub const MAX_FRAMES: usize = 512;

/// Non-reproducible stand-in for `av_get_random_seed()` (upstream mixes the
/// clock, pid and other entropy sources; the exact value is never
/// reproducible). Tests always pass an explicit seed.
fn av_get_random_seed() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let mut x = now ^ (u64::from(std::process::id()) << 32);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x >> 16) as u32
}

/// `vf_random.c` random (return random frames).
pub struct RandomFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub nb_frames: i32,
    pub random_seed: i64,
    lfg: AvLfg,
    frames: Vec<Option<AVFrame>>,
    pts: Vec<i64>,
    duration: Vec<i64>,
    nb_frames_filled: i32,
    flush_idx: i32,
}

impl RandomFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            nb_frames: 30,
            random_seed: -1,
            lfg: AvLfg::init(0),
            frames: (0..MAX_FRAMES).map(|_| None).collect(),
            pts: vec![0; MAX_FRAMES],
            duration: vec![0; MAX_FRAMES],
            nb_frames_filled: 0,
            flush_idx: 0,
        });
        walk_opts(args, &["frames", "seed"], |key, val| {
            match key {
                "frames" => s.nb_frames = parse_int_opt(val, 2.0, MAX_FRAMES as f64)? as i32,
                "seed" => s.random_seed = parse_int_opt(val, -1.0, f64::from(u32::MAX))?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): resolve the seed and seed the LFG.
        if s.random_seed < 0 {
            s.random_seed = i64::from(av_get_random_seed());
        }
        s.lfg = AvLfg::init(s.random_seed as u32);
        Ok(s)
    }
}

impl FilterInstance for RandomFilter {
    fn name(&self) -> &str {
        "random"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = <Self as StreamFilter>::push_frame(self, link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for RandomFilter {
    /// `vf_random.c:filter_frame`: fill the cache, then replace a random slot.
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        if self.nb_frames_filled < self.nb_frames {
            let idx = self.nb_frames_filled as usize;
            self.duration[idx] = frame.pkt_duration;
            self.pts[idx] = frame.pts;
            self.frames[idx] = Some(frame);
            self.nb_frames_filled += 1;
            return Ok(Vec::new());
        }

        let idx = (self.lfg.get() % self.nb_frames as u32) as usize;

        let mut out = self.frames[idx].take().expect("filled slot");
        out.pts = self.pts[0];
        out.pkt_duration = self.duration[0];
        // memmove(&s->pts[0], &s->pts[1], (nb_frames - 1) * sizeof(..))
        self.pts.remove(0);
        self.duration.remove(0);
        let in_pts = frame.pts;
        let in_duration = frame.pkt_duration;
        self.frames[idx] = Some(frame);
        self.pts[self.nb_frames as usize - 1] = in_pts;
        self.duration[self.nb_frames as usize - 1] = in_duration;
        Ok(vec![out])
    }

    /// `vf_random.c:request_frame` at EOF: drain the cache from the highest
    /// slot down, assigning the queued pts/duration in order.
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        let mut out = Vec::new();
        while self.nb_frames > 0 {
            let idx = self.nb_frames as usize - 1;
            match self.frames[idx].take() {
                None => self.nb_frames -= 1,
                Some(mut f) => {
                    f.pkt_duration = self.duration[self.flush_idx as usize];
                    f.pts = self.pts[self.flush_idx as usize];
                    self.flush_idx += 1;
                    out.push(f);
                    self.nb_frames -= 1;
                }
            }
        }
        Ok(out)
    }
}

// ============================================================ repeatfields

/// `pixel_fmts_eq[]` of `vf_repeatfields.c` (the complete list).
const REPEATFIELDS_FORMATS: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv444p",
];

/// `vf_repeatfields.c` repeatfields (hard repeat fields based on the MPEG
/// repeat field flag).
pub struct RepeatFieldsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// Output link frame rate (`AVFilterLink.frame_rate`), used by
    /// `update_pts`; [`Link`] does not carry it.
    pub frame_rate: AVRational,
    state: i32,
    nb_planes: usize,
    linesize: [i32; 4],
    planeheight: [i32; 4],
    frame: Option<AVFrame>,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl RepeatFieldsFilter {
    pub fn parse(_args: &str) -> Result<Box<Self>, i32> {
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            frame_rate: AVRational::new(0, 1),
            state: 0,
            nb_planes: 0,
            linesize: [0; 4],
            planeheight: [0; 4],
            frame: None,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        }))
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let desc = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&desc, REPEATFIELDS_FORMATS) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.linesize = av_image_fill_linesizes(format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        self.planeheight[1] = ceil_rshift(h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `update_pts`.
    fn update_pts(frame_rate: AVRational, link: &Link, f: &mut AVFrame, pts: i64, fields: i32) {
        if av_cmp_q(frame_rate, AVRational::new(30000, 1001)) == 0
            && av_cmp_q(link.time_base, AVRational::new(1001, 60000)) <= 0
        {
            f.pts = pts
                + av_rescale_q(
                    i64::from(fields),
                    AVRational::new(1001, 60000),
                    link.time_base,
                );
        } else {
            f.pts = AV_NOPTS_VALUE;
        }
    }

    /// Copy every other row of `src` into `dst` starting at row `row0`,
    /// exactly `av_image_copy_plane(dst + row0*ls, ls*2, src + row0*sls,
    /// sls*2, bytewidth, planeheight/2)`.
    fn copy_field(
        src: &AVFrame,
        dst: &mut AVFrame,
        p: usize,
        bytewidth: usize,
        rows: usize,
        row0: usize,
    ) -> Result<(), i32> {
        if rows == 0 {
            return Ok(());
        }
        let src_ls_raw = src.linesize[p];
        if src_ls_raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src_ls = src_ls_raw as usize;
        let src_data = src.plane(p);
        // Validate the strided reads (C would read out of bounds).
        if src_data.len() < plane_need(src_ls, bytewidth, (rows - 1) * 2 + row0 + 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        let dst_ls_raw = dst.linesize[p];
        if dst_ls_raw < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let dst_ls = dst_ls_raw as usize;
        let dst_len = dst.buf[p].as_ref().map_or(0, rustmpeg_util::AVBuffer::len);
        if dst_len < plane_need(dst_ls, bytewidth, (rows - 1) * 2 + row0 + 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        let dst_data = dst.plane_mut(p);
        for r in 0..rows {
            let dr = (row0 + 2 * r) * dst_ls;
            let sr = (row0 + 2 * r) * src_ls;
            dst_data[dr..dr + bytewidth].copy_from_slice(&src_data[sr..sr + bytewidth]);
        }
        Ok(())
    }

    /// `filter_frame` with the per-frame `repeat_pict` value supplied by the
    /// caller (AVFrame carries no `repeat_pict` field in this crate).
    pub fn push_frame_ext(
        &mut self,
        link: &Link,
        frame: AVFrame,
        repeat_pict: i32,
    ) -> Result<Vec<AVFrame>, i32> {
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        if self.frame.is_none() {
            let mut f = frame.clone_ref();
            f.pts = AV_NOPTS_VALUE;
            self.frame = Some(f);
        }

        let mut state = self.state;
        let top = frame.flags & AV_FRAME_FLAG_TOP_FIELD_FIRST != 0;
        if (state == 0 && !top) || (state == 1 && top) {
            state ^= 1;
        }

        let mut outs = Vec::new();
        if state == 0 {
            outs.push(frame.clone_ref());
            if repeat_pict != 0 {
                let frame_rate = self.frame_rate;
                let sframe = self.frame.as_mut().expect("frame");
                Self::update_pts(frame_rate, link, sframe, frame.pts, 2);
                for i in 0..self.nb_planes {
                    Self::copy_field(
                        &frame,
                        sframe,
                        i,
                        self.linesize[i].max(0) as usize,
                        (self.planeheight[i] / 2).max(0) as usize,
                        0,
                    )?;
                }
                state = 1;
            }
        } else {
            for i in 0..self.nb_planes {
                let sframe = self.frame.as_mut().expect("frame");
                Self::copy_field(
                    &frame,
                    sframe,
                    i,
                    self.linesize[i].max(0) as usize,
                    (self.planeheight[i] / 2).max(0) as usize,
                    1,
                )?;
            }
            outs.push(self.frame.as_ref().expect("frame").clone_ref());
            if repeat_pict != 0 {
                outs.push(frame.clone_ref());
                state = 0;
            } else {
                let frame_rate = self.frame_rate;
                let sframe = self.frame.as_mut().expect("frame");
                Self::update_pts(frame_rate, link, sframe, frame.pts, 1);
                for i in 0..self.nb_planes {
                    Self::copy_field(
                        &frame,
                        sframe,
                        i,
                        self.linesize[i].max(0) as usize,
                        (self.planeheight[i] / 2).max(0) as usize,
                        0,
                    )?;
                }
            }
        }
        self.state = state;
        Ok(outs)
    }
}

impl FilterInstance for RepeatFieldsFilter {
    fn name(&self) -> &str {
        "repeatfields"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(REPEATFIELDS_FORMATS)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = <Self as StreamFilter>::push_frame(self, link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for RepeatFieldsFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        self.push_frame_ext(link, frame, 0)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// =================================================================== shear

/// `AVCOL_RANGE_*` (libavutil/pixfmt.h).
pub const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
pub const AVCOL_RANGE_MPEG: i32 = 1;
pub const AVCOL_RANGE_JPEG: i32 = 2;

/// `AVAlphaMode` (libavutil/pixfmt.h).
pub const AVALPHA_MODE_UNSPECIFIED: i32 = 0;
pub const AVALPHA_MODE_PREMULTIPLIED: i32 = 1;
pub const AVALPHA_MODE_STRAIGHT: i32 = 2;

pub const INTERP_NEAREST: i32 = 0;
pub const INTERP_BILINEAR: i32 = 1;

/// 8-bit entries of the `pix_fmts[]` list of `vf_shear.c`.
const SHEAR_FORMATS8: &[&str] = &[
    "gray", "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p",
    "yuvj422p", "yuvj440p", "yuvj444p", "yuvj411p", "gbrp", "yuva420p", "yuva422p", "yuva444p",
    "gbrap",
];

/// `FFDrawContext` subset for 8-bit pixel formats.
#[derive(Clone)]
struct DrawCtx {
    format: i32,
    nb_planes: usize,
    pixelstep: [i32; 4],
    hsub: [i32; 4],
    vsub: [i32; 4],
    range: i32,
    rgb2yuv: [[f64; 3]; 3],
}

/// `FFDrawColor` (8-bit: one byte per component).
#[derive(Clone, Copy)]
struct DrawColor {
    comp: [[u8; 8]; 4],
}

/// `ff_matrix_mul_3x3_vec`.
fn matrix_mul_3x3_vec(vec: &[f64; 3], mat: &[[f64; 3]; 3]) -> [f64; 3] {
    let mut dst = [0f64; 3];
    for m in 0..3 {
        dst[m] = vec[0] * mat[m][0] + vec[1] * mat[m][1] + vec[2] * mat[m][2];
    }
    dst
}

/// `ff_fill_rgb2yuv_table` of `libavfilter/colorspace.c`.
fn fill_rgb2yuv_table(coeffs: (f64, f64, f64), m: &mut [[f64; 3]; 3]) {
    let (cr, cg, cb) = coeffs;
    if cr == 0.25 && cg == 0.5 && cb == 0.25 {
        *m = [[0.25, 0.5, 0.25], [-0.25, 0.5, -0.25], [0.5, 0.0, -0.5]];
        return;
    } else if cr == 1.0 && cg == 1.0 && cb == 1.0 {
        *m = [[0.0, 1.0, 0.0], [0.0, -0.5, 0.5], [0.5, -0.5, 0.0]];
        return;
    }
    m[0] = [cr, cg, cb];
    let bscale = 0.5 / (cb - 1.0);
    let rscale = 0.5 / (cr - 1.0);
    m[1] = [bscale * cr, bscale * cg, 0.5];
    m[2] = [0.5, rscale * cg, rscale * cb];
}

/// `ff_draw_init2` for the 8-bit formats this port supports.
fn draw_init(format: i32, range_in: i32, alpha: i32) -> Result<DrawCtx, i32> {
    let desc = av_pix_fmt_desc_get(format).ok_or(EINVAL)?;
    if desc.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(ENOSYS);
    }
    if desc.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0 {
        return Err(ENOSYS);
    }
    let is_rgb = desc.flags & AV_PIX_FMT_FLAG_RGB != 0;
    let mut range = range_in;
    if range == AVCOL_RANGE_UNSPECIFIED {
        range = if matches!(
            desc.name,
            "yuvj420p" | "yuvj422p" | "yuvj444p" | "yuvj411p" | "yuvj440p"
        ) || is_rgb
        {
            AVCOL_RANGE_JPEG
        } else {
            AVCOL_RANGE_MPEG
        };
    }
    if range != AVCOL_RANGE_JPEG && range != AVCOL_RANGE_MPEG {
        return Err(EINVAL);
    }
    let _ = alpha;
    let mut pixelstep = [0i32; 4];
    let mut nb_planes = 0usize;
    let mut depthb = 0i32;
    for i in 0..desc.nb_components.max(0) as usize {
        let c = &desc.comp[i];
        if !(8..=16).contains(&c.depth) {
            return Err(ENOSYS);
        }
        // Documented 8-bit limit: 9..16-bit draw paths are not ported.
        if c.depth != 8 {
            return Err(ENOSYS);
        }
        if c.plane < 0 || c.plane >= 4 {
            return Err(ENOSYS);
        }
        if c.shift != 0 && ((c.shift + c.depth) & 7) != 0 {
            return Err(ENOSYS);
        }
        let db = (c.depth + 7) / 8;
        if depthb != 0 && depthb != db {
            return Err(ENOSYS);
        }
        depthb = db;
        if db * (c.offset + 1) > 16 {
            return Err(ENOSYS);
        }
        if c.offset % db != 0 {
            return Err(ENOSYS);
        }
        if pixelstep[c.plane as usize] != 0 && pixelstep[c.plane as usize] != c.step {
            return Err(ENOSYS);
        }
        pixelstep[c.plane as usize] = c.step;
        if pixelstep[c.plane as usize] >= 8 {
            return Err(ENOSYS);
        }
        nb_planes = nb_planes.max(c.plane as usize + 1);
    }
    let mut rgb2yuv = [[0f64; 3]; 3];
    if !is_rgb {
        // AVCOL_SPC_SMPTE170M is the default for non-RGB formats.
        fill_rgb2yuv_table((0.299, 0.587, 0.114), &mut rgb2yuv);
    }
    let mut hsub = [0i32; 4];
    let mut vsub = [0i32; 4];
    hsub[1] = desc.log2_chroma_w;
    hsub[2] = desc.log2_chroma_w;
    vsub[1] = desc.log2_chroma_h;
    vsub[2] = desc.log2_chroma_h;
    Ok(DrawCtx {
        format,
        nb_planes,
        pixelstep,
        hsub,
        vsub,
        range,
        rgb2yuv,
    })
}

/// `ff_draw_color`.
fn draw_color(draw: &DrawCtx, rgba: [u8; 4], alpha_mode: i32) -> DrawColor {
    let Some(desc) = av_pix_fmt_desc_get(draw.format) else {
        return DrawColor { comp: [[0; 8]; 4] };
    };
    let mut rgbad = [0f64; 4];
    for i in 0..4 {
        rgbad[i] = f64::from(rgba[i]) / 255.0;
    }
    if alpha_mode == AVALPHA_MODE_PREMULTIPLIED {
        for i in 0..3 {
            rgbad[i] *= rgbad[3];
        }
    }
    let mut yuvad = [0f64; 4];
    if desc.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        yuvad[..3].copy_from_slice(&rgbad[..3]);
    } else {
        let v = matrix_mul_3x3_vec(&[rgbad[0], rgbad[1], rgbad[2]], &draw.rgb2yuv);
        yuvad[..3].copy_from_slice(&v);
    }
    yuvad[3] = rgbad[3];
    for i in 0..3 {
        let chroma = desc.flags & AV_PIX_FMT_FLAG_RGB == 0 && i > 0;
        if draw.range == AVCOL_RANGE_MPEG {
            yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
            yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
        } else if chroma {
            yuvad[i] += 0.5;
        }
    }
    if desc.nb_components <= 2 {
        yuvad[1] = yuvad[3];
    }
    let mut color = DrawColor {
        comp: [[0u8; 8]; 4],
    };
    for i in 0..desc.nb_components.max(0) as usize {
        let depth = desc.comp[i].depth;
        let shift = desc.comp[i].shift;
        let val = (yuvad[i] * f64::from((1i32 << (depth + shift)) - 1) + 0.5) as u32;
        let plane = desc.comp[i].plane as usize;
        let off = desc.comp[i].offset as usize;
        color.comp[plane][off] = val as u8;
    }
    color
}

/// `ff_fill_rectangle` on tight planes, clipped to the active area.
fn fill_rectangle(
    draw: &DrawCtx,
    color: &DrawColor,
    dst: &mut [Vec<u8>],
    dst_ls: &[i32],
    dst_dims: &[(usize, usize)],
    dst_x: i32,
    dst_y: i32,
    w: i32,
    h: i32,
) {
    for plane in 0..draw.nb_planes {
        let hsub = draw.hsub[plane];
        let vsub = draw.vsub[plane];
        let step = draw.pixelstep[plane].max(0) as usize;
        let px = (dst_x >> hsub) * draw.pixelstep[plane];
        let py = dst_y >> vsub;
        let wp = ceil_rshift(w, hsub);
        let hp = ceil_rshift(h, vsub);
        if hp == 0 {
            return;
        }
        let (_, ph) = dst_dims[plane];
        let ls = dst_ls[plane].max(0) as usize;
        for yy in 0..hp {
            let row = py + yy;
            if row < 0 || row as usize >= ph {
                continue;
            }
            for xx in 0..wp {
                let col = px + xx * draw.pixelstep[plane];
                if col < 0 {
                    continue;
                }
                let col = col as usize;
                if col + step > ls {
                    break;
                }
                dst[plane][row as usize * ls + col..row as usize * ls + col + step]
                    .copy_from_slice(&color.comp[plane][..step]);
            }
        }
    }
}

/// `vf_shear.c` shear transform, 8-bit path.
pub struct ShearFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub shx: f32,
    pub shy: f32,
    pub fillcolor_str: String,
    pub interp: i32,
    fillcolor: [u8; 4],
    fillcolor_enable: bool,
    nb_planes: usize,
    depth: i32,
    hsub: i32,
    vsub: i32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    /// Input colour range (`AVFilterLink.color_range`).
    pub color_range: i32,
    /// Input alpha mode (`AVFilterLink.alpha_mode`).
    pub alpha_mode: i32,
    draw: Option<DrawCtx>,
    color: DrawColor,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl ShearFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            shx: 0.0,
            shy: 0.0,
            fillcolor_str: "black".to_string(),
            interp: INTERP_BILINEAR,
            fillcolor: [0, 0, 0, 255],
            fillcolor_enable: true,
            nb_planes: 0,
            depth: 8,
            hsub: 1,
            vsub: 1,
            planewidth: [0; 4],
            planeheight: [0; 4],
            color_range: AVCOL_RANGE_UNSPECIFIED,
            alpha_mode: AVALPHA_MODE_UNSPECIFIED,
            draw: None,
            color: DrawColor { comp: [[0; 8]; 4] },
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["shx", "shy", "fillcolor", "interp"], |key, val| {
            match key {
                "shx" => s.shx = parse_float_opt(val, -2.0, 2.0)?,
                "shy" => s.shy = parse_float_opt(val, -2.0, 2.0)?,
                "fillcolor" | "c" => s.fillcolor_str = strip_quotes(val),
                "interp" => {
                    s.interp = parse_int_named(
                        val,
                        &[
                            ("nearest", i64::from(INTERP_NEAREST)),
                            ("bilinear", i64::from(INTERP_BILINEAR)),
                        ],
                        0.0,
                        1.0,
                    )? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): resolve the fill colour.
        if s.fillcolor_str == "none" {
            s.fillcolor_enable = false;
        } else {
            s.fillcolor = parse_color_opt(&s.fillcolor_str)?;
            s.fillcolor_enable = true;
        }
        Ok(s)
    }

    /// `config_output` (+ the input-side plane geometry).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        let desc = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&desc, SHEAR_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&desc)?;
        self.nb_planes = av_pix_fmt_count_planes(format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        self.depth = desc.comp[0].depth;
        self.hsub = 1 << desc.log2_chroma_w;
        self.vsub = 1 << desc.log2_chroma_h;
        self.planewidth[1] = ceil_rshift(w, desc.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = w;
        self.planewidth[3] = w;
        self.planeheight[1] = ceil_rshift(h, desc.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = h;
        self.planeheight[3] = h;

        let draw = draw_init(format, self.color_range, self.alpha_mode)?;
        self.color = draw_color(&draw, self.fillcolor, self.alpha_mode);
        self.draw = Some(draw);
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    /// `filter_slice_nn8`.
    fn filter_slice_nn8(
        &self,
        input: &AVFrame,
        out: &mut [Vec<u8>],
        out_ls: &[i32],
    ) -> Result<(), i32> {
        let shx = self.shx;
        let shy = self.shy;
        for p in 0..self.nb_planes {
            let hsub = if p == 1 || p == 2 { self.hsub } else { 1 };
            let vsub = if p == 1 || p == 2 { self.vsub } else { 1 };
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let wx = (vsub as f32 * shx * height as f32 * 0.5f32 / hsub as f32) as i32;
            let wy = (hsub as f32 * shy * width as f32 * 0.5f32 / vsub as f32) as i32;
            let (src, src_ls) = plane_view(input, p, width as usize, height as usize)?;
            let dst_ls = out_ls[p].max(0) as usize;
            let dst = &mut out[p];
            let slice_start = slice_pos(height, 0, 1);
            let slice_end = slice_pos(height, 1, 1);
            for y in slice_start..slice_end {
                for x in 0..width {
                    let sx =
                        (x as f32 + vsub as f32 * shx * y as f32 / hsub as f32 - wx as f32) as i32;
                    let sy =
                        (y as f32 + hsub as f32 * shy * x as f32 / vsub as f32 - wy as f32) as i32;
                    if sx >= 0 && sx < width - 1 && sy >= 0 && sy < height - 1 {
                        dst[y as usize * dst_ls + x as usize] =
                            src[sy as usize * src_ls + sx as usize];
                    }
                }
            }
        }
        Ok(())
    }

    /// `filter_slice_bl8`.
    fn filter_slice_bl8(
        &self,
        input: &AVFrame,
        out: &mut [Vec<u8>],
        out_ls: &[i32],
    ) -> Result<(), i32> {
        let depth = self.depth;
        let shx = self.shx;
        let shy = self.shy;
        for p in 0..self.nb_planes {
            let hsub = if p == 1 || p == 2 { self.hsub } else { 1 };
            let vsub = if p == 1 || p == 2 { self.vsub } else { 1 };
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let wx = vsub as f32 * shx * height as f32 * 0.5f32 / hsub as f32;
            let wy = hsub as f32 * shy * width as f32 * 0.5f32 / vsub as f32;
            let (src, src_ls) = plane_view(input, p, width as usize, height as usize)?;
            let dst_ls = out_ls[p].max(0) as usize;
            let dst = &mut out[p];
            let slice_start = slice_pos(height, 0, 1);
            let slice_end = slice_pos(height, 1, 1);
            for y in slice_start..slice_end {
                for x in 0..width {
                    let sx = x as f32 + vsub as f32 * shx * y as f32 / hsub as f32 - wx;
                    let sy = y as f32 + hsub as f32 * shy * x as f32 / vsub as f32 - wy;
                    if sx >= 0.0 && sx < (width - 1) as f32 && sy >= 0.0 && sy < (height - 1) as f32
                    {
                        let mut sum = 0f32;
                        let ax = sx.floor() as i32;
                        let ay = sy.floor() as i32;
                        let du = sx - ax as f32;
                        let dv = sy - ay as f32;
                        let bx = (ax + 1).min(width - 1);
                        let by = (ay + 1).min(height - 1);
                        sum += (1.0 - du)
                            * (1.0 - dv)
                            * f32::from(src[ay as usize * src_ls + ax as usize]);
                        sum += du * (1.0 - dv) * f32::from(src[ay as usize * src_ls + bx as usize]);
                        sum += (1.0 - du) * dv * f32::from(src[by as usize * src_ls + ax as usize]);
                        sum += du * dv * f32::from(src[by as usize * src_ls + bx as usize]);
                        dst[y as usize * dst_ls + x as usize] =
                            av_clip_uintp2(lrintf(sum), depth) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let linesizes =
            av_image_fill_linesizes(frame.format, frame.width).map_err(|_| AVERROR_INVALIDDATA)?;
        let n = plane_count(&desc);
        let dims: Vec<(usize, usize)> = (0..n)
            .map(|p| plane_dims(&desc, frame.width, frame.height, p))
            .collect();
        let mut planes: Vec<Vec<u8>> = dims.iter().map(|&(w, h)| vec![0u8; w * h]).collect();
        let ls: Vec<i32> = linesizes.to_vec();

        if self.fillcolor_enable {
            fill_rectangle(
                self.draw.as_ref().ok_or(EINVAL)?,
                &self.color,
                &mut planes,
                &ls,
                &dims,
                0,
                0,
                frame.width,
                frame.height,
            );
        }

        // ff_filter_execute(..., FFMIN(planeheight[1], ff_filter_get_nb_threads))
        // with one thread: a single job.
        if self.interp == INTERP_NEAREST {
            self.filter_slice_nn8(frame, &mut planes, &ls)?;
        } else {
            self.filter_slice_bl8(frame, &mut planes, &ls)?;
        }
        Ok(make_video_output(
            frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
    }
}

impl FilterInstance for ShearFilter {
    fn name(&self) -> &str {
        "shear"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        format_ids(SHEAR_FORMATS8)
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

impl StreamFilter for ShearFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        Ok(Vec::new())
    }
}

// ========================================================== shuffleframes

/// `sscanf(map, "%d", &v)`: optional whitespace/sign then decimal digits
/// (trailing garbage is ignored, like `%d`).
fn sscanf_d(tok: &str) -> Option<i32> {
    let t = tok.trim_start_matches(|c: char| c.is_ascii_whitespace());
    let b = t.as_bytes();
    let mut i = 0usize;
    let mut sign = 1i64;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        if b[i] == b'-' {
            sign = -1;
        }
        i += 1;
    }
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    let v: i64 = t[start..i].parse().ok()?;
    Some((sign * v) as i32)
}

/// `vf_shuffleframes.c` shuffleframes.
pub struct ShuffleFramesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub mapping: String,
    map: Vec<i32>,
    frames: Vec<Option<AVFrame>>,
    pts: Vec<i64>,
    nb_frames: usize,
    in_frames: usize,
}

impl ShuffleFramesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mapping: "0".to_string(),
            map: Vec::new(),
            frames: Vec::new(),
            pts: Vec::new(),
            nb_frames: 0,
            in_frames: 0,
        });
        walk_opts(args, &["mapping"], |key, val| {
            match key {
                "mapping" => s.mapping = strip_quotes(val),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): count items from separators, tokenize on " |", sscanf %d.
        let mut nb_items = 1usize;
        for c in s.mapping.chars() {
            if c == '|' || c == ' ' {
                nb_items += 1;
            }
        }
        let mut map = Vec::with_capacity(nb_items);
        for tok in s.mapping.split(['|', ' ']).filter(|t| !t.is_empty()) {
            let v = sscanf_d(tok).ok_or(EINVAL)?;
            if v < -1 || v >= nb_items as i32 {
                return Err(EINVAL);
            }
            map.push(v);
        }
        if map.len() != nb_items {
            return Err(EINVAL);
        }
        s.map = map;
        s.frames = (0..nb_items).map(|_| None).collect();
        s.pts = vec![0; nb_items];
        s.nb_frames = nb_items;
        Ok(s)
    }
}

impl FilterInstance for ShuffleFramesFilter {
    fn name(&self) -> &str {
        "shuffleframes"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let mut outs = <Self as StreamFilter>::push_frame(self, link, frame)?;
        if outs.is_empty() {
            Err(EAGAIN)
        } else {
            Ok(outs.remove(0))
        }
    }
}

impl StreamFilter for ShuffleFramesFilter {
    fn push_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        let mut outs = Vec::new();
        if self.in_frames < self.nb_frames {
            self.pts[self.in_frames] = frame.pts;
            self.frames[self.in_frames] = Some(frame);
            self.in_frames += 1;
        }
        if self.in_frames == self.nb_frames {
            for n in 0..self.nb_frames {
                let x = self.map[n];
                if x >= 0 {
                    let mut out = self.frames[x as usize]
                        .as_ref()
                        .expect("buffered frame")
                        .clone_ref();
                    out.pts = self.pts[n];
                    outs.push(out);
                }
                self.in_frames -= 1;
            }
            self.frames.fill(None);
        }
        Ok(outs)
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
        // uninit(): buffered frames are freed without output.
        self.frames.fill(None);
        self.in_frames = 0;
        Ok(Vec::new())
    }
}

// ========================================================== shuffleplanes

/// `vf_shuffleplanes.c` shuffleplanes.
pub struct ShufflePlanesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub map: [i32; 4],
    planes: usize,
    copy: bool,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
}

impl ShufflePlanesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            map: [0, 1, 2, 3],
            planes: 0,
            copy: false,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
        });
        walk_opts(args, &["map0", "map1", "map2", "map3"], |key, val| {
            let slot = match key {
                "map0" => 0,
                "map1" => 1,
                "map2" => 2,
                "map3" => 3,
                _ => return Err(EINVAL),
            };
            s.map[slot] = parse_int_opt(val, 0.0, 3.0)? as i32;
            Ok(())
        })?;
        Ok(s)
    }

    /// `query_formats`: every non-paletted, non-hwaccel format whose plane
    /// layout is compatible with the map.
    pub fn accepted_formats(&self) -> Vec<i32> {
        let mut out = Vec::new();
        for fmt in 0..AV_PIX_FMT_NB {
            let Some(desc) = av_pix_fmt_desc_get(fmt) else {
                continue;
            };
            if desc.flags & AV_PIX_FMT_FLAG_PALETTE != 0
                || desc.flags & AV_PIX_FMT_FLAG_HWACCEL != 0
            {
                continue;
            }
            let Ok(planes) = av_pix_fmt_count_planes(fmt) else {
                continue;
            };
            let mut ok = true;
            for i in 0..4 {
                if self.map[i] >= planes {
                    ok = false;
                    break;
                }
                if (desc.log2_chroma_h != 0 || desc.log2_chroma_w != 0)
                    && ((i == 1 || i == 2) != (self.map[i] == 1 || self.map[i] == 2))
                {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(fmt);
            }
        }
        out
    }

    /// `shuffleplanes_config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        if !self.accepted_formats().contains(&format) {
            return Err(EINVAL);
        }
        self.copy = false;
        self.planes = av_pix_fmt_count_planes(format).map_err(|_| AVERROR_INVALIDDATA)? as usize;
        let mut used = [0i32; 4];
        for i in 0..self.planes {
            let m = self.map[i] as usize;
            if used[m] != 0 {
                self.copy = true;
            }
            used[m] += 1;
        }
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn process(&mut self, frame: &AVFrame) -> Result<AVFrame, i32> {
        if !self.configured
            || self.format != frame.format
            || self.w != frame.width
            || self.h != frame.height
        {
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let desc = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;

        let mut out = AVFrame::new();
        out.width = frame.width;
        out.height = frame.height;
        out.format = frame.format;
        out.pts = frame.pts;
        out.pkt_duration = frame.pkt_duration;
        out.time_base = frame.time_base;
        out.flags = frame.flags;
        out.channel_layout = frame.channel_layout;
        out.sample_rate = frame.sample_rate;
        out.channels = frame.channels;
        out.nb_samples = frame.nb_samples;
        for i in 0..self.planes {
            let src = self.map[i] as usize;
            out.buf[i].clone_from(&frame.buf[src]);
            out.linesize[i] = frame.linesize[src];
            out.data_offset[i] = frame.data_offset[src];
        }

        if self.copy {
            let linesizes = av_image_fill_linesizes(frame.format, frame.width)
                .map_err(|_| AVERROR_INVALIDDATA)?;
            let mut copy = AVFrame::new();
            copy.width = frame.width;
            copy.height = frame.height;
            copy.format = frame.format;
            copy.pts = out.pts;
            copy.pkt_duration = out.pkt_duration;
            copy.time_base = out.time_base;
            copy.flags = out.flags;
            copy.channel_layout = out.channel_layout;
            copy.sample_rate = out.sample_rate;
            copy.channels = out.channels;
            copy.nb_samples = out.nb_samples;
            for p in 0..self.planes {
                let (_, ph) = plane_dims(&desc, frame.width, frame.height, p);
                let bytewidth = linesizes[p].max(0) as usize;
                let src = self.map[p] as usize;
                let src_ls = out.linesize[src].max(0) as usize;
                let src_data = out.plane(src);
                if ph > 0 && src_data.len() < plane_need(src_ls, bytewidth, ph) {
                    // C's av_frame_copy would read out of bounds here.
                    return Err(AVERROR_INVALIDDATA);
                }
                copy.linesize[p] = linesizes[p];
                copy.buf[p] = Some(rustmpeg_util::AVBuffer::new(bytewidth * ph));
                let dst = copy.plane_mut(p);
                for row in 0..ph {
                    dst[row * bytewidth..(row + 1) * bytewidth]
                        .copy_from_slice(&src_data[row * src_ls..row * src_ls + bytewidth]);
                }
            }
            return Ok(copy);
        }
        Ok(out)
    }
}

impl FilterInstance for ShufflePlanesFilter {
    fn name(&self) -> &str {
        "shuffleplanes"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        self.accepted_formats()
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        self.process(&frame)
    }
}

impl StreamFilter for ShufflePlanesFilter {
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
        Ok(vec![self.filter_frame(link, frame)?])
    }
    fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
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

fn create_named(name: &str, args: &str) -> Result<Box<dyn FilterInstance>, i32> {
    match name {
        "random" => Ok(RandomFilter::parse(args)? as Box<dyn FilterInstance>),
        "repeatfields" => Ok(RepeatFieldsFilter::parse(args)? as Box<dyn FilterInstance>),
        "shear" => Ok(ShearFilter::parse(args)? as Box<dyn FilterInstance>),
        "shuffleframes" => Ok(ShuffleFramesFilter::parse(args)? as Box<dyn FilterInstance>),
        "shuffleplanes" => Ok(ShufflePlanesFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

fn create_named_stream(name: &str, args: &str) -> Result<Box<dyn StreamFilter>, i32> {
    match name {
        "random" => Ok(RandomFilter::parse(args)? as Box<dyn StreamFilter>),
        "repeatfields" => Ok(RepeatFieldsFilter::parse(args)? as Box<dyn StreamFilter>),
        "shear" => Ok(ShearFilter::parse(args)? as Box<dyn StreamFilter>),
        "shuffleframes" => Ok(ShuffleFramesFilter::parse(args)? as Box<dyn StreamFilter>),
        "shuffleplanes" => Ok(ShufflePlanesFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    create_named(name, args)
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    create_named_stream(name, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_option_ranges() {
        let f = RandomFilter::parse("").unwrap();
        assert_eq!(f.nb_frames, 30);
        assert!(RandomFilter::parse("frames=1").is_err());
        assert!(RandomFilter::parse("frames=2").is_ok());
        assert!(RandomFilter::parse("frames=512").is_ok());
        assert!(RandomFilter::parse("frames=513").is_err());
        assert!(RandomFilter::parse("seed=-2").is_err());
        assert!(RandomFilter::parse("seed=-1").is_ok());
        assert!(RandomFilter::parse("seed=4294967295").is_ok());
        assert!(RandomFilter::parse("seed=4294967296").is_err());
        let f = RandomFilter::parse("3:42").unwrap();
        assert_eq!((f.nb_frames, f.random_seed), (3, 42));
    }

    #[test]
    fn shear_options() {
        let f = ShearFilter::parse("").unwrap();
        assert_eq!((f.shx, f.shy), (0.0, 0.0));
        assert_eq!(f.interp, INTERP_BILINEAR);
        assert_eq!(f.fillcolor_str, "black");
        assert!(f.fillcolor_enable);
        assert!(ShearFilter::parse("shx=3").is_err());
        assert!(ShearFilter::parse("shy=-3").is_err());
        let f = ShearFilter::parse("0.2:0.1:red:nearest").unwrap();
        assert_eq!((f.shx, f.shy), (0.2, 0.1));
        assert_eq!(f.interp, INTERP_NEAREST);
        assert_eq!(f.fillcolor_str, "red");
        // alias `c`
        let f = ShearFilter::parse("c=none").unwrap();
        assert!(!f.fillcolor_enable);
        assert!(ShearFilter::parse("fillcolor=notacolor").is_err());
    }

    #[test]
    fn shuffleframes_mapping() {
        let f = ShuffleFramesFilter::parse("").unwrap();
        assert_eq!(f.map, vec![0]);
        let f = ShuffleFramesFilter::parse("0|2|1").unwrap();
        assert_eq!(f.map, vec![0, 2, 1]);
        let f = ShuffleFramesFilter::parse("2 -1 0").unwrap();
        assert_eq!(f.map, vec![2, -1, 0]);
        assert!(ShuffleFramesFilter::parse("3").is_err());
        assert!(ShuffleFramesFilter::parse("-2").is_err());
        // three items counted ("|" and " "), only two tokens produced.
        assert!(ShuffleFramesFilter::parse("0| 2").is_err());
        // trailing garbage after the number is ignored by sscanf %d.
        let f = ShuffleFramesFilter::parse("0x").unwrap();
        assert_eq!(f.map, vec![0]);
    }

    #[test]
    fn shuffleplanes_options() {
        let f = ShufflePlanesFilter::parse("").unwrap();
        assert_eq!(f.map, [0, 1, 2, 3]);
        assert!(ShufflePlanesFilter::parse("4").is_err());
        assert!(ShufflePlanesFilter::parse("-1").is_err());
        let f = ShufflePlanesFilter::parse("0:2:1:0").unwrap();
        assert_eq!(f.map, [0, 2, 1, 0]);
        // default map only negotiates 4-plane formats.
        let accepted = f.accepted_formats();
        assert!(accepted.contains(&AV_PIX_FMT_YUV420P));
        assert!(!accepted.contains(&AV_PIX_FMT_RGB24));
    }

    #[test]
    fn repeatfields_repeat_pict_state_machine() {
        // 1 plane, 4x4 gray frames; hand-derived from vf_repeatfields.c.
        let mut f = RepeatFieldsFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_GRAY8;
        link.w = 4;
        link.h = 4;
        link.time_base = AVRational::new(1, 1);
        f.configure(&link).unwrap();

        let mk = |name: u8| {
            let mut fr = AVFrame::new();
            fr.width = 4;
            fr.height = 4;
            fr.format = AV_PIX_FMT_GRAY8;
            fr.linesize[0] = 4;
            let data: Vec<u8> = (0..16).map(|i| name + i as u8).collect();
            fr.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&data));
            fr
        };
        let rows = |fr: &AVFrame| -> Vec<u8> { fr.plane(0).to_vec() };

        let a = mk(10);
        let b = mk(50);
        let c = mk(90);
        let d = mk(130);
        let out1 = f.push_frame_ext(&link, a.clone(), 1).unwrap();
        assert_eq!(out1.len(), 2);
        assert_eq!(rows(&out1[0]), rows(&a));
        assert_eq!(rows(&out1[1]), rows(&a));

        let out2 = f.push_frame_ext(&link, b.clone(), 0).unwrap();
        assert_eq!(out2.len(), 1);
        let mut want = rows(&a);
        want[4..8].copy_from_slice(&rows(&b)[4..8]);
        want[12..16].copy_from_slice(&rows(&b)[12..16]);
        assert_eq!(rows(&out2[0]), want);

        let mut c_tff = c.clone();
        c_tff.flags |= AV_FRAME_FLAG_TOP_FIELD_FIRST;
        let out3 = f.push_frame_ext(&link, c_tff, 1).unwrap();
        assert_eq!(out3.len(), 1);
        assert_eq!(rows(&out3[0]), rows(&c));

        let out4 = f.push_frame_ext(&link, d.clone(), 0).unwrap();
        assert_eq!(out4.len(), 1);
        let mut want = rows(&c);
        want[4..8].copy_from_slice(&rows(&d)[4..8]);
        want[12..16].copy_from_slice(&rows(&d)[12..16]);
        assert_eq!(rows(&out4[0]), want);
    }
}
