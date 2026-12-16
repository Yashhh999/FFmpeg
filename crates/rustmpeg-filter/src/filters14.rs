//! Filter batch 14: despill, elbg, entropy, epx and fillborders (wave-63).
//!
//! Clean-room ports of `libavfilter/vf_despill.c`, `libavfilter/vf_elbg.c`
//! (which pulls in `libavcodec/elbg.c`/`elbg.h`, `libavutil/lfg.c`/`lfg.h`
//! and the MD5-based seed expansion of `av_lfg_init`), `libavfilter/vf_entropy.c`,
//! `libavfilter/vf_epx.c` and `libavfilter/vf_fillborders.c` (with the
//! `ff_fill_rgba_map` helper from `libavfilter/drawutils.c` and the
//! `RGB_TO_*_CCIR` macros from `libavutil/colorspace.h`) against FFmpeg
//! `release/9.1`.
//!
//! All five files exist as filters in `release/9.1`; no substitution was
//! needed.
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `despill`:
//!   - `type` (int, default `green` = 0, range 0..1, unit `type`, named
//!     `green`=0/`blue`=1).
//!   - `mix` (float, default 0.5, range 0..1), `expand` (float, default 0,
//!     range 0..1).
//!   - `red` (float, default 0, range -100..100), `green` (float, default -1,
//!     range -100..100), `blue` (float, default 0, range -100..100),
//!     `brightness` (float, default 0, range -10..10).
//!   - `alpha` (bool, default 0).
//!   - Positional shorthand is the declaration order with named constants
//!     skipped: `type mix expand red green blue brightness alpha`.
//!   - Note the duplicate option names: `green`/`blue` exist both as `type`
//!     constants and as float scale options. Like upstream `av_opt_find`
//!     (which skips `AV_OPT_TYPE_CONST` entries), an explicit `green=0.5`
//!     addresses the *float* option; `type=green` resolves the constant
//!     through the `type` unit.
//! * `elbg`:
//!   - `codebook_length`/`l` (int, default 256, range 1..INT_MAX),
//!     `nb_steps`/`n` (int, default 1, range 1..INT_MAX).
//!   - `seed`/`s` (int64, default -1 = random, range -1..UINT32_MAX).
//!   - `pal8` (bool, default 0) - output PAL8 instead of the input format;
//!     rejected at init when `codebook_length > 256`.
//!   - `use_alpha` (bool, default 0).
//!   - Positional: `codebook_length nb_steps seed pal8 use_alpha`.
//! * `entropy`:
//!   - `mode` (int, default `normal` = 0, range 0..1, unit `mode`, named
//!     `normal`=0/`diff`=1).
//!   - Positional: `mode`.
//! * `epx`:
//!   - `n` (int, default 3, range 2..3) - the scale factor.
//!   - Positional: `n`.
//! * `fillborders`:
//!   - `left`, `right`, `top`, `bottom` (int, default 0, range 0..INT_MAX).
//!   - `mode` (int, default `smear` = 0, range 0..6, unit `mode`, named
//!     `smear`/`mirror`/`fixed`/`reflect`/`wrap`/`fade`/`margins`).
//!   - `color` (color, default `black`) - used by the fixed and fade modes.
//!   - Positional: `left right top bottom mode color`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `despill`: `argb rgba abgr bgra`.
//! * `elbg`: `argb rgba abgr bgra rgb24 bgr24` (input; PAL8 output with
//!   `pal8=1`).
//! * `entropy`: `yuv444p yuv422p yuv420p yuv411p yuv440p yuvj422p yuvj444p
//!   yuvj420p yuvj411p yuvj440p gbrp gray`.
//! * `epx`: `rgba bgra argb abgr`.
//! * `fillborders`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray`.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian). `entropy` and
//!   `fillborders` also list 9/10/12/14/16-bit formats upstream; those are
//!   rejected at configure time here. `despill`/`elbg`/`epx` are 8-bit-only
//!   filters upstream as well.
//! * `entropy` is `AVFILTER_FLAG_METADATA_ONLY`: it never touches pixels and
//!   only sets frame metadata. [`AVFrame`] has no metadata dictionary, so the
//!   port records the exact `lavfi.entropy.*` key/value strings it would have
//!   set in [`EntropyFilter::metadata`] (per frame, in upstream order) and the
//!   entropy math itself is ported literally (float accumulation, double
//!   `log2`, `%f` formatting).
//! * `elbg` ports the ELBG codebook generator including its recursion
//!   (`numpoints > 24 * num_cb`), the lagged-Fibonacci PRNG and its
//!   MD5-derived state. `seed=-1` uses [`av_get_random_seed`], a
//!   non-reproducible analogue of upstream's time/pid mix (upstream is not
//!   reproducible either); tests always pass an explicit seed.
//! * `elbg` PAL8 output: only the first `codebook_length` palette entries are
//!   written upstream; the rest of the 1024-byte palette plane is
//!   uninitialized memory. The port zeroes the unwritten entries (tests use a
//!   full 256-entry codebook for byte-exact palette comparison).
//! * `elbg` writes `p[a_idx]` where `a_idx = rgba_map[3]`, which for
//!   3-component formats (rgb24/bgr24) is the missing fourth byte: upstream
//!   scribbles over the next pixel / row padding (later pixels overwrite it).
//!   The port performs the same writes but drops ones past the end of the
//!   plane. Likewise `use_alpha=1` on 3-component formats reads that padding
//!   byte; the port reads 0 there (use R/G/B/A formats to avoid the quirk).
//! * `epx` only ever touches plane 0 and treats each pixel as one 32-bit
//!   word, exactly like the C (`for (p = 0; p < 1; p++)`).
//! * `fillborders` 16-bit template paths are not ported; `margins` mode's
//!   C loops index rows/columns literally, including their quirks (e.g.
//!   columns `width - 8`..`width - 1` are only refreshed by the tail memcpy).
//! * Runtime option updates (`process_command`) are not exposed by this
//!   crate's filter API; options are read once at parse/configure time.
//!   `fillborders` re-runs `config_input` after a command upstream; the port
//!   has no command path.
//! * Integer overflow follows C wrapping where the C would wrap
//!   (`wrapping_*`); float math keeps the C expression order and precision
//!   (`f32` where C uses `float`, `f64` where it promotes).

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
    clippy::suboptimal_flops
)]

use crate::filters2::parse_color;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip_uint8, av_image_fill_linesizes, av_md5_sum, av_pix_fmt_desc_get, AVBuffer, AVFrame,
    PixDesc,
};

const EINVAL: i32 = -22;
const ERANGE: i32 = -34;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`ff_filter_opt_parse`).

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

/// `AV_OPT_TYPE_BOOL` value parsing (`set_string_bool`: named values or a
/// plain integer).
fn parse_bool_opt(s: &str) -> Result<bool, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    let lower = t.to_ascii_lowercase();
    match lower.as_str() {
        "true" | "y" | "yes" | "enable" | "enabled" | "on" => Ok(true),
        "false" | "n" | "no" | "disable" | "disabled" | "off" => Ok(false),
        _ => {
            let v: i64 = t.parse().map_err(|_| EINVAL)?;
            match v {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(EINVAL),
            }
        }
    }
}

/// Walk `args` segment by segment with the exact `ff_filter_opt_parse`
/// shorthand rules: the next non-const AVOption is the shorthand for a bare
/// segment; once an explicit `key=value` segment is seen all remaining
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
        let (key, val) = match segment_kv(&seg) {
            Some((k, v)) => {
                no_more_shorthand = true;
                (k, v)
            }
            None => {
                if no_more_shorthand {
                    return Err(EINVAL);
                }
                let k = *positional.get(pos).ok_or(EINVAL)?;
                pos += 1;
                (k.to_string(), strip_quotes(&seg))
            }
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

/// Copy every plane of `f` into tightly packed buffers; returns the planes
/// and their active linesizes.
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
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    out
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name.
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// `fill_map` from drawutils.c (packed and planar RGB formats).
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        map[0] = d.comp[0].plane as u8;
        map[1] = d.comp[1].plane as u8;
        map[2] = d.comp[2].plane as u8;
        map[3] = if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            d.comp[3].plane as u8
        } else {
            3
        };
    } else {
        let mut had0 = false;
        let mut depthb = 0i32;
        for i in 0..d.nb_components.max(0) as usize {
            let db = (d.comp[i].depth + 7) / 8;
            if db <= 0 || d.comp[i].offset % db != 0 {
                return Err(EINVAL);
            }
            if depthb != 0 && depthb != db {
                return Err(EINVAL);
            }
            let pos = d.comp[i].offset / db;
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

fn ffmin_i32(a: i32, b: i32) -> i32 {
    if a > b {
        b
    } else {
        a
    }
}

fn ffmax_i32(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

// ------------------------------------------------------- LFG (libavutil/lfg)

/// `AVLFG` (libavutil/lfg.h): a 64-word lagged Fibonacci state plus cursor.
#[derive(Clone)]
pub struct AvLfg {
    pub state: [u32; 64],
    pub index: u32,
}

impl AvLfg {
    /// `av_lfg_init(c, seed)` (lfg.c): the state is an MD5-based expansion.
    pub fn init(seed: u32) -> Self {
        let mut c = Self {
            state: [0; 64],
            index: 0,
        };
        let mut tmp = [0u8; 16];
        let mut i = 8usize;
        while i < 64 {
            // AV_WL32(tmp, seed); tmp[4] = i;
            tmp[..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let mut digest = [0u8; 16];
            av_md5_sum(&mut digest, &tmp);
            tmp = digest;
            for k in 0..4 {
                // AV_RL32(tmp + 4*k)
                c.state[i + k] = u32::from_le_bytes([
                    tmp[4 * k],
                    tmp[4 * k + 1],
                    tmp[4 * k + 2],
                    tmp[4 * k + 3],
                ]);
            }
            i += 4;
        }
        c
    }

    /// `av_lfg_get(c)` (lfg.h).
    pub fn get(&mut self) -> u32 {
        let idx = (self.index & 63) as usize;
        let a = self.state[(self.index.wrapping_sub(24) & 63) as usize]
            .wrapping_add(self.state[(self.index.wrapping_sub(55) & 63) as usize]);
        self.state[idx] = a;
        self.index = self.index.wrapping_add(1);
        a
    }
}

// ------------------------------------------------------ ELBG (libavcodec/elbg)

/// `DELTA_ERR_MAX` (elbg.c): precision of the ELBG algorithm as a
/// percentage error.
const DELTA_ERR_MAX: f64 = 0.1;
const BIG_PRIME: i64 = 433_494_437;

/// `ROUNDED_DIV(a, b)` (libavutil/common.h).
fn rounded_div(a: i32, b: i32) -> i32 {
    let adj = if a >= 0 {
        a.wrapping_add(b >> 1)
    } else {
        a.wrapping_sub(b >> 1)
    };
    adj / b
}

/// `distance_limited()`: squared Euclidean distance, early-out at `limit`.
fn distance_limited(a: &[i32], b: &[i32], dim: usize, limit: i32) -> i32 {
    let mut dist: i32 = 0;
    for i in 0..dim {
        let mut distance: i64 = i64::from(a[i]) - i64::from(b[i]);
        distance = distance.wrapping_mul(distance);
        if i64::from(dist) >= i64::from(limit).wrapping_sub(distance) {
            return limit;
        }
        dist = (i64::from(dist).wrapping_add(distance)) as i32;
    }
    dist
}

/// `vect_division()` when `res` and `vect` are the same buffer.
fn vect_division_same(buf: &mut [i32], div: i32) {
    if div > 1 {
        for v in buf.iter_mut() {
            *v = rounded_div(*v, div);
        }
    }
}

/// `vect_division(res, vect, div, dim)` for distinct buffers.
fn vect_division(res: &mut [i32], vect: &[i32], div: i32) {
    if div > 1 {
        for i in 0..res.len() {
            res[i] = rounded_div(vect[i], div);
        }
    } else {
        res.copy_from_slice(vect);
    }
}

/// Reusable ELBG work buffers (`ELBGContext` minus the pointers into the
/// caller-owned codebook/points/nearest arrays, which are passed per call).
struct ElbgCtx {
    error: i64,
    dim: usize,
    num_cb: usize,
    cells: Vec<Vec<usize>>,
    utility: Vec<i32>,
    utility_inc: Vec<i32>,
    size_part: Vec<i32>,
    scratchbuf: Vec<i32>,
}

impl ElbgCtx {
    fn new() -> Self {
        Self {
            error: 0,
            dim: 0,
            num_cb: 0,
            cells: Vec::new(),
            utility: Vec::new(),
            utility_inc: Vec::new(),
            size_part: Vec::new(),
            scratchbuf: Vec::new(),
        }
    }

    /// Stand-in for the `ALLOCATE_IF_NECESSARY` block of `avpriv_elbg_do`:
    /// the buffers only need to be at least as large as the current request.
    fn prepare(&mut self, dim: usize, num_cb: usize) {
        self.dim = dim;
        self.num_cb = num_cb;
        if self.cells.len() < num_cb {
            self.cells.resize(num_cb, Vec::new());
        }
        self.utility.resize(num_cb, 0);
        self.utility_inc.resize(num_cb, 0);
        self.size_part.resize(num_cb, 0);
        self.scratchbuf.resize(5 * dim, 0);
    }

    fn eval_error_cell(&self, centroid: &[i32], cells: &[usize], points: &[i32]) -> i32 {
        let dim = self.dim;
        let mut error: i32 = 0;
        for &ci in cells {
            let distance =
                distance_limited(centroid, &points[ci * dim..ci * dim + dim], dim, i32::MAX);
            if error >= i32::MAX - distance {
                return i32::MAX;
            }
            error += distance;
        }
        error
    }

    fn get_closest_codebook(&self, codebook: &[i32], index: usize) -> usize {
        let dim = self.dim;
        let mut pick = 0usize;
        let mut diff_min = i32::MAX;
        for i in 0..self.num_cb {
            if i != index {
                let diff = distance_limited(
                    &codebook[i * dim..i * dim + dim],
                    &codebook[index * dim..index * dim + dim],
                    dim,
                    diff_min,
                );
                if diff < diff_min {
                    pick = i;
                    diff_min = diff;
                }
            }
        }
        pick
    }

    fn get_high_utility_cell(&self, rand: &mut AvLfg) -> usize {
        let last = self.utility_inc[self.num_cb - 1];
        let r: u64;
        if last < i32::MAX {
            r = u64::from(rand.get()) % u64::from(last as u32) + 1;
        } else {
            let hi = u64::from(rand.get());
            r = (u64::from(rand.get()) + (hi << 32)) % (last as u64) + 1;
        }
        let mut i = 0usize;
        while i64::from(self.utility_inc[i]) < r as i64 {
            i += 1;
        }
        i
    }

    /// `simple_lbg()`: LBG for two codebooks. `centroid0/1` are updated in
    /// place; `newutility[0..2]` receive the per-cell errors and the return
    /// value is their (saturating) sum.
    fn simple_lbg(
        &self,
        centroid0: &mut [i32],
        centroid1: &mut [i32],
        newutility: &mut [i32; 3],
        points: &[i32],
        cells: &[usize],
    ) -> i32 {
        let dim = self.dim;
        let mut numpoints = [0i32; 2];
        let mut newcentroid0 = vec![0i32; dim];
        let mut newcentroid1 = vec![0i32; dim];
        newutility[0] = 0;
        newutility[1] = 0;
        for &ci in cells {
            let d0 = distance_limited(centroid0, &points[ci * dim..ci * dim + dim], dim, i32::MAX);
            let d1 = distance_limited(centroid1, &points[ci * dim..ci * dim + dim], dim, i32::MAX);
            let idx = usize::from(d0 >= d1);
            numpoints[idx] += 1;
            for i in 0..dim {
                if idx == 0 {
                    newcentroid0[i] += points[ci * dim + i];
                } else {
                    newcentroid1[i] += points[ci * dim + i];
                }
            }
        }
        vect_division(centroid0, &newcentroid0, numpoints[0]);
        vect_division(centroid1, &newcentroid1, numpoints[1]);

        for &ci in cells {
            let dist = [
                distance_limited(centroid0, &points[ci * dim..ci * dim + dim], dim, i32::MAX),
                distance_limited(centroid1, &points[ci * dim..ci * dim + dim], dim, i32::MAX),
            ];
            let idx = usize::from(dist[0] > dist[1]);
            if newutility[idx] >= i32::MAX - dist[idx] {
                newutility[idx] = i32::MAX;
            } else {
                newutility[idx] += dist[idx];
            }
        }

        if newutility[0] >= i32::MAX - newutility[1] {
            i32::MAX
        } else {
            newutility[0] + newutility[1]
        }
    }

    fn get_new_centroids(
        &self,
        huc: usize,
        newcentroid_i: &mut [i32],
        newcentroid_p: &mut [i32],
        points: &[i32],
    ) {
        let dim = self.dim;
        let mut minv = vec![i32::MAX; dim];
        let mut maxv = vec![0i32; dim];
        for &ci in &self.cells[huc] {
            for i in 0..dim {
                minv[i] = ffmin_i32(minv[i], points[ci * dim + i]);
                maxv[i] = ffmax_i32(maxv[i], points[ci * dim + i]);
            }
        }
        for i in 0..dim {
            let span = maxv[i].wrapping_sub(minv[i]);
            newcentroid_i[i] = minv[i].wrapping_add(span / 3);
            newcentroid_p[i] = minv[i].wrapping_add((2i32.wrapping_mul(span)) / 3);
        }
    }

    fn shift_codebook(&mut self, idx: [usize; 3], nc0: &[i32], nc1: &[i32], points: &[i32]) {
        let dim = self.dim;
        let c0 = std::mem::take(&mut self.cells[idx[0]]);
        self.cells[idx[2]].extend(c0);
        let moved = std::mem::take(&mut self.cells[idx[1]]);
        for ci in moved {
            let d0 = distance_limited(&points[ci * dim..ci * dim + dim], nc0, dim, i32::MAX);
            let d1 = distance_limited(&points[ci * dim..ci * dim + dim], nc1, dim, i32::MAX);
            let which = usize::from(d0 > d1);
            self.cells[idx[which]].push(ci);
        }
    }

    fn evaluate_utility_inc(&mut self) {
        let mut inc: i64 = 0;
        for i in 0..self.num_cb {
            if (self.num_cb as i64).wrapping_mul(i64::from(self.utility[i])) > self.error {
                inc = inc.wrapping_add(i64::from(self.utility[i]));
            }
            self.utility_inc[i] = if inc < i64::from(i32::MAX) {
                inc as i32
            } else {
                i32::MAX
            };
        }
    }

    /// `try_shift_candidate()`: evaluate whether shifting the partition
    /// lowers the error, and if so commit it.
    fn try_shift_candidate(&mut self, idx: [usize; 3], points: &[i32], nearest_cb: &mut [i32]) {
        let dim = self.dim;
        let mut olderror: i64 = 0;
        for j in 0..3 {
            olderror = olderror.wrapping_add(i64::from(self.utility[idx[j]]));
        }
        let mut newutility = [0i32; 3];
        let mut nc2 = vec![0i32; dim];
        let mut cont: i32 = 0;
        for k in 0..2 {
            let list = std::mem::take(&mut self.cells[idx[2 * k]]);
            for &ci in &list {
                cont += 1;
                for j in 0..dim {
                    nc2[j] = nc2[j].wrapping_add(points[ci * dim + j]);
                }
            }
            self.cells[idx[2 * k]] = list;
        }
        vect_division_same(&mut nc2, cont);

        let mut nc0 = vec![0i32; dim];
        let mut nc1 = vec![0i32; dim];
        self.get_new_centroids(idx[1], &mut nc0, &mut nc1, points);

        newutility[2] = self.eval_error_cell(&nc2, &self.cells[idx[0]], points);
        let tmp = self.eval_error_cell(&nc2, &self.cells[idx[2]], points);
        newutility[2] = if tmp >= i32::MAX - newutility[2] {
            i32::MAX
        } else {
            newutility[2] + tmp
        };

        let mut newerror: i64 = i64::from(newutility[2]);

        let tmp = self.simple_lbg(
            &mut nc0,
            &mut nc1,
            &mut newutility,
            points,
            &self.cells[idx[1]],
        );
        if i64::from(tmp) >= i64::from(i32::MAX) - newerror {
            newerror = i64::from(i32::MAX);
        } else {
            newerror += i64::from(tmp);
        }

        if olderror > newerror {
            self.shift_codebook(idx, &nc0, &nc1, points);
            self.error = self.error.wrapping_add(newerror.wrapping_sub(olderror));
            for j in 0..3 {
                self.utility[idx[j]] = newutility[j];
                let list = std::mem::take(&mut self.cells[idx[j]]);
                for &ci in &list {
                    nearest_cb[ci] = idx[j] as i32;
                }
                self.cells[idx[j]] = list;
            }
            self.evaluate_utility_inc();
        }
    }

    fn do_shiftings(
        &mut self,
        points: &[i32],
        codebook: &[i32],
        nearest_cb: &mut [i32],
        rand: &mut AvLfg,
    ) {
        self.evaluate_utility_inc();

        for i0 in 0..self.num_cb {
            if (self.num_cb as i64).wrapping_mul(i64::from(self.utility[i0])) < self.error {
                if self.utility_inc[self.num_cb - 1] == 0 {
                    return;
                }
                let i1 = self.get_high_utility_cell(rand);
                let i2 = self.get_closest_codebook(codebook, i0);
                if i1 != i0 && i1 != i2 {
                    self.try_shift_candidate([i0, i1, i2], points, nearest_cb);
                }
            }
        }
    }

    /// `do_elbg()`: the main ELBG iteration.
    fn do_elbg(
        &mut self,
        points: &[i32],
        numpoints: usize,
        codebook: &mut [i32],
        nearest_cb: &mut [i32],
        rand: &mut AvLfg,
        max_steps: i32,
    ) {
        let dim = self.dim;
        let num_cb = self.num_cb;
        let mut steps: i32 = 0;
        let mut best_idx = 0usize;
        self.error = i64::MAX;

        loop {
            let last_error = self.error;
            steps += 1;
            for u in self.utility.iter_mut() {
                *u = 0;
            }
            for c in self.cells.iter_mut() {
                c.clear();
            }

            self.error = 0;

            for i in 0..numpoints {
                let p = &points[i * dim..i * dim + dim];
                let mut best_dist = distance_limited(
                    p,
                    &codebook[best_idx * dim..best_idx * dim + dim],
                    dim,
                    i32::MAX,
                );
                for k in 0..num_cb {
                    let dist =
                        distance_limited(p, &codebook[k * dim..k * dim + dim], dim, best_dist);
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = k;
                    }
                }
                nearest_cb[i] = best_idx as i32;
                self.error = self.error.wrapping_add(i64::from(best_dist));
                let nb = nearest_cb[i] as usize;
                self.utility[nb] = if self.utility[nb] >= i32::MAX - best_dist {
                    i32::MAX
                } else {
                    self.utility[nb] + best_dist
                };
                self.cells[nb].insert(0, i);
            }

            self.do_shiftings(points, codebook, nearest_cb, rand);

            for sp in self.size_part.iter_mut() {
                *sp = 0;
            }
            for c in codebook.iter_mut() {
                *c = 0;
            }
            for i in 0..numpoints {
                let nb = nearest_cb[i] as usize;
                self.size_part[nb] += 1;
                for j in 0..dim {
                    codebook[nb * dim + j] =
                        codebook[nb * dim + j].wrapping_add(points[i * dim + j]);
                }
            }
            for i in 0..num_cb {
                vect_division_same(&mut codebook[i * dim..i * dim + dim], self.size_part[i]);
            }

            let delta = last_error.wrapping_sub(self.error) as f64;
            if !(delta > DELTA_ERR_MAX * (self.error as f64) && steps < max_steps) {
                break;
            }
        }
    }

    /// `init_elbg()`: seed the codebook, recursively sampling large point sets.
    fn init_elbg(
        &mut self,
        points: &[i32],
        temp_points: &mut [i32],
        numpoints: usize,
        max_steps: i32,
        codebook: &mut [i32],
        nearest_cb: &mut [i32],
        rand: &mut AvLfg,
    ) {
        let dim = self.dim;
        if (numpoints as i64) > 24i64.wrapping_mul(self.num_cb as i64) {
            for i in 0..numpoints / 8 {
                let k = ((i as i64).wrapping_mul(BIG_PRIME) % numpoints as i64) as usize;
                temp_points[i * dim..i * dim + dim]
                    .copy_from_slice(&points[k * dim..k * dim + dim]);
            }
            let (head, tail) = temp_points.split_at_mut(numpoints / 8 * dim);
            self.init_elbg(
                head,
                tail,
                numpoints / 8,
                2i32.wrapping_mul(max_steps),
                codebook,
                nearest_cb,
                rand,
            );
            self.do_elbg(
                head,
                numpoints / 8,
                codebook,
                nearest_cb,
                rand,
                2 * max_steps,
            );
        } else {
            for i in 0..self.num_cb {
                let k = ((i as i64).wrapping_mul(BIG_PRIME) % numpoints as i64) as usize;
                codebook[i * dim..i * dim + dim].copy_from_slice(&points[k * dim..k * dim + dim]);
            }
        }
    }

    /// `avpriv_elbg_do()`: the entry point used by the elbg video filter.
    fn elbg_do(
        &mut self,
        points: &[i32],
        dim: usize,
        numpoints: usize,
        codebook: &mut [i32],
        max_steps: i32,
        closest_cb: &mut [i32],
        rand: &mut AvLfg,
    ) -> Result<(), i32> {
        let num_cb = codebook.len() / dim;
        self.prepare(dim, num_cb);

        let mut temp_points: Vec<i32> = Vec::new();
        if (numpoints as i64) > 24i64.wrapping_mul(num_cb as i64) {
            let prod = dim.wrapping_mul(numpoints / 7);
            if prod > i32::MAX as usize {
                return Err(ERANGE);
            }
            temp_points = vec![0i32; prod];
        }

        self.init_elbg(
            points,
            &mut temp_points,
            numpoints,
            max_steps,
            codebook,
            closest_cb,
            rand,
        );
        self.do_elbg(points, numpoints, codebook, closest_cb, rand, max_steps);
        Ok(())
    }
}

// ------------------------------------------------------------ float helpers

fn ffmax_f(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// x86-64 `cvttss2si` conversion of a float to int, as produced by the C
/// casts in the oracle build: out-of-range and NaN become `INT_MIN`.
fn c_ftoi(x: f32) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

// ================================================================= despill

/// 8-bit entries of the `pix_fmts[]` list of `vf_despill.c`.
const DESPILL_FORMATS: &[&str] = &["argb", "rgba", "abgr", "bgra"];

/// `vf_despill.c` despill (8-bit packed RGBA family).
pub struct DespillFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// `co[4]`: byte offsets of R, G, B, A inside the packed pixel.
    pub co: [i32; 4],
    pub alpha: bool,
    pub type_: i32,
    pub spillmix: f32,
    pub spillexpand: f32,
    pub redscale: f32,
    pub greenscale: f32,
    pub bluescale: f32,
    pub brightness: f32,
}

impl DespillFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            co: [0; 4],
            alpha: false,
            type_: 0,
            spillmix: 0.5,
            spillexpand: 0.0,
            redscale: 0.0,
            greenscale: -1.0,
            bluescale: 0.0,
            brightness: 0.0,
        });
        walk_opts(
            args,
            &[
                "type",
                "mix",
                "expand",
                "red",
                "green",
                "blue",
                "brightness",
                "alpha",
            ],
            |key, val| {
                match key {
                    "type" => {
                        s.type_ =
                            parse_int_named(val, &[("green", 0), ("blue", 1)], 0.0, 1.0)? as i32;
                    }
                    "mix" => s.spillmix = parse_float_opt(val, 0.0, 1.0)?,
                    "expand" => s.spillexpand = parse_float_opt(val, 0.0, 1.0)?,
                    "red" => s.redscale = parse_float_opt(val, -100.0, 100.0)?,
                    "green" => s.greenscale = parse_float_opt(val, -100.0, 100.0)?,
                    "blue" => s.bluescale = parse_float_opt(val, -100.0, 100.0)?,
                    "brightness" => s.brightness = parse_float_opt(val, -10.0, 10.0)?,
                    "alpha" => s.alpha = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }
}

impl FilterInstance for DespillFilter {
    fn name(&self) -> &str {
        "despill"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_output`: `co[i] = desc->comp[i].offset`.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, DESPILL_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        for i in 0..4 {
            self.co[i] = d.comp[i].offset;
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, DESPILL_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        let mut data = tight_plane(&frame, 0, &d)?;
        let w = frame.width as usize;
        let h = frame.height as usize;
        if data.len() < w * h * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ro = self.co[0] as usize;
        let go = self.co[1] as usize;
        let bo = self.co[2] as usize;
        let ao = self.co[3] as usize;
        let factor = (1.0f32 - self.spillmix) * (1.0f32 - self.spillexpand);

        for y in 0..h {
            let row = y * w * 4;
            for x in 0..w {
                let base = row + x * 4;
                let mut red = f32::from(data[base + ro]) / 255.0f32;
                let mut green = f32::from(data[base + go]) / 255.0f32;
                let mut blue = f32::from(data[base + bo]) / 255.0f32;

                let mut spillmap = if self.type_ != 0 {
                    ffmax_f(blue - (red * self.spillmix + green * factor), 0.0f32)
                } else {
                    ffmax_f(green - (red * self.spillmix + blue * factor), 0.0f32)
                };

                red = ffmax_f(
                    red + spillmap * self.redscale + self.brightness * spillmap,
                    0.0f32,
                );
                green = ffmax_f(
                    green + spillmap * self.greenscale + self.brightness * spillmap,
                    0.0f32,
                );
                blue = ffmax_f(
                    blue + spillmap * self.bluescale + self.brightness * spillmap,
                    0.0f32,
                );

                data[base + ro] = av_clip_uint8(c_ftoi(red * 255.0f32));
                data[base + go] = av_clip_uint8(c_ftoi(green * 255.0f32));
                data[base + bo] = av_clip_uint8(c_ftoi(blue * 255.0f32));
                if self.alpha {
                    spillmap = 1.0f32 - spillmap;
                    data[base + ao] = av_clip_uint8(c_ftoi(spillmap * 255.0f32));
                }
            }
        }

        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            vec![data],
            &[(w as i32) * 4],
        ))
    }
}

// ==================================================================== elbg

/// 8-bit entries of the `pix_fmts[]` list of `vf_elbg.c` (input side).
const ELBG_FORMATS: &[&str] = &["argb", "rgba", "abgr", "bgra", "rgb24", "bgr24"];

/// Non-reproducible stand-in for `av_get_random_seed()` (upstream mixes the
/// clock, pid and other entropy sources; the exact value is never
/// reproducible). Tests always pass an explicit seed.
fn av_get_random_seed() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = now ^ (u64::from(std::process::id()) << 32);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x >> 16) as u32
}

/// `vf_elbg.c` elbg (posterize via the ELBG codebook generator).
pub struct ElbgFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub codebook_length: i32,
    pub max_steps_nb: i32,
    pub lfg_seed: i64,
    pub pal8: bool,
    pub use_alpha: bool,
    lfg: AvLfg,
    ctx: ElbgCtx,
    codeword: Vec<i32>,
    closest: Vec<i32>,
    codebook: Vec<i32>,
    w: i32,
    h: i32,
    nb_components: i32,
    rgba_map: [u8; 4],
    configured: bool,
}

impl ElbgFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            codebook_length: 256,
            max_steps_nb: 1,
            lfg_seed: -1,
            pal8: false,
            use_alpha: false,
            lfg: AvLfg {
                state: [0; 64],
                index: 0,
            },
            ctx: ElbgCtx::new(),
            codeword: Vec::new(),
            closest: Vec::new(),
            codebook: Vec::new(),
            w: 0,
            h: 0,
            nb_components: 0,
            rgba_map: [0; 4],
            configured: false,
        });
        walk_opts(
            args,
            &["codebook_length", "nb_steps", "seed", "pal8", "use_alpha"],
            |key, val| {
                match key {
                    "codebook_length" | "l" => {
                        s.codebook_length = parse_int_opt(val, 1.0, i32::MAX as f64)? as i32;
                    }
                    "nb_steps" | "n" => {
                        s.max_steps_nb = parse_int_opt(val, 1.0, i32::MAX as f64)? as i32;
                    }
                    "seed" | "s" => {
                        s.lfg_seed = parse_int_opt(val, -1.0, u32::MAX as f64)?;
                    }
                    "pal8" => s.pal8 = parse_bool_opt(val)?,
                    "use_alpha" => s.use_alpha = parse_bool_opt(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        // init(): pal8 output is limited to a 256-entry palette.
        if s.pal8 && s.codebook_length > 256 {
            return Err(EINVAL);
        }
        if s.lfg_seed == -1 {
            s.lfg_seed = i64::from(av_get_random_seed());
        }
        s.lfg = AvLfg::init(s.lfg_seed as u32);
        Ok(s)
    }
}

impl FilterInstance for ElbgFilter {
    fn name(&self) -> &str {
        "elbg"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `query_formats`: PAL8 output when `pal8=1`, else the input format.
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> {
        if self.pal8 {
            vec![AV_PIX_FMT_PAL8]
        } else {
            Vec::new()
        }
    }

    /// `config_input`: per-frame buffers plus the RGBA map.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, ELBG_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.rgba_map = fill_rgba_map(&d)?;
        self.nb_components = d.nb_components;
        self.w = link.w;
        self.h = link.h;
        if self.w <= 0 || self.h <= 0 {
            return Err(EINVAL);
        }
        let n = self.w as usize * self.h as usize;
        self.codeword = vec![0; n * 4];
        self.closest = vec![0; n];
        self.codebook = vec![0; self.codebook_length as usize * 4];
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let data = tight_plane(&frame, 0, &d)?;
        let w = self.w as usize;
        let h = self.h as usize;
        let nbc = self.nb_components.max(0) as usize;
        if nbc == 0 || data.len() < w * h * nbc {
            return Err(AVERROR_INVALIDDATA);
        }
        let r_idx = self.rgba_map[0] as usize;
        let g_idx = self.rgba_map[1] as usize;
        let b_idx = self.rgba_map[2] as usize;
        let a_idx = self.rgba_map[3] as usize;

        // build the codeword
        let mut k = 0usize;
        for i in 0..h {
            let row = i * w * nbc;
            for j in 0..w {
                let p = row + j * nbc;
                self.codeword[k] = i32::from(data[p + b_idx]);
                self.codeword[k + 1] = i32::from(data[p + g_idx]);
                self.codeword[k + 2] = i32::from(data[p + r_idx]);
                self.codeword[k + 3] = if self.use_alpha {
                    // a_idx can point past the pixel for 3-component formats;
                    // upstream reads the frame padding there.
                    i32::from(data.get(p + a_idx).copied().unwrap_or(0))
                } else {
                    0xff
                };
                k += 4;
            }
        }

        self.ctx.elbg_do(
            &self.codeword,
            4,
            w * h,
            &mut self.codebook,
            self.max_steps_nb,
            &mut self.closest,
            &mut self.lfg,
        )?;

        if self.pal8 {
            let mut out = AVFrame::new();
            out.width = frame.width;
            out.height = frame.height;
            out.format = AV_PIX_FMT_PAL8;
            out.pts = frame.pts;
            out.pkt_duration = frame.pkt_duration;
            out.time_base = frame.time_base;
            out.flags = frame.flags;

            let mut indices = vec![0u8; w * h];
            for (i, idx) in self.closest[..w * h].iter().enumerate() {
                indices[i] = *idx as u8;
            }
            // Only the first codebook_length entries are written upstream;
            // the rest of the palette plane is uninitialized (zeroed here).
            let mut pal = vec![0u8; 1024];
            for i in 0..self.codebook_length as usize {
                let al = if self.use_alpha {
                    self.codebook[i * 4 + 3]
                } else {
                    0xff
                };
                let v: u32 = ((al as u32) << 24)
                    | (((self.codebook[i * 4 + 2] as u32) & 0xff) << 16)
                    | (((self.codebook[i * 4 + 1] as u32) & 0xff) << 8)
                    | ((self.codebook[i * 4] as u32) & 0xff);
                pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
            out.linesize[0] = w as i32;
            out.linesize[1] = 1024;
            out.buf[0] = Some(AVBuffer::from_bytes(&indices));
            out.buf[1] = Some(AVBuffer::from_bytes(&pal));
            return Ok(out);
        }

        // fill the output with the codebook values
        let mut data = data;
        let len = data.len();
        let mut k = 0usize;
        for i in 0..h {
            let row = i * w * nbc;
            for j in 0..w {
                let cb_idx = 4 * self.closest[k] as usize;
                let p = row + j * nbc;
                data[p + b_idx] = self.codebook[cb_idx] as u8;
                data[p + g_idx] = self.codebook[cb_idx + 1] as u8;
                data[p + r_idx] = self.codebook[cb_idx + 2] as u8;
                let av = if self.use_alpha {
                    self.codebook[cb_idx + 3] as u8
                } else {
                    0xFF
                };
                // p[a_idx] can land in the next pixel (overwritten later) or
                // past the plane for 3-component formats; drop the latter.
                if p + a_idx < len {
                    data[p + a_idx] = av;
                }
                k += 1;
            }
        }

        let linesizes =
            av_image_fill_linesizes(frame.format, frame.width).map_err(|_| AVERROR_INVALIDDATA)?;
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            vec![data],
            &linesizes,
        ))
    }
}

// ================================================================= entropy

/// 8-bit entries of the `pixfmts[]` list of `vf_entropy.c`.
const ENTROPY_FORMATS8: &[&str] = &[
    "yuv444p", "yuv422p", "yuv420p", "yuv411p", "yuv440p", "yuvj422p", "yuvj444p", "yuvj420p",
    "yuvj411p", "yuvj440p", "gbrp", "gray",
];

/// `vf_entropy.c` entropy (metadata-only: pixels pass through untouched).
pub struct EntropyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub mode: i32,
    nb_planes: usize,
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    depth: i32,
    is_rgb: bool,
    rgba_map: [u8; 4],
    planenames: [char; 4],
    histogram: Vec<i64>,
    /// The `lavfi.entropy.*` metadata the C filter attaches to each frame,
    /// `(key, value)` in upstream order. `AVFrame` has no metadata dictionary
    /// in this port, so it is surfaced here instead.
    pub metadata: Vec<(String, String)>,
}

impl EntropyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            mode: 0,
            nb_planes: 0,
            planeheight: [0; 4],
            planewidth: [0; 4],
            depth: 0,
            is_rgb: false,
            rgba_map: [0; 4],
            planenames: ['\0'; 4],
            histogram: Vec::new(),
            metadata: Vec::new(),
        });
        walk_opts(args, &["mode"], |key, val| {
            if key == "mode" {
                s.mode = parse_int_named(val, &[("normal", 0), ("diff", 1)], 0.0, 1.0)? as i32;
            } else {
                return Err(EINVAL);
            }
            Ok(())
        })?;
        Ok(s)
    }
}

impl FilterInstance for EntropyFilter {
    fn name(&self) -> &str {
        "entropy"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_input`.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, ENTROPY_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.nb_planes = d.nb_components.max(0) as usize;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.depth = d.comp[0].depth;
        self.is_rgb = fill_rgba_map(&d).is_ok();
        if self.is_rgb {
            self.rgba_map = fill_rgba_map(&d)?;
        }
        self.planenames[0] = if self.is_rgb { 'R' } else { 'Y' };
        self.planenames[1] = if self.is_rgb { 'G' } else { 'U' };
        self.planenames[2] = if self.is_rgb { 'B' } else { 'V' };
        self.planenames[3] = 'A';
        self.histogram = vec![0; 1usize << (if self.depth > 8 { 16 } else { 8 })];
        Ok(())
    }

    /// `filter_frame`: accumulate per-plane histograms and record the
    /// entropy metadata, then pass the frame through.
    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let (planes, _) = copy_planes(&frame, &d)?;
        let hist_len = 1usize << self.depth;

        for plane in 0..self.nb_planes {
            let cidx = if self.is_rgb {
                self.rgba_map[plane] as usize
            } else {
                plane
            };
            let pw = self.planewidth[plane].max(0) as usize;
            let ph = self.planeheight[plane].max(0) as usize;
            let total = (self.planewidth[plane] * self.planeheight[plane]) as f32;
            let mut entropy: f32 = 0.0;

            for v in self.histogram[..hist_len].iter_mut() {
                *v = 0;
            }
            let src = planes.get(plane).ok_or(AVERROR_INVALIDDATA)?;
            if src.len() < pw * ph {
                return Err(AVERROR_INVALIDDATA);
            }
            for y in 0..ph {
                for x in 0..pw {
                    self.histogram[src[y * pw + x] as usize] += 1;
                }
            }

            for y in 0..hist_len {
                if self.mode == 0 {
                    if self.histogram[y] != 0 {
                        let p = (self.histogram[y] as f32) / total;
                        let pd = f64::from(p);
                        entropy = (f64::from(entropy) + -pd.log2() * pd) as f32;
                    }
                } else if y != 0 {
                    let diff = self.histogram[y].wrapping_sub(self.histogram[y - 1]);
                    if diff != 0 {
                        let p = (diff.wrapping_abs() as f32) / total;
                        let pd = f64::from(p);
                        entropy = (f64::from(entropy) + -pd.log2() * pd) as f32;
                    }
                }
            }

            let kind = if self.mode != 0 { "diff" } else { "normal" };
            let pname = self.planenames[cidx];
            self.metadata.push((
                format!("lavfi.entropy.entropy.{kind}.{pname}"),
                format!("{entropy:.6}"),
            ));
            let normalized = f64::from(entropy) / ((1i64 << self.depth) as f64).log2();
            self.metadata.push((
                format!("lavfi.entropy.normalized_entropy.{kind}.{pname}"),
                format!("{normalized:.6}"),
            ));
        }

        Ok(frame)
    }
}

// ==================================================================== epx

/// 8-bit entries of the `pix_fmts[]` list of `vf_epx.c`.
const EPX_FORMATS: &[&str] = &["rgba", "bgra", "argb", "abgr"];

/// `vf_epx.c` epx (EPX/Scale2x/Scale3x pixel-art scaler).
pub struct EpxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub n: i32,
    w: i32,
    h: i32,
}

impl EpxFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            n: 3,
            w: 0,
            h: 0,
        });
        walk_opts(args, &["n"], |key, val| {
            if key == "n" {
                s.n = parse_int_opt(val, 2.0, 3.0)? as i32;
            } else {
                return Err(EINVAL);
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `epx2_slice` for one job covering the whole frame.
    fn epx2(&self, src: &[u32], dst: &mut [u32], width: usize, height: usize, dst_ls: usize) {
        let mut src_line = [0usize, 0, usize::min(1, height - 1)];
        for y in 0..height {
            let dst_row0 = 2 * y;
            let dst_row1 = 2 * y + 1;
            for x in 0..width {
                let b = src[src_line[0] * width + x];
                let d = src[src_line[1] * width + x.saturating_sub(1)];
                let e = src[src_line[1] * width + x];
                let f = src[src_line[1] * width + usize::min(x + 1, width - 1)];
                let h = src[src_line[2] * width + x];

                let (e0, e1, e2, e3);
                if b != h && d != f {
                    e0 = if d == b { d } else { e };
                    e1 = if b == f { f } else { e };
                    e2 = if d == h { d } else { e };
                    e3 = if h == f { f } else { e };
                } else {
                    e0 = e;
                    e1 = e;
                    e2 = e;
                    e3 = e;
                }

                dst[dst_row0 * dst_ls + x * 2] = e0;
                dst[dst_row0 * dst_ls + x * 2 + 1] = e1;
                dst[dst_row1 * dst_ls + x * 2] = e2;
                dst[dst_row1 * dst_ls + x * 2 + 1] = e3;
            }

            // Literal C pointer rotation (src_line[2] keeps its value here -
            // this is deliberately NOT a swap).
            #[allow(clippy::almost_swapped)]
            {
                src_line[0] = src_line[1];
                src_line[1] = src_line[2];
                src_line[2] = src_line[1];
            }
            if y + 2 < height {
                src_line[2] += 1;
            }
        }
    }

    /// `epx3_slice` for one job covering the whole frame.
    fn epx3(&self, src: &[u32], dst: &mut [u32], width: usize, height: usize, dst_ls: usize) {
        let mut src_line = [0usize, 0, usize::min(1, height - 1)];
        for y in 0..height {
            let dst_row0 = 3 * y;
            let dst_row1 = 3 * y + 1;
            let dst_row2 = 3 * y + 2;
            for x in 0..width {
                let xm = x.saturating_sub(1);
                let xp = usize::min(x + 1, width - 1);
                let a = src[src_line[0] * width + xm];
                let b = src[src_line[0] * width + x];
                let c = src[src_line[0] * width + xp];
                let d = src[src_line[1] * width + xm];
                let e = src[src_line[1] * width + x];
                let f = src[src_line[1] * width + xp];
                let g = src[src_line[2] * width + xm];
                let h = src[src_line[2] * width + x];
                let i = src[src_line[2] * width + xp];

                let (e0, e1, e2, e3, e4, e5, e6, e7, e8);
                if b != h && d != f {
                    e0 = if d == b { d } else { e };
                    e1 = if (d == b && e != c) || (b == f && e != a) {
                        b
                    } else {
                        e
                    };
                    e2 = if b == f { f } else { e };
                    e3 = if (d == b && e != g) || (d == h && e != a) {
                        d
                    } else {
                        e
                    };
                    e4 = e;
                    e5 = if (b == f && e != i) || (h == f && e != c) {
                        f
                    } else {
                        e
                    };
                    e6 = if d == h { d } else { e };
                    e7 = if (d == h && e != i) || (h == f && e != g) {
                        h
                    } else {
                        e
                    };
                    e8 = if h == f { f } else { e };
                } else {
                    e0 = e;
                    e1 = e;
                    e2 = e;
                    e3 = e;
                    e4 = e;
                    e5 = e;
                    e6 = e;
                    e7 = e;
                    e8 = e;
                }

                dst[dst_row0 * dst_ls + x * 3] = e0;
                dst[dst_row0 * dst_ls + x * 3 + 1] = e1;
                dst[dst_row0 * dst_ls + x * 3 + 2] = e2;
                dst[dst_row1 * dst_ls + x * 3] = e3;
                dst[dst_row1 * dst_ls + x * 3 + 1] = e4;
                dst[dst_row1 * dst_ls + x * 3 + 2] = e5;
                dst[dst_row2 * dst_ls + x * 3] = e6;
                dst[dst_row2 * dst_ls + x * 3 + 1] = e7;
                dst[dst_row2 * dst_ls + x * 3 + 2] = e8;
            }

            // Same literal C pointer rotation as epx2 (not a swap).
            #[allow(clippy::almost_swapped)]
            {
                src_line[0] = src_line[1];
                src_line[1] = src_line[2];
                src_line[2] = src_line[1];
            }
            if y + 2 < height {
                src_line[2] += 1;
            }
        }
    }
}

impl FilterInstance for EpxFilter {
    fn name(&self) -> &str {
        "epx"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_output`: output size is `n` times the input size.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, EPX_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.w = link.w;
        self.h = link.h;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, EPX_FORMATS) {
            return Err(EINVAL);
        }
        let bytes = tight_plane(&frame, 0, &d)?;
        let w = self.w.max(0) as usize;
        let h = self.h.max(0) as usize;
        if w == 0 || h == 0 || bytes.len() < w * h * 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let src: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n = self.n as usize;
        let out_w = w * n;
        let out_h = h * n;
        let mut dst = vec![0u32; out_w * out_h];
        if self.n == 2 {
            self.epx2(&src, &mut dst, w, h, out_w);
        } else {
            self.epx3(&src, &mut dst, w, h, out_w);
        }
        let out_bytes: Vec<u8> = dst.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let linesizes =
            av_image_fill_linesizes(frame.format, out_w as i32).map_err(|_| AVERROR_INVALIDDATA)?;
        Ok(make_video_output(
            &frame,
            out_w as i32,
            out_h as i32,
            vec![out_bytes],
            &linesizes,
        ))
    }
}

// ============================================================ fillborders

/// 8-bit entries of the `pix_fmts[]` list of `vf_fillborders.c`.
const FILLBORDERS_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

// enum FillMode
pub const FM_SMEAR: i32 = 0;
pub const FM_MIRROR: i32 = 1;
pub const FM_FIXED: i32 = 2;
pub const FM_REFLECT: i32 = 3;
pub const FM_WRAP: i32 = 4;
pub const FM_FADE: i32 = 5;
pub const FM_MARGINS: i32 = 6;
pub const FM_NB_MODES: i32 = 7;

/// `Borders`: per-plane border sizes.
#[derive(Clone, Copy, Default)]
pub struct Borders {
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
}

/// `vf_fillborders.c` fillborders (8-bit paths).
pub struct FillbordersFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
    pub mode: i32,
    pub rgba_color: [u8; 4],
    nb_planes: usize,
    depth: i32,
    borders: [Borders; 4],
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    fill: [u8; 4],
    yuv_color: [u8; 4],
    configured: bool,
}

/// `FIX(x)` (libavutil/colorspace.h).
fn fix(x: f64) -> i32 {
    (x * 1024.0 + 0.5) as i32
}

/// `RGB_TO_Y_CCIR`.
fn rgb_to_y_ccir(r: i32, g: i32, b: i32) -> i32 {
    (fix(0.29900 * 219.0 / 255.0) * r
        + fix(0.58700 * 219.0 / 255.0) * g
        + fix(0.11400 * 219.0 / 255.0) * b
        + (512 + (16 << 10)))
        >> 10
}

/// `RGB_TO_U_CCIR`.
fn rgb_to_u_ccir(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((-fix(0.16874 * 224.0 / 255.0) * r - fix(0.33126 * 224.0 / 255.0) * g
        + fix(0.50000 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (10 + shift))
        + 128
}

/// `RGB_TO_V_CCIR`.
fn rgb_to_v_ccir(r: i32, g: i32, b: i32, shift: i32) -> i32 {
    ((fix(0.50000 * 224.0 / 255.0) * r
        - fix(0.41869 * 224.0 / 255.0) * g
        - fix(0.08131 * 224.0 / 255.0) * b
        + (512 << shift)
        - 1)
        >> (10 + shift))
        + 128
}

/// `lerp8()`: integer fade between `fill` and `src`.
fn lerp8(fill: i32, src: i32, pos: i32, size: i32) -> i32 {
    let a = fill.wrapping_mul(256).wrapping_mul(pos) / size;
    let b = src.wrapping_mul(256).wrapping_mul(size - pos) / size;
    i32::from(av_clip_uint8(a.wrapping_add(b) >> 8))
}

impl FillbordersFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            left: 0,
            right: 0,
            top: 0,
            bottom: 0,
            mode: FM_SMEAR,
            rgba_color: [0, 0, 0, 255],
            nb_planes: 0,
            depth: 0,
            borders: [Borders::default(); 4],
            planewidth: [0; 4],
            planeheight: [0; 4],
            fill: [0; 4],
            yuv_color: [0; 4],
            configured: false,
        });
        walk_opts(
            args,
            &["left", "right", "top", "bottom", "mode", "color"],
            |key, val| {
                match key {
                    "left" => s.left = parse_int_opt(val, 0.0, i32::MAX as f64)? as i32,
                    "right" => s.right = parse_int_opt(val, 0.0, i32::MAX as f64)? as i32,
                    "top" => s.top = parse_int_opt(val, 0.0, i32::MAX as f64)? as i32,
                    "bottom" => s.bottom = parse_int_opt(val, 0.0, i32::MAX as f64)? as i32,
                    "mode" => {
                        s.mode = parse_int_named(
                            val,
                            &[
                                ("smear", i64::from(FM_SMEAR)),
                                ("mirror", i64::from(FM_MIRROR)),
                                ("fixed", i64::from(FM_FIXED)),
                                ("reflect", i64::from(FM_REFLECT)),
                                ("wrap", i64::from(FM_WRAP)),
                                ("fade", i64::from(FM_FADE)),
                                ("margins", i64::from(FM_MARGINS)),
                            ],
                            0.0,
                            f64::from(FM_NB_MODES - 1),
                        )? as i32;
                    }
                    "color" => s.rgba_color = parse_color(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    // ------------------------------------------------------- 8-bit modes

    fn smear8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                if b.left > 0 {
                    let v = ptr[row + b.left as usize];
                    for x in 0..b.left as usize {
                        ptr[row + x] = v;
                    }
                }
                if b.right > 0 {
                    let start = (width - b.right) as usize;
                    let v = ptr[row + start - 1];
                    for x in start..width as usize {
                        ptr[row + x] = v;
                    }
                }
            }

            for y in 0..b.top as usize {
                let src = b.top as usize * ls;
                ptr.copy_within(src..src + ls, y * ls);
            }

            for y in (height - b.bottom) as usize..height as usize {
                let src = (height - b.bottom - 1) as usize * ls;
                ptr.copy_within(src..src + ls, y * ls);
            }
        }
    }

    fn mirror8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                for x in 0..b.left as usize {
                    ptr[row + x] = ptr[row + (b.left * 2 - 1) as usize - x];
                }
                for x in 0..b.right as usize {
                    ptr[row + (width - b.right) as usize + x] =
                        ptr[row + (width - b.right - 1) as usize - x];
                }
            }

            for y in 0..b.top as usize {
                let src = (b.top * 2 - 1 - y as i32) as usize * ls;
                ptr.copy_within(src..src + ls, y * ls);
            }

            for y in 0..b.bottom as usize {
                let dst = (height - b.bottom) as usize + y;
                let src = (height - b.bottom - 1) as usize - y;
                ptr.copy_within(src * ls..src * ls + ls, dst * ls);
            }
        }
    }

    fn fixed8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let fill = self.fill[p];
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                for x in 0..b.left as usize {
                    ptr[row + x] = fill;
                }
                for x in 0..b.right as usize {
                    ptr[row + (width - b.right) as usize + x] = fill;
                }
            }

            for y in 0..b.top as usize {
                let row = y * ls;
                for x in 0..width as usize {
                    ptr[row + x] = fill;
                }
            }

            for y in (height - b.bottom) as usize..height as usize {
                let row = y * ls;
                for x in 0..width as usize {
                    ptr[row + x] = fill;
                }
            }
        }
    }

    fn reflect8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                for x in 0..b.left as usize {
                    ptr[row + x] = ptr[row + (b.left * 2) as usize - x];
                }
                for x in 0..b.right as usize {
                    ptr[row + (width - b.right) as usize + x] =
                        ptr[row + (width - b.right - 2) as usize - x];
                }
            }

            for y in 0..b.top as usize {
                let src = (b.top * 2 - y as i32) as usize * ls;
                ptr.copy_within(src..src + ls, y * ls);
            }

            for y in 0..b.bottom as usize {
                let dst = (height - b.bottom) as usize + y;
                let src = (height - b.bottom - 2 - y as i32) as usize;
                ptr.copy_within(src * ls..src * ls + ls, dst * ls);
            }
        }
    }

    fn wrap8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                for x in 0..b.left as usize {
                    ptr[row + x] = ptr[row + (width - b.right - b.left) as usize + x];
                }
                for x in 0..b.right as usize {
                    ptr[row + (width - b.right) as usize + x] = ptr[row + b.left as usize + x];
                }
            }

            for y in 0..b.top as usize {
                let src = (height - b.bottom - b.top) as usize + y;
                ptr.copy_within(src * ls..src * ls + ls, y * ls);
            }

            for y in 0..b.bottom as usize {
                let dst = (height - b.bottom) as usize + y;
                let src = b.top as usize + y;
                ptr.copy_within(src * ls..src * ls + ls, dst * ls);
            }
        }
    }

    fn fade8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let fill = i32::from(self.fill[p]);
            let b = self.borders[p];
            let start_left = b.left;
            let start_right = width - b.right;
            let start_top = b.top;
            let start_bottom = height - b.bottom;
            let ls = width as usize;
            let ptr = &mut planes[p];

            for y in 0..start_top as usize {
                let row = y * ls;
                for x in 0..width as usize {
                    let src = i32::from(ptr[row + x]);
                    ptr[row + x] = lerp8(fill, src, start_top - y as i32, start_top) as u8;
                }
            }

            for y in start_bottom as usize..height as usize {
                let row = y * ls;
                for x in 0..width as usize {
                    let src = i32::from(ptr[row + x]);
                    ptr[row + x] = lerp8(fill, src, y as i32 - start_bottom, b.bottom) as u8;
                }
            }

            for y in 0..height as usize {
                let row = y * ls;
                for x in 0..start_left as usize {
                    let src = i32::from(ptr[row + x]);
                    ptr[row + x] = lerp8(fill, src, start_left - x as i32, start_left) as u8;
                }
                for x in 0..b.right as usize {
                    let idx = start_right as usize + x;
                    let src = i32::from(ptr[row + idx]);
                    ptr[row + idx] = lerp8(fill, src, x as i32, b.right) as u8;
                }
            }
        }
    }

    fn margins8(&self, planes: &mut [Vec<u8>]) {
        for p in 0..self.nb_planes {
            let width = self.planewidth[p];
            let height = self.planeheight[p];
            let b = self.borders[p];
            let ls = width as usize;
            let tail_width = ffmin_i32(width, 8) as usize;
            let ptr = &mut planes[p];

            for y in b.top..height - b.bottom {
                let row = y as usize * ls;
                if b.left > 0 {
                    let v = ptr[row + b.left as usize];
                    for x in 0..b.left as usize {
                        ptr[row + x] = v;
                    }
                }
                if b.right > 0 {
                    let start = (width - b.right) as usize;
                    let v = ptr[row + start - 1];
                    for x in 0..b.right as usize {
                        ptr[row + start + x] = v;
                    }
                }
            }

            for y in (0..b.top).rev() {
                let row = y as usize * ls;
                let next = (y + 1) as usize * ls;
                ptr[row] = ptr[next];
                let tail_start = width as usize - tail_width;
                ptr.copy_within(next + tail_start..next + width as usize, row + tail_start);
                for x in 1..width - 8 {
                    let x = x as usize;
                    let prev = i32::from(ptr[next + x - 1]);
                    let cur = i32::from(ptr[next + x]);
                    let nextv = i32::from(ptr[next + x + 1]);
                    ptr[row + x] = ((3 * prev + 2 * cur + 3 * nextv + 4) >> 3) as u8;
                }
            }

            for y in height - b.bottom..height {
                let row = y as usize * ls;
                let prev_row = (y - 1) as usize * ls;
                ptr[row] = ptr[prev_row];
                let tail_start = width as usize - tail_width;
                ptr.copy_within(
                    prev_row + tail_start..prev_row + width as usize,
                    row + tail_start,
                );
                for x in 1..width - 8 {
                    let x = x as usize;
                    let prev = i32::from(ptr[prev_row + x - 1]);
                    let cur = i32::from(ptr[prev_row + x]);
                    let nextv = i32::from(ptr[prev_row + x + 1]);
                    ptr[row + x] = ((3 * prev + 2 * cur + 3 * nextv + 4) >> 3) as u8;
                }
            }
        }
    }

    /// Dispatch on `mode` (`config_input`'s function-pointer switch).
    fn fillborders8(&self, planes: &mut [Vec<u8>]) -> Result<(), i32> {
        match self.mode {
            FM_SMEAR => self.smear8(planes),
            FM_MIRROR => self.mirror8(planes),
            FM_FIXED => self.fixed8(planes),
            FM_REFLECT => self.reflect8(planes),
            FM_WRAP => self.wrap8(planes),
            FM_FADE => self.fade8(planes),
            FM_MARGINS => self.margins8(planes),
            _ => return Err(EINVAL),
        }
        Ok(())
    }
}

impl FilterInstance for FillbordersFilter {
    fn name(&self) -> &str {
        "fillborders"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_input`: plane geometry, border validation, fill color.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, FILLBORDERS_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.nb_planes = d.nb_components.max(0) as usize;
        self.depth = d.comp[0].depth;

        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;

        let w = link.w;
        let h = link.h;
        if w < self.left.wrapping_add(self.right)
            || w <= self.left
            || w <= self.right
            || h < self.top.wrapping_add(self.bottom)
            || h <= self.top
            || h <= self.bottom
            || w < self.left.wrapping_mul(2)
            || w < self.right.wrapping_mul(2)
            || h < self.top.wrapping_mul(2)
            || h < self.bottom.wrapping_mul(2)
        {
            return Err(EINVAL);
        }

        // reflect does not repeat the edge pixel, so it reads 2 * border + 1
        if self.mode == FM_REFLECT
            && (w <= self.left.wrapping_mul(2)
                || w <= self.right.wrapping_mul(2)
                || h <= self.top.wrapping_mul(2)
                || h <= self.bottom.wrapping_mul(2))
        {
            return Err(EINVAL);
        }

        self.borders[0] = Borders {
            left: self.left,
            right: self.right,
            top: self.top,
            bottom: self.bottom,
        };
        self.borders[3] = self.borders[0];
        let chroma = Borders {
            left: self.left >> d.log2_chroma_w,
            right: self.right >> d.log2_chroma_w,
            top: self.top >> d.log2_chroma_h,
            bottom: self.bottom >> d.log2_chroma_h,
        };
        self.borders[1] = chroma;
        self.borders[2] = chroma;

        let (r, g, b) = (
            i32::from(self.rgba_color[0]),
            i32::from(self.rgba_color[1]),
            i32::from(self.rgba_color[2]),
        );
        self.yuv_color[0] = rgb_to_y_ccir(r, g, b) as u8;
        self.yuv_color[1] = rgb_to_u_ccir(r, g, b, 0) as u8;
        self.yuv_color[2] = rgb_to_v_ccir(r, g, b, 0) as u8;
        self.yuv_color[3] = self.rgba_color[3];

        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            let rgba_map = fill_rgba_map(&d)?;
            for i in 0..4 {
                self.fill[rgba_map[i] as usize] = self.rgba_color[i];
            }
        } else {
            self.fill = self.yuv_color;
        }
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        self.fillborders8(&mut planes)?;
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &ls,
        ))
    }
}

// ---------------------------------------------------------- stream driver

/// Exact-mirror streaming API for filters with frame delay: `push_frame`
/// per input frame, `flush` at EOF (the graph [`FilterInstance`] path cannot
/// express "no output yet").
pub trait StreamFilter: FilterInstance {
    /// Consume one input frame, returning the frames the C filter would emit
    /// from it (in order).
    fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32>;
    /// EOF: drain every buffered frame.
    fn flush(&mut self, link: &Link) -> Result<Vec<AVFrame>, i32>;
}

/// Feed a whole stream through a [`StreamFilter`] and flush at EOF.
pub fn run_stream<F: StreamFilter + ?Sized>(
    f: &mut F,
    link: &Link,
    input: Vec<AVFrame>,
) -> Result<Vec<AVFrame>, i32> {
    let mut out = Vec::new();
    for fr in input {
        out.extend(f.push_frame(link, fr)?);
    }
    out.extend(f.flush(link)?);
    Ok(out)
}

macro_rules! passthrough_stream {
    ($($t:ty),* $(,)?) => {$(
        impl StreamFilter for $t {
            fn push_frame(&mut self, link: &Link, frame: AVFrame) -> Result<Vec<AVFrame>, i32> {
                Ok(vec![self.filter_frame(link, frame)?])
            }
            fn flush(&mut self, _link: &Link) -> Result<Vec<AVFrame>, i32> {
                Ok(Vec::new())
            }
        }
    )*};
}

passthrough_stream!(
    DespillFilter,
    ElbgFilter,
    EntropyFilter,
    EpxFilter,
    FillbordersFilter
);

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
        "despill" => Ok(DespillFilter::parse(args)? as Box<dyn FilterInstance>),
        "elbg" => Ok(ElbgFilter::parse(args)? as Box<dyn FilterInstance>),
        "entropy" => Ok(EntropyFilter::parse(args)? as Box<dyn FilterInstance>),
        "epx" => Ok(EpxFilter::parse(args)? as Box<dyn FilterInstance>),
        "fillborders" => Ok(FillbordersFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "despill" => Ok(DespillFilter::parse(args)? as Box<dyn StreamFilter>),
        "elbg" => Ok(ElbgFilter::parse(args)? as Box<dyn StreamFilter>),
        "entropy" => Ok(EntropyFilter::parse(args)? as Box<dyn StreamFilter>),
        "epx" => Ok(EpxFilter::parse(args)? as Box<dyn StreamFilter>),
        "fillborders" => Ok(FillbordersFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfg_is_deterministic_per_seed() {
        let mut a = AvLfg::init(42);
        let mut b = AvLfg::init(42);
        let mut c = AvLfg::init(43);
        let sa: Vec<u32> = (0..8).map(|_| a.get()).collect();
        let sb: Vec<u32> = (0..8).map(|_| b.get()).collect();
        let sc: Vec<u32> = (0..8).map(|_| c.get()).collect();
        assert_eq!(sa, sb);
        assert_ne!(sa, sc);
    }

    #[test]
    fn fillborders_rejects_oversized_borders() {
        let mut f = FillbordersFilter::parse("left=40").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_YUV420P;
        link.w = 64;
        link.h = 48;
        // 64 < 40 * 2
        assert_eq!(f.configure(&link), Err(EINVAL));
        let mut ok = FillbordersFilter::parse("left=8:top=4").unwrap();
        assert!(ok.configure(&link).is_ok());
        // reflect needs strictly more than twice the border
        let mut refl = FillbordersFilter::parse("left=32:mode=reflect").unwrap();
        assert_eq!(refl.configure(&link), Err(EINVAL));
    }

    #[test]
    fn epx_rejects_unsupported_format() {
        let mut f = EpxFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_RGB24;
        link.w = 32;
        link.h = 24;
        assert_eq!(f.configure(&link), Err(EINVAL));
    }
}
