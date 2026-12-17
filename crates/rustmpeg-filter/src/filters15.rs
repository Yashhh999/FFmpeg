//! Filter batch 15: floodfill, gradfun, histeq, hqdn3d and hysteresis
//! (wave-64).
//!
//! Clean-room ports of `libavfilter/vf_floodfill.c`, `libavfilter/vf_histeq.c`
//! (with the `ff_fill_rgba_map` helper from `libavfilter/drawutils.c`),
//! `libavfilter/vf_hqdn3d.c` (+ `vf_hqdn3d.h`), `libavfilter/vf_hysteresis.c`
//! and `libavfilter/vf_gradfun.c` (+ `gradfun.h`) against FFmpeg
//! `release/9.1`.
//!
//! `vf_gate.c` does **not exist** in `release/9.1` (`gate` is not a video
//! filter there; only the audio `agate`/`sidechaingate` exist). Per the batch
//! rule, the next small deterministic `vf_*` filter was substituted:
//! `libavfilter/vf_gradfun.c` (two options, 8-bit-only `pix_fmts[]`, fully
//! deterministic scalar C path).
//!
//! The filters are exposed through [`create_filter`]/[`create_stream_filter`]
//! in this module (the module itself is registered in `lib.rs`; the shared
//! factory in `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `floodfill`:
//!   - `x`, `y` (int, default 0, range 0..UINT16_MAX) - seed position.
//!   - `s0`..`s3` (int, default 0, range -1..UINT16_MAX) - source colour.
//!     A negative value means "pick that component from the seed pixel";
//!     note the default is 0, not -1, exactly like the C.
//!   - `d0`..`d3` (int, default 0, range 0..UINT16_MAX) - destination colour.
//!   - Positional: `x y s0 s1 s2 s3 d0 d1 d2 d3`.
//! * `gradfun`:
//!   - `strength` (float, default 1.2, range 0.51..64).
//!   - `radius` (int, default 16, range 4..32); rounded up to an even value
//!     and clipped in `init()`: `av_clip((radius + 1) & ~1, 4, 32)`.
//!   - Positional: `strength radius`.
//! * `histeq`:
//!   - `strength` (float, default 0.2, range 0..1).
//!   - `intensity` (float, default 0.21, range 0..1).
//!   - `antibanding` (int, default `none` = 0, range 0..2, unit
//!     `antibanding`, named `none`/`weak`/`strong`).
//!   - Positional: `strength intensity antibanding`.
//! * `hqdn3d`:
//!   - `luma_spatial` (double, default 0 -> 4), `chroma_spatial` (double,
//!     default 0 -> 3 * luma_spatial / 4), `luma_tmp` (double, default 0 ->
//!     6 * luma_spatial / 4), `chroma_tmp` (double, default 0 ->
//!     luma_tmp * chroma_spatial / luma_spatial); all range 0..DBL_MAX.
//!   - Positional: `luma_spatial chroma_spatial luma_tmp chroma_tmp`.
//!   - A value of exactly 0 (including an explicit `0`) is replaced by the
//!     derived default in `init()`, exactly like the C.
//! * `hysteresis`:
//!   - `planes` (int, default 0xF, range 0..0xF) - bitmask of planes to grow.
//!   - `threshold` (int, default 0, range 0..UINT16_MAX).
//!   - Positional: `planes threshold`.
//!
//! # Pixel formats (upstream lists, 8-bit members accepted)
//!
//! * `floodfill`: `gray yuv444p yuva444p gbrp gbrap`.
//! * `gradfun`: `yuv410p yuv420p gray yuv444p yuv422p yuv411p yuv440p gbrp`.
//! * `histeq`: `argb rgba abgr bgra rgb24 bgr24`.
//! * `hqdn3d`: `yuv420p yuv422p yuv444p yuv410p yuv411p yuv440p yuvj420p
//!   yuvj422p yuvj444p yuvj440p`.
//! * `hysteresis`: `yuva444p yuv444p yuv440p yuvj444p yuvj440p yuva422p
//!   yuv422p yuva420p yuv420p yuvj422p yuvj420p yuvj411p yuv411p yuv410p
//!   gbrp gbrap gray`.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian). The 9/10/12/14/
//!   16-bit template variants of `floodfill`, `hqdn3d` and `hysteresis`
//!   appear in the upstream lists but are rejected at configure time here.
//!   `histeq` and `gradfun` are 8-bit-only upstream as well. The x86 SIMD
//!   paths (`gradfun` line functions, `hqdn3d` `denoise_row`) are not ported:
//!   the oracle runs with `-cpuflags 0`, i.e. the same scalar C reference.
//! * `hqdn3d` is also ported in `filters4` (wave-55); this batch re-ports the
//!   8-bit path under this module's own factory as requested by the task.
//!   Runtime option updates (`process_command` -> `calc_coefs`) are not
//!   exposed by this crate's filter API; coefficients are computed at
//!   configure time.
//! * `hysteresis` has two inputs (`base`, `alt`) and uses framesync upstream.
//!   The graph [`FilterInstance`] API is single-input, so the faithful entry
//!   point is [`HysteresisFilter::filter_pair`] (pairs frames by index, as
//!   the framesync test does); `filter_frame` is a documented convenience
//!   that pairs the current frame (`base`) with the previous one (`alt`) and
//!   passes the first frame through, like the `blend` port. Both inputs must
//!   have the same size and pixel format.
//! * `floodfill` is a queue-based flood fill with a `w*h*4`-entry stack.
//!   Upstream may read/write past the active plane only through padding-free
//!   direct indexing; the port keeps tight planes and bounds every access to
//!   the active area (all accepted formats are 4:4:4 or gray, so every plane
//!   is full size).
//! * `histeq` for the 3-byte formats (`rgb24`/`bgr24`) writes the luminance at
//!   `x + rgba_map[A]`, i.e. one byte past the pixel. The port allocates the
//!   same extra slot so the write/read pair stays self-consistent (the value
//!   read back is always the pixel's own luminance, as in the C), and drops
//!   the slot from the output.
//! * `hqdn3d`'s `denoise_temporal` path (used when `spatial[0] == 0`, i.e.
//!   `luma_spatial == 0`) is unreachable through the AVOptions because
//!   `init()` replaces 0 with 4. It is ported anyway for literalness.
//! * None of these five filters attaches frame metadata in the C, so no
//!   metadata side channel is modelled (`AVFrame` has no metadata dictionary
//!   in this port anyway).
//! * Integer overflow follows the C: wrapping where the C would wrap
//!   (`wrapping_*`), float math keeps the C expression order (`f32` for
//!   `gradfun`/`histeq` options, `f64` for `hqdn3d` coefficients).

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
    clippy::manual_div_ceil
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, PixDesc, av_clip, av_clip_uint8, av_image_fill_linesizes,
    av_pix_fmt_desc_get,
};

const EINVAL: i32 = -22;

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

/// `AV_OPT_TYPE_DOUBLE` value parsing.
fn parse_double_opt(s: &str, min: f64, max: f64) -> Result<f64, i32> {
    let v = parse_f64(s)?;
    if v < min || v > max {
        return Err(EINVAL);
    }
    Ok(v)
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
    if a > b { b } else { a }
}

// =============================================================== floodfill

/// 8-bit entries of the `pixel_fmts[]` list of `vf_floodfill.c`.
const FLOODFILL_FORMATS8: &[&str] = &["gray", "yuv444p", "yuva444p", "gbrp", "gbrap"];

/// `Points` (vf_floodfill.c): a queued pixel coordinate.
#[derive(Clone, Copy, Default)]
pub struct FloodPoint {
    pub x: u16,
    pub y: u16,
}

/// `vf_floodfill.c` floodfill (8-bit paths).
pub struct FloodfillFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub x: i32,
    pub y: i32,
    /// `s[4]`: source colour options.
    pub s: [i32; 4],
    /// `S[4]`: the source colour picked for the seed pixel.
    pub big_s: [i32; 4],
    /// `d[4]`: destination colour.
    pub d: [i32; 4],
    pub nb_planes: usize,
}

fn flood_is_inside(x: i32, y: i32, w: i32, h: i32) -> bool {
    x >= 0 && x < w && y >= 0 && y < h
}

/// Index of (x, y) inside a tight plane of width `w`.
#[inline]
fn flood_idx(x: i32, y: i32, w: i32) -> usize {
    y as usize * w as usize + x as usize
}

impl FloodfillFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            x: 0,
            y: 0,
            s: [0; 4],
            big_s: [0; 4],
            d: [0; 4],
            nb_planes: 0,
        });
        walk_opts(
            args,
            &["x", "y", "s0", "s1", "s2", "s3", "d0", "d1", "d2", "d3"],
            |key, val| {
                match key {
                    "x" => s.x = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    "y" => s.y = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    "s0" => s.s[0] = parse_int_opt(val, -1.0, f64::from(u16::MAX))? as i32,
                    "s1" => s.s[1] = parse_int_opt(val, -1.0, f64::from(u16::MAX))? as i32,
                    "s2" => s.s[2] = parse_int_opt(val, -1.0, f64::from(u16::MAX))? as i32,
                    "s3" => s.s[3] = parse_int_opt(val, -1.0, f64::from(u16::MAX))? as i32,
                    "d0" => s.d[0] = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    "d1" => s.d[1] = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    "d2" => s.d[2] = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    "d3" => s.d[3] = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `pick_pixel{1,3,4}`: only components still negative are read.
    fn pick_pixel(&self, planes: &[Vec<u8>], w: i32, x: i32, y: i32, s: &mut [i32; 4]) {
        for i in 0..self.nb_planes {
            if s[i] < 0 {
                s[i] = i32::from(planes[i][flood_idx(x, y, w)]);
            }
        }
    }

    /// `is_same{1,3,4}`: compare the planes the format has.
    fn is_same(&self, planes: &[Vec<u8>], w: i32, x: i32, y: i32, s: &[i32; 4]) -> bool {
        for i in 0..self.nb_planes {
            let c = u32::from(planes[i][flood_idx(x, y, w)]);
            if s[i] as u32 != c {
                return false;
            }
        }
        true
    }

    /// `set_pixel{1,3,4}`: the C stores `unsigned` into `uint8_t`.
    fn set_pixel(&self, planes: &mut [Vec<u8>], w: i32, x: i32, y: i32) {
        for i in 0..self.nb_planes {
            planes[i][flood_idx(x, y, w)] = self.d[i] as u8;
        }
    }
}

impl FilterInstance for FloodfillFilter {
    fn name(&self) -> &str {
        "floodfill"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_input`: number of planes (function-pointer selection).
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, FLOODFILL_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        self.nb_planes = plane_count(&d);
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, FLOODFILL_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        let w = frame.width;
        let h = frame.height;
        if w > i32::from(u16::MAX) + 1 || h > i32::from(u16::MAX) + 1 {
            return Err(EINVAL);
        }
        // `config_input` has normally run already; recomputing is harmless
        // and keeps a direct filter_frame call from seeing 0 planes.
        self.nb_planes = plane_count(&d);
        let nb = self.nb_planes;
        let (mut planes, _) = copy_planes(&frame, &d)?;

        let mut s = self.s;
        if flood_is_inside(self.x, self.y, w, h) {
            self.pick_pixel(&planes, w, self.x, self.y, &mut s);
            self.big_s = s;
            if (0..nb).all(|i| self.big_s[i] == self.d[i]) {
                return Ok(frame);
            }

            let mut points: Vec<FloodPoint> =
                Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
            if self.is_same(&planes, w, self.x, self.y, &s) {
                points.push(FloodPoint {
                    x: self.x as u16,
                    y: self.y as u16,
                });
            }

            while let Some(pt) = points.pop() {
                let (x, y) = (i32::from(pt.x), i32::from(pt.y));
                if self.is_same(&planes, w, x, y, &s) {
                    self.set_pixel(&mut planes, w, x, y);
                    for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                        if flood_is_inside(nx, ny, w, h) {
                            points.push(FloodPoint {
                                x: nx as u16,
                                y: ny as u16,
                            });
                        }
                    }
                }
            }
        }

        let linesizes =
            av_image_fill_linesizes(frame.format, w).map_err(|_| AVERROR_INVALIDDATA)?;
        Ok(make_video_output(&frame, w, h, planes, &linesizes))
    }
}

// ================================================================== gradfun

/// Dither matrix (`dither[8][8]`, vf_gradfun.c).
const GRADFUN_DITHER: [[u16; 8]; 8] = [
    [0x00, 0x60, 0x18, 0x78, 0x06, 0x66, 0x1E, 0x7E],
    [0x40, 0x20, 0x58, 0x38, 0x46, 0x26, 0x5E, 0x3E],
    [0x10, 0x70, 0x08, 0x68, 0x16, 0x76, 0x0E, 0x6E],
    [0x50, 0x30, 0x48, 0x28, 0x56, 0x36, 0x4E, 0x2E],
    [0x04, 0x64, 0x1C, 0x7C, 0x02, 0x62, 0x1A, 0x7A],
    [0x44, 0x24, 0x5C, 0x3C, 0x42, 0x22, 0x5A, 0x3A],
    [0x14, 0x74, 0x0C, 0x6C, 0x12, 0x72, 0x0A, 0x6A],
    [0x54, 0x34, 0x4C, 0x2C, 0x52, 0x32, 0x4A, 0x2A],
];

/// 8-bit entries of the `pix_fmts[]` list of `vf_gradfun.c`.
const GRADFUN_FORMATS8: &[&str] = &[
    "yuv410p", "yuv420p", "gray", "yuv444p", "yuv422p", "yuv411p", "yuv440p", "gbrp",
];

/// `vf_gradfun.c` gradfun (debanding; scalar C line functions).
pub struct GradfunFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub strength: f32,
    pub radius: i32,
    /// `thresh`: `(1 << 15) / strength` truncated to int.
    pub thresh: i32,
    chroma_w: i32,
    chroma_h: i32,
    chroma_r: i32,
    /// `ctx->buf`: `dc` lives at offset 16, blur rows at `bstride + 32`.
    buf: Vec<u16>,
}

impl GradfunFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            strength: 1.2,
            radius: 16,
            thresh: 0,
            chroma_w: 0,
            chroma_h: 0,
            chroma_r: 0,
            buf: Vec::new(),
        });
        walk_opts(args, &["strength", "radius"], |key, val| {
            match key {
                "strength" => s.strength = parse_float_opt(val, 0.51, 64.0)?,
                "radius" => s.radius = parse_int_opt(val, 4.0, 32.0)? as i32,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init()
        s.thresh = (32768.0f32 / s.strength) as i32;
        s.radius = av_clip((s.radius + 1) & !1, 4, 32);
        Ok(s)
    }

    /// `ff_gradfun_blur_line_c` over the persistent buffer. `dc_off`,
    /// `buf0_off` and `buf1_off` are absolute indices into `self.buf`; the
    /// C pointers may alias (`buf1` of the first rows points into `dc`), so
    /// everything goes through one buffer exactly like the C.
    fn blur_line(
        &mut self,
        dc_off: i64,
        buf0_off: i64,
        buf1_off: i64,
        src: &[u8],
        src_linesize: usize,
        width: usize,
    ) {
        for x in 0..width {
            let v = i32::from(self.buf[(buf1_off as usize) + x])
                + i32::from(src[2 * x])
                + i32::from(src[2 * x + 1])
                + i32::from(src[2 * x + src_linesize])
                + i32::from(src[2 * x + 1 + src_linesize]);
            let old = i32::from(self.buf[(buf0_off as usize) + x]);
            self.buf[(buf0_off as usize) + x] = v as u16;
            self.buf[(dc_off as usize) + x] = (v - old) as u16;
        }
    }

    /// `ff_gradfun_filter_line_c` (in place: upstream may run with
    /// `src == dst`, and the per-pixel read happens before the write).
    fn filter_line(
        &self,
        plane: &mut [u8],
        row_off: usize,
        dc_base: i64,
        width: usize,
        thresh: i32,
        dither: &[u16; 8],
    ) {
        for x in 0..width {
            let pix = i32::from(plane[row_off + x]) << 7;
            let delta = i32::from(self.buf[(dc_base + (x >> 1) as i64) as usize]) - pix;
            let mut m = (delta.abs().wrapping_mul(thresh)) >> 16;
            m = 0.max(127 - m);
            m = m.wrapping_mul(m).wrapping_mul(delta) >> 14;
            let val = pix + m + i32::from(dither[x & 7]);
            plane[row_off + x] = av_clip_uint8(val >> 7);
        }
    }

    /// `filter()` for one plane, in place.
    fn filter_plane(&mut self, plane: &mut [u8], width: i32, height: i32, r: i32) {
        let w = width as usize;
        let h = height as usize;
        let r = r as usize;
        let bstride = (((width + 15) & !15) / 2) as usize;
        let dc_factor: u32 = (1u32 << 21) / (r * r) as u32;
        let dc_off: i64 = 16;
        let buf_off: i64 = (bstride + 32) as i64;

        // memset(dc, 0, (bstride + 16) * sizeof(*buf));
        for v in self.buf[16..16 + bstride + 16].iter_mut() {
            *v = 0;
        }

        let mut y = r;
        for yy in 0..r {
            self.blur_line(
                dc_off,
                buf_off + (yy * bstride) as i64,
                buf_off + (yy as i64 - 1) * bstride as i64,
                &plane[2 * yy * w..],
                w,
                w / 2,
            );
        }
        loop {
            if y + 1 + r < h {
                let mod_ = ((y + r) / 2) % r;
                let buf0 = buf_off + (mod_ * bstride) as i64;
                let buf1 =
                    buf_off + (if mod_ > 0 { mod_ - 1 } else { r - 1 }) as i64 * bstride as i64;
                self.blur_line(dc_off, buf0, buf1, &plane[(y + r) * w..], w, w / 2);
                let mut v: i32 = 0;
                for x in 0..r {
                    v += i32::from(self.buf[(dc_off as usize) + x]);
                }
                for x in r..w / 2 {
                    v += i32::from(self.buf[(dc_off as usize) + x])
                        - i32::from(self.buf[(dc_off as usize) + x - r]);
                    self.buf[(dc_off as usize) + x - r] =
                        ((v as u32).wrapping_mul(dc_factor) >> 16) as u16;
                }
                for x in w / 2..(w + r + 1) / 2 {
                    self.buf[(dc_off as usize) + x - r] =
                        ((v as u32).wrapping_mul(dc_factor) >> 16) as u16;
                }
                for x in -(r as i64 / 2)..0 {
                    let val = self.buf[dc_off as usize];
                    self.buf[(dc_off + x) as usize] = val;
                }
            }
            if y == r {
                for yy in 0..r {
                    self.filter_line(
                        plane,
                        yy * w,
                        dc_off - (r / 2) as i64,
                        w,
                        self.thresh,
                        &GRADFUN_DITHER[yy & 7],
                    );
                }
            }
            self.filter_line(
                plane,
                y * w,
                dc_off - (r / 2) as i64,
                w,
                self.thresh,
                &GRADFUN_DITHER[y & 7],
            );
            y += 1;
            if y >= h {
                break;
            }
            self.filter_line(
                plane,
                y * w,
                dc_off - (r / 2) as i64,
                w,
                self.thresh,
                &GRADFUN_DITHER[y & 7],
            );
            y += 1;
            if y >= h {
                break;
            }
        }
    }
}

impl FilterInstance for GradfunFilter {
    fn name(&self) -> &str {
        "gradfun"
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
        if !named_in(&d, GRADFUN_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        let size = ((link.w + 15) & !15) * (self.radius + 1) / 2 + 32;
        self.buf = vec![0u16; size.max(0) as usize];
        self.chroma_w = ceil_rshift(link.w, d.log2_chroma_w);
        self.chroma_h = ceil_rshift(link.h, d.log2_chroma_h);
        self.chroma_r = av_clip(
            ((((self.radius >> d.log2_chroma_w) + (self.radius >> d.log2_chroma_h)) / 2) + 1) & !1,
            4,
            32,
        );
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, GRADFUN_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if self.buf.is_empty() {
            let mut link = Link::new(MEDIA_VIDEO);
            link.format = frame.format;
            link.w = frame.width;
            link.h = frame.height;
            self.configure(&link)?;
        }
        let (mut planes, ls) = copy_planes(&frame, &d)?;
        for p in 0..plane_count(&d) {
            let (w, h) = plane_dims(&d, frame.width, frame.height, p);
            if w == 0 || h == 0 {
                continue;
            }
            let r = if p > 0 { self.chroma_r } else { self.radius };
            if ffmin_i32(w as i32, h as i32) > 2 * r {
                self.filter_plane(&mut planes[p], w as i32, h as i32, r);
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

// =================================================================== histeq

/// 8-bit entries of the `pix_fmts[]` list of `vf_histeq.c`.
const HISTEQ_FORMATS: &[&str] = &["argb", "rgba", "abgr", "bgra", "rgb24", "bgr24"];

const HISTEQ_ANTIBANDING_NONE: i32 = 0;
const HISTEQ_ANTIBANDING_WEAK: i32 = 1;
const HISTEQ_ANTIBANDING_STRONG: i32 = 2;

const LCG_A: u32 = 4096;
const LCG_C: u32 = 150_889;
const LCG_M: u32 = 714_025;
const LCG_SEED: u32 = 739_187;

fn lcg(x: u32) -> u32 {
    (x.wrapping_mul(LCG_A).wrapping_add(LCG_C)) % LCG_M
}

/// `vf_histeq.c` histeq (global histogram equalisation).
pub struct HisteqFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub strength: f32,
    pub intensity: f32,
    pub antibanding: i32,
    pub in_histogram: [i32; 256],
    pub out_histogram: [i32; 256],
    pub lut: [i32; 256],
    pub rgba_map: [u8; 4],
    pub bpp: usize,
}

impl HisteqFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            strength: 0.2,
            intensity: 0.21,
            antibanding: HISTEQ_ANTIBANDING_NONE,
            in_histogram: [0; 256],
            out_histogram: [0; 256],
            lut: [0; 256],
            rgba_map: [0; 4],
            bpp: 0,
        });
        walk_opts(
            args,
            &["strength", "intensity", "antibanding"],
            |key, val| {
                match key {
                    "strength" => s.strength = parse_float_opt(val, 0.0, 1.0)?,
                    "intensity" => s.intensity = parse_float_opt(val, 0.0, 1.0)?,
                    "antibanding" => {
                        s.antibanding = parse_int_named(
                            val,
                            &[
                                ("none", i64::from(HISTEQ_ANTIBANDING_NONE)),
                                ("weak", i64::from(HISTEQ_ANTIBANDING_WEAK)),
                                ("strong", i64::from(HISTEQ_ANTIBANDING_STRONG)),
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
        Ok(s)
    }
}

impl FilterInstance for HisteqFilter {
    fn name(&self) -> &str {
        "histeq"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    /// `config_input`: bytes per pixel and component positions.
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, HISTEQ_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        // av_get_bits_per_pixel(desc) / 8 for these packed formats.
        self.bpp = ((d.comp[0].depth as usize + 7) / 8) * d.nb_components.max(0) as usize;
        self.rgba_map = fill_rgba_map(&d)?;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, HISTEQ_FORMATS) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if self.bpp == 0 {
            let mut link = Link::new(MEDIA_VIDEO);
            link.format = frame.format;
            link.w = frame.width;
            link.h = frame.height;
            self.configure(&link)?;
        }
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bpp = self.bpp;
        let ls = w * bpp;
        let map = self.rgba_map;
        let src = tight_plane(&frame, 0, &d)?;
        if src.len() < ls * h {
            return Err(AVERROR_INVALIDDATA);
        }
        // One extra pixel of slack: the C writes the luminance one byte past
        // the last pixel for 3-byte formats and reads it back later.
        let mut dst = vec![0u8; ls * h + 4];

        let strength = (self.strength * 1000.0f32) as i32;
        let intensity = (self.intensity * 1000.0f32) as i32;

        // Calculate and store the luminance and the global histogram.
        self.in_histogram = [0; 256];
        for y in 0..h {
            let row = y * ls;
            let mut x = 0usize;
            while x < ls {
                let r = i32::from(src[row + x + map[0] as usize]);
                let g = i32::from(src[row + x + map[1] as usize]);
                let b = i32::from(src[row + x + map[2] as usize]);
                let luma = (55 * r + 182 * g + 19 * b) >> 8;
                dst[row + x + map[3] as usize] = luma as u8;
                self.in_histogram[luma as usize] += 1;
                x += bpp;
            }
        }

        // Calculate the lookup table.
        self.lut[0] = self.in_histogram[0];
        for x in 1..256 {
            self.lut[x] = self.lut[x - 1].wrapping_add(self.in_histogram[x]);
        }
        // Normalize.
        let total = (h * w) as i32;
        for x in 0..256 {
            self.lut[x] = self.lut[x].wrapping_mul(intensity) / total;
        }
        // Adjust the LUT based on the selected strength: an alpha mix of the
        // calculated LUT and a linear LUT with gain 1.
        for x in 0..256 {
            self.lut[x] = (strength.wrapping_mul(self.lut[x])) / 255
                + ((255 - strength).wrapping_mul(x as i32)) / 255;
        }

        // Output the equalized frame.
        self.out_histogram = [0; 256];
        let mut jran = LCG_SEED;
        for y in 0..h {
            let row = y * ls;
            let mut x = 0usize;
            while x < ls {
                let idx = row + x;
                let luma = i32::from(dst[idx + map[3] as usize]);
                if luma == 0 {
                    for i in 0..bpp {
                        dst[idx + i] = 0;
                    }
                    self.out_histogram[0] += 1;
                } else {
                    let mut lut = self.lut[luma as usize];
                    if self.antibanding != HISTEQ_ANTIBANDING_NONE {
                        let lutlo = if luma > 0 {
                            if self.antibanding == HISTEQ_ANTIBANDING_WEAK {
                                (self.lut[luma as usize] + self.lut[luma as usize - 1]) / 2
                            } else {
                                self.lut[luma as usize - 1]
                            }
                        } else {
                            lut
                        };
                        let luthi = if luma < 255 {
                            if self.antibanding == HISTEQ_ANTIBANDING_WEAK {
                                (self.lut[luma as usize] + self.lut[luma as usize + 1]) / 2
                            } else {
                                self.lut[luma as usize + 1]
                            }
                        } else {
                            lut
                        };
                        if lutlo != luthi {
                            jran = lcg(jran);
                            // C: int * unsigned -> unsigned, wrapping; the sum
                            // with lutlo is unsigned too and wraps into `lut`.
                            let q = ((luthi - lutlo + 1) as u32).wrapping_mul(jran) / LCG_M;
                            lut = (lutlo as u32).wrapping_add(q) as i32;
                        }
                    }

                    // r/g/b are `unsigned int` in the C and `lut` can be
                    // negative (strength > 255), so the products below must
                    // wrap as unsigned, not as signed ints.
                    let mut r = u32::from(src[idx + map[0] as usize]);
                    let mut g = u32::from(src[idx + map[1] as usize]);
                    let mut b = u32::from(src[idx + map[2] as usize]);
                    let m = r.max(g).max(b) as i32;
                    if (m * lut) / luma > 255 {
                        r = (r * 255) / m as u32;
                        g = (g * 255) / m as u32;
                        b = (b * 255) / m as u32;
                    } else {
                        r = r.wrapping_mul(lut as u32) / luma as u32;
                        g = g.wrapping_mul(lut as u32) / luma as u32;
                        b = b.wrapping_mul(lut as u32) / luma as u32;
                    }
                    dst[idx + map[0] as usize] = r as u8;
                    dst[idx + map[1] as usize] = g as u8;
                    dst[idx + map[2] as usize] = b as u8;
                    let oluma = av_clip_uint8(
                        (55u32
                            .wrapping_mul(r)
                            .wrapping_add(182u32.wrapping_mul(g))
                            .wrapping_add(19u32.wrapping_mul(b))
                            >> 8) as i32,
                    );
                    self.out_histogram[oluma as usize] += 1;
                }
                x += bpp;
            }
        }

        dst.truncate(ls * h);
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            vec![dst],
            &[ls as i32],
        ))
    }
}

// ================================================================== hqdn3d

// Header indices (vf_hqdn3d.h).
const LUMA_SPATIAL: usize = 0;
const LUMA_TMP: usize = 1;
const CHROMA_SPATIAL: usize = 2;
const CHROMA_TMP: usize = 3;

const PARAM1_DEFAULT: f64 = 4.0;
const PARAM2_DEFAULT: f64 = 3.0;
const PARAM3_DEFAULT: f64 = 6.0;

/// `LUT_BITS` for the 8-bit port (depth == 8 -> 4).
const LUT_BITS: i32 = 4;

/// 8-bit entries of the `pix_fmts[]` list of `vf_hqdn3d.c`.
const HQDN3D_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuv410p", "yuv411p", "yuv440p", "yuvj420p", "yuvj422p",
    "yuvj444p", "yuvj440p",
];

/// `LOAD(x)` for depth 8: `(src[x] << 8) + 127`.
#[inline]
fn hq_load(src: &[u8], x: usize) -> i32 {
    (i32::from(src[x]) << 8) + (((1 << 8) - 1) >> 1)
}

/// `STORE(x, val)` for depth 8.
#[inline]
fn hq_store(dst: &mut [u8], x: usize, val: u32) {
    dst[x] = (val >> 8) as u8;
}

/// `lowpass()`.
#[inline]
fn hq_lowpass(prev: i32, cur: i32, coef: &[i16], off: usize) -> u32 {
    let d = (prev - cur) >> (8 - LUT_BITS);
    let idx = off as i64 + i64::from(d);
    let c = i32::from(coef[idx as usize]);
    (cur + c) as u32
}

fn hq_denoise_temporal(
    src: &[u8],
    sstride: usize,
    dst: &mut [u8],
    dstride: usize,
    frame_ant: &mut [u16],
    w: usize,
    h: usize,
    temporal: &[i16],
) {
    let off = 256usize << LUT_BITS;
    for y in 0..h {
        let srow = &src[y * sstride..];
        for x in 0..w {
            let tmp = hq_lowpass(
                i32::from(frame_ant[y * w + x]),
                hq_load(srow, x),
                temporal,
                off,
            );
            frame_ant[y * w + x] = tmp as u16;
            hq_store(dst, y * dstride + x, tmp);
        }
    }
}

fn hq_denoise_spatial(
    src: &[u8],
    sstride: usize,
    dst: &mut [u8],
    dstride: usize,
    line_ant: &mut [u16],
    frame_ant: &mut [u16],
    w: usize,
    h: usize,
    spatial: &[i16],
    temporal: &[i16],
) {
    if w == 0 || h == 0 {
        return;
    }
    let off = 256usize << LUT_BITS;
    let mut pixel_ant = hq_load(src, 0);
    for x in 0..w {
        let lp = hq_lowpass(pixel_ant, hq_load(src, x), spatial, off);
        pixel_ant = lp as i32;
        line_ant[x] = lp as u16;
        let tmp = hq_lowpass(i32::from(frame_ant[x]), lp as i32, temporal, off);
        frame_ant[x] = tmp as u16;
        hq_store(dst, x, tmp);
    }
    for y in 1..h {
        let srow = &src[y * sstride..];
        let drow = &mut dst[y * dstride..];
        let frow = &mut frame_ant[y * w..(y + 1) * w];
        let mut pixel_ant = hq_load(srow, 0);
        for x in 0..w - 1 {
            let lp = hq_lowpass(i32::from(line_ant[x]), pixel_ant, spatial, off);
            line_ant[x] = lp as u16;
            pixel_ant = hq_lowpass(pixel_ant, hq_load(srow, x + 1), spatial, off) as i32;
            let tmp = hq_lowpass(i32::from(frow[x]), lp as i32, temporal, off);
            frow[x] = tmp as u16;
            hq_store(drow, x, tmp);
        }
        let x = w - 1;
        let lp = hq_lowpass(i32::from(line_ant[x]), pixel_ant, spatial, off);
        line_ant[x] = lp as u16;
        let tmp = hq_lowpass(i32::from(frow[x]), lp as i32, temporal, off);
        frow[x] = tmp as u16;
        hq_store(drow, x, tmp);
    }
}

/// `precalc_coefs()` for the 8-bit depth (`LUT_BITS = 4`).
fn hq_precalc_coefs(dist25: f64) -> Vec<i16> {
    let n = 512usize << LUT_BITS;
    let off = 256i64 << LUT_BITS;
    let mut ct = vec![0i16; n];
    let gamma = (0.25f64).ln() / (1.0 - dist25.min(252.0) / 255.0 - 0.00001).ln();
    for i in -off..off {
        let f = (i as f64 * f64::from(1i32 << (9 - LUT_BITS))
            + f64::from((1i32 << (8 - LUT_BITS)) - 1))
            / 512.0;
        let simil = (1.0 - f.abs() / 255.0).max(0.0);
        let c = simil.powf(gamma) * 256.0 * f;
        ct[(off + i) as usize] = c.round_ties_even() as i16;
    }
    ct[0] = i16::from(dist25 != 0.0);
    ct
}

/// `vf_hqdn3d.c` hqdn3d (8-bit YUV path).
pub struct Hqdn3dFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub luma_spatial: f64,
    pub chroma_spatial: f64,
    pub luma_tmp: f64,
    pub chroma_tmp: f64,
    /// `strength[4]` in header order.
    pub strength: [f64; 4],
    coefs: [Vec<i16>; 4],
    line: [Vec<u16>; 3],
    frame_prev: [Option<Vec<u16>>; 3],
    hsub: i32,
    vsub: i32,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl Hqdn3dFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma_spatial: 0.0,
            chroma_spatial: 0.0,
            luma_tmp: 0.0,
            chroma_tmp: 0.0,
            strength: [0.0; 4],
            coefs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            line: [Vec::new(), Vec::new(), Vec::new()],
            frame_prev: [None, None, None],
            hsub: 0,
            vsub: 0,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        });
        walk_opts(
            args,
            &["luma_spatial", "chroma_spatial", "luma_tmp", "chroma_tmp"],
            |key, val| {
                let v = parse_double_opt(val, 0.0, f64::MAX)?;
                match key {
                    "luma_spatial" => s.luma_spatial = v,
                    "chroma_spatial" => s.chroma_spatial = v,
                    "luma_tmp" => s.luma_tmp = v,
                    "chroma_tmp" => s.chroma_tmp = v,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `init()`: fill zero strengths with the derived defaults.
    fn init_strengths(&mut self) {
        if self.luma_spatial == 0.0 {
            self.luma_spatial = PARAM1_DEFAULT;
        }
        if self.chroma_spatial == 0.0 {
            self.chroma_spatial = PARAM2_DEFAULT * self.luma_spatial / PARAM1_DEFAULT;
        }
        if self.luma_tmp == 0.0 {
            self.luma_tmp = PARAM3_DEFAULT * self.luma_spatial / PARAM1_DEFAULT;
        }
        if self.chroma_tmp == 0.0 {
            self.chroma_tmp = self.luma_tmp * self.chroma_spatial / self.luma_spatial;
        }
        self.strength[LUMA_SPATIAL] = self.luma_spatial;
        self.strength[LUMA_TMP] = self.luma_tmp;
        self.strength[CHROMA_SPATIAL] = self.chroma_spatial;
        self.strength[CHROMA_TMP] = self.chroma_tmp;
    }

    /// `config_input`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, HQDN3D_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.format = format;
        self.width = w;
        self.height = h;
        for i in 0..4 {
            self.coefs[i] = hq_precalc_coefs(self.strength[i]);
        }
        for l in self.line.iter_mut() {
            *l = vec![0u16; w as usize];
        }
        self.frame_prev = [None, None, None];
        self.configured = true;
        Ok(())
    }

    /// `denoise_depth()` for one plane (8-bit).
    fn denoise_plane(
        &mut self,
        p: usize,
        src: &[u8],
        sstride: usize,
        dst: &mut [u8],
        dstride: usize,
        w: usize,
        h: usize,
    ) {
        if w == 0 || h == 0 {
            return;
        }
        if self.frame_prev[p].is_none() {
            let mut fa = vec![0u16; w * h];
            for y in 0..h {
                for x in 0..w {
                    fa[y * w + x] = hq_load(&src[y * sstride..], x) as u16;
                }
            }
            self.frame_prev[p] = Some(fa);
        }
        let line_ant = &mut self.line[p];
        let frame_ant = self.frame_prev[p].as_mut().unwrap();
        let spatial_idx = if p > 0 { CHROMA_SPATIAL } else { LUMA_SPATIAL };
        let temporal_idx = if p > 0 { CHROMA_TMP } else { LUMA_TMP };
        let spatial = &self.coefs[spatial_idx];
        let temporal = &self.coefs[temporal_idx];

        if spatial[0] != 0 {
            hq_denoise_spatial(
                src, sstride, dst, dstride, line_ant, frame_ant, w, h, spatial, temporal,
            );
        } else {
            hq_denoise_temporal(src, sstride, dst, dstride, frame_ant, w, h, temporal);
        }
    }
}

impl FilterInstance for Hqdn3dFilter {
    fn name(&self) -> &str {
        "hqdn3d"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.init_strengths();
        self.setup(link.format, link.w, link.h)
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, HQDN3D_FORMATS8) {
            return Err(EINVAL);
        }
        if !self.configured
            || self.format != frame.format
            || self.width != frame.width
            || self.height != frame.height
        {
            self.init_strengths();
            self.setup(frame.format, frame.width, frame.height)?;
        }
        let hsub = self.hsub;
        let vsub = self.vsub;
        let mut planes = Vec::with_capacity(3);
        let mut linesizes = Vec::with_capacity(3);
        let active =
            av_image_fill_linesizes(frame.format, frame.width).map_err(|_| AVERROR_INVALIDDATA)?;
        for p in 0..3 {
            let src = tight_plane(&frame, p, &d)?;
            let w = if p > 0 {
                (frame.width as usize + (1usize << hsub) - 1) >> hsub
            } else {
                frame.width as usize
            };
            let h = if p > 0 {
                (frame.height as usize + (1usize << vsub) - 1) >> vsub
            } else {
                frame.height as usize
            };
            let sstride = active[p] as usize;
            let mut dst = vec![0u8; sstride * h];
            self.denoise_plane(p, &src, sstride, &mut dst, sstride, w, h);
            planes.push(dst);
            linesizes.push(active[p]);
        }
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &linesizes,
        ))
    }
}

// ============================================================== hysteresis

/// 8-bit entries of the `pix_fmts[]` list of `vf_hysteresis.c`.
const HYSTERESIS_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_hysteresis.c` hysteresis: grow regions of `alt` connected to seeds
/// where both `base` and `alt` exceed the threshold.
pub struct HysteresisFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    pub threshold: i32,
    width: [i32; 4],
    height: [i32; 4],
    nb_planes: usize,
    map: Vec<u8>,
    xy: Vec<u32>,
    index: i32,
    format: i32,
    w: i32,
    h: i32,
    configured: bool,
    /// Single-input fallback pairing (blend-style).
    prev: Option<AVFrame>,
}

impl HysteresisFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![
                FilterPad::new("base", MEDIA_VIDEO),
                FilterPad::new("alt", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            threshold: 0,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            map: Vec::new(),
            xy: Vec::new(),
            index: -1,
            format: -1,
            w: 0,
            h: 0,
            configured: false,
            prev: None,
        });
        walk_opts(args, &["planes", "threshold"], |key, val| {
            match key {
                "planes" => s.planes = parse_int_opt(val, 0.0, 15.0)? as i32,
                "threshold" => {
                    s.threshold = parse_int_opt(val, 0.0, f64::from(u16::MAX))? as i32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_input` (base link).
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(&d, HYSTERESIS_FORMATS8) {
            return Err(EINVAL);
        }
        check_depth8(&d)?;
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(&d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1] = ceil_rshift(h, vsub);
        self.height[2] = self.height[1];
        self.height[0] = h;
        self.height[3] = h;
        self.width[1] = ceil_rshift(w, hsub);
        self.width[2] = self.width[1];
        self.width[0] = w;
        self.width[3] = w;
        self.map = vec![0u8; w as usize * h as usize];
        self.xy = vec![0u32; w as usize * h as usize];
        self.format = format;
        self.w = w;
        self.h = h;
        self.configured = true;
        Ok(())
    }

    fn passed(&self, x: usize, y: usize, w: usize) -> bool {
        self.map[x + y * w] != 0
    }

    fn push(&mut self, x: usize, y: usize, w: usize) {
        self.map[x + y * w] = 0xff;
        self.index += 1;
        self.xy[self.index as usize] = (u32::from(x as u16) << 16) | u32::from(y as u16);
    }

    fn pop(&mut self) -> (i32, i32) {
        let val = self.xy[self.index as usize];
        self.index -= 1;
        ((val >> 16) as i32, (val & 0x0000_FFFF) as i32)
    }

    fn is_empty(&self) -> bool {
        self.index < 0
    }

    /// `hysteresis8` on tight planes.
    fn hysteresis8(&mut self, bsrc: &[u8], asrc: &[u8], dst: &mut [u8], w: usize, h: usize) {
        let t = self.threshold;
        for y in 0..h {
            for x in 0..w {
                if i32::from(bsrc[x + y * w]) > t
                    && i32::from(asrc[x + y * w]) > t
                    && !self.passed(x, y, w)
                {
                    dst[x + y * w] = asrc[x + y * w];
                    self.push(x, y, w);
                    while !self.is_empty() {
                        let (posx, posy) = self.pop();
                        let posx = posx as usize;
                        let posy = posy as usize;
                        let x_min = if posx > 0 { posx - 1 } else { 0 };
                        let x_max = if posx < w - 1 { posx + 1 } else { posx };
                        let y_min = if posy > 0 { posy - 1 } else { 0 };
                        let y_max = if posy < h - 1 { posy + 1 } else { posy };
                        for yy in y_min..=y_max {
                            for xx in x_min..=x_max {
                                if i32::from(asrc[xx + yy * w]) > t && !self.passed(xx, yy, w) {
                                    dst[xx + yy * w] = asrc[xx + yy * w];
                                    self.push(xx, yy, w);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Two-input entry point: grow `alt` (input 1) from seeds in `base`
    /// (input 0), exactly like `process_frame`.
    pub fn filter_pair(&mut self, base: &AVFrame, alt: &AVFrame) -> Result<AVFrame, i32> {
        if base.width != alt.width || base.height != alt.height {
            return Err(EINVAL);
        }
        if base.format != alt.format {
            return Err(EINVAL);
        }
        if !self.configured
            || self.format != base.format
            || self.w != base.width
            || self.h != base.height
        {
            self.setup(base.format, base.width, base.height)?;
        }
        let d = av_pix_fmt_desc_get(base.format).ok_or(AVERROR_INVALIDDATA)?;
        let (bplanes, _) = copy_planes(base, &d)?;
        let (aplanes, _) = copy_planes(alt, &d)?;
        let mut out = Vec::with_capacity(self.nb_planes);
        for p in 0..self.nb_planes {
            let pw = self.width[p].max(0) as usize;
            let ph = self.height[p].max(0) as usize;
            if (1 << p) & self.planes == 0 {
                out.push(bplanes[p][..pw * ph].to_vec());
                continue;
            }
            let mut dst = vec![0u8; pw * ph];
            self.index = -1;
            self.map.fill(0);
            self.xy.fill(0);
            let (b, a) = (&bplanes[p], &aplanes[p]);
            self.hysteresis8(b, a, &mut dst, pw, ph);
            out.push(dst);
        }
        let linesizes =
            av_image_fill_linesizes(base.format, base.width).map_err(|_| AVERROR_INVALIDDATA)?;
        Ok(make_video_output(
            base,
            base.width,
            base.height,
            out,
            &linesizes,
        ))
    }
}

impl FilterInstance for HysteresisFilter {
    fn name(&self) -> &str {
        "hysteresis"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        self.setup(link.format, link.w, link.h)
    }

    /// Single-input fallback: pair the current frame (`base`) with the
    /// previous one (`alt`); the first frame passes through. Use
    /// [`HysteresisFilter::filter_pair`] for the real two-input filter.
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.setup(link.format, link.w, link.h)?;
        }
        match self.prev.take() {
            None => {
                self.prev = Some(frame.clone_ref());
                Ok(frame)
            }
            Some(prev) => {
                let out = self.filter_pair(&frame, &prev)?;
                self.prev = Some(frame);
                Ok(out)
            }
        }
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

passthrough_stream!(FloodfillFilter, GradfunFilter, HisteqFilter, Hqdn3dFilter);

impl StreamFilter for HysteresisFilter {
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

/// Factory for this batch (graph / [`FilterInstance`] path).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "floodfill" => Ok(FloodfillFilter::parse(args)? as Box<dyn FilterInstance>),
        "gradfun" => Ok(GradfunFilter::parse(args)? as Box<dyn FilterInstance>),
        "histeq" => Ok(HisteqFilter::parse(args)? as Box<dyn FilterInstance>),
        "hqdn3d" => Ok(Hqdn3dFilter::parse(args)? as Box<dyn FilterInstance>),
        "hysteresis" => Ok(HysteresisFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

/// Factory returning the exact-mirror streaming interface.
pub fn create_stream_filter(spec: &str) -> Result<Box<dyn StreamFilter>, i32> {
    let (name, args) = split_spec(spec);
    match name {
        "floodfill" => Ok(FloodfillFilter::parse(args)? as Box<dyn StreamFilter>),
        "gradfun" => Ok(GradfunFilter::parse(args)? as Box<dyn StreamFilter>),
        "histeq" => Ok(HisteqFilter::parse(args)? as Box<dyn StreamFilter>),
        "hqdn3d" => Ok(Hqdn3dFilter::parse(args)? as Box<dyn StreamFilter>),
        "hysteresis" => Ok(HysteresisFilter::parse(args)? as Box<dyn StreamFilter>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradfun_init_clamps_radius() {
        let f = GradfunFilter::parse("radius=5").unwrap();
        assert_eq!(f.radius, 6);
        let f = GradfunFilter::parse("radius=31").unwrap();
        assert_eq!(f.radius, 32);
        let f = GradfunFilter::parse("radius=4").unwrap();
        assert_eq!(f.radius, 4);
        assert_eq!(GradfunFilter::parse("radius=33").err(), Some(EINVAL));
        assert_eq!(GradfunFilter::parse("strength=0.5").err(), Some(EINVAL));
        assert_eq!(GradfunFilter::parse("strength=65").err(), Some(EINVAL));
    }

    #[test]
    fn hqdn3d_default_strengths() {
        let mut f = Hqdn3dFilter::parse("").unwrap();
        f.init_strengths();
        assert_eq!(f.strength[LUMA_SPATIAL], 4.0);
        assert_eq!(f.strength[CHROMA_SPATIAL], 3.0);
        assert_eq!(f.strength[LUMA_TMP], 6.0);
        assert_eq!(f.strength[CHROMA_TMP], 4.5);
        // explicit zeros behave like omitted options
        let mut f = Hqdn3dFilter::parse("luma_spatial=0:chroma_spatial=0").unwrap();
        f.init_strengths();
        assert_eq!(f.strength[LUMA_SPATIAL], 4.0);
        assert_eq!(f.strength[CHROMA_SPATIAL], 3.0);
    }

    #[test]
    fn hqdn3d_coefs_shape() {
        let ct = hq_precalc_coefs(4.0);
        assert_eq!(ct.len(), 8192);
        // ct[0] is the `!!dist25` flag; the curve crosses zero near the middle.
        assert_eq!(ct[0], 1);
        assert!(ct[4096] > 0);
        assert!(ct[4095] < 0);
        assert_eq!(hq_precalc_coefs(0.0)[0], 0);
    }

    #[test]
    fn histeq_bpp_and_map() {
        let mut f = HisteqFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_RGBA;
        link.w = 64;
        link.h = 48;
        f.configure(&link).unwrap();
        assert_eq!(f.bpp, 4);
        assert_eq!(f.rgba_map, [0, 1, 2, 3]);
        let mut f = HisteqFilter::parse("").unwrap();
        link.format = AV_PIX_FMT_BGR24;
        f.configure(&link).unwrap();
        assert_eq!(f.bpp, 3);
        assert_eq!(f.rgba_map, [2, 1, 0, 3]);
    }

    #[test]
    fn hysteresis_rejects_size_mismatch() {
        let mut f = HysteresisFilter::parse("").unwrap();
        let mut a = AVFrame::new();
        a.width = 64;
        a.height = 48;
        a.format = AV_PIX_FMT_YUV420P;
        let mut b = AVFrame::new();
        b.width = 32;
        b.height = 48;
        b.format = AV_PIX_FMT_YUV420P;
        assert_eq!(f.filter_pair(&a, &b).err(), Some(EINVAL));
    }

    #[test]
    fn floodfill_rejects_high_bitdepth() {
        let mut f = FloodfillFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.format = AV_PIX_FMT_GRAY16LE;
        link.w = 64;
        link.h = 48;
        assert_eq!(f.configure(&link), Err(EINVAL));
    }
}
