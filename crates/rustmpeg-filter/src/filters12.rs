//! Filter batch 12: colorchannelmixer, colorcontrast, colorcorrect, colorize
//! and colortemperature (wave-62).
//!
//! Clean-room ports of `libavfilter/vf_colorchannelmixer.c` (together with
//! `libavfilter/colorchannelmixer_template.c` and
//! `libavfilter/preserve_color.h`), `libavfilter/vf_colorcontrast.c`,
//! `libavfilter/vf_colorcorrect.c`, `libavfilter/vf_colorize.c` and
//! `libavfilter/vf_colortemperature.c` against FFmpeg `release/9.1`.
//!
//! The filters are exposed through [`create_filter`] in this module (the
//! module itself is registered in `lib.rs`; the shared factory in
//! `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `colorchannelmixer`:
//!   - `rr rg rb ra gr gg gb ga br bg bb ba ar ag ab aa` (double, default
//!     identity matrix, range -2..2) — one 4x4 mixing matrix, rows are the
//!     output channel, columns the input channel.
//!   - `pc` (int, default `none`, range 0..6, unit `preserve`, named
//!     `none`/`lum`/`max`/`avg`/`sum`/`nrm`/`pwr`).
//!   - `pa` (double, default 0, range 0..1).
//!   - Positional shorthand is the AVOption declaration order with the
//!     named constants skipped: all 16 gains, then `pc`, then `pa`.
//! * `colorcontrast`:
//!   - `rc`, `gm`, `by` (float, default 0, -1..1) — red-cyan,
//!     green-magenta and blue-yellow contrast.
//!   - `rcw`, `gmw`, `byw` (float, default 0, 0..1) — the matching weights.
//!   - `pl` (float, default 0, 0..1) — amount of preserving lightness.
//!   - Positional: `rc gm by rcw gmw byw pl`.
//! * `colorcorrect`:
//!   - `rl`, `bl`, `rh`, `bh` (float, default 0, -1..1) — red/blue shadow
//!     and highlight spots.
//!   - `saturation` (float, default 1, -3..3).
//!   - `analyze` (int, default `manual`, range 0..3, unit `analyze`, named
//!     `manual`/`average`/`minmax`/`median`).
//!   - Positional: `rl bl rh bh saturation analyze`.
//! * `colorize`:
//!   - `hue` (float, default 0, 0..360), `saturation` (float, default 0.5,
//!     0..1), `lightness` (float, default 0.5, 0..1), `mix` (float,
//!     default 1, 0..1).
//!   - Positional: `hue saturation lightness mix`.
//! * `colortemperature`:
//!   - `temperature` (float, default 6500, 1000..40000),
//!     `mix` (float, default 1, 0..1), `pl` (float, default 0, 0..1).
//!   - Positional: `temperature mix pl`.
//!
//! # Port notes / limits
//!
//! * 8-bit paths only (one byte per sample, no big-endian). All five filters
//!   have 16-bit template instantiations upstream (`colorchannelmixer` also
//!   has a 32-bit float instantiation); their formats appear in the
//!   upstream `pix_fmts[]` lists but are rejected at configure time here.
//!   The 8-bit format lists are:
//!   - colorchannelmixer / colorcontrast / colortemperature: `rgb24`,
//!     `bgr24`, `rgba`, `bgra`, `argb`, `abgr`, `0rgb`, `0bgr`, `rgb0`,
//!     `bgr0`, `gbrp`, `gbrap`.
//!   - colorcorrect: `yuv420p`, `yuv422p`, `yuv440p`, `yuv411p`,
//!     `yuv444p`, `yuva420p`, `yuva422p`, `yuva444p`, `yuvj444p`,
//!     `yuvj440p`, `yuvj422p`, `yuvj420p`, `yuvj411p`.
//!   - colorize: `yuv410p`, `yuv411p`, `yuv420p`, `yuv422p`, `yuv440p`,
//!     `yuv444p`, `yuvj420p`, `yuvj422p`, `yuvj440p`, `yuvj444p`,
//!     `yuvj411p`, `yuva420p`, `yuva422p`, `yuva444p`.
//! * Runtime option updates (`process_command`) are not exposed by this
//!   crate's filter API; options are read once at parse/configure time.
//! * `colorchannelmixer`: the C's `filter_frame` works in place when the
//!   input frame is writable and allocates an uninitialised output
//!   otherwise; the port always behaves like the writable path (input bytes
//!   are carried over, so the `X` byte of `rgb0`-family formats and the
//!   alpha plane of planar formats keep their input values when the C does
//!   not write them). The `lrint` LUT and the `preserve_color` path
//!   (`av_clipf`, `preservel`, `sqrtf`, `cbrtf`, `lrintf`) are ported
//!   literally.
//! * `colorcontrast`: the `PROCESS` macro is ported in `f32` exactly
//!   (including `FLT_EPSILON`); when `gmw + byw + rcw <= FLT_EPSILON` the
//!   frame is passed through, as upstream.
//! * `colorcorrect`: `rl`/`bl`/`rh`/`bh` are overwritten by the analysis
//!   result when `analyze` is not `manual`; with a single slice job the
//!   whole chroma plane feeds every analyzer (matching upstream with
//!   `-filter_threads 1`). `av_clip_uint8` truncates the float like the C
//!   int conversion. Only the chroma planes are written; luma and alpha are
//!   copied.
//! * `colorize`: `hsl2rgb` is `f32`; `rgb2yuv` keeps the C's mixed
//!   `double`/`float` arithmetic (the constants without an `f` suffix are
//!   doubles) and truncates to int on assignment.
//! * `colortemperature`: `kelvin2rgb` uses `logf`/`powf`/`fmaxf`; the port
//!   uses `f32::ln`/`f32::powf`/`max`, so byte-exactness depends on the libm
//!   implementations matching the oracle build.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::excessive_precision,
    clippy::manual_memcpy
)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, PixDesc, av_clip_uint8, av_pix_fmt_desc_get};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args
//
// Filter argument syntax shared with the other batches: `key=value` pairs
// separated by ':', quoted values, and the AVOption positional shorthand
// (`ff_filter_opt_parse`/`av_opt_set_from_string`).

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
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
                    && key.chars().all(|c| {
                        c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '/' || c == '.'
                    });
                if valid {
                    return Some((key.to_string(), strip_quotes(&seg[i + 1..])));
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

/// `AV_CEIL_RSHIFT` (libavutil/common.h).
fn ceil_rshift(a: i32, b: i32) -> i32 {
    if a < 0 {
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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(f.format, f.width)
        .map_err(|_| AVERROR_INVALIDDATA)?;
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
    let linesizes = rustmpeg_util::av_image_fill_linesizes(f.format, f.width)
        .map_err(|_| AVERROR_INVALIDDATA)?;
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

// --------------------------------------------------------- libavutil math

/// `av_clipf_c` (libavutil/common.h): `FFMIN(FFMAX(a, amin), amax)`.
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    ffmin(ffmax(a, amin), amax)
}

fn ffmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

fn ffmin(a: f32, b: f32) -> f32 {
    if a > b { b } else { a }
}

fn ffmax3(a: f32, b: f32, c: f32) -> f32 {
    ffmax(ffmax(a, b), c)
}

fn ffmin3(a: f32, b: f32, c: f32) -> f32 {
    ffmin(ffmin(a, b), c)
}

/// `av_clip_uintp2_c` (libavutil/common.h).
fn av_clip_uintp2(a: i32, p: i32) -> i32 {
    if a & !((1 << p) - 1) != 0 {
        (!a >> 31) & ((1 << p) - 1)
    } else {
        a
    }
}

fn lerpf(v0: f32, v1: f32, f: f32) -> f32 {
    v0 + (v1 - v0) * f
}

// ==================================================== colorchannelmixer

// preserve_color.h modes.
pub const P_NONE: i32 = 0;
pub const P_LUM: i32 = 1;
pub const P_MAX: i32 = 2;
pub const P_AVG: i32 = 3;
pub const P_SUM: i32 = 4;
pub const P_NRM: i32 = 5;
pub const P_PWR: i32 = 6;
pub const NB_PRESERVE: i32 = 7;

const CCM_GAIN_NAMES: [&str; 16] = [
    "rr", "rg", "rb", "ra", "gr", "gg", "gb", "ga", "br", "bg", "bb", "ba", "ar", "ag", "ab", "aa",
];

/// 8-bit entries of the `pix_fmts[]` list of `vf_colorchannelmixer.c`
/// (the 16-bit and float formats are rejected by the depth check).
const CCM_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0", "gbrp",
    "gbrap",
];

fn parse_preserve_color(s: &str) -> Result<i32, i32> {
    match strip_quotes(s).trim() {
        "none" => Ok(P_NONE),
        "lum" => Ok(P_LUM),
        "max" => Ok(P_MAX),
        "avg" => Ok(P_AVG),
        "sum" => Ok(P_SUM),
        "nrm" => Ok(P_NRM),
        "pwr" => Ok(P_PWR),
        v => {
            let n = v.parse::<i32>().map_err(|_| EINVAL)?;
            if !(0..NB_PRESERVE).contains(&n) {
                return Err(EINVAL);
            }
            Ok(n)
        }
    }
}

/// `normalize` from preserve_color.h.
fn normalize(r: f32, g: f32, b: f32, max: f32) -> f32 {
    let r = r / max;
    let g = g / max;
    let b = b / max;
    (r * r + g * g + b * b).sqrt()
}

/// `power` from preserve_color.h.
fn power(r: f32, g: f32, b: f32, max: f32) -> f32 {
    let r = r / max;
    let g = g / max;
    let b = b / max;
    (r * r * r + g * g * g + b * b * b).cbrt()
}

/// `preserve_color` from preserve_color.h: returns `(icolor, ocolor)`.
fn preserve_color(
    mode: i32,
    ir: f32,
    ig: f32,
    ib: f32,
    r: f32,
    g: f32,
    b: f32,
    max: f32,
) -> (f32, f32) {
    match mode {
        P_LUM => (
            ffmax3(ir, ig, ib) + ffmin3(ir, ig, ib),
            ffmax3(r, g, b) + ffmin3(r, g, b),
        ),
        P_MAX => (ffmax3(ir, ig, ib), ffmax3(r, g, b)),
        P_AVG => ((ir + ig + ib + 1.0) / 3.0, (r + g + b + 1.0) / 3.0),
        P_SUM => (ir + ig + ib, r + g + b),
        P_NRM => (normalize(ir, ig, ib, max), normalize(r, g, b, max)),
        P_PWR => (power(ir, ig, ib, max), power(r, g, b, max)),
        _ => (0.0, 0.0),
    }
}

/// `preservel` from vf_colorchannelmixer.c.
fn preservel(r: &mut f32, g: &mut f32, b: &mut f32, lin: f32, lout: f32, max: f32) {
    let mut lout = lout;
    if lout <= 0.0 {
        lout = 1.0 / (max * 2.0);
    }
    *r *= lin / lout;
    *g *= lin / lout;
    *b *= lin / lout;
}

/// The `if (pc)` block shared by the planar and packed templates (8-bit):
/// returns the rounded, preserved RGB values.
fn apply_preserve(
    mode: i32,
    pa: f32,
    max: f32,
    rin: f32,
    gin: f32,
    bin: f32,
    rout: i32,
    gout: i32,
    bout: i32,
) -> (i32, i32, i32) {
    let (lin, lout) = preserve_color(
        mode,
        rin,
        gin,
        bin,
        rout as f32,
        gout as f32,
        bout as f32,
        max,
    );
    let mut frout = av_clipf(rout as f32, 0.0, max);
    let mut fgout = av_clipf(gout as f32, 0.0, max);
    let mut fbout = av_clipf(bout as f32, 0.0, max);
    preservel(&mut frout, &mut fgout, &mut fbout, lin, lout, max);
    (
        lerpf(rout as f32, frout, pa).round_ties_even() as i32,
        lerpf(gout as f32, fgout, pa).round_ties_even() as i32,
        lerpf(bout as f32, fbout, pa).round_ties_even() as i32,
    )
}

/// `vf_colorchannelmixer.c` colorchannelmixer (8-bit instantiations).
pub struct ColorChannelMixerFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    /// 4x4 gain matrix `[output][input]` in R/G/B/A order.
    pub gains: [[f64; 4]; 4],
    pub preserve_color: i32,
    pub preserve_amount: f64,
    lut: [[[i32; 256]; 4]; 4],
    rgba_map: [u8; 4],
    format: i32,
    configured: bool,
}

impl ColorChannelMixerFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            gains: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            preserve_color: P_NONE,
            preserve_amount: 0.0,
            lut: [[[0; 256]; 4]; 4],
            rgba_map: [0, 1, 2, 3],
            format: -1,
            configured: false,
        });
        const POSITIONAL: [&str; 18] = [
            "rr", "rg", "rb", "ra", "gr", "gg", "gb", "ga", "br", "bg", "bb", "ba", "ar", "ag",
            "ab", "aa", "pc", "pa",
        ];
        walk_opts(args, &POSITIONAL, |key, val| {
            if let Some(i) = CCM_GAIN_NAMES.iter().position(|&n| n == key) {
                let v = parse_f64(val)?;
                if !(-2.0..=2.0).contains(&v) {
                    return Err(EINVAL);
                }
                s.gains[i / 4][i % 4] = v;
            } else {
                match key {
                    "pc" => s.preserve_color = parse_preserve_color(val)?,
                    "pa" => {
                        let v = parse_f64(val)?;
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.preserve_amount = v;
                    }
                    _ => return Err(EINVAL),
                }
            }
            Ok(())
        })?;
        Ok(s)
    }

    /// `config_output`: build the 16 lookup tables for the 8-bit depth.
    fn config_output(&mut self, d: &PixDesc) -> Result<(), i32> {
        self.rgba_map = fill_rgba_map(d)?;
        let size = 1usize << d.comp[0].depth;
        for i in 0..size {
            for o in 0..4 {
                for c in 0..4 {
                    self.lut[o][c][i] = (i as f64 * self.gains[o][c]).round_ties_even() as i32;
                }
            }
        }
        Ok(())
    }

    fn mix_rgb(&self, rin: u8, gin: u8, bin: u8, ain: u8, have_alpha: bool) -> (i32, i32, i32) {
        let (ri, gi, bi, ai) = (rin as usize, gin as usize, bin as usize, ain as usize);
        let mut rout = self.lut[0][0][ri]
            + self.lut[0][1][gi]
            + self.lut[0][2][bi]
            + if have_alpha { self.lut[0][3][ai] } else { 0 };
        let mut gout = self.lut[1][0][ri]
            + self.lut[1][1][gi]
            + self.lut[1][2][bi]
            + if have_alpha { self.lut[1][3][ai] } else { 0 };
        let mut bout = self.lut[2][0][ri]
            + self.lut[2][1][gi]
            + self.lut[2][2][bi]
            + if have_alpha { self.lut[2][3][ai] } else { 0 };
        if self.preserve_color > 0 {
            let (r, g, b) = apply_preserve(
                self.preserve_color,
                self.preserve_amount as f32,
                255.0,
                rin as f32,
                gin as f32,
                bin as f32,
                rout,
                gout,
                bout,
            );
            rout = r;
            gout = g;
            bout = b;
        }
        (rout, gout, bout)
    }

    fn mix_alpha(&self, rin: u8, gin: u8, bin: u8, ain: u8) -> i32 {
        self.lut[3][0][rin as usize]
            + self.lut[3][1][gin as usize]
            + self.lut[3][2][bin as usize]
            + self.lut[3][3][ain as usize]
    }
}

impl FilterInstance for ColorChannelMixerFilter {
    fn name(&self) -> &str {
        "colorchannelmixer"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, CCM_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.config_output(d)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
            // filter_slice_rgba_planar_8: data[0]=G, data[1]=B, data[2]=R.
            // config_output picks the slice by format name: gbrap has an
            // alpha plane even though its pixdesc has no ALPHA flag.
            let have_alpha = d.name == "gbrap";
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let rin = planes[2][i];
                    let gin = planes[0][i];
                    let bin = planes[1][i];
                    let ain = if have_alpha { planes[3][i] } else { 0 };
                    let (rout, gout, bout) = self.mix_rgb(rin, gin, bin, ain, have_alpha);
                    planes[2][i] = av_clip_uintp2(rout, 8) as u8;
                    planes[0][i] = av_clip_uintp2(gout, 8) as u8;
                    planes[1][i] = av_clip_uintp2(bout, 8) as u8;
                    if have_alpha {
                        planes[3][i] = av_clip_uintp2(self.mix_alpha(rin, gin, bin, ain), 8) as u8;
                    }
                }
            }
        } else {
            // filter_slice_rgba_packed_8 (and the rgb0 variant). The C
            // selects the slice by format name: rgba/bgra/argb/abgr use
            // have_alpha = 1, rgb24/bgr24 use 0 and the rgb0 family uses -1
            // (the last two are identical: the alpha offset is not written).
            let step = d.max_step[0] as usize;
            let have_alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA != 0;
            let ro = self.rgba_map[0] as usize;
            let go = self.rgba_map[1] as usize;
            let bo = self.rgba_map[2] as usize;
            let ao = self.rgba_map[3] as usize;
            let row = linesizes[0] as usize;
            for y in 0..h {
                for x in 0..w {
                    let j = y * row + x * step;
                    let rin = planes[0][j + ro];
                    let gin = planes[0][j + go];
                    let bin = planes[0][j + bo];
                    let ain = if have_alpha { planes[0][j + ao] } else { 0 };
                    let (rout, gout, bout) = self.mix_rgb(rin, gin, bin, ain, have_alpha);
                    planes[0][j + ro] = av_clip_uintp2(rout, 8) as u8;
                    planes[0][j + go] = av_clip_uintp2(gout, 8) as u8;
                    planes[0][j + bo] = av_clip_uintp2(bout, 8) as u8;
                    if have_alpha {
                        planes[0][j + ao] =
                            av_clip_uintp2(self.mix_alpha(rin, gin, bin, ain), 8) as u8;
                    }
                }
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ======================================================== colorcontrast

/// 8-bit entries of the `pix_fmts[]` list of `vf_colorcontrast.c`.
const CONTRAST_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0", "gbrp",
    "gbrap",
];

/// `vf_colorcontrast.c` colorcontrast (8-bit slices).
pub struct ColorContrastFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub rc: f32,
    pub gm: f32,
    pub by: f32,
    pub rcw: f32,
    pub gmw: f32,
    pub byw: f32,
    pub preserve: f32,
    step: usize,
    rgba_map: [u8; 4],
    format: i32,
    configured: bool,
}

impl ColorContrastFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            rc: 0.0,
            gm: 0.0,
            by: 0.0,
            rcw: 0.0,
            gmw: 0.0,
            byw: 0.0,
            preserve: 0.0,
            step: 0,
            rgba_map: [0, 1, 2, 3],
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["rc", "gm", "by", "rcw", "gmw", "byw", "pl"],
            |key, val| {
                let v = parse_f64(val)?;
                match key {
                    "rc" | "gm" | "by" => {
                        if !(-1.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        match key {
                            "rc" => s.rc = v as f32,
                            "gm" => s.gm = v as f32,
                            _ => s.by = v as f32,
                        }
                    }
                    "rcw" | "gmw" | "byw" => {
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        match key {
                            "rcw" => s.rcw = v as f32,
                            "gmw" => s.gmw = v as f32,
                            _ => s.byw = v as f32,
                        }
                    }
                    "pl" => {
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.preserve = v as f32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// The `PROCESS(max)` macro, returned as the new `(nr, ng, nb)`.
    fn process(&self, r: f32, g: f32, b: f32, scale: f32, max: f32) -> (f32, f32, f32) {
        let gm = self.gm * 0.5;
        let by = self.by * 0.5;
        let rc = self.rc * 0.5;
        let br = (b + r) * 0.5;
        let gb = (g + b) * 0.5;
        let rg = (r + g) * 0.5;
        let gd = g - br;
        let bd = b - rg;
        let rd = r - gb;
        let g0 = g + gd * gm;
        let b0 = b - gd * gm;
        let r0 = r - gd * gm;
        let g1 = g - bd * by;
        let b1 = b + bd * by;
        let r1 = r - bd * by;
        let g2 = g - rd * rc;
        let b2 = b - rd * rc;
        let r2 = r + rd * rc;
        let ng = av_clipf(
            (g0 * self.gmw + g1 * self.byw + g2 * self.rcw) * scale,
            0.0,
            max,
        );
        let nb = av_clipf(
            (b0 * self.gmw + b1 * self.byw + b2 * self.rcw) * scale,
            0.0,
            max,
        );
        let nr = av_clipf(
            (r0 * self.gmw + r1 * self.byw + r2 * self.rcw) * scale,
            0.0,
            max,
        );
        let li = ffmax3(r, g, b) + ffmin3(r, g, b);
        let lo = ffmax3(nr, ng, nb) + ffmin3(nr, ng, nb) + f32::EPSILON;
        let lf = li / lo;
        let r_new = nr * lf;
        let g_new = ng * lf;
        let b_new = nb * lf;
        let nr = lerpf(nr, r_new, self.preserve);
        let ng = lerpf(ng, g_new, self.preserve);
        let nb = lerpf(nb, b_new, self.preserve);
        (nr, ng, nb)
    }
}

impl FilterInstance for ColorContrastFilter {
    fn name(&self) -> &str {
        "colorcontrast"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, CONTRAST_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.step = d.nb_components.max(0) as usize;
        if matches!(d.name, "rgb0" | "0rgb" | "bgr0" | "0bgr") {
            self.step = 4;
        }
        self.rgba_map = fill_rgba_map(d)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        let sum = self.gmw + self.byw + self.rcw;
        if sum > f32::EPSILON {
            let scale = 1.0 / sum;
            if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
                // colorcontrast_slice8: data[0]=G, data[1]=B, data[2]=R.
                for y in 0..h {
                    for x in 0..w {
                        let i = y * w + x;
                        let g = planes[0][i] as f32;
                        let b = planes[1][i] as f32;
                        let r = planes[2][i] as f32;
                        let (nr, ng, nb) = self.process(r, g, b, scale, 255.0);
                        planes[0][i] = av_clip_uint8(ng as i32);
                        planes[1][i] = av_clip_uint8(nb as i32);
                        planes[2][i] = av_clip_uint8(nr as i32);
                    }
                }
            } else {
                // colorcontrast_slice8p.
                let step = self.step;
                let ro = self.rgba_map[0] as usize;
                let go = self.rgba_map[1] as usize;
                let bo = self.rgba_map[2] as usize;
                let row = linesizes[0] as usize;
                for y in 0..h {
                    for x in 0..w {
                        let j = y * row + x * step;
                        let g = planes[0][j + go] as f32;
                        let b = planes[0][j + bo] as f32;
                        let r = planes[0][j + ro] as f32;
                        let (nr, ng, nb) = self.process(r, g, b, scale, 255.0);
                        planes[0][j + go] = av_clip_uint8(ng as i32);
                        planes[0][j + bo] = av_clip_uint8(nb as i32);
                        planes[0][j + ro] = av_clip_uint8(nr as i32);
                    }
                }
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ========================================================= colorcorrect

const MANUAL: i32 = 0;
const AVERAGE: i32 = 1;
const MINMAX: i32 = 2;
const MEDIAN: i32 = 3;
const NB_ANALYZE: i32 = 4;

/// 8-bit entries of the `pix_fmts[]` list of `vf_colorcorrect.c`.
const CORRECT_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv440p", "yuv411p", "yuv444p", "yuva420p", "yuva422p", "yuva444p",
    "yuvj444p", "yuvj440p", "yuvj422p", "yuvj420p", "yuvj411p",
];

fn parse_analyze(s: &str) -> Result<i32, i32> {
    match strip_quotes(s).trim() {
        "manual" => Ok(MANUAL),
        "average" => Ok(AVERAGE),
        "minmax" => Ok(MINMAX),
        "median" => Ok(MEDIAN),
        v => {
            let n = v.parse::<i32>().map_err(|_| EINVAL)?;
            if !(0..NB_ANALYZE).contains(&n) {
                return Err(EINVAL);
            }
            Ok(n)
        }
    }
}

/// `vf_colorcorrect.c` colorcorrect (8-bit slices).
pub struct ColorCorrectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub rl: f32,
    pub bl: f32,
    pub rh: f32,
    pub bh: f32,
    pub saturation: f32,
    pub analyze: i32,
    chroma_w: i32,
    chroma_h: i32,
    planeheight: [i32; 4],
    planewidth: [i32; 4],
    format: i32,
    configured: bool,
}

impl ColorCorrectFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            rl: 0.0,
            bl: 0.0,
            rh: 0.0,
            bh: 0.0,
            saturation: 1.0,
            analyze: MANUAL,
            chroma_w: 1,
            chroma_h: 1,
            planeheight: [0; 4],
            planewidth: [0; 4],
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["rl", "bl", "rh", "bh", "saturation", "analyze"],
            |key, val| {
                match key {
                    "rl" | "bl" | "rh" | "bh" => {
                        let v = parse_f64(val)?;
                        if !(-1.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        match key {
                            "rl" => s.rl = v as f32,
                            "bl" => s.bl = v as f32,
                            "rh" => s.rh = v as f32,
                            _ => s.bh = v as f32,
                        }
                    }
                    "saturation" => {
                        let v = parse_f64(val)?;
                        if !(-3.0..=3.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.saturation = v as f32;
                    }
                    "analyze" => s.analyze = parse_analyze(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// `average_slice8` (single slice job): returns the four `analyzeret`
    /// entries.
    fn analyze_average(&self, planes: &[Vec<u8>], w: usize, h: usize) -> [f32; 4] {
        let imax = 1.0f32 / 255.0;
        let mut sum_u = 0i32;
        let mut sum_v = 0i32;
        for y in 0..h {
            for x in 0..w {
                sum_u += planes[1][y * w + x] as i32;
                sum_v += planes[2][y * w + x] as i32;
            }
        }
        let cnt = (h * w) as f32;
        let u = imax * sum_u as f32 / cnt - 0.5;
        let v = imax * sum_v as f32 / cnt - 0.5;
        [u, v, u, v]
    }

    /// `minmax_slice8`.
    fn analyze_minmax(&self, planes: &[Vec<u8>], w: usize, h: usize) -> [f32; 4] {
        let imax = 1.0f32 / 255.0;
        let (mut min_u, mut min_v) = (255i32, 255i32);
        let (mut max_u, mut max_v) = (0i32, 0i32);
        for y in 0..h {
            for x in 0..w {
                let u = planes[1][y * w + x] as i32;
                let v = planes[2][y * w + x] as i32;
                min_u = min_u.min(u);
                min_v = min_v.min(v);
                max_u = max_u.max(u);
                max_v = max_v.max(v);
            }
        }
        [
            imax * min_u as f32 - 0.5,
            imax * min_v as f32 - 0.5,
            imax * max_u as f32 - 0.5,
            imax * max_v as f32 - 0.5,
        ]
    }

    /// `median_8` (always a single job upstream).
    fn analyze_median(&self, planes: &[Vec<u8>], w: usize, h: usize) -> [f32; 4] {
        let imax = 1.0f32 / 255.0;
        let mut uh = [0u32; 256];
        let mut vh = [0u32; 256];
        for y in 0..h {
            for x in 0..w {
                uh[planes[1][y * w + x] as usize] += 1;
                vh[planes[2][y * w + x] as usize] += 1;
            }
        }
        let half_size = (w * h / 2) as u32;
        let mut umedian = 255i32;
        let mut vmedian = 255i32;
        let mut ucnt = 0u32;
        let mut vcnt = 0u32;
        for i in 0..256 {
            ucnt += uh[i];
            if ucnt >= half_size {
                umedian = i as i32;
                break;
            }
        }
        for i in 0..256 {
            vcnt += vh[i];
            if vcnt >= half_size {
                vmedian = i as i32;
                break;
            }
        }
        [
            imax * umedian as f32 - 0.5,
            imax * vmedian as f32 - 0.5,
            imax * umedian as f32 - 0.5,
            imax * vmedian as f32 - 0.5,
        ]
    }
}

impl FilterInstance for ColorCorrectFilter {
    fn name(&self) -> &str {
        "colorcorrect"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, CORRECT_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.chroma_w = 1 << d.log2_chroma_w;
        self.chroma_h = 1 << d.log2_chroma_h;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let w = self.planewidth[1] as usize;
        let h = self.planeheight[1] as usize;
        if self.analyze != MANUAL {
            let ret = match self.analyze {
                AVERAGE => self.analyze_average(&planes, w, h),
                MINMAX => self.analyze_minmax(&planes, w, h),
                MEDIAN => self.analyze_median(&planes, w, h),
                _ => [0.0; 4],
            };
            // One slice job: analyzeret[0] feeds the coefficients, negated.
            self.bl = -ret[0];
            self.rl = -ret[1];
            self.bh = -ret[2];
            self.rh = -ret[3];
        }
        let max = 255.0f32;
        let imax = 1.0f32 / 255.0;
        let saturation = self.saturation;
        let bl = self.bl;
        let rl = self.rl;
        let bd = self.bh - bl;
        let rd = self.rh - rl;
        let yw = self.planewidth[0] as usize;
        let cw = self.chroma_w as usize;
        let ch = self.chroma_h as usize;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let yv = planes[0][(y * ch) * yw + x * cw] as f32 * imax;
                let u = planes[1][i] as f32 * imax - 0.5;
                let v = planes[2][i] as f32 * imax - 0.5;
                let nu = saturation * (u + yv * bd + bl);
                let nv = saturation * (v + yv * rd + rl);
                planes[1][i] = av_clip_uint8(((nu + 0.5) * max) as i32);
                planes[2][i] = av_clip_uint8(((nv + 0.5) * max) as i32);
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ============================================================== colorize

/// 8-bit entries of the `pix_fmts[]` list of `vf_colorize.c`.
const COLORIZE_FORMATS8: &[&str] = &[
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p", "yuvj422p",
    "yuvj440p", "yuvj444p", "yuvj411p", "yuva420p", "yuva422p", "yuva444p",
];

/// `hue2rgb` from `vf_colorize.c`.
fn hue2rgb(p: f32, q: f32, t: f32) -> f32 {
    let mut t = t;
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 1.0 / 2.0 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

/// `hsl2rgb` from `vf_colorize.c` (all-`float` arithmetic).
fn hsl2rgb(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    let h = h / 360.0;
    if s == 0.0 {
        (l, l, l)
    } else {
        let q = if l < 0.5 {
            l * (1.0 + s)
        } else {
            l + s - l * s
        };
        let p = 2.0 * l - q;
        (
            hue2rgb(p, q, h + 1.0 / 3.0),
            hue2rgb(p, q, h),
            hue2rgb(p, q, h - 1.0 / 3.0),
        )
    }
}

/// `rgb2yuv` from `vf_colorize.c`: the constants without an `f` suffix are
/// doubles in C, so the products are evaluated in double and truncated on
/// assignment to int.
fn rgb2yuv(r: f32, g: f32, b: f32, depth: i32) -> (i32, i32, i32) {
    let (r, g, b) = (r as f64, g as f64, b as f64);
    let scale = ((1i64 << depth) - 1) as f64;
    let y = ((0.21260 * 219.0 / 255.0) * r
        + (0.71520 * 219.0 / 255.0) * g
        + (0.07220 * 219.0 / 255.0) * b)
        * scale;
    let u = (-(0.11457 * 224.0 / 255.0) * r - (0.38543 * 224.0 / 255.0) * g
        + (0.50000 * 224.0 / 255.0) * b
        + 0.5)
        * scale;
    let v = ((0.50000 * 224.0 / 255.0) * r
        - (0.45415 * 224.0 / 255.0) * g
        - (0.04585 * 224.0 / 255.0) * b
        + 0.5)
        * scale;
    (y as i32, u as i32, v as i32)
}

/// `vf_colorize.c` colorize (8-bit slices).
pub struct ColorizeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub hue: f32,
    pub saturation: f32,
    pub lightness: f32,
    pub mix: f32,
    planewidth: [i32; 4],
    planeheight: [i32; 4],
    format: i32,
    configured: bool,
}

impl ColorizeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hue: 0.0,
            saturation: 0.5,
            lightness: 0.5,
            mix: 1.0,
            planewidth: [0; 4],
            planeheight: [0; 4],
            format: -1,
            configured: false,
        });
        walk_opts(
            args,
            &["hue", "saturation", "lightness", "mix"],
            |key, val| {
                let v = parse_f64(val)?;
                match key {
                    "hue" => {
                        if !(0.0..=360.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.hue = v as f32;
                    }
                    "saturation" => {
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.saturation = v as f32;
                    }
                    "lightness" => {
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.lightness = v as f32;
                    }
                    "mix" => {
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.mix = v as f32;
                    }
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(s)
    }

    /// The `c[3]` targets computed from the HSL options (per frame in C).
    pub fn target_color(&self) -> [i32; 3] {
        let (r, g, b) = hsl2rgb(self.hue, self.saturation, self.lightness);
        let (y, u, v) = rgb2yuv(r, g, b, 8);
        [y, u, v]
    }
}

impl FilterInstance for ColorizeFilter {
    fn name(&self) -> &str {
        "colorize"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, COLORIZE_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.planewidth[1] = ceil_rshift(link.w, d.log2_chroma_w);
        self.planewidth[2] = self.planewidth[1];
        self.planewidth[0] = link.w;
        self.planewidth[3] = link.w;
        self.planeheight[1] = ceil_rshift(link.h, d.log2_chroma_h);
        self.planeheight[2] = self.planeheight[1];
        self.planeheight[0] = link.h;
        self.planeheight[3] = link.h;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let c = self.target_color();
        let mix = self.mix;
        let yv = c[0] as f32;
        let w0 = self.planewidth[0] as usize;
        let h0 = self.planeheight[0] as usize;
        for i in 0..w0 * h0 {
            planes[0][i] = lerpf(yv, planes[0][i] as f32, mix) as u8;
        }
        let w1 = self.planewidth[1] as usize;
        let h1 = self.planeheight[1] as usize;
        for i in 0..w1 * h1 {
            planes[1][i] = c[1] as u8;
            planes[2][i] = c[2] as u8;
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ==================================================== colortemperature

/// 8-bit entries of the `pix_fmts[]` list of `vf_colortemperature.c`.
const TEMPERATURE_FORMATS8: &[&str] = &[
    "rgb24", "bgr24", "rgba", "bgra", "argb", "abgr", "0rgb", "0bgr", "rgb0", "bgr0", "gbrp",
    "gbrap",
];

/// `saturate` from `vf_colortemperature.c`.
fn saturate(input: f32) -> f32 {
    av_clipf(input, 0.0, 1.0)
}

/// `kelvin2rgb` from `vf_colortemperature.c`.
fn kelvin2rgb(k: f32) -> [f32; 3] {
    let kelvin = k / 100.0;
    let mut rgb = [0.0f32; 3];
    if kelvin <= 66.0 {
        rgb[0] = 1.0;
        rgb[1] = saturate(0.39008157876901960784 * kelvin.ln() - 0.63184144378862745098);
    } else {
        let t = ffmax(kelvin - 60.0, 0.0);
        rgb[0] = saturate(1.29293618606274509804 * t.powf(-0.1332047592));
        rgb[1] = saturate(1.12989086089529411765 * t.powf(-0.0755148492));
    }
    if kelvin >= 66.0 {
        rgb[2] = 1.0;
    } else if kelvin <= 19.0 {
        rgb[2] = 0.0;
    } else {
        rgb[2] = saturate(0.54320678911019607843 * (kelvin - 10.0).ln() - 1.19625408914);
    }
    rgb
}

/// `vf_colortemperature.c` colortemperature (8-bit slices).
pub struct ColorTemperatureFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub temperature: f32,
    pub mix: f32,
    pub preserve: f32,
    step: usize,
    rgba_map: [u8; 4],
    format: i32,
    configured: bool,
}

impl ColorTemperatureFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            temperature: 6500.0,
            mix: 1.0,
            preserve: 0.0,
            step: 0,
            rgba_map: [0, 1, 2, 3],
            format: -1,
            configured: false,
        });
        walk_opts(args, &["temperature", "mix", "pl"], |key, val| {
            let v = parse_f64(val)?;
            match key {
                "temperature" => {
                    if !(1000.0..=40000.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.temperature = v as f32;
                }
                "mix" => {
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.mix = v as f32;
                }
                "pl" => {
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.preserve = v as f32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(s)
    }

    fn process(&self, r: f32, g: f32, b: f32, color: &[f32; 3]) -> (f32, f32, f32) {
        let mut nr = r * color[0];
        let mut ng = g * color[1];
        let mut nb = b * color[2];
        nr = lerpf(r, nr, self.mix);
        ng = lerpf(g, ng, self.mix);
        nb = lerpf(b, nb, self.mix);
        let l0 = (ffmax3(r, g, b) + ffmin3(r, g, b)) + f32::EPSILON;
        let l1 = (ffmax3(nr, ng, nb) + ffmin3(nr, ng, nb)) + f32::EPSILON;
        let l = l0 / l1;
        let r_new = nr * l;
        let g_new = ng * l;
        let b_new = nb * l;
        let nr = lerpf(nr, r_new, self.preserve);
        let ng = lerpf(ng, g_new, self.preserve);
        let nb = lerpf(nb, b_new, self.preserve);
        (nr, ng, nb)
    }
}

impl FilterInstance for ColorTemperatureFilter {
    fn name(&self) -> &str {
        "colortemperature"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, TEMPERATURE_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        check_depth8(d)?;
        self.step = d.nb_components.max(0) as usize;
        if matches!(d.name, "rgb0" | "0rgb" | "bgr0" | "0bgr") {
            self.step = 4;
        }
        self.rgba_map = fill_rgba_map(d)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let (mut planes, linesizes) = copy_planes(&f, d)?;
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        let color = kelvin2rgb(self.temperature);
        if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
            // temperature_slice8: data[0]=G, data[1]=B, data[2]=R.
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let g = planes[0][i] as f32;
                    let b = planes[1][i] as f32;
                    let r = planes[2][i] as f32;
                    let (nr, ng, nb) = self.process(r, g, b, &color);
                    planes[0][i] = av_clip_uint8(ng as i32);
                    planes[1][i] = av_clip_uint8(nb as i32);
                    planes[2][i] = av_clip_uint8(nr as i32);
                }
            }
        } else {
            // temperature_slice8p.
            let step = self.step;
            let ro = self.rgba_map[0] as usize;
            let go = self.rgba_map[1] as usize;
            let bo = self.rgba_map[2] as usize;
            let row = linesizes[0] as usize;
            for y in 0..h {
                for x in 0..w {
                    let j = y * row + x * step;
                    let g = planes[0][j + go] as f32;
                    let b = planes[0][j + bo] as f32;
                    let r = planes[0][j + ro] as f32;
                    let (nr, ng, nb) = self.process(r, g, b, &color);
                    planes[0][j + go] = av_clip_uint8(ng as i32);
                    planes[0][j + bo] = av_clip_uint8(nb as i32);
                    planes[0][j + ro] = av_clip_uint8(nr as i32);
                }
            }
        }
        Ok(make_video_output(&f, f.width, f.height, planes, &linesizes))
    }
}

// ==================================================================== factory

/// Factory for this batch.
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "colorchannelmixer" => Ok(ColorChannelMixerFilter::parse(args)? as Box<dyn FilterInstance>),
        "colorcontrast" => Ok(ColorContrastFilter::parse(args)? as Box<dyn FilterInstance>),
        "colorcorrect" => Ok(ColorCorrectFilter::parse(args)? as Box<dyn FilterInstance>),
        "colorize" => Ok(ColorizeFilter::parse(args)? as Box<dyn FilterInstance>),
        "colortemperature" => Ok(ColorTemperatureFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colorchannelmixer_options() {
        let f = ColorChannelMixerFilter::parse("").unwrap();
        assert_eq!(
            f.gains,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]
            ]
        );
        assert_eq!(f.preserve_color, P_NONE);
        assert_eq!(f.preserve_amount, 0.0);
        let f = ColorChannelMixerFilter::parse("0.5:0.25:pc=lum:pa=0.7").unwrap();
        assert_eq!(f.gains[0][0], 0.5);
        assert_eq!(f.gains[0][1], 0.25);
        assert_eq!(f.preserve_color, P_LUM);
        assert_eq!(f.preserve_amount, 0.7);
        // named constants and numeric enum values
        for (name, want) in [
            ("none", P_NONE),
            ("lum", P_LUM),
            ("max", P_MAX),
            ("avg", P_AVG),
            ("sum", P_SUM),
            ("nrm", P_NRM),
            ("pwr", P_PWR),
        ] {
            let f = ColorChannelMixerFilter::parse(&format!("pc={name}")).unwrap();
            assert_eq!(f.preserve_color, want, "{name}");
        }
        assert_eq!(
            ColorChannelMixerFilter::parse("pc=6")
                .unwrap()
                .preserve_color,
            P_PWR
        );
        assert!(ColorChannelMixerFilter::parse("pc=7").is_err());
        assert!(ColorChannelMixerFilter::parse("rr=2.5").is_err());
        assert!(ColorChannelMixerFilter::parse("rr=-2").is_ok());
        assert!(ColorChannelMixerFilter::parse("pa=1.5").is_err());
        // once a key=value pair is seen, no more positional shorthand
        assert!(ColorChannelMixerFilter::parse("rr=1:0.5").is_err());
    }

    #[test]
    fn colorchannelmixer_lut_rounding() {
        let mut f = ColorChannelMixerFilter::parse("rr=0.5:gg=0.7:bb=1.2").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 4;
        link.h = 2;
        link.format = AV_PIX_FMT_RGB24;
        f.configure(&link).unwrap();
        assert_eq!(f.lut[0][0][255], 128); // lrint(127.5) = 128 (ties to even)
        assert_eq!(f.lut[0][0][1], 0); // lrint(0.5) = 0
        assert_eq!(f.lut[1][1][255], 178); // 0.7*255 = 178.4999... -> 178
        assert_eq!(f.lut[2][2][255], 306); // 1.2*255 = 305.9999... -> 306
    }

    #[test]
    fn colorchannelmixer_formats() {
        let mut flt = ColorChannelMixerFilter::parse("").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 4;
        link.h = 2;
        for name in CCM_FORMATS8 {
            link.format = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            assert!(flt.configure(&link).is_ok(), "{name}");
        }
        link.format = AV_PIX_FMT_YUV420P;
        assert!(flt.configure(&link).is_err());
        link.format = rustmpeg_util::av_pix_fmt_from_name("rgb48le").unwrap();
        assert!(flt.configure(&link).is_err());
    }

    #[test]
    fn rgba_map_variants() {
        for (name, want) in [
            ("rgb24", [0u8, 1, 2, 3]),
            ("bgr24", [2, 1, 0, 3]),
            ("rgba", [0, 1, 2, 3]),
            ("argb", [1, 2, 3, 0]),
            ("bgra", [2, 1, 0, 3]),
            ("abgr", [3, 2, 1, 0]),
            ("0rgb", [1, 2, 3, 0]),
            ("rgb0", [0, 1, 2, 3]),
            ("0bgr", [3, 2, 1, 0]),
            ("bgr0", [2, 1, 0, 3]),
            ("gbrp", [2, 0, 1, 3]),
            ("gbrap", [2, 0, 1, 3]),
        ] {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            let d = av_pix_fmt_desc_get(fmt).unwrap();
            assert_eq!(fill_rgba_map(d).unwrap(), want, "{name}");
        }
    }

    #[test]
    fn clip_uintp2_matches_c() {
        assert_eq!(av_clip_uintp2(-1, 8), 0);
        assert_eq!(av_clip_uintp2(0, 8), 0);
        assert_eq!(av_clip_uintp2(255, 8), 255);
        assert_eq!(av_clip_uintp2(256, 8), 255);
        assert_eq!(av_clip_uintp2(330, 8), 255);
        assert_eq!(av_clip_uintp2(i32::MIN, 8), 0);
        assert_eq!(av_clip_uintp2(1023, 10), 1023);
        assert_eq!(av_clip_uintp2(1024, 10), 1023);
    }

    #[test]
    fn preserve_helpers() {
        // normalize/power of a unit vector
        assert!((normalize(255.0, 0.0, 0.0, 255.0) - 1.0).abs() < 1e-6);
        assert!((power(255.0, 0.0, 0.0, 255.0) - 1.0).abs() < 1e-6);
        // preservel with a non-positive output luminance clamps the divisor
        let (mut r, mut g, mut b) = (10.0f32, 20.0, 30.0);
        preservel(&mut r, &mut g, &mut b, 5.0, 0.0, 255.0);
        let lout = 1.0 / (255.0 * 2.0);
        assert_eq!(r, 10.0 * 5.0 / lout);
        // av_clipf keeps the C's NaN behaviour (NaN -> amin)
        assert_eq!(av_clipf(f32::NAN, 1.0, 2.0), 1.0);
        assert_eq!(av_clipf(3.0, 1.0, 2.0), 2.0);
    }

    #[test]
    fn colorcontrast_options() {
        let f = ColorContrastFilter::parse("").unwrap();
        assert_eq!((f.rc, f.gm, f.by), (0.0, 0.0, 0.0));
        assert_eq!((f.rcw, f.gmw, f.byw), (0.0, 0.0, 0.0));
        assert_eq!(f.preserve, 0.0);
        let f = ColorContrastFilter::parse("0.3:0.1:-0.2:0.5:0.3:0.2:0.7").unwrap();
        assert_eq!((f.rc, f.gm, f.by), (0.3, 0.1, -0.2));
        assert_eq!((f.rcw, f.gmw, f.byw), (0.5, 0.3, 0.2));
        assert_eq!(f.preserve, 0.7);
        assert!(ColorContrastFilter::parse("rc=1.5").is_err());
        assert!(ColorContrastFilter::parse("rcw=-0.1").is_err());
        assert!(ColorContrastFilter::parse("pl=2").is_err());
    }

    #[test]
    fn colorcontrast_zero_weights_is_identity() {
        let mut f = ColorContrastFilter::parse("rc=0.3:gm=0.1").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 2;
        link.h = 1;
        link.format = AV_PIX_FMT_RGB24;
        f.configure(&link).unwrap();
        let mut frame = AVFrame::new();
        frame.width = 2;
        frame.height = 1;
        frame.format = AV_PIX_FMT_RGB24;
        frame.buf[0] = Some(AVBuffer::from_bytes(&[10, 20, 30, 40, 50, 60]));
        frame.linesize[0] = 6;
        let out = f.filter_frame(&link, frame).unwrap();
        assert_eq!(out.plane(0), &[10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn colorcorrect_options() {
        let f = ColorCorrectFilter::parse("").unwrap();
        assert_eq!((f.rl, f.bl, f.rh, f.bh), (0.0, 0.0, 0.0, 0.0));
        assert_eq!(f.saturation, 1.0);
        assert_eq!(f.analyze, MANUAL);
        let f = ColorCorrectFilter::parse("0.2:-0.1:0.3:-0.4:1.5:minmax").unwrap();
        assert_eq!((f.rl, f.bl, f.rh, f.bh), (0.2, -0.1, 0.3, -0.4));
        assert_eq!(f.saturation, 1.5);
        assert_eq!(f.analyze, MINMAX);
        assert_eq!(
            ColorCorrectFilter::parse("analyze=3").unwrap().analyze,
            MEDIAN
        );
        assert!(ColorCorrectFilter::parse("rl=1.5").is_err());
        assert!(ColorCorrectFilter::parse("saturation=-4").is_err());
        assert!(ColorCorrectFilter::parse("analyze=4").is_err());
    }

    #[test]
    fn colorcorrect_median_analysis() {
        let f = ColorCorrectFilter::parse("analyze=median").unwrap();
        // 4 pixels: u = 10,10,20,30 -> half_size 2 -> median 10
        let planes = vec![vec![0u8; 4], vec![10, 10, 20, 30], vec![40, 50, 60, 70]];
        let ret = f.analyze_median(&planes, 2, 2);
        assert_eq!(ret[0], ret[2]);
        assert_eq!(ret[1], ret[3]);
        assert!((ret[0] - (10.0 / 255.0 - 0.5)).abs() < 1e-7);
        assert!((ret[1] - (50.0 / 255.0 - 0.5)).abs() < 1e-7);
    }

    #[test]
    fn colorize_options_and_color() {
        let f = ColorizeFilter::parse("").unwrap();
        assert_eq!(
            (f.hue, f.saturation, f.lightness, f.mix),
            (0.0, 0.5, 0.5, 1.0)
        );
        let f = ColorizeFilter::parse("120:0.5:0.2:0.8").unwrap();
        assert_eq!(
            (f.hue, f.saturation, f.lightness, f.mix),
            (120.0, 0.5, 0.2, 0.8)
        );
        // saturation 0: r=g=b=l, yuv of a gray is (l*219-ish, 128, 128)
        let f = ColorizeFilter::parse("hue=0:saturation=0:lightness=0.5").unwrap();
        let c = f.target_color();
        // 0.5 * 255 = 127.5 truncates to 127 (the +0.5 bias is inside the scale)
        assert_eq!((c[1], c[2]), (127, 127));
        assert_eq!(c[0], (0.5 * 219.0 / 255.0 * 255.0) as i32);
        assert!(ColorizeFilter::parse("hue=361").is_err());
        assert!(ColorizeFilter::parse("saturation=2").is_err());
        assert!(ColorizeFilter::parse("mix=-1").is_err());
    }

    #[test]
    fn colortemperature_options() {
        let f = ColorTemperatureFilter::parse("").unwrap();
        assert_eq!((f.temperature, f.mix, f.preserve), (6500.0, 1.0, 0.0));
        let f = ColorTemperatureFilter::parse("8000:0.5:0.25").unwrap();
        assert_eq!((f.temperature, f.mix, f.preserve), (8000.0, 0.5, 0.25));
        assert!(ColorTemperatureFilter::parse("temperature=999").is_err());
        assert!(ColorTemperatureFilter::parse("temperature=40001").is_err());
        assert!(ColorTemperatureFilter::parse("mix=1.5").is_err());
        assert!(ColorTemperatureFilter::parse("pl=-0.5").is_err());
    }

    #[test]
    fn kelvin_color_curves() {
        // below 1900K the blue channel is fully off
        assert_eq!(kelvin2rgb(1000.0)[2], 0.0);
        // at 6600K (kelvin = 66) the first branch ends: red = blue = 1
        let c = kelvin2rgb(6600.0);
        assert_eq!(c[0], 1.0);
        assert_eq!(c[2], 1.0);
        // above 6600K red comes from the pow branch and is clipped
        let c = kelvin2rgb(40000.0);
        assert!((0.0..=1.0).contains(&c[0]));
        assert!((0.0..=1.0).contains(&c[1]));
        assert_eq!(c[2], 1.0);
    }

    #[test]
    fn create_filter_names() {
        for spec in [
            "colorchannelmixer",
            "colorcontrast",
            "colorcorrect",
            "colorize",
            "colortemperature",
        ] {
            let f = create_filter(spec).unwrap_or_else(|_| panic!("{spec}"));
            assert_eq!(f.name(), spec);
        }
        assert!(create_filter("nope").is_err());
        assert!(create_filter("colorize=bogus=1").is_err());
    }
}
