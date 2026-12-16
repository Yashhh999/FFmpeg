//! Filter batch 8: boxblur, lut/lutrgb, maskedmerge, smartblur (wave-58).
//!
//! * `boxblur`    — libavfilter/boxblur.c + vf_boxblur.c (sliding-window box
//!   blur with the C `inv`/`sum>>16` rounding, per-plane radius/power)
//! * `lut`/`lutrgb` — libavfilter/vf_lut.c (per-component 8/16-bit LUT built
//!   from an av_expr expression; the expression engine is the av_expr port in
//!   [`crate::filters6`])
//! * `maskedmerge`  — libavfilter/vf_maskedmerge.c (three inputs, per-plane
//!   integer merge `(base*(max-mask) + overlay*mask + half) / max`)
//! * `smartblur`   — libavfilter/vf_smartblur.c (Gaussian kernel through
//!   swscale's fixed-point separable scaler + per-pixel threshold blending)
//!
//! Options follow the upstream AVOption tables (names, aliases, defaults,
//! ranges). Arithmetic mirrors the C templates: i32 sliding sums for boxblur,
//! the exact integer/fixed-point paths for lut and maskedmerge, and the
//! swscale 14-bit horizontal / 12-bit vertical coefficient quantization for
//! smartblur.
//!
//! # Documented limits
//!
//! * `boxblur`: upstream negotiates only planar formats (or single-plane
//!   gray), so packed `rgb24` is converted by the CLI's auto-inserted
//!   `scale` to `gbrp` before the filter; the port matches C and the tests
//!   cover `gbrp` as the RGB path. For 16-bit samples the C sliding `sum` is
//!   `int` and can overflow (UB; x86 wraps) - the port wraps identically.
//! * `lut`/`lutrgb`: `minval`, `maxval`, `negval`, `clipval` and the 3-arg
//!   `clip()` are expression variables/functions from vf_lut.c, not
//!   AVOptions. `gammaval()`/`gammaval709()` are expanded into equivalent
//!   builtin expressions; upstream evaluates the argument once, so stateful
//!   arguments (`st`, `random`) would differ. `lutyuv` is not exposed. The C
//!   `(int)res` cast is UB for out-of-range doubles; Rust saturates.
//! * `maskedmerge`: upstream 9.1 has only the `planes` option (the third
//!   input is the mask; there is no mask expression). The framesync
//!   three-input model is adapted to [`MaskedMergeFilter::merge_frames`];
//!   all inputs must share one pixel format. The 16-bit merge sum wraps in
//!   u32 exactly like C.
//! * `smartblur`: `luma/chroma/alpha_threshold` are int AVOptions upstream
//!   (not expressions). The blur reproduces swscale's same-size gray8 path:
//!   Gaussian vector -> 14-bit horizontal / 12-bit vertical `initFilter`
//!   quantization (sign-aware `ROUNDED_DIV`, border coefficient folding),
//!   `hScale8To15_c` then `yuv2planeX_8_c` with the constant 64 dither.
//!   Only upstream's 8-bit YUV/gray formats are negotiated.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::filters6::Expr;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, PixDesc, av_clip, av_clip_uint8, av_pix_fmt_desc_get};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args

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

/// `key=value` with an identifier key (upstream `is_key_char`: alnum, '-',
/// '_', '/', '.'), split on the first '=' outside quotes.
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
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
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

fn parse_i32(s: &str) -> Result<i32, i32> {
    strip_quotes(s).trim().parse::<i32>().map_err(|_| EINVAL)
}

fn parse_f32(s: &str) -> Result<f32, i32> {
    strip_quotes(s).trim().parse::<f32>().map_err(|_| EINVAL)
}

/// Walk `args` segment by segment; bare segments consume `positional` in
/// AVOption declaration order (avfilter's shorthand convention).
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    for seg in split_segments(args.trim()) {
        if seg.trim().is_empty() {
            pos += 1;
            continue;
        }
        let (key, val) = match segment_kv(&seg) {
            Some((k, v)) => (k, v),
            None => {
                let k = *positional.get(pos).ok_or(EINVAL)?;
                pos += 1;
                (k.to_string(), strip_quotes(&seg))
            }
        };
        set(&key, &val)?;
    }
    Ok(())
}

// ---------------------------------------------------------- frame plumbing

fn plane_count(d: &PixDesc) -> usize {
    let mut n = 1usize;
    for c in 0..d.nb_components.max(0) as usize {
        n = n.max(d.comp[c].plane as usize + 1);
    }
    n
}

fn is_alpha_plane(d: &PixDesc, p: usize) -> bool {
    d.nb_components >= 4 && d.comp[3].plane as usize == p
}

fn plane_dims(d: &PixDesc, w: i32, h: i32, p: usize) -> (usize, usize) {
    let (mut pw, mut ph) = (w.max(0) as usize, h.max(0) as usize);
    if p > 0 && !is_alpha_plane(d, p) {
        if d.log2_chroma_w > 0 {
            pw = ((w as usize) + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = ((h as usize) + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

fn checked_mul(a: usize, b: usize) -> Result<usize, i32> {
    a.checked_mul(b).ok_or(AVERROR_INVALIDDATA)
}

/// Validated view of one plane.
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    bps: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 || f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let depth = d.comp[p.min(3)].depth;
    if depth <= 0 || depth > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    let bps = ((depth + 7) / 8) as usize;
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let row = checked_mul(pw, bps)?;
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 { row } else { ls_raw as usize };
    if linesize < row {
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
    Ok(VPlane {
        data,
        linesize,
        pw,
        ph,
        bps,
    })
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

fn ceil_rshift(v: i32, s: i32) -> usize {
    if s <= 0 {
        v.max(0) as usize
    } else {
        ((v.max(0) as usize) + (1usize << s) - 1) >> s
    }
}

fn read_smp(b: &[u8], off: usize, bps: usize) -> i32 {
    match bps {
        1 => b[off] as i32,
        2 => u16::from_le_bytes([b[off], b[off + 1]]) as i32,
        4 => u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as i32,
        _ => 0,
    }
}

fn write_smp(b: &mut [u8], off: usize, bps: usize, v: i32) {
    match bps {
        1 => b[off] = v as u8,
        2 => b[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes()),
        4 => b[off..off + 4].copy_from_slice(&(v as u32).to_le_bytes()),
        _ => {}
    }
}

// ================================================================== boxblur

/// One box-blur pass over `len` samples (`BLUR` macro from boxblur.c).
fn blur_pass(src: &[u8], len: usize, radius: usize, bps: usize) -> Vec<u8> {
    let length = radius * 2 + 1;
    let inv = (((1i64 << 16) + (length as i64) / 2) / length as i64) as i32;
    let get = |i: usize| read_smp(src, i * bps, bps);
    let mut sum: i32 = get(radius);
    for x in 0..radius {
        sum = sum.wrapping_add(get(x) << 1);
    }
    sum = sum.wrapping_mul(inv).wrapping_add(1 << 15);
    let mut dst = vec![0u8; len * bps];
    let mut x = 0usize;
    while x <= radius {
        sum = sum.wrapping_add((get(radius + x) - get(radius - x)).wrapping_mul(inv));
        write_smp(&mut dst, x * bps, bps, sum >> 16);
        x += 1;
    }
    while x < len - radius {
        sum = sum.wrapping_add((get(radius + x) - get(x - radius - 1)).wrapping_mul(inv));
        write_smp(&mut dst, x * bps, bps, sum >> 16);
        x += 1;
    }
    while x < len {
        sum = sum
            .wrapping_add((get(2 * len - radius - x - 1) - get(x - radius - 1)).wrapping_mul(inv));
        write_smp(&mut dst, x * bps, bps, sum >> 16);
        x += 1;
    }
    dst
}

/// `blur_power`: `power` chained box passes over a contiguous sample run.
fn blur_power(src: &[u8], len: usize, radius: usize, power: i32, bps: usize) -> Vec<u8> {
    if radius == 0 || power == 0 {
        return src.to_vec();
    }
    let mut cur = blur_pass(src, len, radius, bps);
    for _ in 1..power {
        cur = blur_pass(&cur, len, radius, bps);
    }
    cur
}

fn hblur(
    dst: &mut [u8],
    dst_ls: usize,
    src: &[u8],
    src_ls: usize,
    w: usize,
    h: usize,
    radius: usize,
    power: i32,
    bps: usize,
) {
    if w == 0 {
        return;
    }
    for y in 0..h {
        let s = y * src_ls;
        let o = y * dst_ls;
        let out = blur_power(&src[s..s + w * bps], w, radius, power, bps);
        dst[o..o + w * bps].copy_from_slice(&out);
    }
}

fn vblur(dst: &mut [u8], ls: usize, w: usize, h: usize, radius: usize, power: i32, bps: usize) {
    if h == 0 {
        return;
    }
    let mut col = vec![0u8; h * bps];
    for x in 0..w {
        let off = x * bps;
        for y in 0..h {
            let o = y * ls + off;
            col[y * bps..(y + 1) * bps].copy_from_slice(&dst[o..o + bps]);
        }
        let out = blur_power(&col, h, radius, power, bps);
        for y in 0..h {
            let o = y * ls + off;
            dst[o..o + bps].copy_from_slice(&out[y * bps..(y + 1) * bps]);
        }
    }
}

/// `vf_boxblur.c` boxblur.
pub struct BoxBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub luma_radius_expr: String,
    pub luma_power: i32,
    pub chroma_radius_expr: Option<String>,
    pub chroma_power: i32,
    pub alpha_radius_expr: Option<String>,
    pub alpha_power: i32,
    radius: [i32; 4],
    power: [i32; 4],
    hsub: i32,
    vsub: i32,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl BoxBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma_radius_expr: "2".to_string(),
            luma_power: 2,
            chroma_radius_expr: None,
            chroma_power: -1,
            alpha_radius_expr: None,
            alpha_power: -1,
            radius: [0; 4],
            power: [0; 4],
            hsub: 0,
            vsub: 0,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = [
            "luma_radius",
            "luma_power",
            "chroma_radius",
            "chroma_power",
            "alpha_radius",
            "alpha_power",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "luma_radius" | "lr" => s.luma_radius_expr = val.to_string(),
                "luma_power" | "lp" => {
                    let v = parse_i32(val)?;
                    if v < 0 {
                        return Err(EINVAL);
                    }
                    s.luma_power = v;
                }
                "chroma_radius" | "cr" => s.chroma_radius_expr = Some(val.to_string()),
                "chroma_power" | "cp" => {
                    let v = parse_i32(val)?;
                    if v < -1 {
                        return Err(EINVAL);
                    }
                    s.chroma_power = v;
                }
                "alpha_radius" | "ar" => s.alpha_radius_expr = Some(val.to_string()),
                "alpha_power" | "ap" => {
                    let v = parse_i32(val)?;
                    if v < -1 {
                        return Err(EINVAL);
                    }
                    s.alpha_power = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        // query_formats(): reject hwaccel/bitstream/palette, depth > 16,
        // non-planar multi-component, and big-endian on a little-endian host.
        if d.flags & (AV_PIX_FMT_FLAG_HWACCEL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            return false;
        }
        if d.flags & AV_PIX_FMT_FLAG_BE != 0 && d.comp[0].depth != 8 {
            return false;
        }
        d.comp[0].depth <= 16 && (d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 || d.nb_components == 1)
    }

    /// `config_input` + `ff_boxblur_eval_filter_params`.
    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        if w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        let cw = w >> self.hsub;
        let ch = h >> self.vsub;

        if self.chroma_radius_expr.is_none() {
            self.chroma_radius_expr = Some(self.luma_radius_expr.clone());
        }
        if self.chroma_power < 0 {
            self.chroma_power = self.luma_power;
        }
        if self.alpha_radius_expr.is_none() {
            self.alpha_radius_expr = Some(self.luma_radius_expr.clone());
        }
        if self.alpha_power < 0 {
            self.alpha_power = self.luma_power;
        }

        let names = ["w", "h", "cw", "ch", "hsub", "vsub"];
        let cv = [
            w as f64,
            h as f64,
            cw as f64,
            ch as f64,
            (1i32 << self.hsub) as f64,
            (1i32 << self.vsub) as f64,
        ];
        let eval_radius = |expr: &str| -> Result<i32, i32> {
            let mut e = Expr::parse(expr, &names)?;
            let res = e.eval(&cv);
            Ok(res as i32)
        };
        let lr = eval_radius(&self.luma_radius_expr)?;
        let cr = eval_radius(self.chroma_radius_expr.as_deref().ok_or(EINVAL)?)?;
        let ar = eval_radius(self.alpha_radius_expr.as_deref().ok_or(EINVAL)?)?;

        let check = |radius: i32, ww: i32, hh: i32| -> Result<(), i32> {
            if radius < 0 || 2 * radius >= ww.min(hh) {
                return Err(EINVAL);
            }
            Ok(())
        };
        check(lr, w, h)?;
        check(cr, cw, ch)?;
        check(ar, w, h)?;

        self.radius = [lr, cr, cr, ar];
        self.power = [
            self.luma_power,
            self.chroma_power,
            self.chroma_power,
            self.alpha_power,
        ];
        self.format = format;
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for BoxBlurFilter {
    fn name(&self) -> &str {
        "boxblur"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        if !self.configured
            || self.format != f.format
            || self.width != f.width
            || self.height != f.height
        {
            self.setup(f.format, f.width, f.height)?;
        }
        let bps = ((d.comp[0].depth + 7) / 8) as usize;
        let mut out_planes = Vec::new();
        let mut out_ls = Vec::new();
        for plane in 0..4 {
            if f.buf[plane].is_none() || f.linesize[plane] == 0 {
                break;
            }
            let pw = if plane == 1 || plane == 2 {
                ceil_rshift(f.width, self.hsub)
            } else {
                f.width.max(0) as usize
            };
            let ph = if plane == 1 || plane == 2 {
                ceil_rshift(f.height, self.vsub)
            } else {
                f.height.max(0) as usize
            };
            let row = checked_mul(pw, bps)?;
            let ls_raw = f.linesize[plane];
            if ls_raw < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let src_ls = if ls_raw == 0 { row } else { ls_raw as usize };
            let need = if ph == 0 {
                0
            } else {
                (ph - 1)
                    .checked_mul(src_ls)
                    .and_then(|v| v.checked_add(row))
                    .ok_or(AVERROR_INVALIDDATA)?
            };
            if src_ls < row || f.plane(plane).len() < need {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut dst = vec![0u8; checked_mul(row, ph)?];
            hblur(
                &mut dst,
                row,
                f.plane(plane),
                src_ls,
                pw,
                ph,
                self.radius[plane] as usize,
                self.power[plane],
                bps,
            );
            vblur(
                &mut dst,
                row,
                pw,
                ph,
                self.radius[plane] as usize,
                self.power[plane],
                bps,
            );
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(
            &f, f.width, f.height, out_planes, &out_ls,
        ))
    }
}

// ======================================================================= lut

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LutKind {
    Lut,
    LutRgb,
}

fn lut_bits_per_pixel(d: &PixDesc) -> i32 {
    let mut bits = 0i32;
    let log2_pixels = d.log2_chroma_w + d.log2_chroma_h;
    for c in 0..d.nb_components.max(0) as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += d.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// `ff_fill_rgba_map` (drawutils.c `fill_map`): RGBA color index -> component.
fn rgba_map(d: &PixDesc) -> [usize; 4] {
    let mut map = [0usize; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        map[0] = d.comp[0].plane as usize;
        map[1] = d.comp[1].plane as usize;
        map[2] = d.comp[2].plane as usize;
        map[3] = if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
            d.comp[3].plane as usize
        } else {
            3
        };
    } else {
        let db = ((d.comp[0].depth + 7) / 8).max(1) as i32;
        let mut had0 = false;
        for i in 0..d.nb_components.max(0) as usize {
            let pos = (d.comp[i].offset / db) as usize;
            had0 |= pos == 0;
            map[i] = pos;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    map
}

fn lut_is_yuv_fmt(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_YUV420P
            | AV_PIX_FMT_YUV422P
            | AV_PIX_FMT_YUV444P
            | AV_PIX_FMT_YUV410P
            | AV_PIX_FMT_YUV411P
            | AV_PIX_FMT_YUV440P
            | AV_PIX_FMT_YUVA420P
            | AV_PIX_FMT_YUVA422P
            | AV_PIX_FMT_YUVA444P
            | AV_PIX_FMT_YUVJ420P
            | AV_PIX_FMT_YUVJ444P
            | AV_PIX_FMT_YUV420P10LE
            | AV_PIX_FMT_YUV422P10LE
            | AV_PIX_FMT_YUV444P10LE
    )
}

fn lut_is_rgb_fmt(fmt: i32) -> bool {
    matches!(
        fmt,
        AV_PIX_FMT_RGB24
            | AV_PIX_FMT_BGR24
            | AV_PIX_FMT_RGBA
            | AV_PIX_FMT_ARGB
            | AV_PIX_FMT_ABGR
            | AV_PIX_FMT_BGRA
            | AV_PIX_FMT_GBRP
            | AV_PIX_FMT_GBRAP
            | AV_PIX_FMT_GBRP10LE
            | AV_PIX_FMT_GBRP16LE
            | AV_PIX_FMT_GBRAP10LE
            | AV_PIX_FMT_GBRAP16LE
            | AV_PIX_FMT_RGB48LE
    )
}

fn lut_is_gray_fmt(fmt: i32) -> bool {
    matches!(fmt, AV_PIX_FMT_GRAY8 | AV_PIX_FMT_GRAY16LE)
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Expand vf_lut's custom one-argument functions (`gammaval`,
/// `gammaval709`) into equivalent builtin expressions, then hand the result
/// to the shared av_expr port. Upstream evaluates the argument once; the
/// expansion repeats it, so stateful arguments (`st`, `random`) would differ
/// (documented limitation).
fn rewrite_lut_funcs(s: &str) -> String {
    let b = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(s.len());
    let mut i = 0usize;
    while i < b.len() {
        if !s.is_char_boundary(i) {
            out.push(b[i]);
            i += 1;
            continue;
        }
        let rest = &s[i..];
        let is709 = rest.starts_with("gammaval709");
        let isgam = !is709 && rest.starts_with("gammaval");
        if (is709 || isgam) && (i == 0 || !is_ident_byte(b[i - 1])) {
            let name_len = if is709 { 11 } else { 8 };
            let after = i + name_len;
            if b.get(after) == Some(&b'(') {
                let mut depth = 0i32;
                let mut j = after;
                while j < b.len() {
                    match b[j] {
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                if j < b.len() {
                    let arg = rewrite_lut_funcs(&s[after + 1..j]);
                    let expanded = if is709 {
                        let lvl = "((clipval-minval)/(maxval-minval))";
                        format!(
                            "(if(lt({lvl},0.018),4.5*{lvl},1.099*pow({lvl},1.0/({arg}))-0.099)*(maxval-minval)+minval)"
                        )
                    } else {
                        format!(
                            "(pow((clipval-minval)/(maxval-minval),{arg})*(maxval-minval)+minval)"
                        )
                    };
                    out.extend_from_slice(expanded.as_bytes());
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

/// `vf_lut.c` lut/lutrgb.
pub struct LutFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: LutKind,
    comp_expr_str: [String; 4],
    lut: Vec<Vec<u16>>,
    is_rgb: bool,
    is_planar: bool,
    is_16bit: bool,
    step: usize,
    hsub: i32,
    vsub: i32,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl LutFilter {
    pub fn parse(args: &str, kind: LutKind) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind,
            comp_expr_str: [
                "clipval".to_string(),
                "clipval".to_string(),
                "clipval".to_string(),
                "clipval".to_string(),
            ],
            lut: vec![vec![0u16; 65536]; 4],
            is_rgb: false,
            is_planar: false,
            is_16bit: false,
            step: 0,
            hsub: 0,
            vsub: 0,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = ["c0", "c1", "c2", "c3", "y", "u", "v", "r", "g", "b", "a"];
        walk_opts(args, &positional, |key, val| {
            let idx = match key {
                "c0" | "y" | "r" => 0,
                "c1" | "u" | "g" => 1,
                "c2" | "v" | "b" => 2,
                "c3" | "a" => 3,
                _ => return Err(EINVAL),
            };
            s.comp_expr_str[idx] = val.to_string();
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        let is_rgb = lut_is_rgb_fmt(format);
        let is_yuv = lut_is_yuv_fmt(format);
        let is_gray = lut_is_gray_fmt(format);
        match self.kind {
            LutKind::LutRgb => {
                if !is_rgb {
                    return Err(EINVAL);
                }
            }
            LutKind::Lut => {
                if !is_rgb && !is_yuv && !is_gray {
                    return Err(EINVAL);
                }
            }
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.is_16bit = d.comp[0].depth > 8;
        self.is_rgb = is_rgb;
        self.is_planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        if is_rgb && !self.is_planar {
            let mut step = (lut_bits_per_pixel(d) >> 3) as usize;
            if self.is_16bit {
                step >>= 1;
            }
            self.step = step;
        }

        let depth = d.comp[0].depth;
        let mut min = [0i32; 4];
        let mut max = [0i32; 4];
        if is_yuv {
            min[0] = 16 * (1 << (d.comp[0].depth - 8));
            min[1] = 16 * (1 << (d.comp[1].depth - 8));
            min[2] = 16 * (1 << (d.comp[2].depth - 8));
            min[3] = 0;
            max[0] = 235 * (1 << (d.comp[0].depth - 8));
            max[1] = 240 * (1 << (d.comp[1].depth - 8));
            max[2] = 240 * (1 << (d.comp[2].depth - 8));
            max[3] = (1 << depth) - 1;
        } else if format == AV_PIX_FMT_RGB48LE {
            min = [0; 4];
            max = [65535; 4];
        } else {
            min = [0; 4];
            let m = 255 * (1 << (depth - 8));
            max = [m; 4];
        }

        let names = ["w", "h", "val", "maxval", "minval", "negval", "clipval"];
        let map = rgba_map(d);
        let nb_components = d.nb_components.max(0) as usize;
        for color in 0..nb_components {
            let comp = if is_rgb { map[color] } else { color };
            let mut expr = Expr::parse(&rewrite_lut_funcs(&self.comp_expr_str[color]), &names)?;
            let mut var = [0f64; 7];
            var[0] = w as f64;
            var[1] = h as f64;
            var[3] = max[color] as f64;
            var[4] = min[color] as f64;
            for val in 0..65536i32 {
                var[2] = val as f64;
                var[5] = av_clip(min[color] + max[color] - val, min[color], max[color]) as f64;
                var[6] = av_clip(val, min[color], max[color]) as f64;
                let res = expr.eval(&var);
                if res.is_nan() {
                    return Err(EINVAL);
                }
                self.lut[comp][val as usize] = av_clip(res as i32, 0, max[3]) as u16;
            }
        }
        self.format = format;
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }

    fn ensure(&mut self, f: &AVFrame) -> Result<(), i32> {
        if !self.configured
            || self.format != f.format
            || self.width != f.width
            || self.height != f.height
        {
            self.setup(f.format, f.width, f.height)?;
        }
        Ok(())
    }
}

impl FilterInstance for LutFilter {
    fn name(&self) -> &str {
        match self.kind {
            LutKind::Lut => "lut",
            LutKind::LutRgb => "lutrgb",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        self.ensure(&f)?;
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut out_planes = Vec::new();
        let mut out_ls = Vec::new();
        if self.is_rgb && !self.is_planar {
            // packed
            let bps = if self.is_16bit { 2 } else { 1 };
            let step = self.step;
            if step == 0 || f.buf[0].is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            let row = checked_mul(f.width.max(0) as usize, step * bps)?;
            let ls_raw = f.linesize[0];
            if ls_raw < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let src_ls = if ls_raw == 0 { row } else { ls_raw as usize };
            if src_ls < row || f.plane(0).len() < row.saturating_mul(f.height.max(1) as usize) {
                return Err(AVERROR_INVALIDDATA);
            }
            let h = f.height.max(0) as usize;
            let w = f.width.max(0) as usize;
            let mut dst = vec![0u8; checked_mul(row, h)?];
            let src = f.plane(0);
            for y in 0..h {
                let s = y * src_ls;
                let o = y * row;
                for x in 0..w {
                    let so = s + x * step * bps;
                    let dofs = o + x * step * bps;
                    for k in (0..step).rev() {
                        if bps == 1 {
                            dst[dofs + k] = self.lut[k][src[so + k] as usize] as u8;
                        } else {
                            let v = self.lut[k][u16::from_le_bytes([
                                src[so + 2 * k],
                                src[so + 2 * k + 1],
                            ]) as usize];
                            dst[dofs + 2 * k..dofs + 2 * k + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        } else {
            // planar (also the single-plane gray path)
            let bps = ((d.comp[0].depth + 7) / 8) as usize;
            for plane in 0..4 {
                if f.buf[plane].is_none() || f.linesize[plane] == 0 {
                    break;
                }
                let pl = get_plane(&f, plane, d)?;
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
                let h = ceil_rshift(f.height, vsub);
                let w = ceil_rshift(f.width, hsub);
                let row = checked_mul(w, bps)?;
                let mut dst = vec![0u8; checked_mul(row, h)?];
                for y in 0..h {
                    let s = y * pl.linesize;
                    let o = y * row;
                    for x in 0..w {
                        if bps == 1 {
                            dst[o + x] = self.lut[plane][pl.data[s + x] as usize] as u8;
                        } else {
                            let v = self.lut[plane][u16::from_le_bytes([
                                pl.data[s + 2 * x],
                                pl.data[s + 2 * x + 1],
                            ]) as usize];
                            dst[o + 2 * x..o + 2 * x + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
                out_planes.push(dst);
            }
        }
        Ok(make_video_output(
            &f, f.width, f.height, out_planes, &out_ls,
        ))
    }
}

// ============================================================== maskedmerge
/// `vf_maskedmerge.c` maskedmerge (three video inputs: base, overlay, mask).
///
/// The upstream filter is a framesync filter with three input pads; the
/// crate's [`FilterInstance`] model is single-input, so [`Self::merge_frames`]
/// is the 1:1 port, and `filter_frame` merges `base` using the overlay/mask
/// stored by [`Self::set_overlay`]/[`Self::set_mask`].
pub struct MaskedMergeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub planes: i32,
    width: [usize; 4],
    height: [usize; 4],
    nb_planes: usize,
    half: i32,
    depth: i32,
    max: i32,
    overlay: Option<AVFrame>,
    mask: Option<AVFrame>,
    format: i32,
    frame_w: i32,
    frame_h: i32,
    configured: bool,
}

impl MaskedMergeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![
                FilterPad::new("base", MEDIA_VIDEO),
                FilterPad::new("overlay", MEDIA_VIDEO),
                FilterPad::new("mask", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            planes: 0xF,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            half: 0,
            depth: 8,
            max: 255,
            overlay: None,
            mask: None,
            format: -1,
            frame_w: 0,
            frame_h: 0,
            configured: false,
        };
        let positional = ["planes"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "planes" => {
                    let v = parse_i32(val)?;
                    if !(0..=0xF).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.planes = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    pub fn set_overlay(&mut self, f: AVFrame) {
        self.overlay = Some(f);
    }

    pub fn set_mask(&mut self, f: AVFrame) {
        self.mask = Some(f);
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.nb_planes = plane_count(d);
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        self.height[1] = ceil_rshift(h, vsub);
        self.height[2] = self.height[1];
        self.height[0] = h.max(0) as usize;
        self.height[3] = self.height[0];
        self.width[1] = ceil_rshift(w, hsub);
        self.width[2] = self.width[1];
        self.width[0] = w.max(0) as usize;
        self.width[3] = self.width[0];
        self.depth = d.comp[0].depth;
        self.max = (1i32 << self.depth) - 1;
        self.half = self.max / 2;
        self.format = format;
        self.frame_w = w;
        self.frame_h = h;
        self.configured = true;
        Ok(())
    }

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BITSTREAM
                | AV_PIX_FMT_FLAG_PALETTE)
            != 0
        {
            return false;
        }
        let depth = d.comp[0].depth;
        let flt = d.flags & AV_PIX_FMT_FLAG_FLOAT != 0;
        if flt {
            if depth != 32 {
                return false;
            }
        } else if !(8..=16).contains(&depth) {
            return false;
        }
        if !(1..=4).contains(&d.nb_components) {
            return false;
        }
        // Every upstream maskedmerge format is planar (or single-plane gray
        // / grayf32); packed multi-component formats are not in pix_fmts.
        let mut seen = [false; 4];
        for c in 0..d.nb_components.max(0) as usize {
            let p = d.comp[c].plane;
            if p < 0 || p >= 4 || seen[p as usize] {
                return false;
            }
            seen[p as usize] = true;
        }
        true
    }

    /// One plane of the C `MASKEDMERGE` template.
    fn merge_plane(
        &self,
        base: &[u8],
        base_ls: usize,
        overlay: &[u8],
        overlay_ls: usize,
        mask: &[u8],
        mask_ls: usize,
        dst: &mut [u8],
        dst_ls: usize,
        w: usize,
        h: usize,
    ) {
        if self.depth == 8 {
            for y in 0..h {
                let b = &base[y * base_ls..];
                let o = &overlay[y * overlay_ls..];
                let m = &mask[y * mask_ls..];
                let drow = &mut dst[y * dst_ls..];
                for x in 0..w {
                    let invm = 255u16 - m[x] as u16;
                    let r = (b[x] as u16 * invm) + (m[x] as u16 * o[x] as u16 + 127u16);
                    drow[x] = (r / 255) as u8;
                }
            }
        } else if self.depth <= 16 {
            let max = self.max as u32;
            let half = self.half as u32;
            for y in 0..h {
                let b = &base[y * base_ls..];
                let o = &overlay[y * overlay_ls..];
                let m = &mask[y * mask_ls..];
                let drow = &mut dst[y * dst_ls..];
                for x in 0..w {
                    let bi = u16::from_le_bytes([b[2 * x], b[2 * x + 1]]) as u32;
                    let oi = u16::from_le_bytes([o[2 * x], o[2 * x + 1]]) as u32;
                    let mi = u16::from_le_bytes([m[2 * x], m[2 * x + 1]]) as u32;
                    let invm = max - mi;
                    let r = (bi.wrapping_mul(invm))
                        .wrapping_add(oi.wrapping_mul(mi).wrapping_add(half))
                        / max;
                    let v = (r as u16).to_le_bytes();
                    drow[2 * x] = v[0];
                    drow[2 * x + 1] = v[1];
                }
            }
        } else {
            for y in 0..h {
                let b = &base[y * base_ls..];
                let o = &overlay[y * overlay_ls..];
                let m = &mask[y * mask_ls..];
                let drow = &mut dst[y * dst_ls..];
                for x in 0..w {
                    let bf =
                        f32::from_le_bytes([b[4 * x], b[4 * x + 1], b[4 * x + 2], b[4 * x + 3]]);
                    let of =
                        f32::from_le_bytes([o[4 * x], o[4 * x + 1], o[4 * x + 2], o[4 * x + 3]]);
                    let mf =
                        f32::from_le_bytes([m[4 * x], m[4 * x + 1], m[4 * x + 2], m[4 * x + 3]]);
                    let invm = 1.0f32 - mf;
                    let r = bf * invm + mf * of + 0.0f32;
                    drow[4 * x..4 * x + 4].copy_from_slice(&r.to_le_bytes());
                }
            }
        }
    }

    /// Merge one triplet of frames (all same size/format).
    pub fn merge_frames(
        &mut self,
        base: &AVFrame,
        overlay: &AVFrame,
        mask: &AVFrame,
    ) -> Result<AVFrame, i32> {
        if base.width != overlay.width
            || base.height != overlay.height
            || base.width != mask.width
            || base.height != mask.height
        {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(base.format).ok_or(AVERROR_INVALIDDATA)?;
        if base.format != overlay.format || base.format != mask.format {
            return Err(EINVAL);
        }
        if !self.configured
            || self.format != base.format
            || self.frame_w != base.width
            || self.frame_h != base.height
        {
            self.setup(base.format, base.width, base.height)?;
        }
        let mut out_planes = Vec::new();
        let mut out_ls = Vec::new();
        for p in 0..self.nb_planes {
            let bp = get_plane(base, p, d)?;
            let op = get_plane(overlay, p, d)?;
            let mp = get_plane(mask, p, d)?;
            let w = self.width[p.min(3)];
            let h = self.height[p.min(3)];
            let row = checked_mul(w, bp.bps)?;
            let mut dst = vec![0u8; checked_mul(row, h)?];
            if (1 << p) & self.planes != 0 {
                self.merge_plane(
                    bp.data,
                    bp.linesize,
                    op.data,
                    op.linesize,
                    mp.data,
                    mp.linesize,
                    &mut dst,
                    row,
                    w,
                    h,
                );
            } else {
                for y in 0..h {
                    dst[y * row..y * row + row]
                        .copy_from_slice(&bp.data[y * bp.linesize..y * bp.linesize + row]);
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(
            base,
            base.width,
            base.height,
            out_planes,
            &out_ls,
        ))
    }
}

impl FilterInstance for MaskedMergeFilter {
    fn name(&self) -> &str {
        "maskedmerge"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, base: AVFrame) -> Result<AVFrame, i32> {
        let overlay = self.overlay.clone().ok_or(EINVAL)?;
        let mask = self.mask.clone().ok_or(EINVAL)?;
        self.merge_frames(&base, &overlay, &mask)
    }
}

// ================================================================ smartblur

/// A fixed-point 1D filter produced by swscale's `initFilter` for the
/// same-size gray8 scaling path.
struct SwsKernel {
    filter: Vec<i16>,
    size: usize,
    pos: Vec<i32>,
}

fn rounded_div(a: i64, b: i64) -> i64 {
    // libavutil/common.h: ROUNDED_DIV(a,b)
    if a >= 0 {
        (a + (b >> 1)) / b
    } else {
        (a - (b >> 1)) / b
    }
}

/// `initFilter()` from libswscale/utils.c for the unscaled (xInc == 1<<16)
/// case with a single source filter vector and filterAlign == 1.
fn init_filter(vec: &[f64], src_len: usize, one: i32) -> SwsKernel {
    let dst_w = src_len;
    let fone: i64 = 1i64 << (54 - rustmpeg_util::av_log2((src_len / dst_w) as u32).min(8));
    let fs = vec.len();

    // filter = [fone] per output pixel, then convolved with the vector.
    let mut filter2 = vec![0i64; dst_w * fs];
    for i in 0..dst_w {
        for k in 0..fs {
            filter2[i * fs + k] = (filter2[i * fs + k] as f64 + vec[k] * fone as f64) as i64;
        }
    }
    let mut pos: Vec<i32> = (0..dst_w as i32)
        .map(|i| i - ((fs as i32 - 1) / 2))
        .collect();

    // try to reduce the filter-size (step 1: find size and shift left)
    let mut min_filter_size = 0usize;
    for i in (0..dst_w).rev() {
        let mut min = fs;
        let mut cutoff: i64 = 0;
        for _j in 0..fs {
            cutoff += filter2[i * fs].abs();
            if cutoff as f64 > 0.002 * fone as f64 {
                break;
            }
            if i < dst_w - 1 && pos[i] >= pos[i + 1] {
                break;
            }
            for k in 1..fs {
                filter2[i * fs + k - 1] = filter2[i * fs + k];
            }
            filter2[i * fs + fs - 1] = 0;
            pos[i] += 1;
        }
        cutoff = 0;
        for j in (1..fs).rev() {
            cutoff += filter2[i * fs + j].abs();
            if cutoff as f64 > 0.002 * fone as f64 {
                break;
            }
            min -= 1;
        }
        if min > min_filter_size {
            min_filter_size = min;
        }
    }

    let filter_size = min_filter_size;
    let mut filter = vec![0i64; dst_w * filter_size];
    for i in 0..dst_w {
        for j in 0..filter_size {
            filter[i * filter_size + j] = if j >= fs { 0 } else { filter2[i * fs + j] };
        }
    }

    // fix borders
    for i in 0..dst_w {
        if pos[i] < 0 {
            for j in 1..filter_size {
                let left = (j as i32 + pos[i]).max(0) as usize;
                filter[i * filter_size + left] += filter[i * filter_size + j];
                filter[i * filter_size + j] = 0;
            }
            pos[i] = 0;
        }
        if pos[i] + filter_size as i32 > src_len as i32 {
            let shift = pos[i] + (filter_size as i32 - src_len as i32).min(0);
            let mut acc: i64 = 0;
            for j in (0..filter_size).rev() {
                if pos[i] + j as i32 >= src_len as i32 {
                    acc += filter[i * filter_size + j];
                    filter[i * filter_size + j] = 0;
                }
            }
            for j in (0..filter_size).rev() {
                if (j as i32) < shift {
                    filter[i * filter_size + j] = 0;
                } else {
                    filter[i * filter_size + j] =
                        filter[i * filter_size + (j as i32 - shift) as usize];
                }
            }
            pos[i] -= shift;
            let idx = src_len - 1 - pos[i] as usize;
            filter[i * filter_size + idx] += acc;
        }
    }

    let out_size = filter_size.min(src_len);
    let mut out = vec![0i16; dst_w * out_size];
    for i in 0..dst_w {
        let mut sum: i64 = 0;
        for j in 0..filter_size {
            sum += filter[i * filter_size + j];
        }
        sum = (sum + one as i64 / 2) / one as i64;
        if sum == 0 {
            sum = 1;
        }
        let mut error: i64 = 0;
        for j in 0..out_size {
            let v = filter[i * filter_size + j] + error;
            let int_v = rounded_div(v, sum);
            out[i * out_size + j] = int_v as i16;
            error = v - int_v * sum;
        }
    }
    SwsKernel {
        filter: out,
        size: out_size,
        pos,
    }
}

/// `sws_getGaussianVec(radius, 3.0)` + `sws_scaleVec(strength)` + center bias.
fn smartblur_vec(radius: f64, strength: f64) -> Vec<f64> {
    let length = ((radius * 3.0 + 0.5) as i32).max(0) as usize | 1;
    let middle = (length as f64 - 1.0) * 0.5;
    let mut coeff = vec![0f64; length];
    let mut sum = 0f64;
    for i in 0..length {
        let dist = i as f64 - middle;
        let v = (-dist * dist / (2.0 * radius * radius)).exp()
            / (2.0 * radius * std::f64::consts::PI).sqrt();
        coeff[i] = v;
        sum += v;
    }
    if sum != 0.0 {
        for c in coeff.iter_mut() {
            *c /= sum;
        }
    }
    for c in coeff.iter_mut() {
        *c *= strength;
    }
    coeff[length / 2] += 1.0 - strength;
    coeff
}

struct PlaneKernel {
    h: SwsKernel,
    v: SwsKernel,
}

fn build_plane_kernel(radius: f64, strength: f64, w: usize, h: usize) -> PlaneKernel {
    let vec = smartblur_vec(radius, strength);
    PlaneKernel {
        h: init_filter(&vec, w, 1 << 14),
        v: init_filter(&vec, h, 1 << 12),
    }
}

#[derive(Clone, Copy)]
struct BlurParam {
    radius: f32,
    strength: f32,
    threshold: i32,
}

/// `vf_smartblur.c` smartblur.
pub struct SmartBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub luma_radius: f32,
    pub luma_strength: f32,
    pub luma_threshold: i32,
    pub chroma_radius: f32,
    pub chroma_strength: f32,
    pub chroma_threshold: i32,
    pub alpha_radius: f32,
    pub alpha_strength: f32,
    pub alpha_threshold: i32,
    luma: BlurParam,
    chroma: BlurParam,
    alpha: BlurParam,
    hsub: i32,
    vsub: i32,
    luma_kernel: Option<PlaneKernel>,
    chroma_kernel: Option<PlaneKernel>,
    alpha_kernel: Option<PlaneKernel>,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

const RADIUS_MIN: f32 = 0.1;
const RADIUS_MAX: f32 = 5.0;
const STRENGTH_MIN: f32 = -1.0;
const STRENGTH_MAX: f32 = 1.0;
const THRESHOLD_MIN: i32 = -30;
const THRESHOLD_MAX: i32 = 30;

impl SmartBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma_radius: 1.0,
            luma_strength: 1.0,
            luma_threshold: 0,
            chroma_radius: RADIUS_MIN - 1.0,
            chroma_strength: STRENGTH_MIN - 1.0,
            chroma_threshold: THRESHOLD_MIN - 1,
            alpha_radius: RADIUS_MIN - 1.0,
            alpha_strength: STRENGTH_MIN - 1.0,
            alpha_threshold: THRESHOLD_MIN - 1,
            luma: BlurParam {
                radius: 1.0,
                strength: 1.0,
                threshold: 0,
            },
            chroma: BlurParam {
                radius: 0.0,
                strength: 0.0,
                threshold: 0,
            },
            alpha: BlurParam {
                radius: 0.0,
                strength: 0.0,
                threshold: 0,
            },
            hsub: 0,
            vsub: 0,
            luma_kernel: None,
            chroma_kernel: None,
            alpha_kernel: None,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = [
            "luma_radius",
            "luma_strength",
            "luma_threshold",
            "chroma_radius",
            "chroma_strength",
            "chroma_threshold",
            "alpha_radius",
            "alpha_strength",
            "alpha_threshold",
        ];
        walk_opts(args, &positional, |key, val| {
            let radius = |v: &str, min: f32| -> Result<f32, i32> {
                let x = parse_f32(v)?;
                if !(min..=RADIUS_MAX).contains(&x) || x.is_nan() {
                    return Err(EINVAL);
                }
                Ok(x)
            };
            let strength = |v: &str, min: f32| -> Result<f32, i32> {
                let x = parse_f32(v)?;
                if !(min..=STRENGTH_MAX).contains(&x) || x.is_nan() {
                    return Err(EINVAL);
                }
                Ok(x)
            };
            let threshold = |v: &str, min: i32| -> Result<i32, i32> {
                let x = parse_i32(v)?;
                if !(min..=THRESHOLD_MAX).contains(&x) {
                    return Err(EINVAL);
                }
                Ok(x)
            };
            match key {
                "luma_radius" | "lr" => s.luma_radius = radius(val, RADIUS_MIN)?,
                "luma_strength" | "ls" => s.luma_strength = strength(val, STRENGTH_MIN)?,
                "luma_threshold" | "lt" => s.luma_threshold = threshold(val, THRESHOLD_MIN)?,
                "chroma_radius" | "cr" => s.chroma_radius = radius(val, RADIUS_MIN - 1.0)?,
                "chroma_strength" | "cs" => s.chroma_strength = strength(val, STRENGTH_MIN - 1.0)?,
                "chroma_threshold" | "ct" => {
                    s.chroma_threshold = threshold(val, THRESHOLD_MIN - 1)?
                }
                "alpha_radius" | "ar" => s.alpha_radius = radius(val, RADIUS_MIN - 1.0)?,
                "alpha_strength" | "as" => s.alpha_strength = strength(val, STRENGTH_MIN - 1.0)?,
                "alpha_threshold" | "at" => s.alpha_threshold = threshold(val, THRESHOLD_MIN - 1)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): chroma/alpha inherit unset values from luma.
        if s.chroma_radius < RADIUS_MIN {
            s.chroma_radius = s.luma_radius;
        }
        if s.chroma_strength < STRENGTH_MIN {
            s.chroma_strength = s.luma_strength;
        }
        if s.chroma_threshold < THRESHOLD_MIN {
            s.chroma_threshold = s.luma_threshold;
        }
        if s.alpha_radius < RADIUS_MIN {
            s.alpha_radius = s.luma_radius;
        }
        if s.alpha_strength < STRENGTH_MIN {
            s.alpha_strength = s.luma_strength;
        }
        if s.alpha_threshold < THRESHOLD_MIN {
            s.alpha_threshold = s.luma_threshold;
        }
        s.luma = BlurParam {
            radius: s.luma_radius,
            strength: s.luma_strength,
            threshold: s.luma_threshold,
        };
        s.chroma = BlurParam {
            radius: s.chroma_radius,
            strength: s.chroma_strength,
            threshold: s.chroma_threshold,
        };
        s.alpha = BlurParam {
            radius: s.alpha_radius,
            strength: s.alpha_strength,
            threshold: s.alpha_threshold,
        };
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BITSTREAM
                | AV_PIX_FMT_FLAG_PALETTE
                | AV_PIX_FMT_FLAG_RGB
                | AV_PIX_FMT_FLAG_FLOAT)
            != 0
        {
            return false;
        }
        matches!(
            d.fmt,
            AV_PIX_FMT_YUV444P
                | AV_PIX_FMT_YUVA444P
                | AV_PIX_FMT_YUV422P
                | AV_PIX_FMT_YUVA422P
                | AV_PIX_FMT_YUV420P
                | AV_PIX_FMT_YUVA420P
                | AV_PIX_FMT_YUV411P
                | AV_PIX_FMT_YUV410P
                | AV_PIX_FMT_YUV440P
                | AV_PIX_FMT_GRAY8
        )
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) || w <= 0 || h <= 0 {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        let cw = ceil_rshift(w, self.hsub);
        let ch = ceil_rshift(h, self.vsub);
        self.luma_kernel = Some(build_plane_kernel(
            self.luma.radius as f64,
            self.luma.strength as f64,
            w as usize,
            h as usize,
        ));
        self.chroma_kernel = Some(build_plane_kernel(
            self.chroma.radius as f64,
            self.chroma.strength as f64,
            cw,
            ch,
        ));
        self.alpha_kernel = Some(build_plane_kernel(
            self.alpha.radius as f64,
            self.alpha.strength as f64,
            w as usize,
            h as usize,
        ));
        self.format = format;
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }

    /// swscale's gray8->gray8 horizontal + vertical passes with a fixed
    /// 1D kernel (hScale8To15_c then yuv2planeX_8_c).
    fn blur_plane(kernel: &PlaneKernel, src: &[u8], src_ls: usize, w: usize, h: usize) -> Vec<u8> {
        let mut hbuf = vec![0i16; w * h];
        for y in 0..h {
            let srow = &src[y * src_ls..];
            let drow = &mut hbuf[y * w..y * w + w];
            for x in 0..w {
                let p = kernel.h.pos[x] as usize;
                let mut val: i32 = 0;
                for j in 0..kernel.h.size {
                    val += (srow[p + j] as i32) * (kernel.h.filter[x * kernel.h.size + j] as i32);
                }
                drow[x] = (val >> 7).min(32767) as i16;
            }
        }
        let mut dst = vec![0u8; w * h];
        for y in 0..h {
            let p = kernel.v.pos[y] as usize;
            for x in 0..w {
                let mut val: i32 = 64 << 12;
                for j in 0..kernel.v.size {
                    val += (hbuf[(p + j) * w + x] as i32)
                        * (kernel.v.filter[y * kernel.v.size + j] as i32);
                }
                dst[y * w + x] = av_clip_uint8(val >> 19);
            }
        }
        dst
    }

    fn threshold_merge(
        orig: &[u8],
        orig_ls: usize,
        filtered: &mut [u8],
        f_ls: usize,
        w: usize,
        h: usize,
        threshold: i32,
    ) {
        if threshold > 0 {
            for y in 0..h {
                for x in 0..w {
                    let o = orig[y * orig_ls + x] as i32;
                    let f = filtered[y * f_ls + x] as i32;
                    let diff = o - f;
                    if diff > 0 {
                        if diff > 2 * threshold {
                            filtered[y * f_ls + x] = o as u8;
                        } else if diff > threshold {
                            filtered[y * f_ls + x] = (o - threshold) as u8;
                        }
                    } else if -diff > 2 * threshold {
                        filtered[y * f_ls + x] = o as u8;
                    } else if -diff > threshold {
                        filtered[y * f_ls + x] = (o + threshold) as u8;
                    }
                }
            }
        } else if threshold < 0 {
            for y in 0..h {
                for x in 0..w {
                    let o = orig[y * orig_ls + x] as i32;
                    let f = filtered[y * f_ls + x] as i32;
                    let diff = o - f;
                    if diff > 0 {
                        if diff <= -threshold {
                            filtered[y * f_ls + x] = o as u8;
                        } else if diff <= -2 * threshold {
                            filtered[y * f_ls + x] = (f - threshold) as u8;
                        }
                    } else if diff >= threshold {
                        filtered[y * f_ls + x] = o as u8;
                    } else if diff >= 2 * threshold {
                        filtered[y * f_ls + x] = (f + threshold) as u8;
                    }
                }
            }
        }
    }
}

impl FilterInstance for SmartBlurFilter {
    fn name(&self) -> &str {
        "smartblur"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        if !self.configured
            || self.format != f.format
            || self.width != f.width
            || self.height != f.height
        {
            self.setup(f.format, f.width, f.height)?;
        }
        let mut out_planes = Vec::new();
        let mut out_ls = Vec::new();
        for plane in 0..4 {
            if f.buf[plane].is_none() || f.linesize[plane] == 0 {
                break;
            }
            let pl = get_plane(&f, plane, d)?;
            let w = pl.pw;
            let h = pl.ph;
            let (kernel, param) = match plane {
                0 => (self.luma_kernel.as_ref().ok_or(EINVAL)?, self.luma),
                3 => (self.alpha_kernel.as_ref().ok_or(EINVAL)?, self.alpha),
                _ => (self.chroma_kernel.as_ref().ok_or(EINVAL)?, self.chroma),
            };
            let mut dst = Self::blur_plane(kernel, pl.data, pl.linesize, w, h);
            Self::threshold_merge(pl.data, pl.linesize, &mut dst, w, w, h, param.threshold);
            out_ls.push(i32::try_from(w).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(
            &f, f.width, f.height, out_planes, &out_ls,
        ))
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
        "boxblur" => Ok(BoxBlurFilter::parse(args)? as Box<dyn FilterInstance>),
        "lut" => Ok(LutFilter::parse(args, LutKind::Lut)? as Box<dyn FilterInstance>),
        "lutrgb" => Ok(LutFilter::parse(args, LutKind::LutRgb)? as Box<dyn FilterInstance>),
        "maskedmerge" => Ok(MaskedMergeFilter::parse(args)? as Box<dyn FilterInstance>),
        "smartblur" => Ok(SmartBlurFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gamma_func_expansion_matches_formula() {
        let names = ["w", "h", "val", "maxval", "minval", "negval", "clipval"];
        for (src, gamma) in [("gammaval(2)", 2.0f64), ("gammaval709(2.2)", 2.2)] {
            let rw = rewrite_lut_funcs(src);
            println!("{src} -> {rw}");
            let mut e = Expr::parse(&rw, &names).expect("parse");
            let mut var = [0f64; 7];
            var[0] = 64.0;
            var[1] = 48.0;
            var[3] = 235.0;
            var[4] = 16.0;
            for val in [0i32, 16, 100, 235, 255] {
                var[2] = val as f64;
                var[6] = av_clip(val, 16, 235) as f64;
                let r = e.eval(&var);
                // direct C formula for comparison
                let level = (var[6] - var[4]) / (var[3] - var[4]);
                let c = if src.starts_with("gammaval709") {
                    let l = if level < 0.018 {
                        4.5 * level
                    } else {
                        1.099 * level.powf(1.0 / gamma) - 0.099
                    };
                    l * (var[3] - var[4]) + var[4]
                } else {
                    level.powf(gamma) * (var[3] - var[4]) + var[4]
                };
                println!("  val={val} eval={r} c={c}");
                assert_eq!(r, c);
            }
        }
    }
}
