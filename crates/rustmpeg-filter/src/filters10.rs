//! Filter batch 10: copy, setdar/setsar, avgblur, chromakey/chromahold,
//! colorkey/colorhold (wave-60).
//!
//! Clean-room ports of `libavfilter/vf_copy.c`, `libavfilter/vf_aspect.c`,
//! `libavfilter/vf_avgblur.c`, `libavfilter/vf_chromakey.c` and
//! `libavfilter/vf_colorkey.c` against FFmpeg `release/9.1`.
//!
//! The filters are exposed through [`create_filter`] in this module (the
//! module itself is registered in `lib.rs`; the shared factory in
//! `filters.rs` is outside this agent's write scope).
//!
//! # Per-filter option coverage (upstream `AVOption` tables)
//!
//! * `copy`  — no options (all non-hwaccel pixel formats).
//! * `setdar` / `setsar` — `dar|ratio|r` resp. `sar|ratio|r` (string,
//!   default `"0"`), `max` (int, default 100, range 1..`INT_MAX`). Positional
//!   shorthand follows `ff_filter_opt_parse`: aliases that share one offset
//!   are skipped, so it is `ratio value`, `max` (see [`AspectFilter`]).
//! * `avgblur` — `sizeX` (int, default 1, 1..1024), `planes` (int, default
//!   0xF, 0..0xF), `sizeY` (int, default 0, 0..1024; 0 means "same as
//!   sizeX").
//! * `chromakey` / `chromahold` — `color` (color, default black),
//!   `similarity` (float, default 0.01, 0.00001..1.0), `blend` (float,
//!   default 0.0, 0..1.0), `yuv` (bool, default 0).
//! * `colorkey` / `colorhold` — `color` (color, default black),
//!   `similarity` (float, default 0.01, 0.00001..1.0), `blend` (float,
//!   default 0.0, 0..1.0).
//!
//! # Port notes / limits
//!
//! * `vf_aspect.c` in release/9.1 only defines `setdar` and `setsar`; the
//!   deprecated `aspectratio`/`asetdar` filters no longer exist upstream.
//! * `rustmpeg_util::AVFrame` has no `sample_aspect_ratio` field and `Link`
//!   has none either: the aspect filters keep SAR/DAR on the instance and
//!   expose them through [`AspectFilter::sar`]/[`AspectFilter::dar`]; the
//!   input SAR (the `sar`/`dar` expression variables) is settable with
//!   [`AspectFilter::set_input_sar`] and defaults to 0/1 like a freshly
//!   created link. `filter_frame` passes the pixels through unchanged.
//! * 8-bit paths only. The 9..16-bit `avgblur` templates, the 9..16-bit
//!   `chromakey`/`chromahold` slices and the `RGBA64`/`BGRA64` colorkey /
//!   colorhold slices are not ported; those formats are rejected at
//!   configure time (higher-bit formats appear in the upstream `pix_fmts`
//!   lists).
//! * `avgblur`: the `uint16_t lut[256*256*256]` of the C is not materialised;
//!   `lut[sum] == sum / area` for every reachable sum (the table is built as
//!   `floor(i/area)` and the window sum is `< max*area`), so the LUT and the
//!   "slow" division templates are numerically identical and one division is
//!   used. Column sums are `i64` instead of C's `int32_t`: the C sums can
//!   overflow (`int` UB) on very large windows; the port computes the exact
//!   value and is byte-identical whenever C does not overflow.
//! * `chromakey`: the neighbour window keeps the C behaviour where an
//!   out-of-frame sample leaves the previous value in the 3x3 array. That
//!   array is memset only at the start of each slice job, so the C output at
//!   slice-boundary pixels depends on the filter thread count; the port is
//!   the single-slice (whole-frame) execution and the oracle fixtures were
//!   generated with `-filter_threads 1`.
//! * Runtime option updates (`process_command` in avgblur/chromakey/colorkey)
//!   are not exposed by this crate's filter API.
//! * Colour options use the crate's [`crate::filters2::parse_color`] (named
//!   colours and `[0x|#]RRGGBB[AA]`), a subset of `av_parse_color`.
//! * Float options are parsed with Rust's `f64` parser (no SI postfixes),
//!   matching the other filter batches.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::filters2::parse_color;
use crate::filters6::Expr;
use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVRational, PixDesc, av_d2q, av_pix_fmt_count_planes, av_pix_fmt_desc_get,
    av_reduce,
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

/// `key=value` with an identifier key, split on the first '=' outside quotes.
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

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

fn parse_i32(s: &str) -> Result<i32, i32> {
    strip_quotes(s).trim().parse::<i32>().map_err(|_| EINVAL)
}

fn parse_bool(s: &str) -> Result<bool, i32> {
    match strip_quotes(s).trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(EINVAL),
    }
}

/// Walk `args` segment by segment; bare segments consume `positional` in the
/// order `ff_filter_opt_parse` would hand out shorthand names.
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

// ------------------------------------------------------- video plumbing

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
            pw = (pw + (1usize << d.log2_chroma_w) - 1) >> d.log2_chroma_w;
        }
        if d.log2_chroma_h > 0 {
            ph = (ph + (1usize << d.log2_chroma_h) - 1) >> d.log2_chroma_h;
        }
    }
    (pw, ph)
}

/// Byte step between horizontally adjacent elements of plane `p`.
fn plane_step(d: &PixDesc, p: usize) -> usize {
    let mut step = 1usize;
    for i in 0..d.nb_components.max(0) as usize {
        if d.comp[i].plane as usize == p {
            step = step.max(d.comp[i].step as usize);
        }
    }
    step
}

/// Validated view of one source plane.
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    step: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let step = plane_step(d, p);
    let row = pw.checked_mul(step).ok_or(AVERROR_INVALIDDATA)?;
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
    Ok(VPlane {
        data,
        linesize,
        pw,
        ph,
        step,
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

/// 8-bit sample formats only (one byte per sample, no big-endian).
fn check_depth8(d: &PixDesc) -> Result<(), i32> {
    if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
        return Err(EINVAL);
    }
    Ok(())
}

/// Membership in an upstream `pix_fmts[]` list, by descriptor name (the
/// shared util crate does not re-export every `AV_PIX_FMT_*` constant).
fn named_in(d: &PixDesc, names: &[&str]) -> bool {
    names.contains(&d.name)
}

/// `av_clipd` (libavutil/common.h).
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

// ==================================================================== copy

/// `vf_copy.c` — copies the input frame unchanged (all non-hwaccel formats).
pub struct CopyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl CopyFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        if !args.trim().is_empty() {
            // no options in the AVOption table
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        }))
    }
}

impl FilterInstance for CopyFilter {
    fn name(&self) -> &str {
        "copy"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.flags & AV_PIX_FMT_FLAG_HWACCEL != 0 {
            return Err(EINVAL);
        }
        // av_frame_copy_props + av_frame_copy: active rows are copied plane by
        // plane into fresh buffers (padding is not part of the visible data).
        let mut out = AVFrame::new();
        out.width = f.width;
        out.height = f.height;
        out.format = f.format;
        out.pts = f.pts;
        out.pkt_duration = f.pkt_duration;
        out.time_base = f.time_base;
        out.flags = f.flags;
        out.channel_layout = f.channel_layout;
        out.sample_rate = f.sample_rate;
        out.channels = f.channels;
        out.nb_samples = f.nb_samples;
        for p in 0..plane_count(d) {
            let pl = get_plane(&f, p, d)?;
            let row = pl.pw * pl.step;
            let size = row.checked_mul(pl.ph).ok_or(AVERROR_INVALIDDATA)?;
            let mut data = vec![0u8; size];
            for y in 0..pl.ph {
                let s = y * pl.linesize;
                let o = y * row;
                data[o..o + row].copy_from_slice(&pl.data[s..s + row]);
            }
            out.linesize[p] = i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?;
            out.buf[p] = Some(AVBuffer::from_bytes(&data));
        }
        Ok(out)
    }
}

// ================================================================== aspect

/// Which `vf_aspect.c` filter this instance is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AspectKind {
    Setdar,
    Setsar,
}

const ASPECT_NAMES: &[&str] = &["w", "h", "a", "dar", "sar", "hsub", "vsub"];

/// `vf_aspect.c` setdar/setsar.
///
/// `configure` runs the C `config_props`: it evaluates the ratio expression
/// with the `w h a dar sar hsub vsub` variables (falling back to
/// `av_parse_ratio` when the expression does not parse), then derives the
/// output SAR exactly like the C. Because the shared frame/link types have no
/// `sample_aspect_ratio`, the result is exposed with [`Self::sar`] (the value
/// the C writes to `outlink->sample_aspect_ratio`) and [`Self::dar`] (the
/// local `dar` used in the C log line; for setdar's default branch it is the
/// unreduced `{w, h}` like upstream).
pub struct AspectFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: AspectKind,
    /// `ratio_expr` (dar/sar/ratio/r all share this offset).
    pub ratio_str: String,
    pub max: i32,
    sar: AVRational,
    dar: AVRational,
    /// `inlink->sample_aspect_ratio`; {0,1} for a fresh link.
    input_sar: AVRational,
}

impl AspectFilter {
    pub fn parse(args: &str, kind: AspectKind) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            kind,
            ratio_str: "0".to_string(),
            max: 100,
            sar: AVRational::new(0, 1),
            dar: AVRational::new(0, 1),
            input_sar: AVRational::new(0, 1),
        };
        // ff_filter_opt_parse skips options sharing an offset with the
        // previous one, so ratio/r are not positional shorthand names.
        let positional: &[&str] = match kind {
            AspectKind::Setdar => &["dar", "max"],
            AspectKind::Setsar => &["sar", "max"],
        };
        let kind = s.kind;
        walk_opts(args, positional, |key, val| {
            match key {
                "ratio" | "r" => s.ratio_str = val.to_string(),
                "dar" if kind == AspectKind::Setdar => s.ratio_str = val.to_string(),
                "sar" if kind == AspectKind::Setsar => s.ratio_str = val.to_string(),
                "max" => {
                    let v = parse_i32(val)?;
                    if v < 1 {
                        return Err(EINVAL);
                    }
                    s.max = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    /// Sets `inlink->sample_aspect_ratio` (there is no SAR field on `Link`).
    pub fn set_input_sar(&mut self, sar: AVRational) {
        self.input_sar = sar;
    }

    /// The SAR the C writes to `outlink->sample_aspect_ratio`.
    #[must_use]
    pub fn sar(&self) -> AVRational {
        self.sar
    }

    /// The C local `dar` (used for the verbose log line).
    #[must_use]
    pub fn dar(&self) -> AVRational {
        self.dar
    }

    /// `compute_dar` from `vf_aspect.c`.
    fn compute_dar(sar: AVRational, w: i32, h: i32) -> AVRational {
        let (n, d, _) = if sar.num != 0 && sar.den != 0 {
            av_reduce(
                sar.num as i64 * w as i64,
                sar.den as i64 * h as i64,
                i32::MAX as i64,
            )
        } else {
            av_reduce(w as i64, h as i64, i32::MAX as i64)
        };
        AVRational::new(n, d)
    }

    /// `av_parse_ratio`: `sscanf("%d:%d%c") == 2`, else an expression.
    fn parse_ratio(s: &str, max: i32) -> Result<AVRational, i32> {
        if let Some((num, den)) = sscanf_ratio(s) {
            let (n, d, _) = av_reduce(num as i64, den as i64, max as i64);
            Ok(AVRational::new(n, d))
        } else {
            let mut e = Expr::parse(s, &[]).map_err(|_| EINVAL)?;
            Ok(av_d2q(e.eval(&[]), max))
        }
    }

    /// `get_aspect_ratio`: expression evaluation first (`av_expr_parse_and_eval`),
    /// `av_parse_ratio` on parse failure, then the validity check.
    fn get_aspect_ratio(&mut self, w: i32, h: i32, format: i32) -> Result<AVRational, i32> {
        let desc = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        let sar = self.input_sar;
        let sar_d = if sar.num != 0 {
            sar.num as f64 / sar.den as f64
        } else {
            1.0
        };
        let a = w as f64 / h as f64;
        let var_values = [
            w as f64,
            h as f64,
            a,
            a * sar_d,
            sar_d,
            (1 << desc.log2_chroma_w) as f64,
            (1 << desc.log2_chroma_h) as f64,
        ];
        let ratio = match Expr::parse(&self.ratio_str, ASPECT_NAMES) {
            Ok(mut e) => av_d2q(e.eval(&var_values), self.max),
            Err(_) => Self::parse_ratio(&self.ratio_str, self.max)?,
        };
        if ratio.num < 0 || ratio.den <= 0 {
            return Err(EINVAL);
        }
        Ok(ratio)
    }

    fn configure_setdar(&mut self, link: &Link) -> Result<(), i32> {
        let dar = self.get_aspect_ratio(link.w, link.h, link.format)?;
        if dar.num != 0 && dar.den != 0 {
            let (n, d, _) = av_reduce(
                dar.num as i64 * link.h as i64,
                dar.den as i64 * link.w as i64,
                i32::MAX as i64,
            );
            self.sar = AVRational::new(n, d);
            self.dar = dar;
        } else {
            self.sar = AVRational::new(1, 1);
            // upstream assigns the raw dimensions (no av_reduce here)
            self.dar = AVRational::new(link.w, link.h);
        }
        Ok(())
    }

    fn configure_setsar(&mut self, link: &Link) -> Result<(), i32> {
        let sar = self.get_aspect_ratio(link.w, link.h, link.format)?;
        self.sar = sar;
        self.dar = Self::compute_dar(sar, link.w, link.h);
        Ok(())
    }
}

impl FilterInstance for AspectFilter {
    fn name(&self) -> &str {
        match self.kind {
            AspectKind::Setdar => "setdar",
            AspectKind::Setsar => "setsar",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        if link.w > 0 && link.h > 0 && link.format >= 0 {
            match self.kind {
                AspectKind::Setdar => self.configure_setdar(link)?,
                AspectKind::Setsar => self.configure_setsar(link)?,
            }
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        // C: frame->sample_aspect_ratio = s->sar (metadata only).
        Ok(f)
    }
}

/// `sscanf(str, "%d:%d%c") == 2` for the av_parse_ratio fast path.
fn sscanf_ratio(s: &str) -> Option<(i32, i32)> {
    let b = s.as_bytes();
    let mut i = 0usize;
    let read_int = |i: &mut usize| -> Option<i32> {
        while *i < b.len() && (b[*i] as char).is_ascii_whitespace() {
            *i += 1;
        }
        let start = *i;
        if *i < b.len() && (b[*i] == b'+' || b[*i] == b'-') {
            *i += 1;
        }
        let digits = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        if *i == digits {
            return None;
        }
        s[start..*i].parse::<i32>().ok()
    };
    let num = read_int(&mut i)?;
    if i >= b.len() || b[i] != b':' {
        return None;
    }
    i += 1;
    let den = read_int(&mut i)?;
    // the trailing %c conversion succeeds iff at least one byte is left
    if i < b.len() {
        return None;
    }
    Some((num, den))
}

// ================================================================= avgblur

/// 8-bit entries of the upstream avgblur `pix_fmts[]` list (9..16-bit
/// variants are in the list too but are rejected by the depth check).
const AVGBLUR_FORMATS8: &[&str] = &[
    "yuva444p", "yuv444p", "yuv440p", "yuvj444p", "yuvj440p", "yuva422p", "yuv422p", "yuva420p",
    "yuv420p", "yuvj422p", "yuvj420p", "yuvj411p", "yuv411p", "yuv410p", "gbrp", "gbrap", "gray",
];

/// `vf_avgblur.c` avgblur.
pub struct AvgBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub size_x: i32,
    pub size_y: i32,
    pub planes: i32,
    radius: i32,
    radius_v: i32,
    area: i32,
    /// `(int64_t)max * area >= FF_ARRAY_ELEMS(lut)` (the C slow template).
    slow: bool,
    format: i32,
    width: [i32; 4],
    height: [i32; 4],
    nb_planes: usize,
    configured: bool,
}

impl AvgBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            size_x: 1,
            size_y: 0,
            planes: 0xF,
            radius: 0,
            radius_v: 0,
            area: 0,
            slow: false,
            format: -1,
            width: [0; 4],
            height: [0; 4],
            nb_planes: 0,
            configured: false,
        };
        walk_opts(args, &["sizeX", "planes", "sizeY"], |key, val| {
            match key {
                "sizeX" => {
                    let v = parse_i32(val)?;
                    if !(1..=1024).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.size_x = v;
                }
                "sizeY" => {
                    let v = parse_i32(val)?;
                    if !(0..=1024).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.size_y = v;
                }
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

    /// `LUT_DIV`/`SLOW_DIV`: both are `sum / area` for 8-bit (see module docs).
    fn div(&self, sum: i64) -> u8 {
        ((sum / self.area as i64) as i32) as u8
    }

    /// True when the C would select the non-LUT template
    /// (`max * area` does not fit `uint16_t[256^3]`). Both templates compute
    /// the same `sum / area`, but the flag documents which C path a window
    /// would take.
    #[must_use]
    pub fn slow_path(&self) -> bool {
        self.slow
    }

    /// One plane of the C `FILTER(...)` template (8-bit, `btype = int32_t`
    /// widened to i64).
    fn average_iir2d(
        &self,
        src: &[u8],
        linesize: usize,
        dst: &mut [u8],
        dlinesize: usize,
        width: usize,
        height: usize,
    ) {
        let size_w = self.radius as isize;
        let size_h = self.radius_v as isize;
        let mut col_sum = vec![0i64; width + 2 * size_w as usize];
        let idx = |x: isize| (x + size_w) as usize;

        for x in -size_w..0 {
            let mut sum = src[0] as i64 * size_h as i64;
            for y in 0..=size_h {
                sum += src[y as usize * linesize] as i64;
            }
            col_sum[idx(x)] = sum;
        }
        for x in 0..width as isize {
            let mut sum = src[x as usize] as i64 * size_h as i64;
            for y in 0..=size_h {
                sum += src[x as usize + y as usize * linesize] as i64;
            }
            col_sum[idx(x)] = sum;
        }
        for x in width as isize..width as isize + size_w {
            let mut sum = src[width - 1] as i64 * size_h as i64;
            for y in 0..=size_h {
                sum += src[width - 1 + y as usize * linesize] as i64;
            }
            col_sum[idx(x)] = sum;
        }

        let mut sum: i64 = 0;
        for x in -size_w..=size_w {
            sum += col_sum[idx(x)];
        }
        dst[0] = self.div(sum);
        for x in 1..width {
            sum = sum - col_sum[idx(x as isize - size_w - 1)] + col_sum[idx(x as isize + size_w)];
            dst[x] = self.div(sum);
        }

        let mut ro = linesize;
        let mut drow = dlinesize;
        for y in 1..height {
            let syp = size_h.min(height as isize - y as isize - 1) as usize * linesize;
            let syn = (y as isize).min(size_h + 1) as usize * linesize;

            for x in -size_w..0 {
                col_sum[idx(x)] += src[ro + syp] as i64 - src[ro - syn] as i64;
            }
            for x in 0..width as isize {
                col_sum[idx(x)] +=
                    src[ro + x as usize + syp] as i64 - src[ro + x as usize - syn] as i64;
            }
            for x in width as isize..width as isize + size_w {
                col_sum[idx(x)] +=
                    src[ro + width - 1 + syp] as i64 - src[ro + width - 1 - syn] as i64;
            }

            let mut sum: i64 = 0;
            for x in -size_w..=size_w {
                sum += col_sum[idx(x)];
            }
            dst[drow] = self.div(sum);
            for x in 1..width {
                sum =
                    sum - col_sum[idx(x as isize - size_w - 1)] + col_sum[idx(x as isize + size_w)];
                dst[drow + x] = self.div(sum);
            }
            ro += linesize;
            drow += dlinesize;
        }
    }
}

impl FilterInstance for AvgBlurFilter {
    fn name(&self) -> &str {
        "avgblur"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, AVGBLUR_FORMATS8) {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        // the 9..16-bit template instantiations are not ported
        check_depth8(d)?;
        self.format = link.format;
        self.width[1] = (link.w as usize).div_ceil(1usize << d.log2_chroma_w) as i32;
        self.width[2] = self.width[1];
        self.width[0] = link.w;
        self.width[3] = link.w;
        self.height[1] = (link.h as usize).div_ceil(1usize << d.log2_chroma_h) as i32;
        self.height[2] = self.height[1];
        self.height[0] = link.h;
        self.height[3] = link.h;
        self.nb_planes =
            av_pix_fmt_count_planes(link.format).map_err(|_| AVERROR_INVALIDDATA)? as usize;

        let mut radius = self.size_x;
        let mut radius_v = self.size_y;
        if radius_v <= 0 {
            radius_v = radius;
        }
        radius = (self.width[1] / 2).min(radius);
        radius_v = (self.height[1] / 2).min(radius_v);
        self.radius = radius;
        self.radius_v = radius_v;
        self.area = (2 * radius_v + 1) * (2 * radius + 1);
        // max = 1 << depth = 256; build_lut() bails out when max*area does
        // not fit the uint16_t[256^3] table.
        self.slow = 256i64 * self.area as i64 >= 256 * 256 * 256;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut out_planes = Vec::with_capacity(self.nb_planes);
        let mut out_ls = Vec::with_capacity(self.nb_planes);
        for plane in 0..self.nb_planes {
            let w = self.width[plane.min(3)].max(0) as usize;
            let h = self.height[plane.min(3)].max(0) as usize;
            let pl = get_plane(&f, plane, d)?;
            let row = w;
            let mut dst = vec![0u8; row.checked_mul(h).ok_or(AVERROR_INVALIDDATA)?];
            if self.planes & (1 << plane) != 0 {
                self.average_iir2d(pl.data, pl.linesize, &mut dst, row, w, h);
            } else {
                // av_image_copy_plane of the untouched plane
                for y in 0..h {
                    let s = y * pl.linesize;
                    let o = y * row;
                    dst[o..o + row].copy_from_slice(&pl.data[s..s + row]);
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(
            &f, f.width, f.height, out_planes, &out_ls,
        ))
    }
}

// =============================================================== chromakey

/// 8-bit entries of the chromakey `pix_fmts[]` list.
const CHROMAKEY_FORMATS8: &[&str] = &["yuva420p", "yuva422p", "yuva444p"];

/// 8-bit entries of the chromahold `pix_fmts[]` list.
const CHROMAHOLD_FORMATS8: &[&str] = &[
    "yuv420p", "yuv422p", "yuv444p", "yuva420p", "yuva422p", "yuva444p",
];

/// `FIXNUM(x)`: `lrint((x) * (1 << 10))` (nearest, ties to even).
fn fixnum(x: f64) -> i32 {
    (x * 1024.0).round_ties_even() as i32
}

/// `RGB_TO_U` from vf_chromakey.c.
fn rgb_to_u(rgb: [u8; 4]) -> i32 {
    ((-fixnum(0.16874) * rgb[0] as i32 - fixnum(0.33126) * rgb[1] as i32
        + fixnum(0.50000) * rgb[2] as i32
        + (1 << 9)
        - 1)
        >> 10)
        + 128
}

/// `RGB_TO_V` from vf_chromakey.c.
fn rgb_to_v(rgb: [u8; 4]) -> i32 {
    ((fixnum(0.50000) * rgb[0] as i32
        - fixnum(0.41869) * rgb[1] as i32
        - fixnum(0.08131) * rgb[2] as i32
        + (1 << 9)
        - 1)
        >> 10)
        + 128
}

/// `vf_chromakey.c` chromakey/chromahold (one context, two filters upstream).
pub struct ChromaKeyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    hold: bool,
    pub color_str: String,
    rgba: [u8; 4],
    pub similarity: f32,
    pub blend: f32,
    pub is_yuv: bool,
    key_uv: [u16; 2],
    hsub: i32,
    vsub: i32,
    format: i32,
    configured: bool,
}

impl ChromaKeyFilter {
    pub fn parse(args: &str, hold: bool) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hold,
            color_str: "black".to_string(),
            rgba: [0, 0, 0, 255],
            similarity: 0.01,
            blend: 0.0,
            is_yuv: false,
            key_uv: [0; 2],
            hsub: 0,
            vsub: 0,
            format: -1,
            configured: false,
        };
        walk_opts(
            args,
            &["color", "similarity", "blend", "yuv"],
            |key, val| {
                match key {
                    "color" => {
                        s.rgba = parse_color(val)?;
                        s.color_str = val.to_string();
                    }
                    "similarity" => {
                        let v = parse_f64(val)?;
                        if !(0.00001..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.similarity = v as f32;
                    }
                    "blend" => {
                        let v = parse_f64(val)?;
                        if !(0.0..=1.0).contains(&v) {
                            return Err(EINVAL);
                        }
                        s.blend = v as f32;
                    }
                    "yuv" => s.is_yuv = parse_bool(val)?,
                    _ => return Err(EINVAL),
                }
                Ok(())
            },
        )?;
        Ok(Box::new(s))
    }

    /// `do_chromakey_pixel` for 8-bit samples.
    fn key_pixel(&self, u: &[u8; 9], v: &[u8; 9]) -> u8 {
        let mut diff = 0.0f64;
        for i in 0..9 {
            let du = u[i] as i32 - self.key_uv[0] as i32;
            let dv = v[i] as i32 - self.key_uv[1] as i32;
            diff += (((du * du + dv * dv) as f64) / (255.0 * 255.0 * 2.0)).sqrt();
        }
        diff /= 9.0;
        if self.blend as f64 > 0.0001 {
            (av_clipd(
                (diff - self.similarity as f64) / self.blend as f64,
                0.0,
                1.0,
            ) * 255.0) as u8
        } else if diff > self.similarity as f64 {
            255
        } else {
            0
        }
    }

    /// `do_chromakey_slice` (single job, whole frame).
    fn chromakey_frame(&mut self, f: &mut AVFrame) -> Result<(), i32> {
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        if f.buf[1].is_none() || f.buf[2].is_none() || f.buf[3].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        // U/V are read-only inputs; copy them so the alpha plane can be
        // borrowed mutably.
        let u_plane = f.plane(1).to_vec();
        let v_plane = f.plane(2).to_vec();
        let uls = f.linesize[1].max(0) as usize;
        let vls = f.linesize[2].max(0) as usize;
        let als = f.linesize[3].max(0) as usize;
        if uls == 0 || vls == 0 || als == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let alpha = f.plane_mut(3);

        let mut u = [self.key_uv[0] as u8; 9];
        let mut v = [self.key_uv[1] as u8; 9];
        for y in 0..h {
            for x in 0..w {
                for yo in 0..3 {
                    for xo in 0..3 {
                        let xx = x as isize + xo as isize - 1;
                        let yy = y as isize + yo as isize - 1;
                        if xx >= 0 && xx < w as isize && yy >= 0 && yy < h as isize {
                            let cx = (xx as usize) >> self.hsub;
                            let cy = (yy as usize) >> self.vsub;
                            u[yo * 3 + xo] = u_plane[cy * uls + cx];
                            v[yo * 3 + xo] = v_plane[cy * vls + cx];
                        }
                    }
                }
                alpha[y * als + x] = self.key_pixel(&u, &v);
            }
        }
        Ok(())
    }

    /// `do_chromahold_slice` (single job, whole frame).
    fn chromahold_frame(&mut self, f: &mut AVFrame) -> Result<(), i32> {
        // C iterates the shifted (floor) dimensions, not the ceil plane size.
        let w = (f.width.max(0) as usize) >> self.hsub;
        let h = (f.height.max(0) as usize) >> self.vsub;
        if f.buf[1].is_none() || f.buf[2].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let uls = f.linesize[1].max(0) as usize;
        let vls = f.linesize[2].max(0) as usize;
        if uls == 0 || vls == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let u_in = f.plane(1)[..].to_vec();
        let v_in = f.plane(2)[..].to_vec();
        let mut u_out = u_in.clone();
        let mut v_out = v_in.clone();
        for y in 0..h {
            for x in 0..w {
                let u = u_in[y * uls + x] as i32;
                let v = v_in[y * vls + x] as i32;
                let du = u - self.key_uv[0] as i32;
                let dv = v - self.key_uv[1] as i32;
                let diff = (((du * du + dv * dv) as f64) / (255.0 * 255.0 * 2.0)).sqrt();
                let alpha = diff > self.similarity as f64;
                if self.blend as f64 > 0.0001 {
                    let fct = 1.0
                        - av_clipd(
                            (diff - self.similarity as f64) / self.blend as f64,
                            0.0,
                            1.0,
                        );
                    u_out[y * uls + x] = (128.0 + (u - 128) as f64 * fct) as u8;
                    v_out[y * vls + x] = (128.0 + (v - 128) as f64 * fct) as u8;
                } else if alpha {
                    u_out[y * uls + x] = 128;
                    v_out[y * vls + x] = 128;
                }
            }
        }
        f.plane_mut(1)[..u_out.len()].copy_from_slice(&u_out);
        f.plane_mut(2)[..v_out.len()].copy_from_slice(&v_out);
        Ok(())
    }
}

impl FilterInstance for ChromaKeyFilter {
    fn name(&self) -> &str {
        if self.hold { "chromahold" } else { "chromakey" }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        let listed = if self.hold {
            named_in(d, CHROMAHOLD_FORMATS8)
        } else {
            named_in(d, CHROMAKEY_FORMATS8)
        };
        if !listed {
            return Err(EINVAL);
        }
        // the 9..16-bit slices are not ported
        check_depth8(d)?;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        let factor = 1; // 1 << (depth - 8)
        if self.is_yuv {
            self.key_uv = [
                (self.rgba[1] as i32 * factor) as u16,
                (self.rgba[2] as i32 * factor) as u16,
            ];
        } else {
            self.key_uv = [
                (rgb_to_u(self.rgba) * factor) as u16,
                (rgb_to_v(self.rgba) * factor) as u16,
            ];
        }
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, mut f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if self.hold {
            self.chromahold_frame(&mut f)?;
        } else {
            self.chromakey_frame(&mut f)?;
        }
        Ok(f)
    }
}

// ================================================================= colorkey

/// The packed RGBA formats of the colorkey/colorhold `pix_fmts[]` list
/// (RGBA64/BGRA64 are listed upstream but are 16-bit).
const COLORKEY_FORMATS: &[&str] = &[
    "argb", "rgba", "abgr", "bgra", "rgba64le", "rgba64be", "bgra64le", "bgra64be",
];

/// `fill_map` from drawutils.c for the packed formats used here.
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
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
    Ok(map)
}

/// `vf_colorkey.c` colorkey/colorhold (one context, two filters upstream).
pub struct ColorKeyFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    hold: bool,
    pub color_str: String,
    rgba: [u8; 4],
    pub similarity: f32,
    pub blend: f32,
    co: [u8; 4],
    max: i32,
    scale: f64,
    format: i32,
    configured: bool,
}

impl ColorKeyFilter {
    pub fn parse(args: &str, hold: bool) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hold,
            color_str: "black".to_string(),
            rgba: [0, 0, 0, 255],
            similarity: 0.01,
            blend: 0.0,
            co: [0, 1, 2, 3],
            max: 255,
            scale: 1.0,
            format: -1,
            configured: false,
        };
        walk_opts(args, &["color", "similarity", "blend"], |key, val| {
            match key {
                "color" => {
                    s.rgba = parse_color(val)?;
                    s.color_str = val.to_string();
                }
                "similarity" => {
                    let v = parse_f64(val)?;
                    if !(0.00001..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.similarity = v as f32;
                }
                "blend" => {
                    let v = parse_f64(val)?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.blend = v as f32;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    /// `do_colorkey_pixel` (8-bit values, `scale` is 1.0 at depth 8).
    fn key_pixel(&self, r: i32, g: i32, b: i32) -> i32 {
        let dr = r as f64 * self.scale - self.rgba[0] as f64;
        let dg = g as f64 * self.scale - self.rgba[1] as f64;
        let db = b as f64 * self.scale - self.rgba[2] as f64;
        let diff = ((dr * dr + dg * dg + db * db) / (255.0 * 255.0 * 3.0)).sqrt();
        // 1.f / ctx->blend, computed in float like the C constant
        let iblend = 1.0f32 / self.blend;
        if (iblend as f64) < 10000.0 {
            let c = av_clipd((diff - self.similarity as f64) * iblend as f64, 0.0, 1.0);
            (c * self.max as f64) as i32
        } else if diff > self.similarity as f64 {
            self.max
        } else {
            0
        }
    }
}

impl FilterInstance for ColorKeyFilter {
    fn name(&self) -> &str {
        if self.hold { "colorhold" } else { "colorkey" }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !named_in(d, COLORKEY_FORMATS) {
            return Err(EINVAL);
        }
        let depth = d.comp[0].depth;
        self.max = (1 << depth) - 1;
        self.scale = 255.0 / self.max as f64;
        // the uint16_t slice (RGBA64/BGRA64) is not ported
        check_depth8(d)?;
        self.co = fill_rgba_map(d)?;
        self.format = link.format;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, mut f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        if f.buf[0].is_none() || f.linesize[0] < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = f.width.max(0) as usize;
        let h = f.height.max(0) as usize;
        let ls = f.linesize[0] as usize;
        let (c0, c1, c2, c3) = (
            self.co[0] as usize,
            self.co[1] as usize,
            self.co[2] as usize,
            self.co[3] as usize,
        );
        let half = self.max / 2;
        let depth = 8;
        let data = f.plane_mut(0);
        for y in 0..h {
            let row = &mut data[y * ls..];
            for x in 0..w {
                let o = x * 4;
                let r = row[o + c0] as i32;
                let g = row[o + c1] as i32;
                let b = row[o + c2] as i32;
                let t = self.key_pixel(r, g, b);
                if self.hold {
                    if t > 0 {
                        let a = (r + g + b) / 3;
                        let rt = self.max - t;
                        row[o + c0] = ((a * t + r * rt + half) >> depth) as u8;
                        row[o + c1] = ((a * t + g * rt + half) >> depth) as u8;
                        row[o + c2] = ((a * t + b * rt + half) >> depth) as u8;
                    }
                } else {
                    row[o + c3] = t as u8;
                }
            }
        }
        Ok(f)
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
        "copy" => Ok(CopyFilter::parse(args)? as Box<dyn FilterInstance>),
        "setdar" => Ok(AspectFilter::parse(args, AspectKind::Setdar)? as Box<dyn FilterInstance>),
        "setsar" => Ok(AspectFilter::parse(args, AspectKind::Setsar)? as Box<dyn FilterInstance>),
        "avgblur" => Ok(AvgBlurFilter::parse(args)? as Box<dyn FilterInstance>),
        "chromakey" => Ok(ChromaKeyFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "chromahold" => Ok(ChromaKeyFilter::parse(args, true)? as Box<dyn FilterInstance>),
        "colorkey" => Ok(ColorKeyFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "colorhold" => Ok(ColorKeyFilter::parse(args, true)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aspect(spec: &str, kind: AspectKind) -> Box<AspectFilter> {
        AspectFilter::parse(spec, kind).unwrap()
    }

    #[test]
    fn aspect_defaults_and_ranges() {
        let f = aspect("", AspectKind::Setdar);
        assert_eq!(f.ratio_str, "0");
        assert_eq!(f.max, 100);
        let f = aspect("16/9:50", AspectKind::Setdar);
        assert_eq!(f.ratio_str, "16/9");
        assert_eq!(f.max, 50);
        // aliases share one offset: positional shorthand is ratio then max
        let f = aspect("4/3:2", AspectKind::Setsar);
        assert_eq!(f.ratio_str, "4/3");
        assert_eq!(f.max, 2);
        assert!(AspectFilter::parse("16/9:0", AspectKind::Setdar).is_err());
        assert!(AspectFilter::parse("bogus_key=1", AspectKind::Setdar).is_err());
    }

    #[test]
    fn aspect_ratio_math() {
        let mut f = aspect("16/9", AspectKind::Setdar);
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 64;
        link.h = 48;
        link.format = AV_PIX_FMT_YUV420P;
        f.configure(&link).unwrap();
        assert_eq!(f.sar(), AVRational::new(4, 3));
        assert_eq!(f.dar(), AVRational::new(16, 9));

        let mut f = aspect("'4:3'", AspectKind::Setdar);
        f.configure(&link).unwrap();
        // quoted "4:3": the expression fails, av_parse_ratio parses num:den
        // -> 4/3; SAR on a 64x48 frame is 1/1
        assert_eq!(f.sar(), AVRational::new(1, 1));
        assert_eq!(f.dar(), AVRational::new(4, 3));

        let mut f = aspect("", AspectKind::Setdar);
        f.configure(&link).unwrap();
        assert_eq!(f.sar(), AVRational::new(1, 1));
        assert_eq!(f.dar(), AVRational::new(64, 48));

        let mut f = aspect("4/3", AspectKind::Setsar);
        f.configure(&link).unwrap();
        assert_eq!(f.sar(), AVRational::new(4, 3));
        assert_eq!(f.dar(), AVRational::new(16, 9));
    }

    #[test]
    fn rgb_to_uv_values() {
        // black maps to the neutral chroma
        assert_eq!(rgb_to_u([0, 0, 0, 255]), 128);
        assert_eq!(rgb_to_v([0, 0, 0, 255]), 128);
        // green (0,255,0): U = ((-339*255+511)>>10)+128 = 44
        assert_eq!(rgb_to_u([0, 255, 0, 255]), 44);
        assert_eq!(rgb_to_v([0, 255, 0, 255]), 21);
        // red (255,0,0): V = ((512*255+511)>>10)+128 = 255
        assert_eq!(rgb_to_u([255, 0, 0, 255]), 85);
        assert_eq!(rgb_to_v([255, 0, 0, 255]), 255);
    }

    #[test]
    fn avgblur_option_defaults() {
        let f = AvgBlurFilter::parse("").unwrap();
        assert_eq!(f.size_x, 1);
        assert_eq!(f.size_y, 0);
        assert_eq!(f.planes, 0xF);
        assert!(AvgBlurFilter::parse("sizeX=0").is_err());
        assert!(AvgBlurFilter::parse("sizeX=1025").is_err());
        assert!(AvgBlurFilter::parse("planes=16").is_err());
        assert!(AvgBlurFilter::parse("sizeY=1025").is_err());
    }

    #[test]
    fn colorkey_rgba_map() {
        for (name, want) in [
            ("rgba", [0u8, 1, 2, 3]),
            ("argb", [1, 2, 3, 0]),
            ("bgra", [2, 1, 0, 3]),
            ("abgr", [3, 2, 1, 0]),
        ] {
            let fmt = rustmpeg_util::av_pix_fmt_from_name(name).unwrap();
            let d = av_pix_fmt_desc_get(fmt).unwrap();
            assert_eq!(fill_rgba_map(d).unwrap(), want, "{name}");
        }
    }

    #[test]
    fn chromakey_option_defaults() {
        let f = ChromaKeyFilter::parse("", false).unwrap();
        assert_eq!(f.rgba, [0, 0, 0, 255]);
        assert_eq!(f.similarity, 0.01);
        assert_eq!(f.blend, 0.0);
        assert!(!f.is_yuv);
        assert!(ChromaKeyFilter::parse("similarity=0", false).is_err());
        assert!(ChromaKeyFilter::parse("blend=1.5", false).is_err());
        assert!(ChromaKeyFilter::parse("color=notacolor", false).is_err());
    }
}
