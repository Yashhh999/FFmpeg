//! Extra libavfilter ports (wave-54).
//!
//! * `negate`      — vf_negate.c
//! * `colorlevels` — vf_colorlevels.c
//! * `highpass`    — af_biquads.c (FilterType highpass)
//! * `lowpass`     — af_biquads.c (FilterType lowpass)
//! * `afade`       — af_afade.c
//!
//! Every filter follows the upstream reference at release/9.1: option
//! names/defaults/ranges, sample-format selection and the exact
//! arithmetic types used by the C templates (float coefficients for
//! s16/f32, double for s32/f64; direct form I state per channel).

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, PixDesc, AV_NOPTS_VALUE};

const EINVAL: i32 = -22;

// ------------------------------------------------------------------ args

/// Split a filter argument string on ':' outside quotes (same subset as
/// filters2: quotes are kept for later stripping).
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

/// `key=value` with an identifier key, split on the first '=' outside
/// quotes. One layer of surrounding quotes is removed from the value.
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
                    && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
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

fn parse_bool(s: &str) -> Result<bool, i32> {
    match strip_quotes(s).trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => other.parse::<i32>().map(|v| v != 0).map_err(|_| EINVAL),
    }
}

fn parse_i64(s: &str) -> Result<i64, i32> {
    let t = strip_quotes(s);
    let t = t.trim();
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i64::from_str_radix(h, 16).map_err(|_| EINVAL)
    } else {
        t.parse::<i64>().map_err(|_| EINVAL)
    }
}

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

// -------------------------------------------------------- video plumbing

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

/// Plane dimensions following the upstream `AV_CEIL_RSHIFT` usage.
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

/// (component step in bytes, bit depth) for a plane.
fn plane_step_depth(d: &PixDesc, p: usize) -> (usize, i32) {
    if p >= 4 {
        return (1, 8);
    }
    let step = d.max_step[p].max(1) as usize;
    let comp = d.max_step_comp[p].clamp(0, 3) as usize;
    (step, d.comp[comp].depth)
}

fn be_format(d: &PixDesc) -> bool {
    d.flags & AV_PIX_FMT_FLAG_BE != 0
}

fn checked_mul(a: usize, b: usize) -> Result<usize, i32> {
    a.checked_mul(b).ok_or(AVERROR_INVALIDDATA)
}

/// Validated view of one source plane.
struct SrcPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    step: usize,
    depth: i32,
}

fn src_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<SrcPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let (step, depth) = plane_step_depth(d, p);
    let row_bytes = checked_mul(pw, step)?;
    let ls_raw = f.linesize[p];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 { row_bytes } else { ls_raw as usize };
    if linesize < row_bytes {
        return Err(AVERROR_INVALIDDATA);
    }
    if f.buf[p].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = f.plane(p);
    let need = if ph == 0 {
        0
    } else {
        (ph - 1)
            .checked_mul(linesize)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(AVERROR_INVALIDDATA)?
    };
    if data.len() < need {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(SrcPlane {
        data,
        linesize,
        pw,
        ph,
        step,
        depth,
    })
}

fn src_row<'a>(p: &SrcPlane<'a>, row: usize) -> Result<&'a [u8], i32> {
    let start = row.checked_mul(p.linesize).ok_or(AVERROR_INVALIDDATA)?;
    let end = start
        .checked_add(p.pw * p.step)
        .ok_or(AVERROR_INVALIDDATA)?;
    p.data.get(start..end).ok_or(AVERROR_INVALIDDATA)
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

// ------------------------------------------------------------------ negate

const COMP_R: i64 = 0x01;
const COMP_G: i64 = 0x02;
const COMP_B: i64 = 0x04;
const COMP_A: i64 = 0x08;
const COMP_Y: i64 = 0x10;
const COMP_U: i64 = 0x20;
const COMP_V: i64 = 0x40;

fn parse_components(s: &str) -> Result<i64, i32> {
    let t = strip_quotes(s);
    if t.trim().is_empty() {
        return Err(EINVAL);
    }
    let mut v = 0i64;
    for part in t.split('+') {
        let p = part.trim().to_ascii_lowercase();
        v |= match p.as_str() {
            "y" => COMP_Y,
            "u" => COMP_U,
            "v" => COMP_V,
            "r" => COMP_R,
            "g" => COMP_G,
            "b" => COMP_B,
            "a" => COMP_A,
            _ => parse_i64(p.as_str())?,
        };
    }
    if !(1..=0xff).contains(&v) {
        return Err(EINVAL);
    }
    Ok(v)
}

/// `vf_negate.c` negate.
pub struct NegateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub requested_components: i64,
    pub negate_alpha: bool,
}

impl NegateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            requested_components: 0x77,
            negate_alpha: false,
        };
        let positional = ["components", "negate_alpha"];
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
            match key.as_str() {
                "components" => s.requested_components = parse_components(&val)?,
                "negate_alpha" => s.negate_alpha = parse_bool(&val)?,
                _ => return Err(EINVAL),
            }
        }
        Ok(Box::new(s))
    }

    /// planes bitmask exactly as in config_input (before the packed
    /// override).
    fn planes_mask(&self, d: &PixDesc) -> Result<u32, i32> {
        let mut planes: u32 = if self.negate_alpha { 0xF } else { 0x7 };
        if self.requested_components != 0x77 {
            let mut comp_avail = if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
                COMP_R | COMP_G | COMP_B
            } else {
                COMP_Y
                    | if d.nb_components > 2 {
                        COMP_U | COMP_V
                    } else {
                        0
                    }
            };
            if d.flags & AV_PIX_FMT_FLAG_ALPHA != 0 {
                comp_avail |= COMP_A;
            }
            if self.requested_components & !comp_avail != 0 {
                return Err(EINVAL);
            }
            planes = 0;
            if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
                if self.requested_components & COMP_Y != 0 {
                    planes |= 1;
                }
                if self.requested_components & COMP_U != 0 {
                    planes |= 2;
                }
                if self.requested_components & COMP_V != 0 {
                    planes |= 4;
                }
                if self.requested_components & COMP_A != 0 {
                    planes |= 8;
                }
            } else {
                if self.requested_components & COMP_R != 0 {
                    planes |= 4;
                }
                if self.requested_components & COMP_G != 0 {
                    planes |= 1;
                }
                if self.requested_components & COMP_B != 0 {
                    planes |= 2;
                }
                if self.requested_components & COMP_A != 0 {
                    planes |= 8;
                }
            }
        }
        Ok(planes)
    }

    /// Byte mask for packed RGB(A): `1 << rgba_map[comp]`.
    fn packed_component_mask(&self, d: &PixDesc) -> u32 {
        let db = ((d.comp[0].depth + 7) / 8).max(1);
        let mut mask = 0u32;
        let bits = [COMP_R, COMP_G, COMP_B, COMP_A];
        for (i, bit) in bits.iter().enumerate() {
            if self.requested_components & bit != 0 && i < d.nb_components.max(0) as usize {
                let pos = (d.comp[i].offset / db) as u32;
                if pos < 32 {
                    mask |= 1 << pos;
                }
            }
        }
        mask
    }
}

fn negate_bytes(dst: &mut [u8], src: &[u8], depth: i32, max: i32) {
    if depth <= 8 {
        for (d, s) in dst.iter_mut().zip(src) {
            *d = 255 - *s;
        }
    } else {
        let nsamp = src.len() / 2;
        for i in 0..nsamp {
            let v = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as i32;
            let n = (max - v) as u16;
            dst[2 * i..2 * i + 2].copy_from_slice(&n.to_le_bytes());
        }
    }
}

impl FilterInstance for NegateFilter {
    fn name(&self) -> &str {
        "negate"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            let d = av_pix_fmt_desc_get(in_link.format).ok_or(AVERROR_INVALIDDATA)?;
            self.planes_mask(d)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if be_format(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes_mask = self.planes_mask(d)?;
        let is_packed =
            d.flags & AV_PIX_FMT_FLAG_PLANAR == 0 && d.nb_components > 1;
        if is_packed {
            planes_mask = 1;
        }
        let comp_mask = self.packed_component_mask(d);
        let nplanes = plane_count(d);
        let mut out_planes = Vec::with_capacity(nplanes);
        let mut out_ls = Vec::with_capacity(nplanes);
        for p in 0..nplanes {
            let sp = src_plane(&f, p, d)?;
            if sp.depth > 16 {
                // Upstream negate has no float/deep pixel formats.
                return Err(AVERROR_INVALIDDATA);
            }
            let row_bytes = checked_mul(sp.pw, sp.step)?;
            let mut dst = vec![0u8; checked_mul(row_bytes, sp.ph)?];
            let max = (1i32 << sp.depth) - 1;
            for r in 0..sp.ph {
                let srow = src_row(&sp, r)?;
                let d0 = r * row_bytes;
                let drow = &mut dst[d0..d0 + row_bytes];
                if p != 0 || !is_packed {
                    if (1u32 << p) & planes_mask != 0 {
                        negate_bytes(drow, srow, sp.depth, max);
                    } else {
                        drow.copy_from_slice(srow);
                    }
                } else {
                    // packed RGB(A): per component byte
                    let bps = if sp.depth <= 8 {
                        1usize
                    } else {
                        2usize
                    };
                    let spp = sp.step / bps; // samples per pixel
                    for x in 0..sp.pw {
                        for j in 0..spp {
                            let idx = x * spp + j;
                            if comp_mask & (1 << j) != 0 {
                                if bps == 1 {
                                    drow[idx] = 255 - srow[idx];
                                } else {
                                    let v = u16::from_le_bytes([
                                        srow[2 * idx],
                                        srow[2 * idx + 1],
                                    ]) as i32;
                                    drow[2 * idx..2 * idx + 2]
                                        .copy_from_slice(&((max - v) as u16).to_le_bytes());
                                }
                            } else if bps == 1 {
                                drow[idx] = srow[idx];
                            } else {
                                drow[2 * idx..2 * idx + 2]
                                    .copy_from_slice(&srow[2 * idx..2 * idx + 2]);
                            }
                        }
                    }
                }
            }
            out_ls.push(i32::try_from(row_bytes).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// ------------------------------------------------------------- colorlevels

const COLOR_PRESERVE_LUM: i32 = 1;
const COLOR_PRESERVE_MAX: i32 = 2;
const COLOR_PRESERVE_AVG: i32 = 3;
const COLOR_PRESERVE_SUM: i32 = 4;
const COLOR_PRESERVE_NRM: i32 = 5;
const COLOR_PRESERVE_PWR: i32 = 6;
const NB_PRESERVE: i32 = 7;

#[derive(Clone, Copy)]
struct Range {
    in_min: f64,
    in_max: f64,
    out_min: f64,
    out_max: f64,
}

impl Default for Range {
    fn default() -> Self {
        Self {
            in_min: 0.0,
            in_max: 1.0,
            out_min: 0.0,
            out_max: 1.0,
        }
    }
}

fn clip_uint8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn max3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).max(c)
}

fn min3(a: f32, b: f32, c: f32) -> f32 {
    a.min(b).min(c)
}

fn preserve_color_fn(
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
        COLOR_PRESERVE_LUM => (max3(ir, ig, ib) + min3(ir, ig, ib), max3(r, g, b) + min3(r, g, b)),
        COLOR_PRESERVE_MAX => (max3(ir, ig, ib), max3(r, g, b)),
        COLOR_PRESERVE_AVG => ((ir + ig + ib + 1.0) / 3.0, (r + g + b + 1.0) / 3.0),
        COLOR_PRESERVE_SUM => (ir + ig + ib, r + g + b),
        COLOR_PRESERVE_NRM => {
            let (irn, ign, ibn) = (ir / max, ig / max, ib / max);
            let (rn, gn, bn) = (r / max, g / max, b / max);
            (
                (irn * irn + ign * ign + ibn * ibn).sqrt(),
                (rn * rn + gn * gn + bn * bn).sqrt(),
            )
        }
        COLOR_PRESERVE_PWR => {
            let (irn, ign, ibn) = (ir / max, ig / max, ib / max);
            let (rn, gn, bn) = (r / max, g / max, b / max);
            (
                (irn * irn * irn + ign * ign * ign + ibn * ibn * ibn).cbrt(),
                (rn * rn * rn + gn * gn * gn + bn * bn * bn).cbrt(),
            )
        }
        _ => (0.0, 0.0),
    }
}

/// `vf_colorlevels.c` colorlevels (8-bit RGB/GBRP subset of the upstream
/// pixel formats available in this codebase).
pub struct ColorLevelsFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    range: [Range; 4],
    preserve_color: i32,
}

impl ColorLevelsFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            range: [Range::default(); 4],
            preserve_color: 0,
        };
        for seg in split_segments(args.trim()) {
            if seg.trim().is_empty() {
                continue;
            }
            let (key, val) = match segment_kv(&seg) {
                Some((k, v)) => (k, v),
                None => return Err(EINVAL),
            };
            let comp_slot = |k: &str| -> Option<(usize, usize)> {
                let b = k.as_bytes();
                if b.len() < 4 {
                    return None;
                }
                let comp = match b[0] {
                    b'r' => 0,
                    b'g' => 1,
                    b'b' => 2,
                    b'a' => 3,
                    _ => return None,
                };
                let slot = match &k[1..] {
                    "imin" => 0,
                    "imax" => 1,
                    "omin" => 2,
                    "omax" => 3,
                    _ => return None,
                };
                Some((comp, slot))
            };
            if key == "preserve" {
                let v = strip_quotes(&val).to_ascii_lowercase();
                s.preserve_color = match v.as_str() {
                    "none" => 0,
                    "lum" => 1,
                    "max" => 2,
                    "avg" => 3,
                    "sum" => 4,
                    "nrm" => 5,
                    "pwr" => 6,
                    other => other.parse::<i32>().map_err(|_| EINVAL)?,
                };
                if !(0..NB_PRESERVE).contains(&s.preserve_color) {
                    return Err(EINVAL);
                }
                continue;
            }
            let (comp, slot) = comp_slot(&key).ok_or(EINVAL)?;
            let v = parse_f64(&val)?;
            let allowed = match slot {
                0 | 1 => (-1.0..=1.0).contains(&v),
                _ => (0.0..=1.0).contains(&v),
            };
            if !allowed {
                return Err(EINVAL);
            }
            let r = &mut s.range[comp];
            match slot {
                0 => r.in_min = v,
                1 => r.in_max = v,
                2 => r.out_min = v,
                _ => r.out_max = v,
            }
        }
        Ok(Box::new(s))
    }
}

impl FilterInstance for ColorLevelsFilter {
    fn name(&self) -> &str {
        "colorlevels"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            let d = av_pix_fmt_desc_get(in_link.format).ok_or(AVERROR_INVALIDDATA)?;
            if d.flags & AV_PIX_FMT_FLAG_RGB == 0 || d.comp[0].depth != 8 {
                return Err(EINVAL);
            }
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.flags & AV_PIX_FMT_FLAG_RGB == 0 || d.comp[0].depth != 8 || be_format(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        if f.width <= 0 || f.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let w = f.width as usize;
        let h = f.height as usize;
        let nb_comp = d.nb_components.max(0) as usize;
        let planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        let step = if planar {
            1usize
        } else {
            d.max_step[0].max(1) as usize
        };
        let linesize = w * step;
        let nplanes = plane_count(d);
        if nplanes > 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        // Source plane views (tight validation).
        let mut spv: Vec<SrcPlane> = Vec::with_capacity(nplanes);
        for p in 0..nplanes {
            spv.push(src_plane(&f, p, d)?);
        }

        // rgba_map: byte/sample position of each logical component.
        let db = ((d.comp[0].depth + 7) / 8).max(1) as usize;
        let mut rgba_map = [0usize; 4];
        for i in 0..4 {
            rgba_map[i] = if i < nb_comp {
                (d.comp[i].offset as usize) / db
            } else {
                i
            };
        }
        let plane_of = |i: usize| -> usize {
            if planar {
                d.comp[i].plane as usize
            } else {
                0
            }
        };
        let offset_of = |i: usize| -> usize {
            if planar {
                0
            } else {
                rgba_map[i]
            }
        };

        // Per-component (imin, omin, coeff) as in filter_frame().
        let mut imin = [0i32; 4];
        let mut omin = [0i32; 4];
        let mut coeff = [0f32; 4];
        for i in 0..nb_comp {
            let r = self.range[i];
            let mut im = (r.in_min * 255.0).round_ties_even() as i32;
            let imax = (r.in_max * 255.0).round_ties_even() as i32;
            let om = (r.out_min * 255.0).round_ties_even() as i32;
            let omax = (r.out_max * 255.0).round_ties_even() as i32;
            // Upstream scans in->data[0] with the rgba_map offset even for
            // planar formats; ported literally.
            let pl = &spv[0];
            let off = rgba_map[i];
            let ls = pl.linesize;
            let data = pl.data;
            if im < 0 {
                im = 255;
                for y in 0..h {
                    let base = y * ls;
                    for x in (0..linesize).step_by(step) {
                        let idx = base + x + off;
                        let v = *data.get(idx).ok_or(AVERROR_INVALIDDATA)? as i32;
                        im = im.min(v);
                    }
                }
            }
            let mut imax_v = imax;
            if imax_v < 0 {
                imax_v = 0;
                for y in 0..h {
                    let base = y * ls;
                    for x in (0..linesize).step_by(step) {
                        let idx = base + x + off;
                        let v = *data.get(idx).ok_or(AVERROR_INVALIDDATA)? as i32;
                        imax_v = imax_v.max(v);
                    }
                }
            }
            imin[i] = im;
            omin[i] = om;
            coeff[i] = ((omax - om) as f64 / (imax_v - im) as f64) as f32;
        }

        // Output planes mirror the source geometry with tight linesizes.
        let mut out_planes: Vec<Vec<u8>> = Vec::with_capacity(nplanes);
        let mut out_ls: Vec<i32> = Vec::with_capacity(nplanes);
        for p in 0..nplanes {
            let pl = &spv[p];
            let bytes = checked_mul(checked_mul(pl.pw, pl.step)?, pl.ph)?;
            out_planes.push(vec![0u8; bytes]);
            out_ls.push(i32::try_from(pl.pw * pl.step).map_err(|_| AVERROR_INVALIDDATA)?);
        }

        for y in 0..h {
            // R/G/B pass (one iteration per pixel, like DO_COMMON).
            if nb_comp >= 3 {
                let (pr, pg, pb) = (plane_of(0), plane_of(1), plane_of(2));
                let (or_off, og_off, ob_off) = (offset_of(0), offset_of(1), offset_of(2));
                let (sr, sg, sb) = (&spv[pr], &spv[pg], &spv[pb]);
                let (dr_ls, dg_ls, db_ls) =
                    (out_ls[pr] as usize, out_ls[pg] as usize, out_ls[pb] as usize);
                for x in (0..linesize).step_by(step) {
                    let ir = *sr
                        .data
                        .get(y * sr.linesize + x + or_off)
                        .ok_or(AVERROR_INVALIDDATA)? as i32;
                    let ig = *sg
                        .data
                        .get(y * sg.linesize + x + og_off)
                        .ok_or(AVERROR_INVALIDDATA)? as i32;
                    let ib = *sb
                        .data
                        .get(y * sb.linesize + x + ob_off)
                        .ok_or(AVERROR_INVALIDDATA)? as i32;
                    let (mut or_, mut og, mut ob);
                    if self.preserve_color > 0 {
                        or_ = ((ir - imin[0]) as f32 * coeff[0] + omin[0] as f32) as i32;
                        og = ((ig - imin[1]) as f32 * coeff[1] + omin[1] as f32) as i32;
                        ob = ((ib - imin[2]) as f32 * coeff[2] + omin[2] as f32) as i32;
                        let (icolor, ocolor) = preserve_color_fn(
                            self.preserve_color,
                            ir as f32,
                            ig as f32,
                            ib as f32,
                            or_ as f32,
                            og as f32,
                            ob as f32,
                            255.0,
                        );
                        if ocolor > 0.0 {
                            let ratio = icolor / ocolor;
                            or_ = (or_ as f32 * ratio) as i32;
                            og = (og as f32 * ratio) as i32;
                            ob = (ob as f32 * ratio) as i32;
                        }
                    } else {
                        or_ = ((ir - imin[0]) as f32 * coeff[0] + omin[0] as f32) as i32;
                        og = ((ig - imin[1]) as f32 * coeff[1] + omin[1] as f32) as i32;
                        ob = ((ib - imin[2]) as f32 * coeff[2] + omin[2] as f32) as i32;
                    }
                    let (di, dj, dk) = (
                        y * dr_ls + x + or_off,
                        y * dg_ls + x + og_off,
                        y * db_ls + x + ob_off,
                    );
                    out_planes[pr][di] = clip_uint8(or_);
                    out_planes[pg][dj] = clip_uint8(og);
                    out_planes[pb][dk] = clip_uint8(ob);
                }
            }
            if nb_comp == 4 {
                let i = 3;
                let p = plane_of(i);
                let off = offset_of(i);
                let src = &spv[p];
                let sbase = y * src.linesize;
                let dbase = y * out_ls[p] as usize;
                let (mi, mo, cf) = (imin[i], omin[i], coeff[i]);
                for x in (0..linesize).step_by(step) {
                    let ia = *src.data.get(sbase + x + off).ok_or(AVERROR_INVALIDDATA)? as i32;
                    let v = ((ia - mi) as f32 * cf + mo as f32) as i32;
                    out_planes[p][dbase + x + off] = clip_uint8(v);
                }
            }
        }

        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// ----------------------------------------------------------- biquad audio

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleKind {
    S16,
    S32,
    Flt,
    Dbl,
}

impl SampleKind {
    fn from_fmt(fmt: i32) -> Option<(Self, bool)> {
        Some(match fmt {
            AV_SAMPLE_FMT_S16 => (Self::S16, false),
            AV_SAMPLE_FMT_S16P => (Self::S16, true),
            AV_SAMPLE_FMT_S32 => (Self::S32, false),
            AV_SAMPLE_FMT_S32P => (Self::S32, true),
            AV_SAMPLE_FMT_FLT => (Self::Flt, false),
            AV_SAMPLE_FMT_FLTP => (Self::Flt, true),
            AV_SAMPLE_FMT_DBL => (Self::Dbl, false),
            AV_SAMPLE_FMT_DBLP => (Self::Dbl, true),
            _ => return None,
        })
    }

    fn bps(self) -> usize {
        match self {
            Self::S16 => 2,
            Self::S32 | Self::Flt => 4,
            Self::Dbl => 8,
        }
    }

    /// `ftype` of the filter template: float for s16/flt, double for
    /// s32/dbl.
    fn is_f32_path(self) -> bool {
        matches!(self, Self::S16 | Self::Flt)
    }
}

struct AudioLayout {
    kind: SampleKind,
    planar: bool,
    bps: usize,
    channels: usize,
    nb_samples: usize,
}

fn audio_layout(f: &AVFrame, link: &Link) -> Result<AudioLayout, i32> {
    if f.nb_samples <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (kind, planar) = SampleKind::from_fmt(f.format).ok_or(AVERROR_INVALIDDATA)?;
    let channels = if f.channels > 0 {
        f.channels
    } else if f.channel_layout != 0 {
        f.channel_layout.count_ones() as i32
    } else if link.channels > 0 {
        link.channels
    } else {
        1
    };
    if channels <= 0 || channels > 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(AudioLayout {
        kind,
        planar,
        bps: kind.bps(),
        channels: channels as usize,
        nb_samples: f.nb_samples as usize,
    })
}

/// Copy the usable audio planes of `f` into tight Vec buffers.
fn audio_planes(f: &AVFrame, l: &AudioLayout) -> Result<Vec<Vec<u8>>, i32> {
    let nplanes = if l.planar { l.channels } else { 1 };
    let row_bytes = if l.planar {
        checked_mul(l.nb_samples, l.bps)?
    } else {
        checked_mul(checked_mul(l.nb_samples, l.channels)?, l.bps)?
    };
    let mut out = Vec::with_capacity(nplanes);
    for p in 0..nplanes {
        if f.buf[p].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let data = f.plane(p);
        if data.len() < row_bytes {
            return Err(AVERROR_INVALIDDATA);
        }
        out.push(data[..row_bytes].to_vec());
    }
    Ok(out)
}

fn make_audio_output(
    src: &AVFrame,
    planes: Vec<Vec<u8>>,
    linesizes: &[i32],
    channels: i32,
) -> AVFrame {
    let mut out = src.clone();
    for slot in out.buf.iter_mut() {
        *slot = None;
    }
    out.linesize = [0; 8];
    out.channels = channels;
    out.width = 0;
    out.height = 0;
    for (i, b) in planes.into_iter().enumerate() {
        if i >= 8 {
            break;
        }
        out.linesize[i] = linesizes.get(i).copied().unwrap_or(0);
        out.buf[i] = Some(AVBuffer::from_bytes(&b));
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BiquadKind {
    Highpass,
    Lowpass,
}

const WT_NONE: i32 = 0;
const WT_HERTZ: i32 = 1;
const WT_OCTAVE: i32 = 2;
const WT_QFACTOR: i32 = 3;
const WT_SLOPE: i32 = 4;
const WT_KHERTZ: i32 = 5;

/// `af_biquads.c` highpass/lowpass (direct form I, auto precision).
pub struct BiquadFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    kind: BiquadKind,
    pub frequency: f64,
    pub width_type: i32,
    pub width: f64,
    pub poles: i32,
    pub mix: f64,
    pub ch_layout_str: String,
    pub normalize: bool,
    a: [f64; 3],
    b: [f64; 3],
    bypass: bool,
    configured_rate: i32,
    cache: Vec<[f64; 4]>,
}

impl BiquadFilter {
    fn parse_kind(kind: BiquadKind, args: &str) -> Result<Box<Self>, i32> {
        let (def_freq, def_width) = match kind {
            BiquadKind::Highpass => (3000.0, 0.707),
            BiquadKind::Lowpass => (500.0, 0.707),
        };
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            kind,
            frequency: def_freq,
            width_type: WT_QFACTOR,
            width: def_width,
            poles: 2,
            mix: 1.0,
            ch_layout_str: "all".to_string(),
            normalize: false,
            a: [1.0, 0.0, 0.0],
            b: [0.0, 0.0, 0.0],
            bypass: false,
            configured_rate: 0,
            cache: Vec::new(),
        };
        let positional = [
            "frequency",
            "width_type",
            "width",
            "poles",
            "mix",
            "channels",
            "normalize",
        ];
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
            match key.as_str() {
                "frequency" | "f" => {
                    s.frequency = parse_f64(&val)?;
                    if !(0.0..=999999.0).contains(&s.frequency) {
                        return Err(EINVAL);
                    }
                }
                "width_type" | "t" => s.width_type = parse_width_type(&val)?,
                "width" | "w" => {
                    s.width = parse_f64(&val)?;
                    if !(0.0..=99999.0).contains(&s.width) {
                        return Err(EINVAL);
                    }
                }
                "poles" | "p" => {
                    s.poles = parse_i64(&val)? as i32;
                    if !(1..=2).contains(&s.poles) {
                        return Err(EINVAL);
                    }
                }
                "mix" | "m" => {
                    s.mix = parse_f64(&val)?;
                    if !(0.0..=1.0).contains(&s.mix) {
                        return Err(EINVAL);
                    }
                }
                "channels" | "c" => s.ch_layout_str = strip_quotes(&val),
                "normalize" | "n" => s.normalize = parse_bool(&val)?,
                _ => return Err(EINVAL),
            }
        }
        Ok(Box::new(s))
    }

    pub fn parse_highpass(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(BiquadKind::Highpass, args)
    }

    pub fn parse_lowpass(args: &str) -> Result<Box<Self>, i32> {
        Self::parse_kind(BiquadKind::Lowpass, args)
    }

    /// `config_filter(outlink, reset=1)`.
    fn setup(&mut self, sample_rate: i32) -> Result<(), i32> {
        if sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.configured_rate = sample_rate;
        let gain = 0.0f64;
        let a_gain = 10f64.powf(gain / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * self.frequency / sample_rate as f64;
        let _k = (w0 / 2.0).tan();

        self.bypass = (w0 > std::f64::consts::PI || w0 <= 0.0) || self.width <= 0.0;
        if self.bypass {
            return Ok(());
        }
        if w0 > std::f64::consts::PI || w0 <= 0.0 {
            return Err(EINVAL);
        }

        let alpha = match self.width_type {
            WT_NONE => 0.0,
            WT_HERTZ => w0.sin() / (2.0 * self.frequency / self.width),
            WT_KHERTZ => w0.sin() / (2.0 * self.frequency / (self.width * 1000.0)),
            WT_OCTAVE => {
                w0.sin() * ((2f64.ln() / 2.0 * self.width * w0) / w0.sin()).sinh()
            }
            WT_QFACTOR => w0.sin() / (2.0 * self.width),
            WT_SLOPE => {
                w0.sin() / 2.0
                    * ((a_gain + 1.0 / a_gain) * (1.0 / self.width - 1.0) + 2.0).sqrt()
            }
            _ => return Err(EINVAL),
        };
        let cos_w0 = w0.cos();

        match self.kind {
            BiquadKind::Lowpass => {
                if self.poles == 1 {
                    self.a[0] = 1.0;
                    self.a[1] = -(-w0).exp();
                    self.a[2] = 0.0;
                    self.b[0] = 1.0 + self.a[1];
                    self.b[1] = 0.0;
                    self.b[2] = 0.0;
                } else {
                    self.a[0] = 1.0 + alpha;
                    self.a[1] = -2.0 * cos_w0;
                    self.a[2] = 1.0 - alpha;
                    self.b[0] = (1.0 - cos_w0) / 2.0;
                    self.b[1] = 1.0 - cos_w0;
                    self.b[2] = (1.0 - cos_w0) / 2.0;
                }
            }
            BiquadKind::Highpass => {
                if self.poles == 1 {
                    self.a[0] = 1.0;
                    self.a[1] = -(-w0).exp();
                    self.a[2] = 0.0;
                    self.b[0] = (1.0 - self.a[1]) / 2.0;
                    self.b[1] = -self.b[0];
                    self.b[2] = 0.0;
                } else {
                    self.a[0] = 1.0 + alpha;
                    self.a[1] = -2.0 * cos_w0;
                    self.a[2] = 1.0 - alpha;
                    self.b[0] = (1.0 + cos_w0) / 2.0;
                    self.b[1] = -(1.0 + cos_w0);
                    self.b[2] = (1.0 + cos_w0) / 2.0;
                }
            }
        }

        self.a[1] /= self.a[0];
        self.a[2] /= self.a[0];
        self.b[0] /= self.a[0];
        self.b[1] /= self.a[0];
        self.b[2] /= self.a[0];
        self.a[0] /= self.a[0];

        if self.normalize && (self.b[0] + self.b[1] + self.b[2]).abs() > 1e-6 {
            let factor = (self.a[0] + self.a[1] + self.a[2])
                / (self.b[0] + self.b[1] + self.b[2]);
            self.b[0] *= factor;
            self.b[1] *= factor;
            self.b[2] *= factor;
        }

        for c in self.cache.iter_mut() {
            *c = [0.0; 4];
        }
        Ok(())
    }

    fn channel_mask(&self) -> Result<Option<u64>, i32> {
        if self.ch_layout_str.trim().eq_ignore_ascii_case("all") {
            return Ok(None);
        }
        let t = self.ch_layout_str.trim().to_ascii_lowercase();
        let mask = match t.as_str() {
            "mono" => 0x4u64,
            "stereo" => 0x3,
            "2.1" => 0x7,
            "3.0" => 0xb,
            "4.0" => 0xf,
            "5.1" => 0x3f,
            "7.1" => 0xff,
            _ => parse_i64(&t)? as u64,
        };
        Ok(Some(mask))
    }
}

fn parse_width_type(s: &str) -> Result<i32, i32> {
    let t = strip_quotes(s).to_ascii_lowercase();
    let v = match t.as_str() {
        "h" | "hz" => WT_HERTZ,
        "q" => WT_QFACTOR,
        "o" | "octave" => WT_OCTAVE,
        "s" | "slope" => WT_SLOPE,
        "k" | "khz" => WT_KHERTZ,
        "none" => WT_NONE,
        other => other.parse::<i32>().map_err(|_| EINVAL)?,
    };
    if !(WT_HERTZ..=WT_KHERTZ).contains(&v) {
        return Err(EINVAL);
    }
    Ok(v)
}

fn read_f32(kind: SampleKind, buf: &[u8], off: usize) -> f32 {
    match kind {
        SampleKind::S16 => i16::from_le_bytes([buf[off], buf[off + 1]]) as f32,
        SampleKind::Flt => f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]),
        _ => unreachable!(),
    }
}

fn write_f32(kind: SampleKind, buf: &mut [u8], off: usize, v: f32) {
    match kind {
        SampleKind::S16 => {
            let mut o = v;
            if o < -32768.0 {
                o = -32768.0;
            } else if o > 32767.0 {
                o = 32767.0;
            }
            let s = o as i16;
            buf[off..off + 2].copy_from_slice(&s.to_le_bytes());
        }
        SampleKind::Flt => {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        _ => unreachable!(),
    }
}

fn read_f64(kind: SampleKind, buf: &[u8], off: usize) -> f64 {
    match kind {
        SampleKind::S32 => i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as f64,
        SampleKind::Dbl => f64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ]),
        _ => unreachable!(),
    }
}

fn write_f64(kind: SampleKind, buf: &mut [u8], off: usize, v: f64) {
    match kind {
        SampleKind::S32 => {
            let mut o = v;
            if o < i32::MIN as f64 {
                o = i32::MIN as f64;
            } else if o > i32::MAX as f64 {
                o = i32::MAX as f64;
            }
            let s = o as i32;
            buf[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
        SampleKind::Dbl => {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        _ => unreachable!(),
    }
}

impl FilterInstance for BiquadFilter {
    fn name(&self) -> &str {
        match self.kind {
            BiquadKind::Highpass => "highpass",
            BiquadKind::Lowpass => "lowpass",
        }
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.sample_rate > 0 {
            self.setup(in_link.sample_rate)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let l = audio_layout(&f, link)?;
        let rate = if f.sample_rate > 0 {
            f.sample_rate
        } else {
            link.sample_rate
        };
        if rate != self.configured_rate || self.configured_rate == 0 {
            self.setup(rate)?;
        }
        if self.bypass {
            return Ok(f);
        }
        if self.cache.len() < l.channels {
            self.cache.resize(l.channels, [0.0; 4]);
        }
        let mask = self.channel_mask()?;
        let mut planes = audio_planes(&f, &l)?;
        let a = self.a;
        let b = self.b;
        let n = l.nb_samples;
        for ch in 0..l.channels {
            let selected = match mask {
                None => true,
                Some(m) => m & (1u64 << ch) != 0,
            };
            if !selected {
                continue;
            }
            let plane_idx = if l.planar { ch } else { 0 };
            let stride = if l.planar { 1usize } else { l.channels };
            let bps = l.bps;
            let buf = &mut planes[plane_idx];
            let mut cache = self.cache[ch];
            if l.kind.is_f32_path() {
                let a1 = -(a[1] as f32);
                let a2 = -(a[2] as f32);
                let b0 = b[0] as f32;
                let b1 = b[1] as f32;
                let b2 = b[2] as f32;
                let wet = self.mix as f32;
                let dry = 1.0f32 - wet;
                let mut i1 = cache[0] as f32;
                let mut i2 = cache[1] as f32;
                let mut o1 = cache[2] as f32;
                let mut o2 = cache[3] as f32;
                let mut i = 0usize;
                while i + 1 < n {
                    let off = (i * stride + ch) * bps;
                    let x = read_f32(l.kind, buf, off);
                    let o = i2 * b2 + i1 * b1 + x * b0 + o2 * a2 + o1 * a1;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o;
                    write_f32(l.kind, buf, off, o * wet + x * dry);
                    i += 1;

                    let off = (i * stride + ch) * bps;
                    let x = read_f32(l.kind, buf, off);
                    let o = i2 * b2 + i1 * b1 + x * b0 + o2 * a2 + o1 * a1;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o;
                    write_f32(l.kind, buf, off, o * wet + x * dry);
                    i += 1;
                }
                if i < n {
                    let off = (i * stride + ch) * bps;
                    let x = read_f32(l.kind, buf, off);
                    let o0 = x * b0 + i1 * b1 + i2 * b2 + o1 * a1 + o2 * a2;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o0;
                    write_f32(l.kind, buf, off, o0 * wet + i1 * dry);
                }
                cache = [i1 as f64, i2 as f64, o1 as f64, o2 as f64];
            } else {
                let a1 = -a[1];
                let a2 = -a[2];
                let b0 = b[0];
                let b1 = b[1];
                let b2 = b[2];
                let wet = self.mix;
                let dry = 1.0 - wet;
                let mut i1 = cache[0];
                let mut i2 = cache[1];
                let mut o1 = cache[2];
                let mut o2 = cache[3];
                let mut i = 0usize;
                while i + 1 < n {
                    let off = (i * stride + ch) * bps;
                    let x = read_f64(l.kind, buf, off);
                    let o = i2 * b2 + i1 * b1 + x * b0 + o2 * a2 + o1 * a1;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o;
                    write_f64(l.kind, buf, off, o * wet + x * dry);
                    i += 1;

                    let off = (i * stride + ch) * bps;
                    let x = read_f64(l.kind, buf, off);
                    let o = i2 * b2 + i1 * b1 + x * b0 + o2 * a2 + o1 * a1;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o;
                    write_f64(l.kind, buf, off, o * wet + x * dry);
                    i += 1;
                }
                if i < n {
                    let off = (i * stride + ch) * bps;
                    let x = read_f64(l.kind, buf, off);
                    let o0 = x * b0 + i1 * b1 + i2 * b2 + o1 * a1 + o2 * a2;
                    i2 = i1;
                    i1 = x;
                    o2 = o1;
                    o1 = o0;
                    write_f64(l.kind, buf, off, o0 * wet + i1 * dry);
                }
                cache = [i1, i2, o1, o2];
            }
            self.cache[ch] = cache;
        }
        let linesizes: Vec<i32> = planes
            .iter()
            .map(|p| i32::try_from(p.len()).unwrap_or(i32::MAX))
            .collect();
        Ok(make_audio_output(
            &f,
            planes,
            &linesizes,
            l.channels as i32,
        ))
    }
}

// ------------------------------------------------------------------ afade

const CURVE_NONE: i32 = -1;
const CURVE_TRI: i32 = 0;
const CURVE_QSIN: i32 = 1;
const CURVE_ESIN: i32 = 2;
const CURVE_HSIN: i32 = 3;
const CURVE_LOG: i32 = 4;
const CURVE_IPAR: i32 = 5;
const CURVE_QUA: i32 = 6;
const CURVE_CUB: i32 = 7;
const CURVE_SQU: i32 = 8;
const CURVE_CBR: i32 = 9;
const CURVE_PAR: i32 = 10;
const CURVE_EXP: i32 = 11;
const CURVE_IQSIN: i32 = 12;
const CURVE_IHSIN: i32 = 13;
const CURVE_DESE: i32 = 14;
const CURVE_DESI: i32 = 15;
const CURVE_LOSI: i32 = 16;
const CURVE_SINC: i32 = 17;
const CURVE_ISINC: i32 = 18;
const CURVE_QUAT: i32 = 19;
const CURVE_QUATR: i32 = 20;
const CURVE_QSIN2: i32 = 21;
const CURVE_HSIN2: i32 = 22;
const NB_CURVES: i32 = 23;

fn parse_curve(s: &str) -> Result<i32, i32> {
    let t = strip_quotes(s).to_ascii_lowercase();
    let v = match t.as_str() {
        "nofade" => CURVE_NONE,
        "tri" | "lin" => CURVE_TRI,
        "qsin" => CURVE_QSIN,
        "esin" => CURVE_ESIN,
        "hsin" => CURVE_HSIN,
        "log" => CURVE_LOG,
        "ipar" => CURVE_IPAR,
        "qua" => CURVE_QUA,
        "cub" => CURVE_CUB,
        "squ" => CURVE_SQU,
        "cbr" => CURVE_CBR,
        "par" => CURVE_PAR,
        "exp" => CURVE_EXP,
        "iqsin" => CURVE_IQSIN,
        "ihsin" => CURVE_IHSIN,
        "dese" => CURVE_DESE,
        "desi" => CURVE_DESI,
        "losi" => CURVE_LOSI,
        "sinc" => CURVE_SINC,
        "isinc" => CURVE_ISINC,
        "quat" => CURVE_QUAT,
        "quatr" => CURVE_QUATR,
        "qsin2" => CURVE_QSIN2,
        "hsin2" => CURVE_HSIN2,
        other => other.parse::<i32>().map_err(|_| EINVAL)?,
    };
    if !(CURVE_NONE..NB_CURVES).contains(&v) {
        return Err(EINVAL);
    }
    Ok(v)
}

/// One `S+[.m...][suffix]` field: (whole seconds, microseconds, tail).
fn parse_secs_part(s: &str) -> Result<(i64, i64, &str), i32> {
    let end = s
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(s.len());
    if end == 0 {
        return Err(EINVAL);
    }
    let whole: i64 = s[..end].parse().map_err(|_| EINVAL)?;
    let rest = &s[end..];
    if let Some(r) = rest.strip_prefix('.') {
        let dend = r
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(r.len());
        let digits = &r[..dend];
        let mut us = 0i64;
        let mut n = 100_000i64;
        for c in digits.chars() {
            us += n * (c as i64 - '0' as i64);
            n /= 10;
            if n == 0 {
                break;
            }
        }
        Ok((whole, us, &r[dend..]))
    } else {
        Ok((whole, 0, rest))
    }
}

/// `av_parse_time` for AV_OPT_TYPE_DURATION: microseconds.
fn parse_duration_us(s: &str) -> Result<i64, i32> {
    let text = strip_quotes(s);
    let mut p = text.trim();
    if p.is_empty() {
        return Err(EINVAL);
    }
    let neg = p.starts_with('-');
    if neg {
        p = &p[1..];
    }
    let parts: Vec<&str> = p.split(':').collect();
    let (mut whole, mut us, tail) = parse_secs_part(parts[parts.len() - 1])?;
    match parts.len() {
        1 => {}
        2 => whole += parts[0].parse::<i64>().map_err(|_| EINVAL)? * 60,
        3 => {
            whole += parts[0].parse::<i64>().map_err(|_| EINVAL)? * 3600;
            whole += parts[1].parse::<i64>().map_err(|_| EINVAL)? * 60;
        }
        _ => return Err(EINVAL),
    }
    let mut suffix = 1_000_000i64;
    if tail.starts_with("ms") {
        suffix = 1000;
        us /= 1000;
    } else if tail.starts_with("us") {
        suffix = 1;
        us = 0;
    }
    let t = whole
        .checked_mul(suffix)
        .and_then(|v| v.checked_add(us))
        .ok_or(EINVAL)?;
    Ok(if neg { -t } else { t })
}

fn av_rescale_rnd_near(a: i64, b: i64, c: i64) -> i64 {
    if c <= 0 {
        return i64::MIN;
    }
    let x = a as i128 * b as i128;
    let cc = c as i128;
    let r = if x >= 0 {
        (x + cc / 2) / cc
    } else {
        -((-x + cc / 2) / cc)
    };
    if r < i64::MIN as i128 || r > i64::MAX as i128 {
        i64::MIN
    } else {
        r as i64
    }
}

fn av_rescale_q(a: i64, bq: rustmpeg_util::AVRational, cq: rustmpeg_util::AVRational) -> i64 {
    av_rescale_rnd_near(
        a,
        bq.num as i64 * cq.den as i64,
        cq.num as i64 * bq.den as i64,
    )
}

fn clipd(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

fn cube(a: f64) -> f64 {
    a * a * a
}

fn fade_gain(curve: i32, index: i64, range: i64, silence: f64, unity: f64) -> f64 {
    let mut gain = clipd(1.0 * index as f64 / range as f64);
    match curve {
        CURVE_QSIN => gain = (gain * std::f64::consts::PI / 2.0).sin(),
        CURVE_IQSIN => gain = 0.6366197723675814 * gain.asin(),
        CURVE_ESIN => {
            gain = 1.0 - (std::f64::consts::PI / 4.0 * (cube(2.0 * gain - 1.0) + 1.0)).cos()
        }
        CURVE_HSIN => gain = (1.0 - (gain * std::f64::consts::PI).cos()) / 2.0,
        CURVE_IHSIN => gain = 0.3183098861837907 * (1.0 - 2.0 * gain).acos(),
        CURVE_EXP => gain = (-11.512925464970227 * (1.0 - gain)).exp(),
        CURVE_LOG => gain = clipd(1.0 + 0.2 * gain.log10()),
        CURVE_PAR => gain = 1.0 - (1.0 - gain).sqrt(),
        CURVE_IPAR => gain = 1.0 - (1.0 - gain) * (1.0 - gain),
        CURVE_QUA => gain *= gain,
        CURVE_CUB => gain = cube(gain),
        CURVE_SQU => gain = gain.sqrt(),
        CURVE_CBR => gain = gain.cbrt(),
        CURVE_DESE => {
            gain = if gain <= 0.5 {
                (2.0 * gain).cbrt() / 2.0
            } else {
                1.0 - (2.0 * (1.0 - gain)).cbrt() / 2.0
            }
        }
        CURVE_DESI => {
            gain = if gain <= 0.5 {
                cube(2.0 * gain) / 2.0
            } else {
                1.0 - cube(2.0 * (1.0 - gain)) / 2.0
            }
        }
        CURVE_LOSI => {
            let a = 1.0 / (1.0 - 0.787) - 1.0;
            let aa = 1.0 / (1.0 + (0.0 - ((gain - 0.5) * a * 2.0)).exp());
            let bb = 1.0 / (1.0 + a.exp());
            let cc = 1.0 / (1.0 + (0.0 - a).exp());
            gain = (aa - bb) / (cc - bb);
        }
        CURVE_SINC => {
            gain = if gain >= 1.0 {
                1.0
            } else {
                (std::f64::consts::PI * (1.0 - gain)).sin()
                    / (std::f64::consts::PI * (1.0 - gain))
            }
        }
        CURVE_ISINC => {
            gain = if gain <= 0.0 {
                0.0
            } else {
                1.0 - (std::f64::consts::PI * gain).sin() / (std::f64::consts::PI * gain)
            }
        }
        CURVE_QUAT => gain = gain * gain * gain * gain,
        CURVE_QUATR => gain = gain.powf(0.25),
        CURVE_QSIN2 => {
            let s = (gain * std::f64::consts::PI / 2.0).sin();
            gain = s * s;
        }
        CURVE_HSIN2 => {
            gain = ((1.0 - (gain * std::f64::consts::PI).cos()) / 2.0).powf(2.0)
        }
        CURVE_NONE => gain = 1.0,
        _ => {}
    }
    silence + (unity - silence) * gain
}

/// `af_afade.c` afade.
pub struct AFadeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub fade_type: i32,
    pub curve: i32,
    pub nb_samples: i64,
    pub start_sample: i64,
    pub duration: i64,
    pub start_time: i64,
    pub silence: f64,
    pub unity: f64,
}

impl AFadeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            fade_type: 0,
            curve: CURVE_TRI,
            nb_samples: 44100,
            start_sample: 0,
            duration: 0,
            start_time: 0,
            silence: 0.0,
            unity: 1.0,
        };
        let positional = [
            "type",
            "start_sample",
            "nb_samples",
            "start_time",
            "duration",
            "curve",
            "silence",
            "unity",
        ];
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
            match key.as_str() {
                "type" | "t" => {
                    let v = strip_quotes(&val).to_ascii_lowercase();
                    s.fade_type = match v.as_str() {
                        "in" => 0,
                        "out" => 1,
                        other => other.parse::<i32>().map_err(|_| EINVAL)?,
                    };
                    if !(0..=1).contains(&s.fade_type) {
                        return Err(EINVAL);
                    }
                }
                "start_sample" | "ss" => {
                    s.start_sample = parse_i64(&val)?;
                    if s.start_sample < 0 {
                        return Err(EINVAL);
                    }
                }
                "nb_samples" | "ns" => {
                    s.nb_samples = parse_i64(&val)?;
                    if s.nb_samples < 1 {
                        return Err(EINVAL);
                    }
                }
                "start_time" | "st" => s.start_time = parse_duration_us(&val)?,
                "duration" | "d" => s.duration = parse_duration_us(&val)?,
                "curve" | "c" => s.curve = parse_curve(&val)?,
                "silence" => {
                    s.silence = parse_f64(&val)?;
                    if !(0.0..=1.0).contains(&s.silence) {
                        return Err(EINVAL);
                    }
                }
                "unity" => {
                    s.unity = parse_f64(&val)?;
                    if !(0.0..=1.0).contains(&s.unity) {
                        return Err(EINVAL);
                    }
                }
                _ => return Err(EINVAL),
            }
        }
        if i64::MAX - s.nb_samples < s.start_sample {
            return Err(EINVAL);
        }
        Ok(Box::new(s))
    }

    fn setup(&mut self, sample_rate: i32) {
        if self.duration != 0 {
            self.nb_samples = av_rescale_rnd_near(self.duration, sample_rate as i64, 1_000_000);
        }
        self.duration = 0;
        if self.start_time != 0 {
            self.start_sample = av_rescale_rnd_near(self.start_time, sample_rate as i64, 1_000_000);
        }
        self.start_time = 0;
    }
}

impl FilterInstance for AFadeFilter {
    fn name(&self) -> &str {
        "afade"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.sample_rate > 0 {
            self.setup(in_link.sample_rate);
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let l = audio_layout(&f, link)?;
        let rate = if f.sample_rate > 0 {
            f.sample_rate
        } else {
            link.sample_rate
        };
        if rate <= 0 && (self.duration != 0 || self.start_time != 0) {
            return Err(EINVAL);
        }
        if rate > 0 {
            self.setup(rate);
        }
        let nb_samples = l.nb_samples as i64;
        let tb = if link.time_base.den != 0 {
            link.time_base
        } else {
            f.time_base
        };
        let cur_sample = if f.pts == AV_NOPTS_VALUE {
            0
        } else {
            av_rescale_q(
                f.pts,
                tb,
                rustmpeg_util::AVRational {
                    num: 1,
                    den: rate.max(1),
                },
            )
        };

        if self.unity == 1.0
            && ((self.fade_type == 0 && self.start_sample + self.nb_samples < cur_sample)
                || (self.fade_type != 0 && cur_sample + nb_samples < self.start_sample))
        {
            return Ok(f);
        }

        let mut planes = audio_planes(&f, &l)?;
        let ch_pp = if l.planar { 1 } else { l.channels };
        let kind = l.kind;

        let scale = |planes: &mut [Vec<u8>], gain: f64| {
            for buf in planes.iter_mut() {
                let mut k = 0usize;
                for _ in 0..l.nb_samples {
                    for _ in 0..ch_pp {
                        let off = k * l.bps;
                        match kind {
                            SampleKind::S16 => {
                                let s = i16::from_le_bytes([buf[off], buf[off + 1]]);
                                let v = (s as f64 * gain) as i16;
                                buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::S32 => {
                                let s = i32::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                ]);
                                let v = (s as f64 * gain) as i32;
                                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::Flt => {
                                let s = f32::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                ]);
                                let v = (s as f64 * gain) as f32;
                                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::Dbl => {
                                let s = f64::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                    buf[off + 4],
                                    buf[off + 5],
                                    buf[off + 6],
                                    buf[off + 7],
                                ]);
                                let v = s * gain;
                                buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        k += 1;
                    }
                }
            }
        };

        if (self.fade_type == 0 && cur_sample + nb_samples < self.start_sample)
            || (self.fade_type != 0 && self.start_sample + self.nb_samples < cur_sample)
        {
            if self.silence == 0.0 {
                for buf in planes.iter_mut() {
                    buf.fill(0);
                }
            } else {
                scale(&mut planes, self.silence);
            }
        } else if (self.fade_type != 0 && cur_sample + nb_samples < self.start_sample)
            || (self.fade_type == 0 && self.start_sample + self.nb_samples < cur_sample)
        {
            scale(&mut planes, self.unity);
        } else {
            let start = if self.fade_type == 0 {
                cur_sample - self.start_sample
            } else {
                self.start_sample + self.nb_samples - cur_sample
            };
            let dir: i64 = if self.fade_type != 0 { -1 } else { 1 };
            for buf in planes.iter_mut() {
                let mut k = 0usize;
                for i in 0..l.nb_samples {
                    let gain = fade_gain(
                        self.curve,
                        start + i as i64 * dir,
                        self.nb_samples,
                        self.silence,
                        self.unity,
                    );
                    for _ in 0..ch_pp {
                        let off = k * l.bps;
                        match kind {
                            SampleKind::S16 => {
                                let s = i16::from_le_bytes([buf[off], buf[off + 1]]);
                                let v = (s as f64 * gain) as i16;
                                buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::S32 => {
                                let s = i32::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                ]);
                                let v = (s as f64 * gain) as i32;
                                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::Flt => {
                                let s = f32::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                ]);
                                let v = (s as f64 * gain) as f32;
                                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                            }
                            SampleKind::Dbl => {
                                let s = f64::from_le_bytes([
                                    buf[off],
                                    buf[off + 1],
                                    buf[off + 2],
                                    buf[off + 3],
                                    buf[off + 4],
                                    buf[off + 5],
                                    buf[off + 6],
                                    buf[off + 7],
                                ]);
                                let v = s * gain;
                                buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        k += 1;
                    }
                }
            }
        }

        let linesizes: Vec<i32> = planes
            .iter()
            .map(|p| i32::try_from(p.len()).unwrap_or(i32::MAX))
            .collect();
        Ok(make_audio_output(
            &f,
            planes,
            &linesizes,
            l.channels as i32,
        ))
    }
}
