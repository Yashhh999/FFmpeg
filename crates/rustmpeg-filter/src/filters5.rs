//! Extra libavfilter ports, wave-56.
//!
//! * `unsharp` — vf_unsharp.c (Gaussian blur via the finite-state machine of
//!   Waltz/Miller, per-plane amount)
//! * `gblur`   — vf_gblur.c + gblur.h + vf_gblur_init.h (recursive Gaussian
//!   IIR: forward/backward passes with boundary scaling)
//! * `compand` — af_compand.c (piecewise transfer function + attack/decay
//!   volume envelope, f64 math)
//! * `aecho`   — af_aecho.c (per-channel echo delay line; f32/f64/s16/s32)
//!
//! Options follow the upstream AVOption tables (names, aliases, defaults,
//! ranges). Arithmetic types mirror the C templates: u32 integer FSM for
//! unsharp, f32 for gblur, f64 for compand, type-specific for aecho.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, PixDesc};

const EINVAL: i32 = -22;
const M_LN10: f64 = std::f64::consts::LN_10;
const M_LOG2_10: f64 = std::f64::consts::LOG2_10;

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
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '/' || c == '.');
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

fn parse_f32(s: &str) -> Result<f32, i32> {
    Ok(parse_f64(s)? as f32)
}

fn parse_i32(s: &str) -> Result<i32, i32> {
    strip_quotes(s).trim().parse::<i32>().map_err(|_| EINVAL)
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

/// `sscanf("%lf")`: longest numeric prefix of the token.
fn sscanf_double(tok: &str) -> Option<f64> {
    let t = tok.trim_start();
    for end in (1..=t.len()).rev() {
        if !t.is_char_boundary(end) {
            continue;
        }
        if let Ok(v) = t[..end].parse::<f64>() {
            return Some(v);
        }
    }
    None
}

/// `strtok` on a delimiter set: skip runs of delimiters.
fn strtok_items<'a>(s: &'a str, delims: &[char]) -> Vec<&'a str> {
    s.split(|c| delims.contains(&c))
        .filter(|t| !t.is_empty())
        .collect()
}

/// `av_clipf` (C FFMIN(FFMAX(a, amin), amax)).
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    let x = if a > amin { a } else { amin };
    if x < amax { x } else { amax }
}

/// `av_clipd`.
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uintp2_c`.
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `ff_exp10`: `exp2(M_LOG2_10 * x)`.
fn ff_exp10(x: f64) -> f64 {
    (M_LOG2_10 * x).exp2()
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

/// Validated view of one planar source plane.
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    bps: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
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

fn read_sample(b: &[u8], row_off: usize, x: usize, bps: usize) -> u32 {
    let off = row_off + x * bps;
    match bps {
        1 => b[off] as u32,
        2 => u16::from_le_bytes([b[off], b[off + 1]]) as u32,
        4 => u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]),
        _ => 0,
    }
}

fn write_sample(b: &mut [u8], row_off: usize, x: usize, bps: usize, v: u32) {
    let off = row_off + x * bps;
    match bps {
        1 => b[off] = v as u8,
        2 => b[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes()),
        4 => b[off..off + 4].copy_from_slice(&v.to_le_bytes()),
        _ => {}
    }
}

// ------------------------------------------------------------------ unsharp

const MIN_MATRIX_SIZE: i32 = 3;
const MAX_MATRIX_SIZE: i32 = 23;
const MAX_SCALEBITS: i32 = 25;

#[derive(Clone, Default)]
struct UnsharpParam {
    msize_x: i32,
    msize_y: i32,
    amount: i32,
    steps_x: usize,
    steps_y: usize,
    scalebits: i32,
    halfscale: u32,
    sr: Vec<u32>,
    sc: Vec<Vec<u32>>,
}

impl UnsharpParam {
    /// `set_filter_param`: amount is `float * 65536.0` truncated to int.
    fn set(&mut self, msize_x: i32, msize_y: i32, amount: f32) -> Result<(), i32> {
        self.msize_x = msize_x;
        self.msize_y = msize_y;
        self.amount = (amount as f64 * 65536.0) as i32;
        self.steps_x = (msize_x / 2) as usize;
        self.steps_y = (msize_y / 2) as usize;
        self.scalebits = ((self.steps_x + self.steps_y) * 2) as i32;
        self.halfscale = 1u32 << (self.scalebits - 1);
        if self.scalebits > MAX_SCALEBITS {
            return Err(EINVAL);
        }
        Ok(())
    }
}

/// `DEF_UNSHARP_SLICE_FUNC` for both bit depths (the C template only differs
/// in the sample type; arithmetic is on u32 either way).
fn unsharp_slice(
    fp: &mut UnsharpParam,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    width: usize,
    height: usize,
    bps: usize,
    bitdepth: i32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let steps_x = fp.steps_x;
    let steps_y = fp.steps_y;
    let scalebits = fp.scalebits;
    let halfscale = fp.halfscale;
    let amount = fp.amount;
    if amount == 0 {
        for y in 0..height {
            let s = y * src_stride;
            let o = y * dst_stride;
            dst[o..o + width * bps].copy_from_slice(&src[s..s + width * bps]);
        }
        return;
    }
    let sr = &mut fp.sr;
    let sc = &mut fp.sc;
    for row in sc.iter_mut() {
        row.fill(0);
    }
    let y0 = -(steps_y as i64);
    let y1 = steps_y as i64 + height as i64;
    for y in y0..y1 {
        let src_y = y.clamp(0, height as i64 - 1) as usize;
        sr[..2 * steps_x - 1].fill(0);
        for x in -(steps_x as i64)..(width as i64 + steps_x as i64) {
            let xi = if x <= 0 {
                0
            } else if x >= width as i64 {
                width - 1
            } else {
                x as usize
            };
            let mut tmp1 = read_sample(src, src_y * src_stride, xi, bps);
            for z in (0..2 * steps_x).step_by(2) {
                let tmp2 = sr[z].wrapping_add(tmp1);
                sr[z] = tmp1;
                tmp1 = sr[z + 1].wrapping_add(tmp2);
                sr[z + 1] = tmp2;
            }
            let xsi = (x + steps_x as i64) as usize;
            for z in (0..2 * steps_y).step_by(2) {
                let tmp2 = sc[z][xsi].wrapping_add(tmp1);
                sc[z][xsi] = tmp1;
                tmp1 = sc[z + 1][xsi].wrapping_add(tmp2);
                sc[z + 1][xsi] = tmp2;
            }
            if x >= steps_x as i64 && y >= steps_y as i64 {
                let ry = (y - steps_y as i64) as usize;
                let rx = (x - steps_x as i64) as usize;
                let srx = read_sample(src, ry * src_stride, rx, bps);
                let blurred = tmp1.wrapping_add(halfscale) >> scalebits;
                let diff = (srx as i32).wrapping_sub(blurred as i32);
                let adj = ((diff as i64 * amount as i64) >> 16) as i32;
                let res = (srx as i32).wrapping_add(adj);
                let v = av_clip_uintp2(res, bitdepth);
                write_sample(dst, ry * dst_stride, rx, bps, v);
            }
        }
    }
}

/// `vf_unsharp.c` unsharp (planar YUV/YUVA, 8..16 bit).
pub struct UnsharpFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub luma_msize_x: i32,
    pub luma_msize_y: i32,
    pub luma_amount: f32,
    pub chroma_msize_x: i32,
    pub chroma_msize_y: i32,
    pub chroma_amount: f32,
    pub alpha_msize_x: i32,
    pub alpha_msize_y: i32,
    pub alpha_amount: f32,
    luma: UnsharpParam,
    chroma: UnsharpParam,
    alpha: UnsharpParam,
    hsub: i32,
    vsub: i32,
    bitdepth: i32,
    bps: usize,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl UnsharpFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            luma_msize_x: 5,
            luma_msize_y: 5,
            luma_amount: 1.0,
            chroma_msize_x: 5,
            chroma_msize_y: 5,
            chroma_amount: 0.0,
            alpha_msize_x: 5,
            alpha_msize_y: 5,
            alpha_amount: 0.0,
            luma: UnsharpParam::default(),
            chroma: UnsharpParam::default(),
            alpha: UnsharpParam::default(),
            hsub: 0,
            vsub: 0,
            bitdepth: 8,
            bps: 1,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = [
            "luma_msize_x",
            "luma_msize_y",
            "luma_amount",
            "chroma_msize_x",
            "chroma_msize_y",
            "chroma_amount",
            "alpha_msize_x",
            "alpha_msize_y",
            "alpha_amount",
        ];
        walk_opts(args, &positional, |key, val| {
            let msize = |v: &str| -> Result<i32, i32> {
                let n = parse_i32(v)?;
                if !(MIN_MATRIX_SIZE..=MAX_MATRIX_SIZE).contains(&n) {
                    return Err(EINVAL);
                }
                Ok(n)
            };
            let amount = |v: &str| -> Result<f32, i32> {
                let a = parse_f32(v)?;
                if !(-2.0..=5.0).contains(&a) {
                    return Err(EINVAL);
                }
                Ok(a)
            };
            match key {
                "luma_msize_x" | "lx" => s.luma_msize_x = msize(val)?,
                "luma_msize_y" | "ly" => s.luma_msize_y = msize(val)?,
                "luma_amount" | "la" => s.luma_amount = amount(val)?,
                "chroma_msize_x" | "cx" => s.chroma_msize_x = msize(val)?,
                "chroma_msize_y" | "cy" => s.chroma_msize_y = msize(val)?,
                "chroma_amount" | "ca" => s.chroma_amount = amount(val)?,
                "alpha_msize_x" | "ax" => s.alpha_msize_x = msize(val)?,
                "alpha_msize_y" | "ay" => s.alpha_msize_y = msize(val)?,
                "alpha_amount" | "aa" => s.alpha_amount = amount(val)?,
                // OpenCL variant of the filter: no OpenCL here, option ignored.
                "opencl" => {}
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): set_filter_param for every effect.
        s.luma.set(s.luma_msize_x, s.luma_msize_y, s.luma_amount)?;
        s.chroma.set(s.chroma_msize_x, s.chroma_msize_y, s.chroma_amount)?;
        s.alpha.set(s.alpha_msize_x, s.alpha_msize_y, s.alpha_amount)?;
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
                | AV_PIX_FMT_FLAG_RGB
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BAYER
                | AV_PIX_FMT_FLAG_PALETTE
                | AV_PIX_FMT_FLAG_BITSTREAM
                | AV_PIX_FMT_FLAG_FLOAT)
            != 0
        {
            return false;
        }
        let depth = d.comp[0].depth;
        if !(8..=16).contains(&depth) {
            return false;
        }
        (1..=4).contains(&d.nb_components) && fully_planar(d)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.bitdepth = d.comp[0].depth;
        self.bps = if self.bitdepth > 8 { 2 } else { 1 };
        let cw = if self.hsub > 0 {
            ((w as usize) + (1usize << self.hsub) - 1) >> self.hsub
        } else {
            w.max(0) as usize
        };
        let lw = w.max(0) as usize;
        for (fp, width) in [
            (&mut self.luma, lw),
            (&mut self.chroma, cw),
            (&mut self.alpha, lw),
        ] {
            if fp.msize_x & fp.msize_y & 1 == 0 {
                return Err(EINVAL);
            }
            fp.sr = vec![0u32; 2 * fp.steps_x];
            fp.sc = vec![vec![0u32; width + 2 * fp.steps_x]; 2 * fp.steps_y];
        }
        self.format = format;
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }
}

impl FilterInstance for UnsharpFilter {
    fn name(&self) -> &str {
        "unsharp"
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
        let bps = self.bps;
        let bitdepth = self.bitdepth;
        let nplanes = plane_count(d).min(4);
        let mut out_planes = Vec::with_capacity(nplanes);
        let mut out_ls = Vec::with_capacity(nplanes);
        for p in 0..nplanes {
            let pl = get_plane(&f, p, d)?;
            let row = checked_mul(pl.pw, pl.bps)?;
            let mut dst = vec![0u8; checked_mul(row, pl.ph)?];
            let fp = match p {
                0 => &mut self.luma,
                3 => &mut self.alpha,
                _ => &mut self.chroma,
            };
            unsharp_slice(
                fp,
                &mut dst,
                row,
                pl.data,
                pl.linesize,
                pl.pw,
                pl.ph,
                bps,
                bitdepth,
            );
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// -------------------------------------------------------------------- gblur

/// `set_params` from vf_gblur.c (all intermediate math in double, stored f32).
fn gblur_set_params(
    sigma: f32,
    steps: i32,
    postscale: &mut f32,
    boundaryscale: &mut f32,
    nu: &mut f32,
) {
    let sigma = sigma as f64;
    let steps = steps as f64;
    let lambda = (sigma * sigma) / (2.0 * steps);
    let dnu = (1.0 + 2.0 * lambda - (1.0 + 4.0 * lambda).sqrt()) / (2.0 * lambda);
    let mut ps = (dnu / lambda).powf(steps) as f32;
    let mut bs = (1.0 / (1.0 - dnu)) as f32;
    let mut n = dnu as f32;
    if !ps.is_normal() {
        ps = 1.0;
    }
    if !bs.is_normal() {
        bs = 1.0;
    }
    if !n.is_normal() {
        n = 0.0;
    }
    *postscale = ps;
    *boundaryscale = bs;
    *nu = n;
}

/// `horiz_slice_c`.
fn gblur_horiz_slice(buffer: &mut [f32], width: usize, height: usize, steps: i32, nu: f32, bscale: f32) {
    if width == 0 {
        return;
    }
    for y in 0..height {
        for _step in 0..steps {
            let ptr = &mut buffer[width * y..width * y + width];
            ptr[0] *= bscale;
            for x in 1..width {
                ptr[x] += nu * ptr[x - 1];
            }
            let mut x = width - 1;
            ptr[x] *= bscale;
            while x > 0 {
                ptr[x - 1] += nu * ptr[x];
                x -= 1;
            }
        }
    }
}

/// `do_vertical_columns`.
fn gblur_do_vertical_columns(
    buffer: &mut [f32],
    width: usize,
    height: usize,
    column_begin: usize,
    column_end: usize,
    steps: i32,
    nu: f32,
    boundaryscale: f32,
    column_step: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    let numpixels = width * height;
    let mut x = column_begin;
    while x < column_end {
        for _step in 0..steps {
            for k in 0..column_step {
                buffer[x + k] *= boundaryscale;
            }
            let mut i = width;
            while i < numpixels {
                for k in 0..column_step {
                    buffer[i + x + k] += nu * buffer[i - width + x + k];
                }
                i += width;
            }
            i = numpixels - width;
            for k in 0..column_step {
                buffer[i + x + k] *= boundaryscale;
            }
            while i > 0 {
                for k in 0..column_step {
                    buffer[i - width + x + k] += nu * buffer[i + x + k];
                }
                i -= width;
            }
        }
        x += column_step;
    }
}

/// `verti_slice_c`.
fn gblur_verti_slice(
    buffer: &mut [f32],
    width: usize,
    height: usize,
    steps: i32,
    nu: f32,
    boundaryscale: f32,
) {
    let aligned_end = (width >> 3) << 3;
    gblur_do_vertical_columns(buffer, width, height, 0, aligned_end, steps, nu, boundaryscale, 8);
    gblur_do_vertical_columns(buffer, width, height, aligned_end, width, steps, nu, boundaryscale, 1);
}

/// `lrintf` (round-to-nearest-even under the default FP environment).
fn lrintf_i64(v: f32) -> i64 {
    v.round_ties_even() as i64
}

/// `vf_gblur.c` gblur (recursive Gaussian IIR; planar integer 8..16-bit and
/// f32 planes).
pub struct GBlurFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub sigma: f32,
    pub sigma_v: f32,
    pub steps: i32,
    pub planes: i32,
    postscale: f32,
    boundaryscale: f32,
    nu: f32,
    postscale_v: f32,
    boundaryscale_v: f32,
    nu_v: f32,
    configured: bool,
}

impl GBlurFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            sigma: 0.5,
            sigma_v: -1.0,
            steps: 1,
            planes: 0xF,
            postscale: 1.0,
            boundaryscale: 1.0,
            nu: 0.0,
            postscale_v: 1.0,
            boundaryscale_v: 1.0,
            nu_v: 0.0,
            configured: false,
        };
        let positional = ["sigma", "steps", "planes", "sigmaV"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "sigma" => {
                    let v = parse_f32(val)?;
                    if !(0.0..=1024.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.sigma = v;
                }
                "sigmaV" => {
                    let v = parse_f32(val)?;
                    if !(-1.0..=1024.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.sigma_v = v;
                }
                "steps" => {
                    let v = parse_i32(val)?;
                    if !(1..=6).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.steps = v;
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

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BAYER
                | AV_PIX_FMT_FLAG_PALETTE
                | AV_PIX_FMT_FLAG_BITSTREAM)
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
        (1..=4).contains(&d.nb_components) && fully_planar(d)
    }
}

/// Each component in its own plane (upstream filters that iterate
/// `data[plane]` per component; 10/16-bit formats use step 2 per component but
/// still one plane each).
fn fully_planar(d: &PixDesc) -> bool {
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

impl FilterInstance for GBlurFilter {
    fn name(&self) -> &str {
        "gblur"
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
            if !Self::format_ok(d) {
                return Err(EINVAL);
            }
        }
        // config_input(): sigmaV falls back to sigma once.
        if self.sigma_v < 0.0 {
            self.sigma_v = self.sigma;
        }
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        if !self.configured || self.sigma_v < 0.0 {
            if self.sigma_v < 0.0 {
                self.sigma_v = self.sigma;
            }
            self.configured = true;
        }
        gblur_set_params(self.sigma, self.steps, &mut self.postscale, &mut self.boundaryscale, &mut self.nu);
        gblur_set_params(self.sigma_v, self.steps, &mut self.postscale_v, &mut self.boundaryscale_v, &mut self.nu_v);
        let postscale = self.postscale * self.postscale_v;
        let steps = self.steps;
        let nu = self.nu;
        let bscale = self.boundaryscale;
        let nu_v = self.nu_v;
        let bscale_v = self.boundaryscale_v;
        let planes_mask = self.planes;

        let nplanes = plane_count(d);
        let mut out_planes = Vec::with_capacity(nplanes);
        let mut out_ls = Vec::with_capacity(nplanes);
        for plane in 0..nplanes {
            let pl = get_plane(&f, plane, d)?;
            let width = pl.pw;
            let height = pl.ph;
            let depth = d.comp[plane.min(3)].depth;
            let flt = d.flags & AV_PIX_FMT_FLAG_FLOAT != 0;
            let bps = if flt { 4 } else { ((depth + 7) / 8) as usize };
            let row = checked_mul(width, bps)?;
            let mut dst = vec![0u8; checked_mul(row, height)?];
            if planes_mask & (1 << plane) == 0 {
                for y in 0..height {
                    let s = y * pl.linesize;
                    let o = y * row;
                    dst[o..o + row].copy_from_slice(&pl.data[s..s + row]);
                }
                out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
                out_planes.push(dst);
                continue;
            }
            if width == 0 || height == 0 {
                out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
                out_planes.push(dst);
                continue;
            }
            let aw = (width + 63) & !63;
            let ah = (height + 63) & !63;
            let mut buffer = vec![0f32; aw * ah];
            // load plane into the float buffer (row stride = width)
            if flt {
                for y in 0..height {
                    for x in 0..width {
                        let o = y * pl.linesize + x * 4;
                        buffer[y * width + x] = f32::from_le_bytes([
                            pl.data[o],
                            pl.data[o + 1],
                            pl.data[o + 2],
                            pl.data[o + 3],
                        ]);
                    }
                }
            } else if depth == 8 {
                for y in 0..height {
                    for x in 0..width {
                        buffer[y * width + x] = pl.data[y * pl.linesize + x] as f32;
                    }
                }
            } else {
                for y in 0..height {
                    for x in 0..width {
                        let o = y * pl.linesize + 2 * x;
                        buffer[y * width + x] =
                            u16::from_le_bytes([pl.data[o], pl.data[o + 1]]) as f32;
                    }
                }
            }
            // gaussianiir2d
            gblur_horiz_slice(&mut buffer, width, height, steps, nu, bscale);
            gblur_verti_slice(&mut buffer, width, height, steps, nu_v, bscale_v);
            let (min, max) = if flt {
                (-f32::MAX, f32::MAX)
            } else {
                (0.0, ((1i64 << depth) - 1) as f32)
            };
            // postscale slice (single job: contiguous height * aligned width)
            for v in buffer.iter_mut().take(height * aw) {
                *v = av_clipf(*v * postscale, min, max);
            }
            // store back
            if flt {
                for y in 0..height {
                    for x in 0..width {
                        let o = y * row + x * 4;
                        dst[o..o + 4].copy_from_slice(&buffer[y * width + x].to_le_bytes());
                    }
                }
            } else if depth == 8 {
                for y in 0..height {
                    for x in 0..width {
                        dst[y * row + x] = lrintf_i64(buffer[y * width + x]) as u8;
                    }
                }
            } else {
                for y in 0..height {
                    for x in 0..width {
                        let o = y * row + 2 * x;
                        dst[o..o + 2]
                            .copy_from_slice(&(lrintf_i64(buffer[y * width + x]) as u16).to_le_bytes());
                    }
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// ------------------------------------------------------------- audio shared

#[derive(Clone, Copy, PartialEq, Eq)]
enum ASample {
    U8,
    S16,
    S32,
    Flt,
    Dbl,
}

impl ASample {
    fn from_fmt(fmt: i32) -> Option<Self> {
        match av_get_packed_sample_fmt(fmt) {
            AV_SAMPLE_FMT_U8 => Some(Self::U8),
            AV_SAMPLE_FMT_S16 => Some(Self::S16),
            AV_SAMPLE_FMT_S32 => Some(Self::S32),
            AV_SAMPLE_FMT_FLT => Some(Self::Flt),
            AV_SAMPLE_FMT_DBL => Some(Self::Dbl),
            _ => None,
        }
    }

    fn bps(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16 => 2,
            Self::S32 | Self::Flt => 4,
            Self::Dbl => 8,
        }
    }
}

fn sample_read_f64(b: &[u8], off: usize, st: ASample) -> f64 {
    match st {
        ASample::U8 => b[off] as f64,
        ASample::S16 => i16::from_le_bytes([b[off], b[off + 1]]) as f64,
        ASample::S32 => i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f64,
        ASample::Flt => f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f64,
        ASample::Dbl => f64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]),
    }
}

fn sample_write_f64(b: &mut [u8], off: usize, st: ASample, v: f64) {
    match st {
        ASample::U8 => b[off] = v as u8,
        ASample::S16 => b[off..off + 2].copy_from_slice(&(v as i16).to_le_bytes()),
        ASample::S32 => b[off..off + 4].copy_from_slice(&(v as i32).to_le_bytes()),
        ASample::Flt => b[off..off + 4].copy_from_slice(&(v as f32).to_le_bytes()),
        ASample::Dbl => b[off..off + 8].copy_from_slice(&v.to_le_bytes()),
    }
}

fn audio_offset(planar: bool, ch: usize, i: usize, channels: usize, bps: usize) -> usize {
    if planar {
        i * bps
    } else {
        (i * channels + ch) * bps
    }
}

/// Allocate an output audio frame with `ns` samples per channel, same layout
/// and format as `src`.
fn alloc_audio_out(src: &AVFrame, ns: usize, channels: usize, fmt: i32) -> (AVFrame, bool, usize) {
    let planar = av_sample_fmt_is_planar(fmt);
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let mut out = AVFrame::new();
    out.format = fmt;
    out.channels = channels as i32;
    out.channel_layout = src.channel_layout;
    out.sample_rate = src.sample_rate;
    out.nb_samples = ns as i32;
    out.pts = src.pts;
    out.time_base = src.time_base;
    if planar {
        for ch in 0..channels {
            let buf = vec![0u8; ns * bps];
            out.linesize[ch] = buf.len() as i32;
            out.buf[ch] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = vec![0u8; ns * channels * bps];
        out.linesize[0] = buf.len() as i32;
        out.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    (out, planar, bps)
}

// ------------------------------------------------------------------ compand

#[derive(Clone, Copy, Default)]
struct ChanParam {
    attack: f64,
    decay: f64,
    volume: f64,
}

#[derive(Clone, Copy, Default)]
struct CompandSegment {
    x: f64,
    y: f64,
    a: f64,
    b: f64,
}

/// `af_compand.c` compand (f64 internal math; float input/output formats).
pub struct CompandFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    attacks: String,
    decays: String,
    points: String,
    pub curve_db: f64,
    pub gain_db: f64,
    pub initial_volume: f64,
    pub delay: f64,
    segments: Vec<CompandSegment>,
    chan: Vec<ChanParam>,
    in_min_lin: f64,
    out_min_lin: f64,
    delay_samples: usize,
    delay_count: usize,
    delay_index: usize,
    delay_buf: Vec<Vec<f64>>,
    sample_rate: i32,
    channels: usize,
    configured_for: Option<(i32, usize)>,
}

impl CompandFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            attacks: "0".into(),
            decays: "0.8".into(),
            points: "-70/-70|-60/-20|1/0".into(),
            curve_db: 0.01,
            gain_db: 0.0,
            initial_volume: 0.0,
            delay: 0.0,
            segments: Vec::new(),
            chan: Vec::new(),
            in_min_lin: 0.0,
            out_min_lin: 0.0,
            delay_samples: 0,
            delay_count: 0,
            delay_index: 0,
            delay_buf: Vec::new(),
            sample_rate: 0,
            channels: 0,
            configured_for: None,
        };
        let positional = ["attacks", "decays", "points", "soft-knee", "gain", "volume", "delay"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "attacks" => s.attacks = val.to_string(),
                "decays" => s.decays = val.to_string(),
                "points" => s.points = val.to_string(),
                "soft-knee" => {
                    let v = parse_f64(val)?;
                    if !(0.01..=900.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.curve_db = v;
                }
                "gain" => {
                    let v = parse_f64(val)?;
                    if !(-900.0..=900.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.gain_db = v;
                }
                "volume" => {
                    let v = parse_f64(val)?;
                    if !(-900.0..=0.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.initial_volume = v;
                }
                "delay" => {
                    let v = parse_f64(val)?;
                    if !(0.0..=20.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.delay = v;
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn count_items(s: &str) -> usize {
        1 + s.chars().filter(|&c| c == ' ' || c == '|').count()
    }

    /// config_output(): build segments and per-channel params.
    fn setup(&mut self, sample_rate: i32, channels: usize) -> Result<(), i32> {
        if channels == 0 || sample_rate <= 0 {
            return Err(EINVAL);
        }
        let radius = self.curve_db * M_LN10 / 20.0;
        let mut nb_attacks = Self::count_items(&self.attacks);
        let mut nb_decays = Self::count_items(&self.decays);
        let nb_points = Self::count_items(&self.points);

        if nb_attacks > channels || nb_decays > channels {
            nb_attacks = nb_attacks.min(channels);
            nb_decays = nb_decays.min(channels);
        }

        let nb_segments = (nb_points + 4) * 2;
        self.chan = vec![ChanParam::default(); channels];
        self.segments = vec![CompandSegment::default(); nb_segments];

        // attacks
        let toks = strtok_items(&self.attacks, &[' ', '|']);
        let mut new_items = 0usize;
        for i in 0..nb_attacks {
            let t = *toks.get(i).ok_or(EINVAL)?;
            if let Some(v) = sscanf_double(t) {
                self.chan[i].attack = v;
                new_items += 1;
            }
            if self.chan[i].attack < 0.0 {
                return Err(EINVAL);
            }
        }
        nb_attacks = new_items;

        // decays
        let toks = strtok_items(&self.decays, &[' ', '|']);
        new_items = 0;
        for i in 0..nb_decays {
            let t = *toks.get(i).ok_or(EINVAL)?;
            if let Some(v) = sscanf_double(t) {
                self.chan[i].decay = v;
                new_items += 1;
            }
            if self.chan[i].decay < 0.0 {
                return Err(EINVAL);
            }
        }
        nb_decays = new_items;

        if nb_attacks != nb_decays {
            return Err(EINVAL);
        }
        for i in nb_decays..channels {
            self.chan[i].attack = self.chan[nb_decays - 1].attack;
            self.chan[i].decay = self.chan[nb_decays - 1].decay;
        }

        // points: parsed into segments[2 * (i + 1)]
        let toks = strtok_items(&self.points, &[' ', '|']);
        let mut num = 0usize;
        for i in 0..nb_points {
            let t = *toks.get(i).ok_or(EINVAL)?;
            let mut it = t.split('/');
            let x = it.next().and_then(sscanf_double).ok_or(EINVAL)?;
            let y = it.next().and_then(sscanf_double).ok_or(EINVAL)?;
            if i > 0 && self.segments[2 * i].x > x {
                return Err(EINVAL);
            }
            let seg = &mut self.segments[2 * (i + 1)];
            seg.x = x;
            seg.y = y;
            seg.y -= seg.x;
            num += 1;
        }
        // Add 0,0 if necessary
        if num == 0 || self.segments[2 * num].x != 0.0 {
            num += 1;
        }
        // Add a tail off segment at the start
        self.segments[0].x = self.segments[2].x - 2.0 * self.curve_db;
        self.segments[0].y = self.segments[2].y;
        num += 1;

        // Join adjacent colinear segments
        let mut i = 2usize;
        while i < num {
            let g1 = (self.segments[i - 1].y - self.segments[i - 2].y)
                * (self.segments[i].x - self.segments[i - 1].x);
            let g2 = (self.segments[i].y - self.segments[i - 1].y)
                * (self.segments[i - 1].x - self.segments[i - 2].x);
            if (g1 - g2).abs() != 0.0 {
                i += 1;
                continue;
            }
            num -= 1;
            let mut j = i - 1;
            while j < num {
                self.segments[j] = self.segments[j + 1];
                j += 1;
            }
        }

        for i in (0..nb_segments).step_by(2) {
            self.segments[i].y += self.gain_db;
            self.segments[i].x *= M_LN10 / 20.0;
            self.segments[i].y *= M_LN10 / 20.0;
        }

        // Knee interpolation
        let mut i = 4usize;
        while i < nb_segments {
            self.segments[i - 4].a = 0.0;
            self.segments[i - 4].b = (self.segments[i - 2].y - self.segments[i - 4].y)
                / (self.segments[i - 2].x - self.segments[i - 4].x);
            self.segments[i - 2].a = 0.0;
            self.segments[i - 2].b =
                (self.segments[i].y - self.segments[i - 2].y) / (self.segments[i].x - self.segments[i - 2].x);

            let mut theta =
                (self.segments[i - 2].y - self.segments[i - 4].y).atan2(self.segments[i - 2].x - self.segments[i - 4].x);
            let mut len = (self.segments[i - 2].x - self.segments[i - 4].x)
                .hypot(self.segments[i - 2].y - self.segments[i - 4].y);
            let mut r = radius.min(len);
            self.segments[i - 3].x = self.segments[i - 2].x - r * theta.cos();
            self.segments[i - 3].y = self.segments[i - 2].y - r * theta.sin();

            theta = (self.segments[i].y - self.segments[i - 2].y).atan2(self.segments[i].x - self.segments[i - 2].x);
            len = (self.segments[i].x - self.segments[i - 2].x).hypot(self.segments[i].y - self.segments[i - 2].y);
            r = (len / 2.0).min(radius);
            let x = self.segments[i - 2].x + r * theta.cos();
            let y = self.segments[i - 2].y + r * theta.sin();

            let cx = (self.segments[i - 3].x + self.segments[i - 2].x + x) / 3.0;
            let cy = (self.segments[i - 3].y + self.segments[i - 2].y + y) / 3.0;

            self.segments[i - 2].x = x;
            self.segments[i - 2].y = y;

            let in1 = cx - self.segments[i - 3].x;
            let out1 = cy - self.segments[i - 3].y;
            let in2 = self.segments[i - 2].x - self.segments[i - 3].x;
            let out2 = self.segments[i - 2].y - self.segments[i - 3].y;
            self.segments[i - 3].a = (out2 / in2 - out1 / in1) / (in2 - in1);
            self.segments[i - 3].b = out1 / in1 - self.segments[i - 3].a * in1;
            i += 2;
        }
        self.segments[nb_segments - 3].x = 0.0;
        self.segments[nb_segments - 3].y = self.segments[nb_segments - 2].y;

        self.in_min_lin = self.segments[1].x.exp();
        self.out_min_lin = self.segments[1].y.exp();

        for i in 0..channels {
            let cp = &mut self.chan[i];
            if cp.attack > 1.0 / sample_rate as f64 {
                cp.attack = 1.0 - (-1.0 / (sample_rate as f64 * cp.attack)).exp();
            } else {
                cp.attack = 1.0;
            }
            if cp.decay > 1.0 / sample_rate as f64 {
                cp.decay = 1.0 - (-1.0 / (sample_rate as f64 * cp.decay)).exp();
            } else {
                cp.decay = 1.0;
            }
            cp.volume = ff_exp10(self.initial_volume / 20.0);
        }

        self.delay_samples = (self.delay * sample_rate as f64) as usize;
        self.delay_count = 0;
        self.delay_index = 0;
        self.delay_buf = vec![vec![0.0f64; self.delay_samples]; channels];
        self.sample_rate = sample_rate;
        self.channels = channels;
        self.configured_for = Some((sample_rate, channels));
        Ok(())
    }

    fn get_volume(&self, in_lin: f64) -> f64 {
        if in_lin < self.in_min_lin {
            return self.out_min_lin;
        }
        let mut in_log = in_lin.ln();
        let n = self.segments.len();
        let mut i = 1usize;
        while i < n {
            if in_log <= self.segments[i].x {
                break;
            }
            i += 1;
        }
        let cs = self.segments[i - 1];
        in_log -= cs.x;
        let out_log = cs.y + in_log * (cs.a * in_log + cs.b);
        out_log.exp()
    }

    fn update_volume(cp: &mut ChanParam, x: f64) {
        let delta = x - cp.volume;
        if delta > 0.0 {
            cp.volume += delta * cp.attack;
        } else {
            cp.volume += delta * cp.decay;
        }
    }

    fn ensure(&mut self, f: &AVFrame, link: &Link) -> Result<(i32, usize), i32> {
        let rate = if f.sample_rate > 0 { f.sample_rate } else { link.sample_rate };
        let channels = if f.channels > 0 { f.channels } else { link.channels };
        if rate <= 0 || channels <= 0 {
            return Err(EINVAL);
        }
        let channels = channels as usize;
        if self.configured_for != Some((rate, channels)) {
            self.setup(rate, channels)?;
        }
        Ok((rate, channels))
    }

    fn nodelay_frame(&mut self, f: &AVFrame, channels: usize) -> Result<AVFrame, i32> {
        let st = ASample::from_fmt(f.format).ok_or(EINVAL)?;
        if !matches!(st, ASample::Flt | ASample::Dbl) {
            return Err(EINVAL);
        }
        let planar = av_sample_fmt_is_planar(f.format);
        let bps = st.bps();
        let n = f.nb_samples as usize;
        let (mut out, _, _) = alloc_audio_out(f, n, channels, f.format);
        for ch in 0..channels {
            let src = f.plane(if planar { ch } else { 0 });
            // process into a local buffer then copy (avoids borrow conflicts)
            let mut tmp = vec![0u8; n * bps];
            for i in 0..n {
                let off = audio_offset(planar, ch, i, channels, bps);
                let x = sample_read_f64(src, off, st);
                let vol = {
                    let cp = &mut self.chan[ch];
                    Self::update_volume(cp, x.abs());
                    cp.volume
                };
                let v = x * self.get_volume(vol);
                sample_write_f64(&mut tmp, i * bps, st, v);
            }
            let dst = out.plane_mut(if planar { ch } else { 0 });
            if planar {
                dst[..n * bps].copy_from_slice(&tmp);
            } else {
                for i in 0..n {
                    let off = audio_offset(planar, ch, i, channels, bps);
                    dst[off..off + bps].copy_from_slice(&tmp[i * bps..i * bps + bps]);
                }
            }
        }
        Ok(out)
    }

    fn delay_frame(&mut self, f: &AVFrame, channels: usize) -> Result<AVFrame, i32> {
        let st = ASample::from_fmt(f.format).ok_or(EINVAL)?;
        if !matches!(st, ASample::Flt | ASample::Dbl) {
            return Err(EINVAL);
        }
        let planar = av_sample_fmt_is_planar(f.format);
        let bps = st.bps();
        let n = f.nb_samples as usize;
        // Number of leading samples that only feed the delay line.
        let i0 = self.delay_samples.saturating_sub(self.delay_count).min(n);
        let out_n = n - i0;
        let (mut out, _, _) = alloc_audio_out(f, out_n, channels, f.format);
        let delay_samples = self.delay_samples;
        for ch in 0..channels {
            let src = f.plane(if planar { ch } else { 0 });
            let mut count = self.delay_count;
            let mut dindex = self.delay_index;
            let mut oindex = 0usize;
            // buffer for this channel's output
            let mut tmp = vec![0u8; out_n * bps];
            for i in 0..n {
                let off = audio_offset(planar, ch, i, channels, bps);
                let x = sample_read_f64(src, off, st);
                let vol = {
                    let cp = &mut self.chan[ch];
                    Self::update_volume(cp, x.abs());
                    cp.volume
                };
                if count >= delay_samples {
                    let v = self.delay_buf[ch][dindex] * self.get_volume(vol);
                    sample_write_f64(&mut tmp, oindex * bps, st, v);
                    oindex += 1;
                } else {
                    count += 1;
                }
                self.delay_buf[ch][dindex] = x;
                dindex = if dindex + 1 >= delay_samples { 0 } else { dindex + 1 };
            }
            self.delay_count = count;
            self.delay_index = dindex;
            let dst = out.plane_mut(if planar { ch } else { 0 });
            if planar {
                dst[..out_n * bps].copy_from_slice(&tmp);
            } else {
                for i in 0..out_n {
                    let off = audio_offset(planar, ch, i, channels, bps);
                    dst[off..off + bps].copy_from_slice(&tmp[i * bps..i * bps + bps]);
                }
            }
        }
        Ok(out)
    }

    fn drain(&mut self, f: &AVFrame, channels: usize) -> Result<AVFrame, i32> {
        let st = ASample::from_fmt(f.format).ok_or(EINVAL)?;
        if !matches!(st, ASample::Flt | ASample::Dbl) {
            return Err(EINVAL);
        }
        let planar = av_sample_fmt_is_planar(f.format);
        let bps = st.bps();
        let n = if self.delay_samples > 0 { self.delay_count } else { 0 };
        let (mut out, _, _) = alloc_audio_out(f, n, channels, f.format);
        if n == 0 {
            return Ok(out);
        }
        let delay_samples = self.delay_samples;
        for ch in 0..channels {
            let mut dindex = self.delay_index;
            let mut tmp = vec![0u8; n * bps];
            let vol = self.get_volume(self.chan[ch].volume);
            for i in 0..n {
                let v = self.delay_buf[ch][dindex] * vol;
                sample_write_f64(&mut tmp, i * bps, st, v);
                dindex = if dindex + 1 >= delay_samples { 0 } else { dindex + 1 };
            }
            self.delay_index = dindex;
            let dst = out.plane_mut(if planar { ch } else { 0 });
            if planar {
                dst[..n * bps].copy_from_slice(&tmp);
            } else {
                for i in 0..n {
                    let off = audio_offset(planar, ch, i, channels, bps);
                    dst[off..off + bps].copy_from_slice(&tmp[i * bps..i * bps + bps]);
                }
            }
        }
        self.delay_count = 0;
        Ok(out)
    }
}

impl FilterInstance for CompandFilter {
    fn name(&self) -> &str {
        "compand"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.sample_rate > 0 && in_link.channels > 0 {
            self.setup(in_link.sample_rate, in_link.channels as usize)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let (_rate, channels) = self.ensure(&f, link)?;
        if f.nb_samples <= 0 {
            return self.drain(&f, channels);
        }
        if self.delay_samples > 0 {
            self.delay_frame(&f, channels)
        } else {
            self.nodelay_frame(&f, channels)
        }
    }
}

// -------------------------------------------------------------------- aecho

trait EchoSample: Copy {
    fn read(b: &[u8], off: usize) -> Self;
    fn write(b: &mut [u8], off: usize, v: Self);
    fn to_f64(self) -> f64;
    /// `dbuf[ix] * decay[j]` with the C type's arithmetic precision.
    fn mul_decay(self, decay: f32) -> f64;
    /// `av_clipd(out, min, max)` converted back to the sample type.
    fn clip_store(v: f64) -> Self;
}

impl EchoSample for f32 {

    fn read(b: &[u8], off: usize) -> Self {
        f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }
    fn write(b: &mut [u8], off: usize, v: Self) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn mul_decay(self, decay: f32) -> f64 {
        (self * decay) as f64
    }
    fn clip_store(v: f64) -> Self {
        av_clipd(v, -1.0, 1.0) as f32
    }
}

impl EchoSample for f64 {

    fn read(b: &[u8], off: usize) -> Self {
        f64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ])
    }
    fn write(b: &mut [u8], off: usize, v: Self) {
        b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn mul_decay(self, decay: f32) -> f64 {
        self * decay as f64
    }
    fn clip_store(v: f64) -> Self {
        av_clipd(v, -1.0, 1.0)
    }
}

impl EchoSample for i16 {

    fn read(b: &[u8], off: usize) -> Self {
        i16::from_le_bytes([b[off], b[off + 1]])
    }
    fn write(b: &mut [u8], off: usize, v: Self) {
        b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn mul_decay(self, decay: f32) -> f64 {
        (self as f32 * decay) as f64
    }
    fn clip_store(v: f64) -> Self {
        av_clipd(v, i16::MIN as f64, i16::MAX as f64) as i16
    }
}

impl EchoSample for i32 {

    fn read(b: &[u8], off: usize) -> Self {
        i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
    }
    fn write(b: &mut [u8], off: usize, v: Self) {
        b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn mul_decay(self, decay: f32) -> f64 {
        (self as f32 * decay) as f64
    }
    fn clip_store(v: f64) -> Self {
        av_clipd(v, i32::MIN as f64, i32::MAX as f64) as i32
    }
}

enum EchoBuf {
    F32(Vec<Vec<f32>>),
    F64(Vec<Vec<f64>>),
    S16(Vec<Vec<i16>>),
    S32(Vec<Vec<i32>>),
}

fn echo_process_channel<T: EchoSample>(
    src: &[u8],
    src0: usize,
    src_step: usize,
    dst: &mut [u8],
    dst0: usize,
    dst_step: usize,
    dbuf: &mut [T],
    index_in: usize,
    samples: &[usize],
    decays: &[f32],
    in_gain: f64,
    out_gain: f64,
    nb_samples: usize,
    max_samples: usize,
) -> usize {
    let mut index = index_in;
    for i in 0..nb_samples {
        let x = T::read(src, src0 + i * src_step);
        let mut out = x.to_f64() * in_gain;
        for j in 0..samples.len() {
            let mut ix = index + max_samples - samples[j];
            if ix >= max_samples {
                ix -= max_samples;
            }
            out += dbuf[ix].mul_decay(decays[j]);
        }
        out *= out_gain;
        let v = T::clip_store(out);
        T::write(dst, dst0 + i * dst_step, v);
        dbuf[index] = x;
        index += 1;
        if index >= max_samples {
            index -= max_samples;
        }
    }
    index
}

/// One drain chunk: run `channels` channels of silence through the echo delay
/// line, appending to the output (planar: per channel, packed: interleaved).
fn echo_drain_chunk<T: EchoSample>(
    dbuf: &mut [Vec<T>],
    zeros: &[u8],
    chunk_start: usize,
    channels: usize,
    bps: usize,
    src_step: usize,
    n: usize,
    index: &mut usize,
    samples: &[usize],
    decays: &[f32],
    in_gain: f64,
    out_gain: f64,
    max_samples: usize,
    out_bytes: &mut [Vec<u8>],
    planar: bool,
) {
    for ch in 0..channels {
        let mut d = vec![0u8; n * bps];
        *index = echo_process_channel::<T>(
            zeros,
            chunk_start * channels * bps + ch * bps,
            src_step,
            &mut d,
            0,
            bps,
            &mut dbuf[ch],
            *index,
            samples,
            decays,
            in_gain,
            out_gain,
            n,
            max_samples,
        );
        if planar {
            out_bytes[ch].extend_from_slice(&d);
        } else {
            for i in 0..n {
                let s = i * bps;
                let o = (chunk_start + i) * channels * bps + ch * bps;
                out_bytes[0][o..o + bps].copy_from_slice(&d[s..s + bps]);
            }
        }
    }
}

/// `af_aecho.c` aecho (per-channel delay line; s16/s32/f32/f64).
pub struct AechoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub in_gain: f32,
    pub out_gain: f32,
    delay: Vec<f32>,
    decay: Vec<f32>,
    nb_echoes: usize,
    samples: Vec<usize>,
    max_samples: usize,
    delay_index: usize,
    fade_out: usize,
    delay_buf: EchoBuf,
    sample_rate: i32,
    channels: usize,
    configured_for: Option<(i32, usize)>,
}

impl AechoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut in_gain = 0.6f32;
        let mut out_gain = 0.3f32;
        let mut delays = "1000".to_string();
        let mut decays = "0.5".to_string();
        let positional = ["in_gain", "out_gain", "delays", "decays"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "in_gain" => {
                    let v = parse_f32(val)?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    in_gain = v;
                }
                "out_gain" => {
                    let v = parse_f32(val)?;
                    if !(0.0..=1.0).contains(&v) {
                        return Err(EINVAL);
                    }
                    out_gain = v;
                }
                "delays" => delays = val.to_string(),
                "decays" => decays = val.to_string(),
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let count = |s: &str| 1 + s.chars().filter(|&c| c == '|').count();
        let nb_delays = count(&delays);
        let nb_decays = count(&decays);
        let mut delay = vec![0f32; nb_delays];
        let mut decay = vec![0f32; nb_decays];
        // fill_items: strtok("|") + sscanf("%f")
        let mut nd = 0usize;
        for t in strtok_items(&delays, &['|']) {
            if nd >= delay.len() {
                break;
            }
            if let Some(v) = sscanf_double(t) {
                delay[nd] = v as f32;
                nd += 1;
            }
        }
        let mut nc = 0usize;
        for t in strtok_items(&decays, &['|']) {
            if nc >= decay.len() {
                break;
            }
            if let Some(v) = sscanf_double(t) {
                decay[nc] = v as f32;
                nc += 1;
            }
        }
        if nd != nc {
            return Err(EINVAL);
        }
        if nd == 0 {
            return Err(EINVAL);
        }
        for i in 0..nd {
            if !(delay[i] > 0.0 && delay[i] <= 90000.0) {
                return Err(EINVAL);
            }
            if !(decay[i] > 0.0 && decay[i] <= 1.0) {
                return Err(EINVAL);
            }
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            in_gain,
            out_gain,
            delay,
            decay,
            nb_echoes: nd,
            samples: Vec::new(),
            max_samples: 0,
            delay_index: 0,
            fade_out: 0,
            delay_buf: EchoBuf::F32(Vec::new()),
            sample_rate: 0,
            channels: 0,
            configured_for: None,
        }))
    }

    fn setup(&mut self, rate: i32, channels: usize, st: ASample) -> Result<(), i32> {
        if rate <= 0 || channels == 0 {
            return Err(EINVAL);
        }
        let mut samples = vec![0usize; self.nb_echoes];
        let mut max_samples = 0usize;
        for i in 0..self.nb_echoes {
            // delay[i] * sample_rate (float) then / 1000.0 (double), truncated.
            let v = (self.delay[i] * rate as f32) as f64 / 1000.0;
            let n = v as i32;
            samples[i] = n.max(0) as usize;
            max_samples = max_samples.max(samples[i]);
        }
        if max_samples == 0 {
            return Err(EINVAL);
        }
        self.samples = samples;
        self.max_samples = max_samples;
        self.fade_out = max_samples;
        self.delay_index = 0;
        self.delay_buf = match st {
            ASample::Flt => EchoBuf::F32(vec![vec![0f32; max_samples]; channels]),
            ASample::Dbl => EchoBuf::F64(vec![vec![0f64; max_samples]; channels]),
            ASample::S16 => EchoBuf::S16(vec![vec![0i16; max_samples]; channels]),
            ASample::S32 => EchoBuf::S32(vec![vec![0i32; max_samples]; channels]),
            ASample::U8 => return Err(EINVAL),
        };
        self.sample_rate = rate;
        self.channels = channels;
        self.configured_for = Some((rate, channels));
        Ok(())
    }

    /// True when the delay line storage already matches the sample type.
    fn buf_matches(&self, st: ASample) -> bool {
        matches!(
            (&self.delay_buf, st),
            (EchoBuf::F32(_), ASample::Flt)
                | (EchoBuf::F64(_), ASample::Dbl)
                | (EchoBuf::S16(_), ASample::S16)
                | (EchoBuf::S32(_), ASample::S32)
        )
    }

    fn ensure(&mut self, f: &AVFrame, link: &Link) -> Result<(i32, usize, ASample), i32> {
        let rate = if f.sample_rate > 0 { f.sample_rate } else { link.sample_rate };
        let channels = if f.channels > 0 { f.channels } else { link.channels };
        if rate <= 0 || channels <= 0 {
            return Err(EINVAL);
        }
        let channels = channels as usize;
        let st = ASample::from_fmt(f.format).ok_or(EINVAL)?;
        if self.configured_for != Some((rate, channels)) || !self.buf_matches(st) {
            self.setup(rate, channels, st)?;
        }
        Ok((rate, channels, st))
    }

    fn process_frame(&mut self, f: &AVFrame, channels: usize, _st: ASample) -> Result<AVFrame, i32> {
        let n = f.nb_samples as usize;
        let (mut out, planar, bps) = alloc_audio_out(f, n, channels, f.format);
        let samples = self.samples.clone();
        let decays = self.decay.clone();
        let in_gain = self.in_gain as f64;
        let out_gain = self.out_gain as f64;
        let max_samples = self.max_samples;
        let index_in = self.delay_index;
        let src_step = if planar { bps } else { channels * bps };
        let dst_step = src_step;
        let mut index = index_in;
        match &mut self.delay_buf {
            EchoBuf::F32(b) => {
                for ch in 0..channels {
                    let src = f.plane(if planar { ch } else { 0 });
                    let dst = out.plane_mut(if planar { ch } else { 0 });
                    index = echo_process_channel::<f32>(
                        src, ch * bps, src_step, dst, ch * bps, dst_step, &mut b[ch], index_in, &samples,
                        &decays, in_gain, out_gain, n, max_samples,
                    );
                }
            }
            EchoBuf::F64(b) => {
                for ch in 0..channels {
                    let src = f.plane(if planar { ch } else { 0 });
                    let dst = out.plane_mut(if planar { ch } else { 0 });
                    index = echo_process_channel::<f64>(
                        src, ch * bps, src_step, dst, ch * bps, dst_step, &mut b[ch], index_in, &samples,
                        &decays, in_gain, out_gain, n, max_samples,
                    );
                }
            }
            EchoBuf::S16(b) => {
                for ch in 0..channels {
                    let src = f.plane(if planar { ch } else { 0 });
                    let dst = out.plane_mut(if planar { ch } else { 0 });
                    index = echo_process_channel::<i16>(
                        src, ch * bps, src_step, dst, ch * bps, dst_step, &mut b[ch], index_in, &samples,
                        &decays, in_gain, out_gain, n, max_samples,
                    );
                }
            }
            EchoBuf::S32(b) => {
                for ch in 0..channels {
                    let src = f.plane(if planar { ch } else { 0 });
                    let dst = out.plane_mut(if planar { ch } else { 0 });
                    index = echo_process_channel::<i32>(
                        src, ch * bps, src_step, dst, ch * bps, dst_step, &mut b[ch], index_in, &samples,
                        &decays, in_gain, out_gain, n, max_samples,
                    );
                }
            }
        }
        self.delay_index = index;
        Ok(out)
    }

    fn drain(&mut self, f: &AVFrame, channels: usize, _st: ASample) -> Result<AVFrame, i32> {
        let total = self.fade_out;
        let planar = av_sample_fmt_is_planar(f.format);
        let bps = av_get_bytes_per_sample(f.format).max(0) as usize;
        if total == 0 {
            return Ok(alloc_audio_out(f, 0, channels, f.format).0);
        }
        let zeros = vec![0u8; total * channels * bps];
        // packed layouts assemble one interleaved plane, planar one per channel
        let mut out_bytes: Vec<Vec<u8>> = if planar {
            vec![Vec::with_capacity(total * bps); channels]
        } else {
            vec![vec![0u8; total * channels * bps]]
        };
        let samples = self.samples.clone();
        let decays = self.decay.clone();
        let in_gain = self.in_gain as f64;
        let out_gain = self.out_gain as f64;
        let max_samples = self.max_samples;
        let src_step = if planar { bps } else { channels * bps };
        let mut index = self.delay_index;
        let mut remaining = total;
        let mut chunk_start = 0usize;
        while remaining > 0 {
            let n = remaining.min(2048);
            match &mut self.delay_buf {
                EchoBuf::F32(b) => echo_drain_chunk::<f32>(
                    b, &zeros, chunk_start, channels, bps, src_step, n, &mut index, &samples,
                    &decays, in_gain, out_gain, max_samples, &mut out_bytes, planar,
                ),
                EchoBuf::F64(b) => echo_drain_chunk::<f64>(
                    b, &zeros, chunk_start, channels, bps, src_step, n, &mut index, &samples,
                    &decays, in_gain, out_gain, max_samples, &mut out_bytes, planar,
                ),
                EchoBuf::S16(b) => echo_drain_chunk::<i16>(
                    b, &zeros, chunk_start, channels, bps, src_step, n, &mut index, &samples,
                    &decays, in_gain, out_gain, max_samples, &mut out_bytes, planar,
                ),
                EchoBuf::S32(b) => echo_drain_chunk::<i32>(
                    b, &zeros, chunk_start, channels, bps, src_step, n, &mut index, &samples,
                    &decays, in_gain, out_gain, max_samples, &mut out_bytes, planar,
                ),
            }
            chunk_start += n;
            remaining -= n;
        }
        self.delay_index = index;
        self.fade_out = 0;
        // assemble
        let mut out = AVFrame::new();
        out.format = f.format;
        out.channels = channels as i32;
        out.channel_layout = f.channel_layout;
        out.sample_rate = f.sample_rate;
        out.nb_samples = total as i32;
        out.time_base = f.time_base;
        if planar {
            for ch in 0..channels {
                out.linesize[ch] = out_bytes[ch].len() as i32;
                out.buf[ch] = Some(AVBuffer::from_bytes(&out_bytes[ch]));
            }
        } else {
            out.linesize[0] = out_bytes[0].len() as i32;
            out.buf[0] = Some(AVBuffer::from_bytes(&out_bytes[0]));
        }
        Ok(out)
    }
}

impl FilterInstance for AechoFilter {
    fn name(&self) -> &str {
        "aecho"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.sample_rate > 0 && in_link.channels > 0 {
            if let Some(st) = ASample::from_fmt(in_link.format) {
                self.setup(in_link.sample_rate, in_link.channels as usize, st)?;
            }
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let (_rate, channels, st) = self.ensure(&f, link)?;
        if f.nb_samples <= 0 {
            return self.drain(&f, channels, st);
        }
        self.process_frame(&f, channels, st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsharp_parse_defaults() {
        let f = UnsharpFilter::parse("").unwrap();
        assert_eq!(f.luma_msize_x, 5);
        assert_eq!(f.luma_amount, 1.0);
        assert_eq!(f.chroma_amount, 0.0);
        assert_eq!(f.alpha_amount, 0.0);
        assert_eq!(f.luma.steps_x, 2);
        assert_eq!(f.luma.scalebits, 8);
        assert_eq!(f.luma.halfscale, 128);
        assert_eq!(f.luma.amount, 65536);
        // even matrix size is rejected at config time
        let mut f = UnsharpFilter::parse("luma_msize_x=4").unwrap();
        let mut l = Link::new(MEDIA_VIDEO);
        l.w = 16;
        l.h = 12;
        l.format = AV_PIX_FMT_YUV420P;
        assert!(f.configure(&l).is_err());
    }

    #[test]
    fn gblur_params() {
        let mut ps = 0f32;
        let mut bs = 0f32;
        let mut nu = 0f32;
        gblur_set_params(1.5, 1, &mut ps, &mut bs, &mut nu);
        assert!(ps.is_finite() && ps > 0.0);
        assert!(bs.is_finite());
        assert!(nu > 0.0 && nu < 1.0);
        // sigma 0 collapses to the fallback values
        gblur_set_params(0.0, 1, &mut ps, &mut bs, &mut nu);
        assert_eq!(ps, 1.0);
        assert_eq!(bs, 1.0);
        assert_eq!(nu, 0.0);
    }

    #[test]
    fn compand_points_and_envelope() {
        let mut f = CompandFilter::parse("").unwrap();
        f.setup(44100, 1).unwrap();
        assert!(!f.segments.is_empty());
        // 0 dB in maps to 0 dB out on the reference curve
        let v = f.get_volume(1.0);
        assert!((v - 1.0).abs() < 0.2, "volume at 0dB = {v}");
        // attack faster than decay on a rising signal
        let mut cp = ChanParam { attack: 0.5, decay: 0.1, volume: 1.0 };
        CompandFilter::update_volume(&mut cp, 3.0);
        assert!((cp.volume - 2.0).abs() < 1e-12);
        CompandFilter::update_volume(&mut cp, 0.0);
        assert!((cp.volume - 1.8).abs() < 1e-12);
    }

    #[test]
    fn aecho_parse() {
        let f = AechoFilter::parse("").unwrap();
        assert_eq!(f.nb_echoes, 1);
        assert_eq!(f.delay, vec![1000.0]);
        assert_eq!(f.decay, vec![0.5]);
        assert!(AechoFilter::parse("delays=10|20:decays=0.5").is_err());
        assert!(AechoFilter::parse("delays=0:decays=0.5").is_err());
        assert!(AechoFilter::parse("delays=10:decays=2").is_err());
        let f = AechoFilter::parse("0.6:0.3:10|25:0.5|0.3").unwrap();
        assert_eq!(f.delay, vec![10.0, 25.0]);
        assert_eq!(f.decay, vec![0.5, 0.3]);
    }

    #[test]
    fn factory_registers_filters5() {
        assert!(crate::create_filter("unsharp").is_ok());
        assert!(crate::create_filter("gblur=sigma=2").is_ok());
        assert!(crate::create_filter("compand=attacks=0.1:decays=0.2").is_ok());
        assert!(crate::create_filter("aecho=0.6:0.3:10|25:0.5|0.3").is_ok());
        // opencl variant option is accepted and ignored; aliases resolve.
        assert!(crate::create_filter("unsharp=opencl=1:lx=5:ly=5:la=1").is_ok());
        // out-of-range option values are rejected like av_opt_set.
        assert!(crate::create_filter("gblur=steps=7").is_err());
        assert!(crate::create_filter("unsharp=luma_msize_x=2").is_err());
        assert!(crate::create_filter("compand=delay=21").is_err());
    }
}
