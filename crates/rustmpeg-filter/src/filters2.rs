//! Additional filters: crop, pad, hflip, vflip, transpose, volume.
//!
//! Semantics follow upstream vf_crop.c / vf_pad.c / vf_hflip.c /
//! vf_vflip.c / vf_transpose.c / af_volume.c at the pinned revision for
//! the implemented subset. Video filters operate plane-wise using each
//! plane's linesize and pixel step (yuv420p/yuv422p/yuv444p + J variants,
//! gray, rgb24/bgr24, rgba-family, nv12/nv21); unsupported formats and
//! truncated planes fail with `AVERROR_INVALIDDATA`. Dimensions and
//! positions are expressions evaluated (like upstream) over
//! iw/ih/in_w/in_h/ow/out_w/oh/out_h/x/y/a/sar/dar/hsub/vsub/n/t with a
//! small recursive-descent evaluator: literals and + - * / % ^ (),
//! unary minus, and min/max/clip/abs/if/trunc/floor/ceil/round calls.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{
    AV_NOPTS_VALUE, AVBuffer, AVFrame, av_get_bytes_per_sample, av_get_packed_sample_fmt,
    av_sample_fmt_is_planar,
};

const EINVAL: i32 = -22;
// Upstream values without a named constant in pixfmt.rs.
const AV_PIX_FMT_YUVJ422P: i32 = 13;
const AV_PIX_FMT_YUVJ444P: i32 = 14;
const AV_PIX_FMT_NV21: i32 = 24;

// ------------------------------------------------------------------ args

/// Split a filter argument string on ':' outside quotes, keeping the
/// quotes for later stripping (volume expressions arrive quoted).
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
/// quotes. The value has one layer of surrounding quotes removed.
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

// ------------------------------------------------------------- expressions

#[derive(Debug, Clone)]
struct EvalVars {
    iw: f64,
    ih: f64,
    ow: f64,
    oh: f64,
    x: f64,
    y: f64,
    a: f64,
    sar: f64,
    dar: f64,
    hsub: f64,
    vsub: f64,
    n: f64,
    t: f64,
    volume: f64,
    sample_rate: f64,
    nb_channels: f64,
    nb_samples: f64,
    pts: f64,
    startpts: f64,
    startt: f64,
    nb_consumed_samples: f64,
    tb: f64,
}

impl EvalVars {
    fn lookup(&self, name: &str) -> Option<f64> {
        Some(match name {
            "iw" | "in_w" => self.iw,
            "ih" | "in_h" => self.ih,
            "ow" | "out_w" => self.ow,
            "oh" | "out_h" => self.oh,
            "x" => self.x,
            "y" => self.y,
            "a" => self.a,
            "sar" => self.sar,
            "dar" => self.dar,
            "hsub" => self.hsub,
            "vsub" => self.vsub,
            "n" => self.n,
            "t" => self.t,
            "volume" => self.volume,
            "sample_rate" => self.sample_rate,
            "nb_channels" => self.nb_channels,
            "nb_samples" => self.nb_samples,
            "pts" => self.pts,
            "startpts" => self.startpts,
            "startt" => self.startt,
            "nb_consumed_samples" => self.nb_consumed_samples,
            "tb" => self.tb,
            "PI" | "pi" => std::f64::consts::PI,
            "E" | "e" => std::f64::consts::E,
            _ => return None,
        })
    }
}

fn tokenize(expr: &str) -> Vec<String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
            let mut tok = String::new();
            while i < chars.len() {
                let ch = chars[i];
                let exp_sign =
                    (ch == '+' || ch == '-') && matches!(tok.chars().last(), Some('e' | 'E'));
                if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || exp_sign {
                    tok.push(ch);
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(tok);
        } else {
            out.push(c.to_string());
            i += 1;
        }
    }
    out
}

struct ExprParser<'a> {
    toks: Vec<String>,
    pos: usize,
    vars: &'a EvalVars,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<&str> {
        self.toks.get(self.pos).map(|s| s.as_str())
    }
    fn next_tok(&mut self) -> Option<String> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn parse_expr(&mut self) -> Option<f64> {
        let mut v = self.parse_term()?;
        loop {
            match self.peek() {
                Some("+") => {
                    self.pos += 1;
                    v += self.parse_term()?;
                }
                Some("-") => {
                    self.pos += 1;
                    v -= self.parse_term()?;
                }
                _ => return Some(v),
            }
        }
    }
    fn parse_term(&mut self) -> Option<f64> {
        let mut v = self.parse_power()?;
        loop {
            match self.peek() {
                Some("*") => {
                    self.pos += 1;
                    v *= self.parse_power()?;
                }
                Some("/") => {
                    self.pos += 1;
                    v /= self.parse_power()?;
                }
                Some("%") => {
                    self.pos += 1;
                    v %= self.parse_power()?;
                }
                _ => return Some(v),
            }
        }
    }
    fn parse_power(&mut self) -> Option<f64> {
        let base = self.parse_unary()?;
        if self.peek() == Some("^") {
            self.pos += 1;
            let exp = self.parse_power()?;
            Some(base.powf(exp))
        } else {
            Some(base)
        }
    }
    fn parse_unary(&mut self) -> Option<f64> {
        match self.peek() {
            Some("-") => {
                self.pos += 1;
                Some(-self.parse_unary()?)
            }
            Some("+") => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_atom(),
        }
    }
    fn parse_atom(&mut self) -> Option<f64> {
        let tok = self.next_tok()?;
        if tok == "(" {
            let v = self.parse_expr()?;
            if self.peek() == Some(")") {
                self.pos += 1;
                Some(v)
            } else {
                None
            }
        } else if self.peek() == Some("(") {
            self.pos += 1;
            let mut args = Vec::new();
            if self.peek() == Some(")") {
                self.pos += 1;
            } else {
                loop {
                    args.push(self.parse_expr()?);
                    match self.peek() {
                        Some(",") => {
                            self.pos += 1;
                        }
                        Some(")") => {
                            self.pos += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
            }
            eval_func(&tok, &args)
        } else if let Some(v) = self.vars.lookup(&tok) {
            Some(v)
        } else {
            tok.parse::<f64>().ok()
        }
    }
}

fn eval_func(name: &str, args: &[f64]) -> Option<f64> {
    let get = |i: usize| args.get(i).copied();
    Some(match name.to_ascii_lowercase().as_str() {
        "min" => args.iter().copied().fold(f64::INFINITY, f64::min),
        "max" => args.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "clip" => {
            let (x, lo, hi) = (get(0)?, get(1)?, get(2)?);
            if x < lo {
                lo
            } else if x > hi {
                hi
            } else {
                x
            }
        }
        "abs" => get(0)?.abs(),
        "trunc" => get(0)?.trunc(),
        "floor" => get(0)?.floor(),
        "ceil" => get(0)?.ceil(),
        "round" => get(0)?.round_ties_even(),
        "sqrt" => get(0)?.sqrt(),
        "pow" => get(0)?.powf(get(1)?),
        "exp" => get(0)?.exp(),
        "log" => get(0)?.ln(),
        "log10" => get(0)?.log10(),
        "sin" => get(0)?.sin(),
        "cos" => get(0)?.cos(),
        "tan" => get(0)?.tan(),
        "if" => {
            if get(0)? != 0.0 {
                get(1)?
            } else {
                get(2).unwrap_or(0.0)
            }
        }
        _ => return None,
    })
}

fn eval_expr(expr: &str, vars: &EvalVars) -> Option<f64> {
    let toks = tokenize(expr);
    if toks.is_empty() {
        return None;
    }
    let mut p = ExprParser { toks, pos: 0, vars };
    let v = p.parse_expr()?;
    if p.pos == p.toks.len() { Some(v) } else { None }
}

/// `lrint` under the default round-to-nearest-even mode (upstream
/// normalize_double), saturating like the C INT_MAX/INT_MIN clamps.
fn lrint_i32(x: f64) -> Option<i32> {
    if x.is_nan() {
        None
    } else if x >= i32::MAX as f64 {
        Some(i32::MAX)
    } else if x <= i32::MIN as f64 {
        Some(i32::MIN)
    } else {
        Some(x.round_ties_even() as i32)
    }
}

fn make_vars(inw: i32, inh: i32, max_hsub: u32, max_vsub: u32, n: f64, t: f64) -> EvalVars {
    let a = inw as f64 / inh.max(1) as f64;
    EvalVars {
        iw: inw as f64,
        ih: inh as f64,
        ow: f64::NAN,
        oh: f64::NAN,
        x: f64::NAN,
        y: f64::NAN,
        a,
        sar: 1.0,
        dar: a,
        hsub: (1u32 << max_hsub) as f64,
        vsub: (1u32 << max_vsub) as f64,
        n,
        t,
        volume: f64::NAN,
        sample_rate: f64::NAN,
        nb_channels: f64::NAN,
        nb_samples: f64::NAN,
        pts: f64::NAN,
        startpts: f64::NAN,
        startt: f64::NAN,
        nb_consumed_samples: f64::NAN,
        tb: f64::NAN,
    }
}

fn frame_t(frame: &AVFrame) -> f64 {
    if frame.pts == AV_NOPTS_VALUE || frame.time_base.den == 0 {
        f64::NAN
    } else {
        frame.pts as f64 * frame.time_base.num as f64 / frame.time_base.den as f64
    }
}

// ------------------------------------------------------------ plane model

#[derive(Debug, Clone, Copy)]
struct PlaneDesc {
    hsub: u32,
    vsub: u32,
    step: usize,
}

const PD_FULL1: PlaneDesc = PlaneDesc {
    hsub: 0,
    vsub: 0,
    step: 1,
};
const PD_HALF1: PlaneDesc = PlaneDesc {
    hsub: 1,
    vsub: 0,
    step: 1,
};
const PD_HALF2: PlaneDesc = PlaneDesc {
    hsub: 1,
    vsub: 1,
    step: 1,
};
const PD_RGB24: PlaneDesc = PlaneDesc {
    hsub: 0,
    vsub: 0,
    step: 3,
};
const PD_RGBA: PlaneDesc = PlaneDesc {
    hsub: 0,
    vsub: 0,
    step: 4,
};
const PD_NV12_UV: PlaneDesc = PlaneDesc {
    hsub: 1,
    vsub: 1,
    step: 2,
};

const PLANES_420: [PlaneDesc; 3] = [PD_FULL1, PD_HALF2, PD_HALF2];
const PLANES_422: [PlaneDesc; 3] = [PD_FULL1, PD_HALF1, PD_HALF1];
const PLANES_444: [PlaneDesc; 3] = [PD_FULL1, PD_FULL1, PD_FULL1];
const PLANES_GRAY: [PlaneDesc; 1] = [PD_FULL1];
const PLANES_RGB24: [PlaneDesc; 1] = [PD_RGB24];
const PLANES_RGBA: [PlaneDesc; 1] = [PD_RGBA];
const PLANES_NV12: [PlaneDesc; 2] = [PD_FULL1, PD_NV12_UV];

fn plane_descs(fmt: i32) -> Option<&'static [PlaneDesc]> {
    Some(match fmt {
        AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVJ420P => &PLANES_420[..],
        AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUVJ422P => &PLANES_422[..],
        AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUVJ444P => &PLANES_444[..],
        AV_PIX_FMT_GRAY8 => &PLANES_GRAY[..],
        AV_PIX_FMT_RGB24 | AV_PIX_FMT_BGR24 => &PLANES_RGB24[..],
        AV_PIX_FMT_RGBA | AV_PIX_FMT_BGRA | AV_PIX_FMT_ARGB | AV_PIX_FMT_ABGR => &PLANES_RGBA[..],
        AV_PIX_FMT_NV12 | AV_PIX_FMT_NV21 => &PLANES_NV12[..],
        _ => return None,
    })
}

fn ceil_shift(v: i32, shift: u32) -> i32 {
    if shift == 0 {
        v
    } else {
        (v + ((1i32 << shift) - 1)) >> shift
    }
}

fn plane_wh(desc: &PlaneDesc, w: i32, h: i32) -> (usize, usize) {
    (
        ceil_shift(w, desc.hsub).max(0) as usize,
        ceil_shift(h, desc.vsub).max(0) as usize,
    )
}

fn max_subs(descs: &[PlaneDesc]) -> (u32, u32) {
    (
        descs.iter().map(|d| d.hsub).max().unwrap_or(0),
        descs.iter().map(|d| d.vsub).max().unwrap_or(0),
    )
}

fn checked_mul3(a: usize, b: usize, c: usize) -> Result<usize, i32> {
    a.checked_mul(b)
        .and_then(|v| v.checked_mul(c))
        .ok_or(EINVAL)
}

struct SrcPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    desc: PlaneDesc,
}

fn src_plane<'a>(frame: &'a AVFrame, idx: usize, desc: PlaneDesc) -> Result<SrcPlane<'a>, i32> {
    if frame.width <= 0 || frame.height <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (pw, ph) = plane_wh(&desc, frame.width, frame.height);
    let row_bytes = checked_mul3(pw, desc.step, 1)?;
    let ls_raw = frame.linesize[idx];
    if ls_raw < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let linesize = if ls_raw == 0 {
        row_bytes
    } else {
        ls_raw as usize
    };
    if linesize < row_bytes {
        return Err(AVERROR_INVALIDDATA);
    }
    if frame.buf[idx].is_none() {
        return Err(AVERROR_INVALIDDATA);
    }
    let data = frame.plane(idx);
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
        desc,
    })
}

fn src_row<'a>(p: &'a SrcPlane<'a>, row: usize) -> Result<&'a [u8], i32> {
    let start = row.checked_mul(p.linesize).ok_or(AVERROR_INVALIDDATA)?;
    let end = start
        .checked_add(p.pw * p.desc.step)
        .ok_or(AVERROR_INVALIDDATA)?;
    p.data.get(start..end).ok_or(AVERROR_INVALIDDATA)
}

fn make_output(
    src: &AVFrame,
    w: i32,
    h: i32,
    planes: Vec<Vec<u8>>,
    plane_infos: &[(usize, usize, usize)],
) -> Result<AVFrame, i32> {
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
        // plane_infos holds (pw, ph, step); the tight output stride is
        // pw*step bytes per row (not the whole plane size).
        let (pw, _, step) = plane_infos.get(i).copied().unwrap_or((buf.len(), 1, 1));
        let ls = i32::try_from(pw * step).map_err(|_| AVERROR_INVALIDDATA)?;
        out.linesize[i] = ls;
        out.buf[i] = Some(AVBuffer::from_bytes(&buf));
    }
    Ok(out)
}

fn video_descs_or_err(fmt: i32) -> Result<&'static [PlaneDesc], i32> {
    plane_descs(fmt).ok_or(AVERROR_INVALIDDATA)
}

// ------------------------------------------------------------------- crop

pub struct CropFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w_expr: String,
    pub h_expr: String,
    pub x_expr: String,
    pub y_expr: String,
    pub keep_aspect: bool,
    pub exact: bool,
    out_w: i32,
    out_h: i32,
    frame_count: i64,
}

impl CropFilter {
    /// `crop[=out_w:out_h:x:y]` positional, or key=value with
    /// w/out_w, h/out_h, x, y, keep_aspect, exact (upstream defaults
    /// iw/ih/(in_w-out_w)/2/(in_h-out_h)/2, exact=false).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w_expr: "iw".to_string(),
            h_expr: "ih".to_string(),
            x_expr: "(in_w-out_w)/2".to_string(),
            y_expr: "(in_h-out_h)/2".to_string(),
            keep_aspect: false,
            exact: false,
            out_w: 0,
            out_h: 0,
            frame_count: 0,
        };
        let positional = ["w", "h", "x", "y", "keep_aspect", "exact"];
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
                "w" | "out_w" | "width" => s.w_expr = val,
                "h" | "out_h" | "height" => s.h_expr = val,
                "x" => s.x_expr = val,
                "y" => s.y_expr = val,
                "keep_aspect" => s.keep_aspect = parse_bool(&val)?,
                "exact" => s.exact = parse_bool(&val)?,
                _ => return Err(EINVAL),
            }
        }
        Ok(Box::new(s))
    }

    pub fn dims(&self) -> (i32, i32) {
        (self.out_w, self.out_h)
    }

    fn resolve(
        &self,
        in_w: i32,
        in_h: i32,
        descs: &[PlaneDesc],
        n: f64,
        t: f64,
    ) -> Result<(i32, i32, i32, i32), i32> {
        let (mh, mv) = max_subs(descs);
        let mut vars = make_vars(in_w, in_h, mh, mv, n, t);
        // width, then height, then width again (may depend on oh).
        let res_w = eval_expr(&self.w_expr, &vars).ok_or(EINVAL)?;
        vars.ow = res_w;
        let res_h = eval_expr(&self.h_expr, &vars).ok_or(EINVAL)?;
        vars.oh = res_h;
        let res_w = eval_expr(&self.w_expr, &vars).ok_or(EINVAL)?;
        vars.ow = res_w;
        let mut w = lrint_i32(vars.ow).ok_or(EINVAL)?;
        let mut h = lrint_i32(vars.oh).ok_or(EINVAL)?;
        if !self.exact {
            if mh > 0 {
                w &= !((1i32 << mh) - 1);
            }
            if mv > 0 {
                h &= !((1i32 << mv) - 1);
            }
        }
        if w <= 0 || h <= 0 || w > in_w || h > in_h {
            return Err(EINVAL);
        }
        vars.ow = w as f64;
        vars.oh = h as f64;
        // x, then y, then x again (may depend on y).
        let default_x = (in_w - w) / 2;
        let default_y = (in_h - h) / 2;
        let rx = eval_expr(&self.x_expr, &vars).ok_or(EINVAL)?;
        vars.x = rx;
        let ry = eval_expr(&self.y_expr, &vars).ok_or(EINVAL)?;
        vars.y = ry;
        let rx = eval_expr(&self.x_expr, &vars).ok_or(EINVAL)?;
        let mut x = lrint_i32(rx).unwrap_or(default_x);
        let mut y = lrint_i32(vars.y).unwrap_or(default_y);
        if x < 0 {
            x = 0;
        }
        if y < 0 {
            y = 0;
        }
        if x as i64 + w as i64 > in_w as i64 {
            x = in_w - w;
        }
        if y as i64 + h as i64 > in_h as i64 {
            y = in_h - h;
        }
        if !self.exact {
            if mh > 0 {
                x &= !((1i32 << mh) - 1);
            }
            if mv > 0 {
                y &= !((1i32 << mv) - 1);
            }
        }
        Ok((w, h, x, y))
    }
}

impl FilterInstance for CropFilter {
    fn name(&self) -> &str {
        "crop"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.w > 0 && in_link.h > 0 {
            let fallback: &[PlaneDesc] = &[PD_FULL1];
            let descs: &[PlaneDesc] = if in_link.format >= 0 {
                video_descs_or_err(in_link.format)?
            } else {
                fallback
            };
            let (w, h, _, _) = self.resolve(in_link.w, in_link.h, descs, 0.0, f64::NAN)?;
            self.out_w = w;
            self.out_h = h;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let descs = video_descs_or_err(f.format)?;
        let n = self.frame_count;
        self.frame_count += 1;
        let (w, h, x, y) = self.resolve(f.width, f.height, descs, n as f64, frame_t(&f))?;
        self.out_w = w;
        self.out_h = h;
        let mut planes = Vec::with_capacity(descs.len());
        let mut infos = Vec::with_capacity(descs.len());
        for (i, desc) in descs.iter().enumerate() {
            let sp = src_plane(&f, i, *desc)?;
            let (pw_out, ph_out) = plane_wh(desc, w, h);
            let sx = (x >> desc.hsub) as usize * desc.step;
            let sy = (y >> desc.vsub) as usize;
            let row_bot = checked_mul3(pw_out, desc.step, 1)?;
            let mut dst = vec![0u8; checked_mul3(pw_out, ph_out, desc.step)?];
            for r in 0..ph_out {
                let src = src_row(&sp, sy + r)?;
                let s = src.get(sx..sx + row_bot).ok_or(AVERROR_INVALIDDATA)?;
                let d0 = r * row_bot;
                dst[d0..d0 + row_bot].copy_from_slice(s);
            }
            infos.push((pw_out, ph_out, desc.step));
            planes.push(dst);
        }
        make_output(&f, w, h, planes, &infos)
    }
}

// -------------------------------------------------------------------- pad

fn named_color(name: &str) -> Option<(u8, u8, u8)> {
    Some(match name {
        "black" => (0, 0, 0),
        "white" => (255, 255, 255),
        "red" => (255, 0, 0),
        "green" => (0, 128, 0),
        "lime" => (0, 255, 0),
        "blue" => (0, 0, 255),
        "yellow" => (255, 255, 0),
        "cyan" | "aqua" => (0, 255, 255),
        "magenta" | "fuchsia" => (255, 0, 255),
        "gray" | "grey" => (128, 128, 128),
        "silver" => (192, 192, 192),
        "maroon" => (128, 0, 0),
        "olive" => (128, 128, 0),
        "purple" => (128, 0, 128),
        "teal" => (0, 128, 128),
        "navy" => (0, 0, 128),
        "orange" => (255, 165, 0),
        "pink" => (255, 192, 203),
        "brown" => (165, 42, 42),
        "gold" => (255, 215, 0),
        "violet" => (238, 130, 238),
        "indigo" => (75, 0, 130),
        "coral" => (255, 127, 80),
        "salmon" => (250, 128, 114),
        "khaki" => (240, 230, 140),
        "beige" => (245, 245, 220),
        "ivory" => (255, 255, 240),
        "turquoise" => (64, 224, 208),
        "tan" => (210, 180, 140),
        "skyblue" => (135, 206, 235),
        "lavender" => (230, 230, 250),
        _ => return None,
    })
}

/// Parse an FFmpeg color (`av_parse_color` subset): a named color or
/// `[0x|#]RRGGBB[AA]`, with an optional `@alpha` (0..1) suffix.
pub fn parse_color(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    let (body, alpha_suffix) = match text.split_once('@') {
        Some((b, a)) => (b.trim().to_string(), Some(a.trim().to_string())),
        None => (text, None),
    };
    let mut rgba: [u8; 4] = [0, 0, 0, 255];
    let lower = body.to_ascii_lowercase();
    if lower == "transparent" {
        rgba = [0, 0, 0, 0];
    } else if let Some((r, g, b)) = named_color(&lower) {
        rgba = [r, g, b, 255];
    } else {
        let hex = lower
            .strip_prefix("0x")
            .or_else(|| lower.strip_prefix('#'))
            .unwrap_or(&lower);
        if !(hex.len() == 6 || hex.len() == 8) || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(EINVAL);
        }
        let parse_pair = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).map_err(|_| EINVAL);
        rgba[0] = parse_pair(0)?;
        rgba[1] = parse_pair(2)?;
        rgba[2] = parse_pair(4)?;
        if hex.len() == 8 {
            rgba[3] = parse_pair(6)?;
        }
    }
    if let Some(a) = alpha_suffix {
        let v: f64 = strip_quotes(&a).parse().map_err(|_| EINVAL)?;
        if !(0.0..=1.0).contains(&v) {
            return Err(EINVAL);
        }
        rgba[3] = (v * 255.0 + 0.5) as u8;
    }
    Ok(rgba)
}

/// BT.601 RGB -> YUV in the drawutils `ff_draw_color` scaling: limited
/// (MPEG) range for the yuv* formats, full (JPEG) range for yuvj*.
fn rgb_to_yuv(r: u8, g: u8, b: u8, jpeg: bool) -> (u8, u8, u8) {
    let (kr, kg, kb) = (0.299f64, 0.587f64, 0.114f64);
    let (rd, gd, bd) = (r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
    let y = kr * rd + kg * gd + kb * bd;
    let u = 0.5 * (bd - y) / (1.0 - kb);
    let v = 0.5 * (rd - y) / (1.0 - kr);
    let conv = |c: f64, chroma: bool| -> u8 {
        let scaled = if jpeg {
            if chroma { c + 0.5 } else { c }
        } else if chroma {
            c * (224.0 / 255.0) + 128.0 / 255.0
        } else {
            c * (219.0 / 255.0) + 16.0 / 255.0
        };
        // C assigns `scaled * 255 + 0.5` to unsigned (truncation).
        ((scaled * 255.0 + 0.5) as i32).clamp(0, 255) as u8
    };
    (conv(y, false), conv(u, true), conv(v, true))
}

fn pad_pattern(fmt: i32, plane: usize, rgba: [u8; 4]) -> Result<Vec<u8>, i32> {
    let (r, g, b, a) = (rgba[0], rgba[1], rgba[2], rgba[3]);
    Ok(match fmt {
        AV_PIX_FMT_RGB24 => vec![r, g, b],
        AV_PIX_FMT_BGR24 => vec![b, g, r],
        AV_PIX_FMT_RGBA => vec![r, g, b, a],
        AV_PIX_FMT_BGRA => vec![b, g, r, a],
        AV_PIX_FMT_ARGB => vec![a, r, g, b],
        AV_PIX_FMT_ABGR => vec![a, b, g, r],
        AV_PIX_FMT_GRAY8 => vec![rgb_to_yuv(r, g, b, false).0],
        AV_PIX_FMT_NV12 => {
            let (y, u, v) = rgb_to_yuv(r, g, b, false);
            if plane == 0 { vec![y] } else { vec![u, v] }
        }
        AV_PIX_FMT_NV21 => {
            let (y, u, v) = rgb_to_yuv(r, g, b, false);
            if plane == 0 { vec![y] } else { vec![v, u] }
        }
        AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUV444P | AV_PIX_FMT_YUVJ420P
        | AV_PIX_FMT_YUVJ422P | AV_PIX_FMT_YUVJ444P => {
            let jpeg = matches!(
                fmt,
                AV_PIX_FMT_YUVJ420P | AV_PIX_FMT_YUVJ422P | AV_PIX_FMT_YUVJ444P
            );
            let (y, u, v) = rgb_to_yuv(r, g, b, jpeg);
            vec![[y, u, v].get(plane).copied().ok_or(EINVAL)?]
        }
        _ => return Err(AVERROR_INVALIDDATA),
    })
}

pub struct PadFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w_expr: String,
    pub h_expr: String,
    pub x_expr: String,
    pub y_expr: String,
    pub color: [u8; 4],
    pub eval_mode: i32,
    pub aspect: f64,
    out_w: i32,
    out_h: i32,
}

impl PadFilter {
    /// `pad[=width:height:x:y:color]` positional, or key=value with
    /// w/width, h/height, x, y, color, eval, aspect (upstream defaults
    /// iw/ih/0/0/black).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w_expr: "iw".to_string(),
            h_expr: "ih".to_string(),
            x_expr: "0".to_string(),
            y_expr: "0".to_string(),
            color: [0, 0, 0, 255],
            eval_mode: 0,
            aspect: 0.0,
            out_w: 0,
            out_h: 0,
        };
        let positional = ["w", "h", "x", "y", "color", "eval", "aspect"];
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
                "w" | "width" | "out_w" => s.w_expr = val,
                "h" | "height" | "out_h" => s.h_expr = val,
                "x" => s.x_expr = val,
                "y" => s.y_expr = val,
                "color" => s.color = parse_color(&val)?,
                "eval" => {
                    s.eval_mode = match strip_quotes(&val).to_ascii_lowercase().as_str() {
                        "init" | "0" => 0,
                        "frame" | "1" => 1,
                        _ => return Err(EINVAL),
                    };
                }
                "aspect" => {
                    let v = strip_quotes(&val);
                    s.aspect = if let Some((n, d)) = v.split_once('/') {
                        let den: f64 = d.trim().parse().map_err(|_| EINVAL)?;
                        let num: f64 = n.trim().parse().map_err(|_| EINVAL)?;
                        if den == 0.0 {
                            return Err(EINVAL);
                        }
                        num / den
                    } else {
                        v.parse::<f64>().map_err(|_| EINVAL)?
                    };
                }
                _ => return Err(EINVAL),
            }
        }
        Ok(Box::new(s))
    }

    pub fn dims(&self) -> (i32, i32) {
        (self.out_w, self.out_h)
    }

    fn resolve(
        &self,
        in_w: i32,
        in_h: i32,
        descs: &[PlaneDesc],
    ) -> Result<(i32, i32, i32, i32), i32> {
        let (mh, mv) = max_subs(descs);
        let mut vars = make_vars(in_w, in_h, mh, mv, 0.0, f64::NAN);
        let trunc_i32 = |x: f64| -> Result<i32, i32> {
            if x.is_nan() {
                Err(EINVAL)
            } else {
                Ok(x as i32)
            }
        };
        let mut w;
        // Upstream vf_pad assigns the eval results with C truncation.
        let res_w = eval_expr(&self.w_expr, &vars).ok_or(EINVAL)?;
        let _ = trunc_i32(res_w)?;
        vars.ow = res_w;
        let res_h = eval_expr(&self.h_expr, &vars).ok_or(EINVAL)?;
        let mut h = trunc_i32(res_h)?;
        vars.oh = res_h;
        if h == 0 {
            vars.oh = in_h as f64;
            h = in_h;
        }
        let res_w = eval_expr(&self.w_expr, &vars).ok_or(EINVAL)?;
        w = trunc_i32(res_w)?;
        vars.ow = res_w;
        if w == 0 {
            vars.ow = in_w as f64;
            w = in_w;
        }
        if self.aspect > 0.0 {
            // SAR is assumed 1 in this frame model.
            if (h as f64) < (w as f64) / self.aspect {
                h = ((w as f64) / self.aspect).round_ties_even() as i32;
            } else {
                w = ((h as f64) * self.aspect).round_ties_even() as i32;
            }
            vars.ow = w as f64;
            vars.oh = h as f64;
        }
        let rx = eval_expr(&self.x_expr, &vars).ok_or(EINVAL)?;
        let mut x;
        vars.x = rx;
        let ry = eval_expr(&self.y_expr, &vars).ok_or(EINVAL)?;
        let mut y = if ry.is_nan() { -1 } else { ry as i32 };
        vars.y = ry;
        let rx = eval_expr(&self.x_expr, &vars).ok_or(EINVAL)?;
        x = if rx.is_nan() { -1 } else { rx as i32 };
        if x < 0 || x as i64 + in_w as i64 > w as i64 {
            x = ((w as i64 - in_w as i64) / 2) as i32;
        }
        if y < 0 || y as i64 + in_h as i64 > h as i64 {
            y = ((h as i64 - in_h as i64) / 2) as i32;
        }
        let round_sub =
            |v: i32, shift: u32| -> i32 { if shift == 0 { v } else { (v >> shift) << shift } };
        w = round_sub(w, mh);
        h = round_sub(h, mv);
        if w < in_w || h < in_h {
            return Err(EINVAL);
        }
        x = round_sub(x, mh);
        y = round_sub(y, mv);
        if x < 0
            || y < 0
            || w <= 0
            || h <= 0
            || x as i64 + in_w as i64 > w as i64
            || y as i64 + in_h as i64 > h as i64
        {
            return Err(EINVAL);
        }
        Ok((w, h, x, y))
    }
}

impl FilterInstance for PadFilter {
    fn name(&self) -> &str {
        "pad"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.w > 0 && in_link.h > 0 {
            let fallback: &[PlaneDesc] = &[PD_FULL1];
            let descs: &[PlaneDesc] = if in_link.format >= 0 {
                video_descs_or_err(in_link.format)?
            } else {
                fallback
            };
            let (w, h, _, _) = self.resolve(in_link.w, in_link.h, descs)?;
            self.out_w = w;
            self.out_h = h;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let descs = video_descs_or_err(f.format)?;
        let (w, h, x, y) = self.resolve(f.width, f.height, descs)?;
        self.out_w = w;
        self.out_h = h;
        let mut planes = Vec::with_capacity(descs.len());
        let mut infos = Vec::with_capacity(descs.len());
        for (i, desc) in descs.iter().enumerate() {
            let sp = src_plane(&f, i, *desc)?;
            let (pw_out, ph_out) = plane_wh(desc, w, h);
            let pattern = pad_pattern(f.format, i, self.color)?;
            if pattern.len() != desc.step {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut dst = vec![0u8; checked_mul3(pw_out, ph_out, desc.step)?];
            for chunk in dst.chunks_mut(desc.step) {
                chunk.copy_from_slice(&pattern);
            }
            let dx = (x >> desc.hsub) as usize;
            let dy = (y >> desc.vsub) as usize;
            let copy_pw = sp.pw.min(pw_out.saturating_sub(dx));
            let copy_ph = sp.ph.min(ph_out.saturating_sub(dy));
            let row_bytes = copy_pw * desc.step;
            for r in 0..copy_ph {
                let srow = src_row(&sp, r)?;
                let d0 = (dy + r) * pw_out * desc.step + dx * desc.step;
                dst[d0..d0 + row_bytes].copy_from_slice(&srow[..row_bytes]);
            }
            infos.push((pw_out, ph_out, desc.step));
            planes.push(dst);
        }
        make_output(&f, w, h, planes, &infos)
    }
}

// ------------------------------------------------------------ hflip/vflip

pub struct HFlipFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl HFlipFilter {
    pub fn parse(_args: &str) -> Result<Box<Self>, i32> {
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        }))
    }
}

impl FilterInstance for HFlipFilter {
    fn name(&self) -> &str {
        "hflip"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            video_descs_or_err(in_link.format)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let descs = video_descs_or_err(f.format)?;
        let mut planes = Vec::with_capacity(descs.len());
        let mut infos = Vec::with_capacity(descs.len());
        for (i, desc) in descs.iter().enumerate() {
            let sp = src_plane(&f, i, *desc)?;
            let mut dst = vec![0u8; checked_mul3(sp.pw, sp.ph, desc.step)?];
            let row_bytes = sp.pw * desc.step;
            for r in 0..sp.ph {
                let srow = src_row(&sp, r)?;
                for c in 0..sp.pw {
                    let s0 = (sp.pw - 1 - c) * desc.step;
                    let d0 = r * row_bytes + c * desc.step;
                    dst[d0..d0 + desc.step].copy_from_slice(&srow[s0..s0 + desc.step]);
                }
            }
            infos.push((sp.pw, sp.ph, desc.step));
            planes.push(dst);
        }
        make_output(&f, f.width, f.height, planes, &infos)
    }
}

pub struct VFlipFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl VFlipFilter {
    pub fn parse(_args: &str) -> Result<Box<Self>, i32> {
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        }))
    }
}

impl FilterInstance for VFlipFilter {
    fn name(&self) -> &str {
        "vflip"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            video_descs_or_err(in_link.format)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let descs = video_descs_or_err(f.format)?;
        let mut planes = Vec::with_capacity(descs.len());
        let mut infos = Vec::with_capacity(descs.len());
        for (i, desc) in descs.iter().enumerate() {
            let sp = src_plane(&f, i, *desc)?;
            let row_bytes = sp.pw * desc.step;
            let mut dst = vec![0u8; checked_mul3(sp.pw, sp.ph, desc.step)?];
            for r in 0..sp.ph {
                let srow = src_row(&sp, sp.ph - 1 - r)?;
                dst[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(srow);
            }
            infos.push((sp.pw, sp.ph, desc.step));
            planes.push(dst);
        }
        make_output(&f, f.width, f.height, planes, &infos)
    }
}

// -------------------------------------------------------------- transpose

/// Upstream `TransposeDir`: 0 cclock_flip, 1 clock, 2 cclock,
/// 3 clock_flip; values 4..7 are the deprecated passthrough forms
/// (dir &= 3 with landscape passthrough, per vf_transpose.c).
pub const TRANSPOSE_CCLOCK_FLIP: i32 = 0;
pub const TRANSPOSE_CLOCK: i32 = 1;
pub const TRANSPOSE_CCLOCK: i32 = 2;
pub const TRANSPOSE_CLOCK_FLIP: i32 = 3;

pub struct TransposeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub dir: i32,
    pub passthrough: i32,
    out_w: i32,
    out_h: i32,
}

fn parse_transpose_dir(s: &str) -> Result<i32, i32> {
    let v = strip_quotes(s);
    let d = match v.to_ascii_lowercase().as_str() {
        "cclock_flip" | "counterclockwise_flip" => TRANSPOSE_CCLOCK_FLIP,
        "clock" | "clockwise" => TRANSPOSE_CLOCK,
        "cclock" | "counterclockwise" | "counter_clockwise" => TRANSPOSE_CCLOCK,
        "clock_flip" | "clockwise_flip" => TRANSPOSE_CLOCK_FLIP,
        "reversal" => 4,
        "hflip" => 5,
        "vflip" => 6,
        other => other.parse::<i32>().map_err(|_| EINVAL)?,
    };
    if !(0..=7).contains(&d) {
        return Err(EINVAL);
    }
    Ok(d)
}

fn parse_passthrough(s: &str) -> Result<i32, i32> {
    let v = strip_quotes(s);
    let p = match v.to_ascii_lowercase().as_str() {
        "none" => 0,
        "landscape" => 1,
        "portrait" => 2,
        other => other.parse::<i32>().map_err(|_| EINVAL)?,
    };
    if !(0..=2).contains(&p) {
        return Err(EINVAL);
    }
    Ok(p)
}

impl TransposeFilter {
    /// `transpose[=dir[:passthrough]]` positional or dir=/passthrough=;
    /// dir accepts 0..3 (and deprecated 4..7) or the upstream names
    /// cclock_flip/clock/cclock/clock_flip. Default dir=0.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            dir: TRANSPOSE_CCLOCK_FLIP,
            passthrough: 0,
            out_w: 0,
            out_h: 0,
        };
        let positional = ["dir", "passthrough"];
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
                "dir" => s.dir = parse_transpose_dir(&val)?,
                "passthrough" => s.passthrough = parse_passthrough(&val)?,
                _ => return Err(EINVAL),
            }
        }
        Ok(Box::new(s))
    }

    fn effective_dir(&self) -> i32 {
        self.dir & 3
    }

    fn passthrough_active(&self, w: i32, h: i32) -> bool {
        // dir >= 4 forces landscape passthrough upstream.
        let mode = if self.dir >= 4 { 1 } else { self.passthrough };
        (mode == 1 && w >= h) || (mode == 2 && w <= h)
    }

    pub fn dims(&self) -> (i32, i32) {
        (self.out_w, self.out_h)
    }
}

impl FilterInstance for TransposeFilter {
    fn name(&self) -> &str {
        "transpose"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            video_descs_or_err(in_link.format)?;
        }
        if in_link.w > 0 && in_link.h > 0 {
            if self.passthrough_active(in_link.w, in_link.h) {
                self.out_w = in_link.w;
                self.out_h = in_link.h;
            } else {
                self.out_w = in_link.h;
                self.out_h = in_link.w;
            }
        }
        Ok(())
    }
    fn filter_frame(&mut self, _link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let descs = video_descs_or_err(f.format)?;
        if f.width <= 0 || f.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.passthrough_active(f.width, f.height) {
            self.out_w = f.width;
            self.out_h = f.height;
            return Ok(f);
        }
        let dir = self.effective_dir();
        let out_w = f.height;
        let out_h = f.width;
        self.out_w = out_w;
        self.out_h = out_h;
        let mut planes = Vec::with_capacity(descs.len());
        let mut infos = Vec::with_capacity(descs.len());
        for (i, desc) in descs.iter().enumerate() {
            let sp = src_plane(&f, i, *desc)?;
            let (pw_out, ph_out) = (sp.ph, sp.pw);
            let mut dst = vec![0u8; checked_mul3(pw_out, ph_out, desc.step)?];
            for sr in 0..sp.ph {
                let srow = src_row(&sp, sr)?;
                for sc in 0..sp.pw {
                    // Slice-transpose mapping of vf_transpose.c:
                    // base transpose, bit1 flips the source column,
                    // bit2 flips the destination row.
                    let (dr, dc) = match dir {
                        0 => (sc, sr),
                        1 => (sc, sp.ph - 1 - sr),
                        2 => (sp.pw - 1 - sc, sr),
                        _ => (sp.pw - 1 - sc, sp.ph - 1 - sr),
                    };
                    let s0 = sc * desc.step;
                    let d0 = (dr * pw_out + dc) * desc.step;
                    dst[d0..d0 + desc.step].copy_from_slice(&srow[s0..s0 + desc.step]);
                }
            }
            infos.push((pw_out, ph_out, desc.step));
            planes.push(dst);
        }
        make_output(&f, out_w, out_h, planes, &infos)
    }
}

// ----------------------------------------------------------------- volume

/// `parse_volume_factor`: a plain number, a quoted number, a simple
/// arithmetic expression, or a decibel value such as `6dB` / `-6dB`
/// (linear factor 10^(dB/20), as documented for the volume filter).
pub fn parse_volume_factor(s: &str) -> Result<f64, i32> {
    let text = strip_quotes(s);
    let text = text.trim();
    if text.is_empty() {
        return Err(EINVAL);
    }
    let value = if text.len() >= 2 && text.to_ascii_lowercase().ends_with("db") {
        let db_text = text[..text.len() - 2].trim();
        let db = eval_volume_expr_str(db_text)?;
        10f64.powf(db / 20.0)
    } else {
        eval_volume_expr_str(text)?
    };
    if !value.is_finite() {
        return Err(EINVAL);
    }
    Ok(value)
}

fn eval_volume_expr_str(s: &str) -> Result<f64, i32> {
    let vars = EvalVars {
        iw: f64::NAN,
        ih: f64::NAN,
        ow: f64::NAN,
        oh: f64::NAN,
        x: f64::NAN,
        y: f64::NAN,
        a: f64::NAN,
        sar: f64::NAN,
        dar: f64::NAN,
        hsub: f64::NAN,
        vsub: f64::NAN,
        n: 0.0,
        t: 0.0,
        volume: f64::NAN,
        sample_rate: f64::NAN,
        nb_channels: f64::NAN,
        nb_samples: f64::NAN,
        pts: f64::NAN,
        startpts: f64::NAN,
        startt: f64::NAN,
        nb_consumed_samples: 0.0,
        tb: f64::NAN,
    };
    match eval_expr(s.trim(), &vars) {
        Some(v) if !v.is_nan() => Ok(v),
        _ => Err(EINVAL),
    }
}

pub const PRECISION_FIXED: i32 = 0;
pub const PRECISION_FLOAT: i32 = 1;
pub const PRECISION_DOUBLE: i32 = 2;

pub struct VolumeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub volume: f64,
    pub volume_expr: String,
    pub volume_i: i64,
    pub precision: i32,
    pub eval_mode: i32,
}

impl VolumeFilter {
    /// `volume[=volume_expr[:precision[:eval]]]` positional, or
    /// volume=/precision=/eval= key=value. The expression is a number,
    /// a quoted number ('1.5'), or a dB value ('6dB'). Default 1.0.
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            volume: 1.0,
            volume_expr: "1.0".to_string(),
            volume_i: 256,
            precision: PRECISION_FLOAT,
            eval_mode: 0,
        };
        let positional = ["volume", "precision", "eval"];
        let mut pos = 0usize;
        // A known named key consumes no positional slot; only segments
        // that look like key=value with an unknown key are an error.
        const KNOWN: &[&str] = &[
            "volume",
            "precision",
            "eval",
            "replaygain",
            "replaygain_preamp",
            "replaygain_noclip",
        ];
        for seg in split_segments(args.trim()) {
            if seg.trim().is_empty() {
                pos += 1;
                continue;
            }
            let kv = segment_kv(&seg);
            let is_named = kv
                .as_ref()
                .is_some_and(|(k, _)| KNOWN.contains(&k.as_str()));
            let (key, val) = match kv {
                Some((k, v)) if is_named => (k, v),
                Some((k, _)) if k != "volume" => {
                    // Unknown key=value: upstream option-not-found.
                    // (A bare expression segment has no identifier key.)
                    if seg
                        .trim()
                        .starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                    {
                        return Err(EINVAL);
                    }
                    let k = *positional.get(pos).ok_or(EINVAL)?;
                    pos += 1;
                    (k.to_string(), strip_quotes(&seg))
                }
                _ => {
                    let k = *positional.get(pos).ok_or(EINVAL)?;
                    pos += 1;
                    (k.to_string(), strip_quotes(&seg))
                }
            };
            match key.as_str() {
                "volume" => {
                    s.volume = parse_volume_factor(&val)?;
                    s.volume_expr = strip_quotes(&val);
                }
                "precision" => {
                    s.precision = match strip_quotes(&val).to_ascii_lowercase().as_str() {
                        "fixed" | "0" => PRECISION_FIXED,
                        "float" | "1" => PRECISION_FLOAT,
                        "double" | "2" => PRECISION_DOUBLE,
                        _ => return Err(EINVAL),
                    };
                }
                "eval" => {
                    s.eval_mode = match strip_quotes(&val).to_ascii_lowercase().as_str() {
                        "once" | "0" => 0,
                        "frame" | "1" => 1,
                        _ => return Err(EINVAL),
                    };
                }
                // ReplayGain side-data handling is outside this subset;
                // the options are accepted and ignored.
                "replaygain" | "replaygain_preamp" | "replaygain_noclip" => {}
                _ => return Err(EINVAL),
            }
        }
        // Upstream set_volume: volume_i = (int)(volume * 256 + 0.5).
        s.volume_i = (s.volume * 256.0 + 0.5) as i64;
        Ok(Box::new(s))
    }

    pub fn volume_factor(&self) -> f64 {
        self.volume
    }
}

fn clip_i128(v: i128, lo: i128, hi: i128) -> i128 {
    v.clamp(lo, hi)
}

fn scaled_fixed(sample: i128, volume_i: i64) -> i128 {
    // (sample * volume_i + 128) >> 8 with overflow clamped, matching
    // scale_samples_s16/s32 in af_volume.c.
    let prod = sample.checked_mul(volume_i as i128).unwrap_or(
        if sample < 0 && volume_i > 0 || sample > 0 && volume_i < 0 {
            i128::MIN
        } else {
            i128::MAX
        },
    );
    prod.checked_add(128).unwrap_or(prod) >> 8
}

fn scale_sample(
    bytes: &[u8],
    packed_fmt: i32,
    volume: f64,
    volume_i: i64,
    precision: i32,
    out: &mut [u8],
) -> Result<(), i32> {
    match packed_fmt {
        AV_SAMPLE_FMT_U8 => {
            let v = bytes[0] as i64;
            let scaled = (((v - 128) * volume_i + 128) >> 8) + 128;
            out[0] = scaled.clamp(0, 255) as u8;
        }
        AV_SAMPLE_FMT_S16 => {
            let v = i16::from_le_bytes([bytes[0], bytes[1]]) as i128;
            out[..2].copy_from_slice(
                &(clip_i128(scaled_fixed(v, volume_i), -32768, 32767) as i16).to_le_bytes(),
            );
        }
        AV_SAMPLE_FMT_S32 => {
            let v = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i128;
            out[..4].copy_from_slice(
                &(clip_i128(
                    scaled_fixed(v, volume_i),
                    i32::MIN as i128,
                    i32::MAX as i128,
                ) as i32)
                    .to_le_bytes(),
            );
        }
        AV_SAMPLE_FMT_S64 => {
            let v = i64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]) as i128;
            out[..8].copy_from_slice(
                &(clip_i128(
                    scaled_fixed(v, volume_i),
                    i64::MIN as i128,
                    i64::MAX as i128,
                ) as i64)
                    .to_le_bytes(),
            );
        }
        AV_SAMPLE_FMT_FLT => {
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let factor = if precision == PRECISION_FIXED {
                (volume_i as f64 / 256.0) as f32
            } else {
                volume as f32
            };
            out[..4].copy_from_slice(&(v * factor).to_le_bytes());
        }
        AV_SAMPLE_FMT_DBL => {
            let v = f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            let factor = if precision == PRECISION_FIXED {
                volume_i as f64 / 256.0
            } else {
                volume
            };
            out[..8].copy_from_slice(&(v * factor).to_le_bytes());
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    Ok(())
}

impl FilterInstance for VolumeFilter {
    fn name(&self) -> &str {
        "volume"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 {
            let bps = av_get_bytes_per_sample(in_link.format);
            if bps == 0 || in_link.format == AV_SAMPLE_FMT_DSD {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if !self.volume.is_finite() {
            return Err(EINVAL);
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let packed_fmt = av_get_packed_sample_fmt(f.format);
        let bps = av_get_bytes_per_sample(f.format) as usize;
        if bps == 0 || packed_fmt < 0 || f.format == AV_SAMPLE_FMT_DSD {
            return Err(AVERROR_INVALIDDATA);
        }
        let channels = if f.channels > 0 {
            f.channels
        } else if f.channel_layout != 0 {
            f.channel_layout.count_ones() as i32
        } else if link.channels > 0 {
            link.channels
        } else {
            1
        };
        if channels <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if f.nb_samples <= 0 {
            return Ok(f);
        }
        let planar = av_sample_fmt_is_planar(f.format);
        let planes = if planar { channels } else { 1 };
        if planes > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let samples_per_plane = if planar {
            f.nb_samples as usize
        } else {
            f.nb_samples as usize * channels as usize
        };
        let row_bytes = samples_per_plane
            .checked_mul(bps)
            .ok_or(AVERROR_INVALIDDATA)?;
        let mut out_planes: Vec<Vec<u8>> = Vec::with_capacity(planes as usize);
        for p in 0..planes as usize {
            let src_idx = if planar { p } else { 0 };
            if f.buf[src_idx].is_none() {
                return Err(AVERROR_INVALIDDATA);
            }
            let ls_raw = f.linesize[src_idx];
            if ls_raw < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let src = f.plane(src_idx);
            if ls_raw > 0 && (ls_raw as usize) < row_bytes {
                return Err(AVERROR_INVALIDDATA);
            }
            if src.len() < row_bytes {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut dst = vec![0u8; row_bytes];
            for i in 0..samples_per_plane {
                let s0 = i * bps;
                scale_sample(
                    &src[s0..s0 + bps],
                    packed_fmt,
                    self.volume,
                    self.volume_i,
                    self.precision,
                    &mut dst[s0..s0 + bps],
                )?;
            }
            out_planes.push(dst);
        }
        let infos: Vec<(usize, usize, usize)> = out_planes
            .iter()
            .map(|b| (b.len() / bps.max(1), 1, bps))
            .collect();
        let mut out = make_output(&f, 0, 0, out_planes, &infos)?;
        out.width = 0;
        out.height = 0;
        out.channels = channels;
        if out.sample_rate <= 0 && link.sample_rate > 0 {
            out.sample_rate = link.sample_rate;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::MEDIA_VIDEO;

    fn link_video(w: i32, h: i32, fmt: i32) -> Link {
        let mut l = Link::new(MEDIA_VIDEO);
        l.w = w;
        l.h = h;
        l.format = fmt;
        l
    }

    fn gray_frame(w: i32, h: i32, data: &[u8]) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_GRAY8;
        f.linesize[0] = w;
        f.buf[0] = Some(AVBuffer::from_bytes(data));
        f
    }

    fn yuv420p_frame(y: &[u8], u: &[u8], v: &[u8], w: i32, h: i32, cw: i32, ch: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = w;
        f.height = h;
        f.format = AV_PIX_FMT_YUV420P;
        f.linesize[0] = w;
        f.linesize[1] = cw;
        f.linesize[2] = cw;
        f.buf[0] = Some(AVBuffer::from_bytes(y));
        f.buf[1] = Some(AVBuffer::from_bytes(u));
        f.buf[2] = Some(AVBuffer::from_bytes(v));
        let _ = ch;
        f
    }

    fn yuv4x4() -> AVFrame {
        yuv420p_frame(
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
            &[100, 101, 102, 103],
            &[200, 201, 202, 203],
            4,
            4,
            2,
            2,
        )
    }

    #[test]
    fn crop_yuv420p_exact_bytes() {
        let mut flt = CropFilter::parse("2:2:2:0").unwrap();
        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        flt.configure(&link).unwrap();
        assert_eq!(flt.dims(), (2, 2));
        let out = flt.filter_frame(&link, yuv4x4()).unwrap();
        assert_eq!((out.width, out.height), (2, 2));
        assert_eq!(&out.linesize[..3], &[2, 1, 1]);
        assert_eq!(out.plane(0), &[2, 3, 6, 7]);
        assert_eq!(out.plane(1), &[101]);
        assert_eq!(out.plane(2), &[201]);
    }

    #[test]
    fn crop_default_center_is_masked_to_subsampling() {
        // Default x/y = (in-out)/2 = 1, masked down to 0 for yuv420p
        // (exact=false), matching vf_crop.c.
        let mut flt = CropFilter::parse("2:2").unwrap();
        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        let out = flt.filter_frame(&link, yuv4x4()).unwrap();
        assert_eq!(out.plane(0), &[0, 1, 4, 5]);
        assert_eq!(out.plane(1), &[100]);
        assert_eq!(out.plane(2), &[200]);
    }

    #[test]
    fn crop_gray_respects_linesize_and_exact() {
        // 5x3 gray, linesize 8 with 0xEE padding after each row.
        let mut buf = Vec::new();
        for r in 0..3u8 {
            buf.extend_from_slice(&[r * 5, r * 5 + 1, r * 5 + 2, r * 5 + 3, r * 5 + 4]);
            buf.extend_from_slice(&[0xEE, 0xEE, 0xEE]);
        }
        let mut f = AVFrame::new();
        f.width = 5;
        f.height = 3;
        f.format = AV_PIX_FMT_GRAY8;
        f.linesize[0] = 8;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
        let mut flt = CropFilter::parse("w=3:h=2:x=1:y=1:exact=1").unwrap();
        let link = link_video(5, 3, AV_PIX_FMT_GRAY8);
        let out = flt.filter_frame(&link, f).unwrap();
        assert_eq!(out.plane(0), &[6, 7, 8, 11, 12, 13]);
    }

    #[test]
    fn crop_rgb24_pixel_units() {
        let mut f = AVFrame::new();
        f.width = 3;
        f.height = 2;
        f.format = AV_PIX_FMT_RGB24;
        f.linesize[0] = 9;
        f.buf[0] = Some(AVBuffer::from_bytes(&(0..18u8).collect::<Vec<_>>()));
        let mut flt = CropFilter::parse("2:1:1:1").unwrap();
        let link = link_video(3, 2, AV_PIX_FMT_RGB24);
        let out = flt.filter_frame(&link, f).unwrap();
        assert_eq!(out.plane(0), &[12, 13, 14, 15, 16, 17]);
    }

    #[test]
    fn crop_too_big_errors() {
        let mut flt = CropFilter::parse("10:2:0:0").unwrap();
        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        assert!(flt.configure(&link).is_err());
        let mut flt2 = CropFilter::parse("10:2:0:0").unwrap();
        assert!(flt2.filter_frame(&link, yuv4x4()).is_err());
    }

    #[test]
    fn hflip_gray_yuv420p_and_rgb24() {
        let link = link_video(3, 2, AV_PIX_FMT_GRAY8);
        let mut flt = HFlipFilter::parse("").unwrap();
        let out = flt
            .filter_frame(&link, gray_frame(3, 2, &[0, 1, 2, 3, 4, 5]))
            .unwrap();
        assert_eq!(out.plane(0), &[2, 1, 0, 5, 4, 3]);

        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        let mut flt = HFlipFilter::parse("").unwrap();
        let out = flt.filter_frame(&link, yuv4x4()).unwrap();
        assert_eq!(
            out.plane(0),
            &[3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12]
        );
        assert_eq!(out.plane(1), &[101, 100, 103, 102]);
        assert_eq!(out.plane(2), &[201, 200, 203, 202]);

        // rgb24: whole 3-byte pixels move, not individual bytes.
        let mut f = AVFrame::new();
        f.width = 2;
        f.height = 1;
        f.format = AV_PIX_FMT_RGB24;
        f.linesize[0] = 6;
        f.buf[0] = Some(AVBuffer::from_bytes(&[10, 11, 12, 20, 21, 22]));
        let mut flt = HFlipFilter::parse("").unwrap();
        let out = flt
            .filter_frame(&link_video(2, 1, AV_PIX_FMT_RGB24), f)
            .unwrap();
        assert_eq!(out.plane(0), &[20, 21, 22, 10, 11, 12]);
    }

    #[test]
    fn vflip_gray_and_yuv420p() {
        let link = link_video(3, 2, AV_PIX_FMT_GRAY8);
        let mut flt = VFlipFilter::parse("").unwrap();
        let out = flt
            .filter_frame(&link, gray_frame(3, 2, &[0, 1, 2, 3, 4, 5]))
            .unwrap();
        assert_eq!(out.plane(0), &[3, 4, 5, 0, 1, 2]);

        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        let mut flt = VFlipFilter::parse("").unwrap();
        let out = flt.filter_frame(&link, yuv4x4()).unwrap();
        assert_eq!(
            out.plane(0),
            &[12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3]
        );
        assert_eq!(out.plane(1), &[102, 103, 100, 101]);
        assert_eq!(out.plane(2), &[202, 203, 200, 201]);
    }

    #[test]
    fn pad_black_yuv420p_rounds_offset_down() {
        // x=y=1 round down to 0 for yuv420p (ff_draw_round_to_sub);
        // black in limited-range YUV is Y=16, U=V=128.
        let f = yuv420p_frame(&[10, 20, 30, 40], &[100], &[200], 2, 2, 1, 1);
        let mut flt = PadFilter::parse("4:4:1:1:black").unwrap();
        let link = link_video(2, 2, AV_PIX_FMT_YUV420P);
        flt.configure(&link).unwrap();
        assert_eq!(flt.dims(), (4, 4));
        let out = flt.filter_frame(&link, f).unwrap();
        assert_eq!(
            out.plane(0),
            &[
                10, 20, 16, 16, 30, 40, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16
            ]
        );
        assert_eq!(out.plane(1), &[100, 128, 128, 128]);
        assert_eq!(out.plane(2), &[200, 128, 128, 128]);
    }

    #[test]
    fn pad_black_rgb24_centered() {
        let mut f = AVFrame::new();
        f.width = 1;
        f.height = 1;
        f.format = AV_PIX_FMT_RGB24;
        f.linesize[0] = 3;
        f.buf[0] = Some(AVBuffer::from_bytes(&[10, 20, 30]));
        let mut flt = PadFilter::parse("3:3:1:1:color=black").unwrap();
        let out = flt
            .filter_frame(&link_video(1, 1, AV_PIX_FMT_RGB24), f)
            .unwrap();
        assert_eq!(
            out.plane(0),
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 20, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            ]
        );
    }

    #[test]
    fn pad_red_yuv_matches_oracle_values() {
        // Verified against system ffmpeg pad color=red on yuv420p:
        // Y=81, U=90, V=240 in the padded area.
        let f = yuv420p_frame(&[10, 20, 30, 40], &[100], &[200], 2, 2, 1, 1);
        let mut flt = PadFilter::parse("w=4:h=4:x=2:y=2:color=red").unwrap();
        let out = flt
            .filter_frame(&link_video(2, 2, AV_PIX_FMT_YUV420P), f)
            .unwrap();
        assert_eq!(out.plane(0)[0], 81);
        assert_eq!(out.plane(1), &[90, 90, 90, 100]);
        assert_eq!(out.plane(2), &[240, 240, 240, 200]);
    }

    #[test]
    fn pad_smaller_than_input_errors() {
        let mut flt = PadFilter::parse("2:2:0:0").unwrap();
        let link = link_video(4, 4, AV_PIX_FMT_YUV420P);
        assert!(flt.configure(&link).is_err());
    }

    #[test]
    fn transpose_gray_all_dirs() {
        let src = || gray_frame(3, 2, &[0, 1, 2, 3, 4, 5]);
        let link = link_video(3, 2, AV_PIX_FMT_GRAY8);
        // dir 0 (cclock_flip): main-diagonal transpose.
        let mut flt = TransposeFilter::parse("0").unwrap();
        let out = flt.filter_frame(&link, src()).unwrap();
        assert_eq!((out.width, out.height), (2, 3));
        assert_eq!(out.plane(0), &[0, 3, 1, 4, 2, 5]);
        // dir 1 (clock): clockwise rotation.
        let mut flt = TransposeFilter::parse("1").unwrap();
        let out = flt.filter_frame(&link, src()).unwrap();
        assert_eq!((out.width, out.height), (2, 3));
        assert_eq!(out.plane(0), &[3, 0, 4, 1, 5, 2]);
        // dir 2 (cclock): counter-clockwise rotation.
        let mut flt = TransposeFilter::parse("2").unwrap();
        let out = flt.filter_frame(&link, src()).unwrap();
        assert_eq!(out.plane(0), &[2, 5, 1, 4, 0, 3]);
        // Named form equals numeric clock.
        let mut flt = TransposeFilter::parse("dir=clock").unwrap();
        assert_eq!(flt.dir, 1);
        let out = flt.filter_frame(&link, src()).unwrap();
        assert_eq!(out.plane(0), &[3, 0, 4, 1, 5, 2]);
    }

    #[test]
    fn transpose_yuv420p_dir1_chroma() {
        // 4x2 -> 2x4; chroma plane 2x1 -> 1x2.
        let f = yuv420p_frame(
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[100, 101],
            &[200, 201],
            4,
            2,
            2,
            1,
        );
        let mut flt = TransposeFilter::parse("1").unwrap();
        let out = flt
            .filter_frame(&link_video(4, 2, AV_PIX_FMT_YUV420P), f)
            .unwrap();
        assert_eq!((out.width, out.height), (2, 4));
        assert_eq!(out.plane(0), &[4, 0, 5, 1, 6, 2, 7, 3]);
        assert_eq!(out.plane(1), &[100, 101]);
        assert_eq!(out.plane(2), &[200, 201]);
    }

    #[test]
    fn transpose_default_dir_is_cclock_flip() {
        let flt = TransposeFilter::parse("").unwrap();
        assert_eq!(flt.dir, 0);
        assert_eq!(TransposeFilter::parse("dir=cclock").unwrap().dir, 2);
        assert!(TransposeFilter::parse("dir=9").is_err());
    }

    #[test]
    fn unsupported_pixfmt_is_invaliddata() {
        let mut f = gray_frame(2, 2, &[0, 1, 2, 3]);
        f.format = AV_PIX_FMT_YUV420P10LE;
        let mut flt = HFlipFilter::parse("").unwrap();
        assert!(matches!(
            flt.filter_frame(&link_video(2, 2, AV_PIX_FMT_YUV420P10LE), f),
            Err(AVERROR_INVALIDDATA)
        ));
    }

    fn s16_frame(samples: &[i16], channels: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16;
        f.channels = channels;
        f.nb_samples = (samples.len() as i32) / channels.max(1);
        f.sample_rate = 48000;
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        f.linesize[0] = bytes.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        f
    }

    fn decode_s16(bytes: &[u8]) -> Vec<i16> {
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn volume_s16_half_exact() {
        // Fixed-point scaling (volume_i = 128): (s*128 + 128) >> 8.
        let mut flt = VolumeFilter::parse("0.5").unwrap();
        assert_eq!(flt.volume_i, 128);
        let link = Link::new(MEDIA_AUDIO);
        let out = flt
            .filter_frame(&link, s16_frame(&[1000, -1000, 101, -101, 32767], 1))
            .unwrap();
        assert_eq!(decode_s16(out.plane(0)), vec![500, -500, 51, -50, 16384]);
    }

    #[test]
    fn volume_parse_forms_and_db() {
        assert_eq!(VolumeFilter::parse("0.5").unwrap().volume, 0.5);
        assert_eq!(VolumeFilter::parse("volume='1.5'").unwrap().volume, 1.5);
        assert_eq!(VolumeFilter::parse("'1.5'").unwrap().volume, 1.5);
        assert_eq!(VolumeFilter::parse("volume=1.5").unwrap().volume, 1.5);
        let db6 = VolumeFilter::parse("6dB").unwrap().volume;
        assert!((db6 - 10f64.powf(0.3)).abs() < 1e-12, "{db6}");
        let dbm6 = VolumeFilter::parse("'-6dB'").unwrap().volume;
        assert!((dbm6 - 10f64.powf(-0.3)).abs() < 1e-12, "{dbm6}");
        let fixed = VolumeFilter::parse("volume=0.5:precision=fixed").unwrap();
        assert_eq!(fixed.precision, PRECISION_FIXED);
        assert!(VolumeFilter::parse("bogus").is_err());
    }

    #[test]
    fn volume_u8_and_planar_s16p_and_float() {
        let link = Link::new(MEDIA_AUDIO);
        // U8 mono: ((s-128)*128 + 128) >> 8) + 128, volume_i = 128.
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_U8;
        f.channels = 1;
        f.nb_samples = 3;
        f.linesize[0] = 3;
        f.buf[0] = Some(AVBuffer::from_bytes(&[128, 255, 0]));
        let mut flt = VolumeFilter::parse("0.5").unwrap();
        let out = flt.filter_frame(&link, f).unwrap();
        assert_eq!(out.plane(0), &[128, 192, 64]);

        // S16P stereo: one plane per channel.
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_S16P;
        f.channels = 2;
        f.nb_samples = 2;
        f.linesize[0] = 4;
        f.linesize[1] = 4;
        f.buf[0] = Some(AVBuffer::from_bytes(
            &[1000i16, -1000i16]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        f.buf[1] = Some(AVBuffer::from_bytes(
            &[2000i16, -2000i16]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        let mut flt = VolumeFilter::parse("volume=0.5").unwrap();
        let out = flt.filter_frame(&link, f).unwrap();
        assert_eq!(decode_s16(out.plane(0)), vec![500, -500]);
        assert_eq!(decode_s16(out.plane(1)), vec![1000, -1000]);

        // FLTP mono doubled.
        let mut f = AVFrame::new();
        f.format = AV_SAMPLE_FMT_FLTP;
        f.channels = 1;
        f.nb_samples = 2;
        f.linesize[0] = 8;
        f.buf[0] = Some(AVBuffer::from_bytes(
            &[0.5f32, -0.25f32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
        let mut flt = VolumeFilter::parse("2.0").unwrap();
        let out = flt.filter_frame(&link, f).unwrap();
        let vals: Vec<f32> = out
            .plane(0)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals, vec![1.0f32, -0.5f32]);
    }

    #[test]
    fn factory_registers_new_filters() {
        use crate::filters::create_filter;
        assert_eq!(create_filter("crop=2:2:0:0").unwrap().name(), "crop");
        assert_eq!(create_filter("pad=4:4:0:0").unwrap().name(), "pad");
        assert_eq!(create_filter("hflip").unwrap().name(), "hflip");
        assert_eq!(create_filter("vflip").unwrap().name(), "vflip");
        assert_eq!(create_filter("transpose=1").unwrap().name(), "transpose");
        assert_eq!(
            create_filter("transpose=dir=cclock").unwrap().name(),
            "transpose"
        );
        assert_eq!(create_filter("volume=0.5").unwrap().name(), "volume");
        assert_eq!(
            create_filter("volume=volume='1.5'").unwrap().name(),
            "volume"
        );
        assert_eq!(create_filter("volume='6dB'").unwrap().name(), "volume");
        assert_eq!(
            PadFilter::parse("4:4:0:0:0xFF0000").unwrap().color,
            [255, 0, 0, 255]
        );
    }
}
