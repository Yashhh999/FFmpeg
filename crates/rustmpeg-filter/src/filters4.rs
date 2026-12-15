//! Extra libavfilter ports, wave-55 (eq/hue/hqdn3d/atempo).
//!
//! * `eq`     — vf_eq.c (+ `process_c` from vf_eq.h)
//! * `hue`    — vf_hue.c
//! * `hqdn3d` — vf_hqdn3d.c
//! * `atempo` — af_atempo.c
//!
//! Options follow the upstream AVOption tables (names, defaults, ranges).
//! Arithmetic types mirror the C templates: f64 expressions/LUT math for
//! eq/hue, 16-bit internal samples for hqdn3d, f32 WSOLA for atempo.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame, PixDesc, AV_NOPTS_VALUE};

const EINVAL: i32 = -22;
const EAGAIN: i32 = -11;

// ------------------------------------------------------------------ args

/// Split a filter argument string on ':' outside quotes.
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

fn parse_f64(s: &str) -> Result<f64, i32> {
    strip_quotes(s).trim().parse::<f64>().map_err(|_| EINVAL)
}

/// `av_clipf`: the C helper clips in f32, so results are f32-rounded.
fn av_clipf(a: f64, amin: f64, amax: f64) -> f64 {
    let a = a as f32;
    a.clamp(amin as f32, amax as f32) as f64
}

// --------------------------------------------------- expression evaluator

#[derive(Debug, Clone, PartialEq)]
enum ExprTok {
    Num(f64),
    Ident(String),
    Op(char),
    LParen,
    RParen,
    Comma,
}

fn tokenize_expr(s: &str) -> Result<Vec<ExprTok>, i32> {
    let b: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '+' | '-' | '*' | '/' | '%' => {
                out.push(ExprTok::Op(c));
                i += 1;
            }
            '(' => {
                out.push(ExprTok::LParen);
                i += 1;
            }
            ')' => {
                out.push(ExprTok::RParen);
                i += 1;
            }
            ',' => {
                out.push(ExprTok::Comma);
                i += 1;
            }
            _ if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == '.') {
                    i += 1;
                }
                if i < b.len() && (b[i] == 'e' || b[i] == 'E') {
                    let save = i;
                    i += 1;
                    if i < b.len() && (b[i] == '+' || b[i] == '-') {
                        i += 1;
                    }
                    if i < b.len() && b[i].is_ascii_digit() {
                        while i < b.len() && b[i].is_ascii_digit() {
                            i += 1;
                        }
                    } else {
                        i = save;
                    }
                }
                let txt: String = b[start..i].iter().collect();
                out.push(ExprTok::Num(txt.parse().map_err(|_| EINVAL)?));
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == '_') {
                    i += 1;
                }
                out.push(ExprTok::Ident(b[start..i].iter().collect()));
            }
            _ => return Err(EINVAL),
        }
    }
    Ok(out)
}

fn eval_expr_func(name: &str, args: &[f64]) -> Result<f64, i32> {
    let need = |n: usize| if args.len() == n { Ok(()) } else { Err(EINVAL) };
    match name {
        "sin" => {
            need(1)?;
            Ok(args[0].sin())
        }
        "cos" => {
            need(1)?;
            Ok(args[0].cos())
        }
        "tan" => {
            need(1)?;
            Ok(args[0].tan())
        }
        "atan" => {
            need(1)?;
            Ok(args[0].atan())
        }
        "asin" => {
            need(1)?;
            Ok(args[0].asin())
        }
        "acos" => {
            need(1)?;
            Ok(args[0].acos())
        }
        "abs" => {
            need(1)?;
            Ok(args[0].abs())
        }
        "sqrt" => {
            need(1)?;
            Ok(args[0].sqrt())
        }
        "exp" => {
            need(1)?;
            Ok(args[0].exp())
        }
        "log" => {
            need(1)?;
            Ok(args[0].ln())
        }
        "pow" => {
            need(2)?;
            Ok(args[0].powf(args[1]))
        }
        "min" => {
            need(2)?;
            Ok(args[0].min(args[1]))
        }
        "max" => {
            need(2)?;
            Ok(args[0].max(args[1]))
        }
        "clip" => {
            need(3)?;
            Ok(args[0].max(args[1]).min(args[2]))
        }
        "floor" => {
            need(1)?;
            Ok(args[0].floor())
        }
        "ceil" => {
            need(1)?;
            Ok(args[0].ceil())
        }
        "trunc" => {
            need(1)?;
            Ok(args[0].trunc())
        }
        "round" => {
            need(1)?;
            Ok(args[0].round())
        }
        "mod" => {
            need(2)?;
            Ok(args[0].rem_euclid(args[1]))
        }
        "if" => {
            need(3)?;
            Ok(if args[0] > 0.0 { args[1] } else { args[2] })
        }
        "not" => {
            need(1)?;
            Ok(if args[0] == 0.0 { 1.0 } else { 0.0 })
        }
        "gt" => {
            need(2)?;
            Ok((args[0] > args[1]) as i32 as f64)
        }
        "lt" => {
            need(2)?;
            Ok((args[0] < args[1]) as i32 as f64)
        }
        "gte" => {
            need(2)?;
            Ok((args[0] >= args[1]) as i32 as f64)
        }
        "lte" => {
            need(2)?;
            Ok((args[0] <= args[1]) as i32 as f64)
        }
        "eq" => {
            need(2)?;
            Ok((args[0] == args[1]) as i32 as f64)
        }
        "isnan" => {
            need(1)?;
            Ok(args[0].is_nan() as i32 as f64)
        }
        _ => Err(EINVAL),
    }
}

struct ExprParser<'a> {
    toks: &'a [ExprTok],
    pos: usize,
    names: &'a [&'a str],
    values: &'a [f64],
}

impl ExprParser<'_> {
    fn peek(&self) -> Option<&ExprTok> {
        self.toks.get(self.pos)
    }

    fn parse_expr(&mut self) -> Result<f64, i32> {
        let mut v = self.parse_term()?;
        loop {
            match self.peek() {
                Some(ExprTok::Op('+')) => {
                    self.pos += 1;
                    v += self.parse_term()?;
                }
                Some(ExprTok::Op('-')) => {
                    self.pos += 1;
                    v -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_term(&mut self) -> Result<f64, i32> {
        let mut v = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(ExprTok::Op('*')) => {
                    self.pos += 1;
                    v *= self.parse_unary()?;
                }
                Some(ExprTok::Op('/')) => {
                    self.pos += 1;
                    let d = self.parse_unary()?;
                    v /= d;
                }
                Some(ExprTok::Op('%')) => {
                    self.pos += 1;
                    let d = self.parse_unary()?;
                    v %= d;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_unary(&mut self) -> Result<f64, i32> {
        match self.peek() {
            Some(ExprTok::Op('-')) => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            Some(ExprTok::Op('+')) => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_atom(),
        }
    }

    fn parse_atom(&mut self) -> Result<f64, i32> {
        match self.peek().cloned() {
            Some(ExprTok::Num(v)) => {
                self.pos += 1;
                Ok(v)
            }
            Some(ExprTok::LParen) => {
                self.pos += 1;
                let v = self.parse_expr()?;
                match self.peek() {
                    Some(ExprTok::RParen) => {
                        self.pos += 1;
                        Ok(v)
                    }
                    _ => Err(EINVAL),
                }
            }
            Some(ExprTok::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(ExprTok::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(ExprTok::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            match self.peek() {
                                Some(ExprTok::Comma) => {
                                    self.pos += 1;
                                }
                                _ => break,
                            }
                        }
                    }
                    match self.peek() {
                        Some(ExprTok::RParen) => {
                            self.pos += 1;
                            eval_expr_func(&name, &args)
                        }
                        _ => Err(EINVAL),
                    }
                } else {
                    let idx = self.names.iter().position(|n| *n == name).ok_or(EINVAL)?;
                    Ok(self.values.get(idx).copied().unwrap_or(0.0))
                }
            }
            _ => Err(EINVAL),
        }
    }
}

fn eval_expr(s: &str, names: &[&str], values: &[f64]) -> Result<f64, i32> {
    let toks = tokenize_expr(s)?;
    let mut p = ExprParser {
        toks: &toks,
        pos: 0,
        names,
        values,
    };
    let v = p.parse_expr()?;
    if p.pos != toks.len() {
        return Err(EINVAL);
    }
    Ok(v)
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

fn be_format(d: &PixDesc) -> bool {
    d.flags & AV_PIX_FMT_FLAG_BE != 0
}

fn checked_mul(a: usize, b: usize) -> Result<usize, i32> {
    a.checked_mul(b).ok_or(AVERROR_INVALIDDATA)
}

/// Validated view of one planar source plane (YUV-style layouts: each
/// component lives in its own plane, samples are 1 or 2 bytes).
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
    bps: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let depth = d.comp[p].depth;
    if depth <= 0 || depth > 16 {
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

fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn clip_uintp2(v: i32, p: i32) -> i32 {
    v.clamp(0, (1i32 << p) - 1)
}

// ---------------------------------------------------------------------- eq

const EVAL_MODE_INIT: i32 = 0;
const EVAL_MODE_FRAME: i32 = 1;

const EQ_VAR_NAMES: [&str; 3] = ["n", "r", "t"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum EqAdjust {
    None,
    Process,
    Lut,
}

#[derive(Clone)]
struct EqParam {
    adjust: EqAdjust,
    lut: [u8; 256],
    brightness: f64,
    contrast: f64,
    gamma: f64,
    gamma_weight: f64,
    lut_clean: bool,
}

impl EqParam {
    fn new() -> Self {
        Self {
            adjust: EqAdjust::None,
            lut: [0; 256],
            brightness: 0.0,
            contrast: 1.0,
            gamma: 1.0,
            gamma_weight: 1.0,
            lut_clean: false,
        }
    }

    fn create_lut(&mut self) {
        let g = 1.0 / self.gamma;
        let lw = 1.0 - self.gamma_weight;
        for i in 0..256 {
            let mut v = i as f64 / 255.0;
            v = self.contrast * (v - 0.5) + 0.5 + self.brightness;
            if v <= 0.0 {
                self.lut[i] = 0;
            } else {
                v = v * lw + v.powf(g) * self.gamma_weight;
                self.lut[i] = if v >= 1.0 { 255 } else { (256.0 * v) as u8 };
            }
        }
        self.lut_clean = true;
    }
}

/// `process_c` from vf_eq.h: integer contrast/brightness path.
fn eq_process_c(
    param: &EqParam,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
) {
    let contrast = (param.contrast * 256.0 * 16.0) as i32;
    let brightness = ((100.0 * param.brightness + 100.0) as i32 * 511) / 200 - 128 - contrast / 32;
    for y in 0..h {
        for x in 0..w {
            let mut pel = (((src[y * src_stride + x] as i32) * contrast) >> 12) + brightness;
            if pel & !255 != 0 {
                pel = (-pel) >> 31;
            }
            dst[y * dst_stride + x] = pel as u8;
        }
    }
}

fn eq_apply_lut(
    param: &EqParam,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        for x in 0..w {
            dst[y * dst_stride + x] = param.lut[src[y * src_stride + x] as usize];
        }
    }
}

/// `vf_eq.c` eq.
pub struct EqFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    contrast_expr: String,
    brightness_expr: String,
    saturation_expr: String,
    gamma_expr: String,
    gamma_r_expr: String,
    gamma_g_expr: String,
    gamma_b_expr: String,
    gamma_weight_expr: String,
    eval_mode: i32,
    param: [EqParam; 3],
    contrast: f64,
    brightness: f64,
    saturation: f64,
    gamma: f64,
    gamma_r: f64,
    gamma_g: f64,
    gamma_b: f64,
    gamma_weight: f64,
    frame_rate: f64,
    frame_count: i64,
}

impl EqFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            contrast_expr: "1.0".into(),
            brightness_expr: "0.0".into(),
            saturation_expr: "1.0".into(),
            gamma_expr: "1.0".into(),
            gamma_r_expr: "1.0".into(),
            gamma_g_expr: "1.0".into(),
            gamma_b_expr: "1.0".into(),
            gamma_weight_expr: "1.0".into(),
            eval_mode: EVAL_MODE_INIT,
            param: [EqParam::new(), EqParam::new(), EqParam::new()],
            contrast: 0.0,
            brightness: 0.0,
            saturation: 0.0,
            gamma: 0.0,
            gamma_r: 0.0,
            gamma_g: 0.0,
            gamma_b: 0.0,
            gamma_weight: 0.0,
            frame_rate: 0.0,
            frame_count: 0,
        };
        let positional = [
            "contrast",
            "brightness",
            "saturation",
            "gamma",
            "gamma_r",
            "gamma_g",
            "gamma_b",
            "gamma_weight",
            "eval",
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
                "contrast" => s.contrast_expr = val,
                "brightness" => s.brightness_expr = val,
                "saturation" => s.saturation_expr = val,
                "gamma" => s.gamma_expr = val,
                "gamma_r" => s.gamma_r_expr = val,
                "gamma_g" => s.gamma_g_expr = val,
                "gamma_b" => s.gamma_b_expr = val,
                "gamma_weight" => s.gamma_weight_expr = val,
                "eval" => {
                    s.eval_mode = match strip_quotes(&val).trim().to_ascii_lowercase().as_str() {
                        "init" => EVAL_MODE_INIT,
                        "frame" => EVAL_MODE_FRAME,
                        other => other.parse::<i32>().map_err(|_| EINVAL)?,
                    };
                    if !(EVAL_MODE_INIT..=EVAL_MODE_FRAME).contains(&s.eval_mode) {
                        return Err(EINVAL);
                    }
                }
                _ => return Err(EINVAL),
            }
        }
        // initialize(): evaluate once with the zero-initialized var values,
        // only in the default init eval mode.
        if s.eval_mode == EVAL_MODE_INIT {
            s.set_gamma(0.0, 0.0, 0.0)?;
            s.set_contrast(0.0, 0.0, 0.0)?;
            s.set_brightness(0.0, 0.0, 0.0)?;
            s.set_saturation(0.0, 0.0, 0.0)?;
        }
        Ok(Box::new(s))
    }

    fn vars(&self, n: f64, t: f64, r: f64) -> [f64; 3] {
        [n, r, t]
    }

    fn check_values(&mut self, i: usize) {
        let p = &mut self.param[i];
        if p.contrast == 1.0 && p.brightness == 0.0 && p.gamma == 1.0 {
            p.adjust = EqAdjust::None;
        } else if p.gamma == 1.0 && p.contrast.abs() < 7.9 {
            p.adjust = EqAdjust::Process;
        } else {
            p.adjust = EqAdjust::Lut;
        }
    }

    fn set_contrast(&mut self, n: f64, t: f64, r: f64) -> Result<(), i32> {
        let vars = self.vars(n, t, r);
        let v = eval_expr(&self.contrast_expr, &EQ_VAR_NAMES, &vars)?;
        self.contrast = av_clipf(v, -1000.0, 1000.0);
        self.param[0].contrast = self.contrast;
        self.param[0].lut_clean = false;
        self.check_values(0);
        Ok(())
    }

    fn set_brightness(&mut self, n: f64, t: f64, r: f64) -> Result<(), i32> {
        let vars = self.vars(n, t, r);
        let v = eval_expr(&self.brightness_expr, &EQ_VAR_NAMES, &vars)?;
        self.brightness = av_clipf(v, -1.0, 1.0);
        self.param[0].brightness = self.brightness;
        self.param[0].lut_clean = false;
        self.check_values(0);
        Ok(())
    }

    fn set_gamma(&mut self, n: f64, t: f64, r: f64) -> Result<(), i32> {
        let vars = self.vars(n, t, r);
        self.gamma = av_clipf(eval_expr(&self.gamma_expr, &EQ_VAR_NAMES, &vars)?, 0.1, 10.0);
        self.gamma_r = av_clipf(eval_expr(&self.gamma_r_expr, &EQ_VAR_NAMES, &vars)?, 0.1, 10.0);
        self.gamma_g = av_clipf(eval_expr(&self.gamma_g_expr, &EQ_VAR_NAMES, &vars)?, 0.1, 10.0);
        self.gamma_b = av_clipf(eval_expr(&self.gamma_b_expr, &EQ_VAR_NAMES, &vars)?, 0.1, 10.0);
        self.gamma_weight =
            av_clipf(eval_expr(&self.gamma_weight_expr, &EQ_VAR_NAMES, &vars)?, 0.0, 1.0);

        self.param[0].gamma = self.gamma * self.gamma_g;
        self.param[1].gamma = (self.gamma_b / self.gamma_g).sqrt();
        self.param[2].gamma = (self.gamma_r / self.gamma_g).sqrt();

        for i in 0..3 {
            self.param[i].gamma_weight = self.gamma_weight;
            self.param[i].lut_clean = false;
            self.check_values(i);
        }
        Ok(())
    }

    fn set_saturation(&mut self, n: f64, t: f64, r: f64) -> Result<(), i32> {
        let vars = self.vars(n, t, r);
        let v = eval_expr(&self.saturation_expr, &EQ_VAR_NAMES, &vars)?;
        self.saturation = av_clipf(v, 0.0, 3.0);
        for i in 1..3 {
            self.param[i].contrast = self.saturation;
            self.param[i].lut_clean = false;
            self.check_values(i);
        }
        Ok(())
    }

    fn format_ok(d: &PixDesc) -> bool {
        d.nb_components >= 1
            && d.nb_components <= 4
            && d.comp[0].depth == 8
            && !be_format(d)
            && d.flags & AV_PIX_FMT_FLAG_RGB == 0
            && (d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 || d.nb_components == 1)
    }
}

impl FilterInstance for EqFilter {
    fn name(&self) -> &str {
        "eq"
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
        // config_props: no frame rate is carried by this Link subset, so r
        // stays NAN once configured (upstream uses it only in expressions).
        self.frame_rate = f64::NAN;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        let tb = link.time_base;
        let n = self.frame_count as f64;
        let t = if f.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            f.pts as f64 * tb.num as f64 / tb.den as f64
        };
        let r = self.frame_rate;
        if self.eval_mode == EVAL_MODE_FRAME {
            self.set_gamma(n, t, r)?;
            self.set_contrast(n, t, r)?;
            self.set_brightness(n, t, r)?;
            self.set_saturation(n, t, r)?;
        }
        self.frame_count += 1;

        let nb = d.nb_components.max(0) as usize;
        let mut out_planes = Vec::with_capacity(nb);
        let mut out_ls = Vec::with_capacity(nb);
        for i in 0..nb {
            let pl = get_plane(&f, i, d)?;
            let row = checked_mul(pl.pw, pl.bps)?;
            let mut dst = vec![0u8; checked_mul(row, pl.ph)?];
            let adjust = if i < 3 { self.param[i].adjust } else { EqAdjust::None };
            if i == 3 || adjust == EqAdjust::None {
                for y in 0..pl.ph {
                    let s = y * pl.linesize;
                    let o = y * row;
                    dst[o..o + row].copy_from_slice(&pl.data[s..s + row]);
                }
            } else {
                if adjust == EqAdjust::Lut && !self.param[i].lut_clean {
                    self.param[i].create_lut();
                }
                let param = &self.param[i];
                for y in 0..pl.ph {
                    let s0 = y * pl.linesize;
                    let o0 = y * row;
                    let src_row = &pl.data[s0..s0 + pl.pw];
                    let dst_row = &mut dst[o0..o0 + pl.pw];
                    if adjust == EqAdjust::Process {
                        eq_process_c(param, dst_row, pl.pw, src_row, pl.pw, pl.pw, 1);
                    } else {
                        eq_apply_lut(param, dst_row, pl.pw, src_row, pl.pw, pl.pw, 1);
                    }
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// --------------------------------------------------------------------- hue

const HUE_VAR_NAMES: [&str; 5] = ["n", "pts", "r", "t", "tb"];
const SAT_MIN_VAL: f32 = -10.0;
const SAT_MAX_VAL: f32 = 10.0;

/// `vf_hue.c` hue (8/10-bit YUV path).
pub struct HueFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    hue_deg_expr: Option<String>,
    hue_expr: Option<String>,
    saturation_expr: Option<String>,
    brightness_expr: Option<String>,
    hue_deg: f32,
    hue: f32,
    saturation: f32,
    brightness: f32,
    hue_sin: i32,
    hue_cos: i32,
    is_first: bool,
    hsub: i32,
    vsub: i32,
    frame_rate: f64,
    frame_count: i64,
    lut_l: [u8; 256],
    lut_u: Vec<u8>,
    lut_v: Vec<u8>,
    lut_l16: Vec<u16>,
    lut_u10: Vec<u16>,
    lut_v10: Vec<u16>,
    chroma_lut_depth: i32,
    luma_lut_depth: i32,
}

impl HueFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            hue_deg_expr: None,
            hue_expr: None,
            saturation_expr: Some("1".into()),
            brightness_expr: Some("0".into()),
            hue_deg: 0.0,
            hue: 0.0,
            saturation: 0.0,
            brightness: 0.0,
            hue_sin: 0,
            hue_cos: 0,
            is_first: true,
            hsub: 0,
            vsub: 0,
            frame_rate: f64::NAN,
            frame_count: 0,
            lut_l: [0; 256],
            lut_u: Vec::new(),
            lut_v: Vec::new(),
            lut_l16: Vec::new(),
            lut_u10: Vec::new(),
            lut_v10: Vec::new(),
            chroma_lut_depth: -1,
            luma_lut_depth: -1,
        };
        let positional = ["h", "s", "H", "b"];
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
                "h" => s.hue_deg_expr = Some(val),
                "H" => s.hue_expr = Some(val),
                "s" => s.saturation_expr = Some(val),
                "b" => s.brightness_expr = Some(val),
                _ => return Err(EINVAL),
            }
        }
        if s.hue_expr.is_some() && s.hue_deg_expr.is_some() {
            return Err(EINVAL);
        }
        // init(): compute_sin_and_cos with the zero-initialized fields.
        s.compute_sin_and_cos();
        Ok(Box::new(s))
    }

    fn compute_sin_and_cos(&mut self) {
        let sat = self.saturation as f64;
        self.hue_sin = ((self.hue as f64).sin() * 65536.0 * sat).round_ties_even() as i32;
        self.hue_cos = ((self.hue as f64).cos() * 65536.0 * sat).round_ties_even() as i32;
    }

    fn create_chrominance_lut8(&mut self) {
        let (c, s) = (self.hue_cos, self.hue_sin);
        self.lut_u = vec![0u8; 256 * 256];
        self.lut_v = vec![0u8; 256 * 256];
        for i in 0..256i32 {
            for j in 0..256i32 {
                let u = i - 128;
                let v = j - 128;
                let new_u = c
                    .wrapping_mul(u)
                    .wrapping_sub(s.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(128 << 16)
                    >> 16;
                let new_v = s
                    .wrapping_mul(u)
                    .wrapping_add(c.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(128 << 16)
                    >> 16;
                self.lut_u[(i * 256 + j) as usize] = clip_u8(new_u);
                self.lut_v[(i * 256 + j) as usize] = clip_u8(new_v);
            }
        }
        self.chroma_lut_depth = 8;
    }

    fn create_chrominance_lut10(&mut self) {
        let (c, s) = (self.hue_cos, self.hue_sin);
        self.lut_u10 = vec![0u16; 1024 * 1024];
        self.lut_v10 = vec![0u16; 1024 * 1024];
        for i in 0..1024i32 {
            for j in 0..1024i32 {
                let u = i - 512;
                let v = j - 512;
                let new_u = c
                    .wrapping_mul(u)
                    .wrapping_sub(s.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(512 << 16)
                    >> 16;
                let new_v = s
                    .wrapping_mul(u)
                    .wrapping_add(c.wrapping_mul(v))
                    .wrapping_add(1 << 15)
                    .wrapping_add(512 << 16)
                    >> 16;
                self.lut_u10[(i * 1024 + j) as usize] = clip_uintp2(new_u, 10) as u16;
                self.lut_v10[(i * 1024 + j) as usize] = clip_uintp2(new_v, 10) as u16;
            }
        }
        self.chroma_lut_depth = 10;
    }

    fn create_luma_lut8(&mut self) {
        let b = self.brightness;
        for i in 0..256 {
            self.lut_l[i] = clip_u8((i as f32 + b * 25.5) as i32);
        }
        self.luma_lut_depth = 8;
    }

    fn create_luma_lut10(&mut self) {
        let b = self.brightness;
        self.lut_l16 = (0..65536usize)
            .map(|i| clip_uintp2((i as f32 + b * 102.4) as i32, 10) as u16)
            .collect();
        self.luma_lut_depth = 10;
    }

    fn format_ok(d: &PixDesc) -> bool {
        d.nb_components >= 3
            && d.nb_components <= 4
            && !be_format(d)
            && d.flags & AV_PIX_FMT_FLAG_RGB == 0
            && d.flags & AV_PIX_FMT_FLAG_PLANAR != 0
            && (d.comp[0].depth == 8 || d.comp[0].depth == 10)
    }
}

impl FilterInstance for HueFilter {
    fn name(&self) -> &str {
        "hue"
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
            self.hsub = d.log2_chroma_w;
            self.vsub = d.log2_chroma_h;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        let bps = if d.comp[0].depth > 8 { 2usize } else { 1 };
        let tb = link.time_base;
        let n = self.frame_count as f64;
        let t = if f.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            f.pts as f64 * tb.num as f64 / tb.den as f64
        };
        let pts = if f.pts == AV_NOPTS_VALUE { f64::NAN } else { f.pts as f64 };
        let tb_v = tb.num as f64 / tb.den as f64;
        let r = self.frame_rate;
        let vars = [n, pts, r, t, tb_v];

        let old_sin = self.hue_sin;
        let old_cos = self.hue_cos;
        let old_brightness = self.brightness;

        if let Some(e) = self.saturation_expr.clone() {
            let v = eval_expr(&e, &HUE_VAR_NAMES, &vars)? as f32;
            self.saturation = v;
            if !(SAT_MIN_VAL..=SAT_MAX_VAL).contains(&self.saturation) {
                self.saturation = (self.saturation as i32).clamp(-10, 10) as f32;
            }
        }
        if let Some(e) = self.brightness_expr.clone() {
            let v = eval_expr(&e, &HUE_VAR_NAMES, &vars)? as f32;
            self.brightness = v;
            if !(-10.0..=10.0).contains(&self.brightness) {
                self.brightness = self.brightness.clamp(-10.0, 10.0);
            }
        }
        if let Some(e) = self.hue_deg_expr.clone() {
            self.hue_deg = eval_expr(&e, &HUE_VAR_NAMES, &vars)? as f32;
            self.hue = ((self.hue_deg as f64) * std::f64::consts::PI / 180.0) as f32;
        } else if let Some(e) = self.hue_expr.clone() {
            self.hue = eval_expr(&e, &HUE_VAR_NAMES, &vars)? as f32;
            self.hue_deg = ((self.hue as f64) * 180.0 / std::f64::consts::PI) as f32;
        }
        self.compute_sin_and_cos();

        let depth = d.comp[0].depth;
        let chroma_stale = self.is_first
            || old_sin != self.hue_sin
            || old_cos != self.hue_cos
            || self.chroma_lut_depth != depth;
        if chroma_stale {
            if depth > 8 {
                self.create_chrominance_lut10();
            } else {
                self.create_chrominance_lut8();
            }
        }
        let luma_stale = (self.is_first || old_brightness != self.brightness)
            && self.brightness != 0.0
            || (self.brightness != 0.0 && self.luma_lut_depth != depth);
        if luma_stale {
            if depth > 8 {
                self.create_luma_lut10();
            } else {
                self.create_luma_lut8();
            }
        }

        let nplanes = plane_count(d);
        let mut out_planes: Vec<Vec<u8>> = Vec::with_capacity(nplanes);
        let mut out_ls = Vec::with_capacity(nplanes);
        for p in 0..nplanes {
            let pl = get_plane(&f, p, d)?;
            let row = checked_mul(pl.pw, pl.bps)?;
            let mut dst = vec![0u8; checked_mul(row, pl.ph)?];
            if p == 0 {
                // luma is only touched when brightness != 0
                if self.brightness != 0.0 {
                    for y in 0..pl.ph {
                        let s0 = y * pl.linesize;
                        let o0 = y * row;
                        for x in 0..pl.pw {
                            if bps == 1 {
                                dst[o0 + x] = self.lut_l[pl.data[s0 + x] as usize];
                            } else {
                                let v = u16::from_le_bytes([pl.data[s0 + 2 * x], pl.data[s0 + 2 * x + 1]])
                                    as usize;
                                let nv = self.lut_l16[v];
                                dst[o0 + 2 * x..o0 + 2 * x + 2]
                                    .copy_from_slice(&nv.to_le_bytes());
                            }
                        }
                    }
                } else {
                    for y in 0..pl.ph {
                        let s = y * pl.linesize;
                        let o = y * row;
                        dst[o..o + row].copy_from_slice(&pl.data[s..s + row]);
                    }
                }
            } else if p >= 3 {
                // alpha plane: copied untouched
                for y in 0..pl.ph {
                    let s = y * pl.linesize;
                    let o = y * row;
                    dst[o..o + row].copy_from_slice(&pl.data[s..s + row]);
                }
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        // U/V planes are processed together through the 2D LUT.
        if nplanes >= 3 {
            let up = get_plane(&f, 1, d)?;
            let vp = get_plane(&f, 2, d)?;
            let uls = out_ls[1] as usize;
            let vls = out_ls[2] as usize;
            for y in 0..up.ph {
                let us0 = y * up.linesize;
                let vs0 = y * vp.linesize;
                let uo = y * uls;
                let vo = y * vls;
                for x in 0..up.pw {
                    if bps == 1 {
                        let u = up.data[us0 + x] as usize;
                        let v = vp.data[vs0 + x] as usize;
                        out_planes[1][uo + x] = self.lut_u[u * 256 + v];
                        out_planes[2][vo + x] = self.lut_v[u * 256 + v];
                    } else {
                        let u = u16::from_le_bytes([up.data[us0 + 2 * x], up.data[us0 + 2 * x + 1]]);
                        let v = u16::from_le_bytes([vp.data[vs0 + 2 * x], vp.data[vs0 + 2 * x + 1]]);
                        let u = clip_uintp2(u as i32, 10) as usize;
                        let v = clip_uintp2(v as i32, 10) as usize;
                        let nu = self.lut_u10[u * 1024 + v];
                        let nv = self.lut_v10[u * 1024 + v];
                        out_planes[1][uo + 2 * x..uo + 2 * x + 2]
                            .copy_from_slice(&nu.to_le_bytes());
                        out_planes[2][vo + 2 * x..vo + 2 * x + 2]
                            .copy_from_slice(&nv.to_le_bytes());
                    }
                }
            }
        }
        self.is_first = false;
        self.frame_count += 1;
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// ----------------------------------------------------------------- hqdn3d

const LUMA_SPATIAL: usize = 0;
const CHROMA_SPATIAL: usize = 1;
const LUMA_TMP: usize = 2;
const CHROMA_TMP: usize = 3;

fn hq_lut_bits(depth: i32) -> i32 {
    if depth == 16 { 8 } else { 4 }
}

fn hq_load(src: &[u8], x: usize, depth: i32) -> u32 {
    if depth == 8 {
        ((src[x] as u32) << 8) + 127
    } else {
        let raw = u16::from_le_bytes([src[2 * x], src[2 * x + 1]]) as u32;
        let v = raw & ((1u32 << depth) - 1);
        (v << (16 - depth)) + (((1u32 << (16 - depth)) - 1) >> 1)
    }
}

fn hq_store(dst: &mut [u8], x: usize, val: u32, depth: i32) {
    if depth == 8 {
        dst[x] = (val >> 8) as u8;
    } else {
        let v = (val >> (16 - depth)) as u16;
        dst[2 * x..2 * x + 2].copy_from_slice(&v.to_le_bytes());
    }
}

fn hq_lowpass(prev: i32, cur: i32, coef: &[i16], offset: usize, shift: i32) -> u32 {
    let d = (prev - cur) >> shift;
    let idx = offset as i64 + d as i64;
    let c = coef.get(idx as usize).copied().unwrap_or(0);
    (cur + c as i32) as u32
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
    depth: i32,
) {
    let shift = 8 - hq_lut_bits(depth);
    let off = 256usize << hq_lut_bits(depth);
    for y in 0..h {
        let srow = &src[y * sstride..];
        let drow = &mut dst[y * dstride..];
        for x in 0..w {
            let tmp = hq_lowpass(
                frame_ant[y * w + x] as i32,
                hq_load(srow, x, depth) as i32,
                temporal,
                off,
                shift,
            );
            frame_ant[y * w + x] = tmp as u16;
            hq_store(drow, x, tmp, depth);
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
    depth: i32,
) {
    let shift = 8 - hq_lut_bits(depth);
    let off = 256usize << hq_lut_bits(depth);
    if w == 0 || h == 0 {
        return;
    }
    let mut pixel_ant = hq_load(src, 0, depth);
    for x in 0..w {
        let lp = hq_lowpass(pixel_ant as i32, hq_load(src, x, depth) as i32, spatial, off, shift);
        pixel_ant = lp;
        line_ant[x] = lp as u16;
        let tmp = hq_lowpass(frame_ant[x] as i32, lp as i32, temporal, off, shift);
        frame_ant[x] = tmp as u16;
        hq_store(dst, x, tmp, depth);
    }
    for y in 1..h {
        let srow = &src[y * sstride..];
        let drow = &mut dst[y * dstride..];
        let frow = &mut frame_ant[y * w..(y + 1) * w];
        let mut pixel_ant = hq_load(srow, 0, depth);
        for x in 0..w - 1 {
            let lp = hq_lowpass(line_ant[x] as i32, pixel_ant as i32, spatial, off, shift);
            line_ant[x] = lp as u16;
            pixel_ant = hq_lowpass(
                pixel_ant as i32,
                hq_load(srow, x + 1, depth) as i32,
                spatial,
                off,
                shift,
            );
            let tmp = hq_lowpass(frow[x] as i32, lp as i32, temporal, off, shift);
            frow[x] = tmp as u16;
            hq_store(drow, x, tmp, depth);
        }
        let x = w - 1;
        let lp = hq_lowpass(line_ant[x] as i32, pixel_ant as i32, spatial, off, shift);
        line_ant[x] = lp as u16;
        let tmp = hq_lowpass(frow[x] as i32, lp as i32, temporal, off, shift);
        frow[x] = tmp as u16;
        hq_store(drow, x, tmp, depth);
    }
}

fn hq_precalc_coefs(dist25: f64, depth: i32) -> Vec<i16> {
    let lut_bits = hq_lut_bits(depth);
    let n = 512usize << lut_bits;
    let off = 256usize << lut_bits;
    let mut ct = vec![0i16; n];
    let gamma = (0.25f64).ln() / (1.0 - dist25.min(252.0) / 255.0 - 0.00001).ln();
    for i in -(off as i64)..(off as i64) {
        let f = (i as f64 * f64::from(1i32 << (9 - lut_bits))
            + f64::from((1i32 << (8 - lut_bits)) - 1))
            / 512.0;
        let simil = (1.0 - f.abs() / 255.0).max(0.0);
        let c = simil.powf(gamma) * 256.0 * f;
        ct[(off as i64 + i) as usize] = c.round_ties_even() as i16;
    }
    ct[0] = i16::from(dist25 != 0.0);
    ct
}

/// `vf_hqdn3d.c` hqdn3d (16-bit internal, YUV 8..16-bit).
pub struct Hqdn3dFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub luma_spatial: f64,
    pub chroma_spatial: f64,
    pub luma_tmp: f64,
    pub chroma_tmp: f64,
    strength: [f64; 4],
    coefs: [Vec<i16>; 4],
    line: [Vec<u16>; 3],
    frame_prev: [Option<Vec<u16>>; 3],
    depth: i32,
    hsub: i32,
    vsub: i32,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl Hqdn3dFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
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
            depth: 0,
            hsub: 0,
            vsub: 0,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = ["luma_spatial", "chroma_spatial", "luma_tmp", "chroma_tmp"];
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
            let v = parse_f64(&val)?;
            if v < 0.0 {
                return Err(EINVAL);
            }
            match key.as_str() {
                "luma_spatial" => s.luma_spatial = v,
                "chroma_spatial" => s.chroma_spatial = v,
                "luma_tmp" => s.luma_tmp = v,
                "chroma_tmp" => s.chroma_tmp = v,
                _ => return Err(EINVAL),
            }
        }
        // init(): fill zero strengths with the derived defaults.
        if s.luma_spatial == 0.0 {
            s.luma_spatial = 4.0;
        }
        if s.chroma_spatial == 0.0 {
            s.chroma_spatial = 3.0 * s.luma_spatial / 4.0;
        }
        if s.luma_tmp == 0.0 {
            s.luma_tmp = 6.0 * s.luma_spatial / 4.0;
        }
        if s.chroma_tmp == 0.0 {
            s.chroma_tmp = s.luma_tmp * s.chroma_spatial / s.luma_spatial;
        }
        s.strength = [s.luma_spatial, s.chroma_spatial, s.luma_tmp, s.chroma_tmp];
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        matches!(d.comp[0].depth, 8 | 9 | 10 | 12 | 14 | 16)
            && d.flags & AV_PIX_FMT_FLAG_RGB == 0
            && d.flags & AV_PIX_FMT_FLAG_ALPHA == 0
            && d.nb_components == 3
            && d.flags & AV_PIX_FMT_FLAG_PLANAR != 0
            && !be_format(d)
    }

    fn setup(&mut self, format: i32, w: i32, h: i32) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.format = format;
        self.width = w;
        self.height = h;
        for i in 0..4 {
            self.coefs[i] = hq_precalc_coefs(self.strength[i], self.depth);
        }
        for l in self.line.iter_mut() {
            *l = vec![0u16; w.max(0) as usize];
        }
        self.frame_prev = [None, None, None];
        self.configured = true;
        Ok(())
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
        let depth = self.depth;
        let hsub = self.hsub;
        let vsub = self.vsub;
        let mut out_planes = Vec::with_capacity(3);
        let mut out_ls = Vec::with_capacity(3);
        for p in 0..3 {
            let pl = get_plane(&f, p, d)?;
            let row = checked_mul(pl.pw, pl.bps)?;
            let mut dst = vec![0u8; checked_mul(row, pl.ph)?];
            let w = if p > 0 {
                ((f.width as usize) + (1usize << hsub) - 1) >> hsub
            } else {
                f.width as usize
            };
            let h = if p > 0 {
                ((f.height as usize) + (1usize << vsub) - 1) >> vsub
            } else {
                f.height as usize
            };
            let sstride = pl.linesize;
            let dstride = row;
            let src = pl.data;
            let spatial_idx = if p > 0 { CHROMA_SPATIAL } else { LUMA_SPATIAL };
            let temporal_idx = if p > 0 { CHROMA_TMP } else { LUMA_TMP };

            if self.frame_prev[p].is_none() {
                let mut fa = vec![0u16; w * h];
                for y in 0..h {
                    for x in 0..w {
                        fa[y * w + x] = hq_load(&src[y * sstride..], x, depth) as u16;
                    }
                }
                self.frame_prev[p] = Some(fa);
            }
            let spatial = &self.coefs[spatial_idx];
            let temporal = &self.coefs[temporal_idx];
            let line_ant = &mut self.line[p];
            let frame_ant = self.frame_prev[p].as_mut().unwrap();
            if spatial[0] != 0 {
                hq_denoise_spatial(
                    src,
                    sstride,
                    &mut dst,
                    dstride,
                    line_ant,
                    frame_ant,
                    w,
                    h,
                    spatial,
                    temporal,
                    depth,
                );
            } else {
                hq_denoise_temporal(
                    src,
                    sstride,
                    &mut dst,
                    dstride,
                    frame_ant,
                    w,
                    h,
                    temporal,
                    depth,
                );
            }
            out_ls.push(i32::try_from(row).map_err(|_| AVERROR_INVALIDDATA)?);
            out_planes.push(dst);
        }
        Ok(make_video_output(&f, f.width, f.height, out_planes, &out_ls))
    }
}

// ------------------------------------------------------------------ atempo

#[derive(Clone, Copy, PartialEq, Eq)]
enum AtState {
    LoadFragment,
    AdjustPosition,
    ReloadFragment,
    OutputOverlapAdd,
    FlushOutput,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleType {
    U8,
    S16,
    S32,
    Flt,
    Dbl,
}

impl SampleType {
    fn from_fmt(fmt: i32) -> Option<Self> {
        match fmt {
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

    fn scalar_max(self) -> f32 {
        match self {
            Self::U8 => 127.0,
            Self::S16 => 32767.0,
            Self::S32 => 2147483647.0,
            Self::Flt | Self::Dbl => 1.0,
        }
    }

    fn read_f32(self, b: &[u8], off: usize) -> f32 {
        match self {
            Self::U8 => b[off] as f32,
            Self::S16 => i16::from_le_bytes([b[off], b[off + 1]]) as f32,
            Self::S32 => {
                i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]) as f32
            }
            Self::Flt => f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]),
            Self::Dbl => f64::from_le_bytes([
                b[off],
                b[off + 1],
                b[off + 2],
                b[off + 3],
                b[off + 4],
                b[off + 5],
                b[off + 6],
                b[off + 7],
            ]) as f32,
        }
    }

    fn append_f32(self, out: &mut Vec<u8>, v: f32) {
        match self {
            Self::U8 => out.push(v as u8),
            Self::S16 => out.extend_from_slice(&(v as i16).to_le_bytes()),
            Self::S32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
            Self::Flt => out.extend_from_slice(&v.to_le_bytes()),
            Self::Dbl => out.extend_from_slice(&(v as f64).to_le_bytes()),
        }
    }
}

struct Frag {
    position: [i64; 2],
    data: Vec<u8>,
    nsamples: usize,
    xdat_in: Vec<f32>,
    xdat: Vec<f32>,
}

impl Frag {
    fn new(window: usize, stride: usize) -> Self {
        Self {
            position: [0; 2],
            data: vec![0u8; window * stride],
            nsamples: 0,
            xdat_in: vec![0f32; 2 * (window + 1)],
            xdat: vec![0f32; 2 * (window + 1)],
        }
    }
}

struct FftTables {
    n: usize,
    rev: Vec<usize>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl FftTables {
    fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let mut rev = vec![0usize; n];
        for (i, r) in rev.iter_mut().enumerate() {
            *r = if bits == 0 { 0 } else { i.reverse_bits() >> (usize::BITS - bits) };
        }
        let mut cos = vec![0f32; n / 2];
        let mut sin = vec![0f32; n / 2];
        for k in 0..n / 2 {
            let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            cos[k] = a.cos() as f32;
            sin[k] = a.sin() as f32;
        }
        Self { n, rev, cos, sin }
    }

    fn fft(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let (wr, wi0) = (self.cos[k * step], self.sin[k * step]);
                    let wi = if inverse { wi0 } else { -wi0 };
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len <<= 1;
        }
        if inverse {
            let s = 1.0 / n as f32;
            for v in re.iter_mut() {
                *v *= s;
            }
            for v in im.iter_mut() {
                *v *= s;
            }
        }
    }

    /// Real input (n samples) -> n/2+1 complex bins, interleaved.
    fn forward(&self, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        let mut re = vec![0f32; n];
        let mut im = vec![0f32; n];
        re.copy_from_slice(&input[..n]);
        self.fft(&mut re, &mut im, false);
        for k in 0..=n / 2 {
            output[2 * k] = re[k];
            output[2 * k + 1] = im[k];
        }
    }

    /// n/2+1 complex bins -> n real samples.
    fn inverse(&self, input: &[f32], output: &mut [f32]) {
        let n = self.n;
        let mut re = vec![0f32; n];
        let mut im = vec![0f32; n];
        for k in 0..=n / 2 {
            let r = input[2 * k];
            let i = input[2 * k + 1];
            re[k] = r;
            im[k] = i;
            if k > 0 && k < n / 2 {
                re[n - k] = r;
                im[n - k] = -i;
            }
        }
        self.fft(&mut re, &mut im, true);
        output[..n].copy_from_slice(&re);
    }
}

/// `af_atempo.c` atempo (WSOLA; packed u8/s16/s32/flt/dbl).
pub struct ATempoFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub tempo: f64,
    window: usize,
    ring: usize,
    channels: usize,
    stride: usize,
    format: i32,
    sample_rate: i32,
    buffer: Vec<u8>,
    size: i64,
    head: i64,
    tail: i64,
    position: [i64; 2],
    start_pts: i64,
    hann: Vec<f32>,
    origin: [i64; 2],
    frag: [Frag; 2],
    nfrag: u64,
    state: AtState,
    fft: FftTables,
}

impl ATempoFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut tempo = 1.0f64;
        let positional = ["tempo"];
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
                "tempo" => tempo = parse_f64(&val)?,
                _ => return Err(EINVAL),
            }
        }
        if !(0.5..=100.0).contains(&tempo) {
            return Err(EINVAL);
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            tempo,
            window: 0,
            ring: 0,
            channels: 0,
            stride: 0,
            format: -1,
            sample_rate: 0,
            buffer: Vec::new(),
            size: 0,
            head: 0,
            tail: 0,
            position: [0; 2],
            start_pts: AV_NOPTS_VALUE,
            hann: Vec::new(),
            origin: [0; 2],
            frag: [
                Frag {
                    position: [0; 2],
                    data: Vec::new(),
                    nsamples: 0,
                    xdat_in: Vec::new(),
                    xdat: Vec::new(),
                },
                Frag {
                    position: [0; 2],
                    data: Vec::new(),
                    nsamples: 0,
                    xdat_in: Vec::new(),
                    xdat: Vec::new(),
                },
            ],
            nfrag: 0,
            state: AtState::LoadFragment,
            fft: FftTables::new(2),
        }))
    }

    fn clear(&mut self) {
        self.size = 0;
        self.head = 0;
        self.tail = 0;
        self.nfrag = 0;
        self.state = AtState::LoadFragment;
        self.start_pts = AV_NOPTS_VALUE;
        self.position = [0; 2];
        self.origin = [0; 2];
        for k in 0..2 {
            self.frag[k].position = [0; 2];
            self.frag[k].nsamples = 0;
        }
        self.frag[0].position[0] = -(self.window as i64 / 2);
        self.frag[0].position[1] = -(self.window as i64 / 2);
    }

    fn reset(&mut self, format: i32, sample_rate: i32, channels: usize) -> Result<(), i32> {
        let st = SampleType::from_fmt(format).ok_or(EINVAL)?;
        if channels == 0 || channels > 64 || sample_rate <= 0 {
            return Err(EINVAL);
        }
        self.format = format;
        self.channels = channels;
        self.stride = st.bps() * channels;
        self.sample_rate = sample_rate;

        let mut window = (sample_rate / 24) as usize;
        if window == 0 {
            return Err(EINVAL);
        }
        let mut nlevels = 31 - (window as u32).leading_zeros();
        let pot = 1usize << nlevels;
        if pot < window {
            window = pot * 2;
            nlevels += 1;
        }
        self.window = window;
        self.fft = FftTables::new(1usize << (nlevels + 1));

        self.frag = [
            Frag::new(window, self.stride),
            Frag::new(window, self.stride),
        ];
        self.ring = window * 3;
        self.buffer = vec![0u8; self.ring * self.stride];
        self.hann = Vec::with_capacity(window);
        for i in 0..window {
            let t = i as f64 / (window - 1) as f64;
            let h = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * t).cos());
            self.hann.push(h as f32);
        }
        // Reset positions/state last: yae_clear seeds the negative start
        // positions of the first fragment.
        self.clear();
        Ok(())
    }

    fn load_data(
        &mut self,
        src: &mut usize,
        src_end: usize,
        src_buf: &[u8],
        stop_here: i64,
    ) -> i32 {
        let read_size = stop_here - self.position[0];
        if stop_here <= self.position[0] {
            return 0;
        }
        while self.position[0] < stop_here && *src < src_end {
            let src_samples = ((src_end - *src) / self.stride) as i64;
            let mut nsamples = read_size.min(src_samples);
            nsamples = nsamples.min(self.ring as i64);
            let na = nsamples.min(self.ring as i64 - self.tail);
            let nb = (nsamples - na).min(self.ring as i64);
            if na > 0 {
                let a = self.tail as usize * self.stride;
                let n = na as usize * self.stride;
                self.buffer[a..a + n].copy_from_slice(&src_buf[*src..*src + n]);
                *src += n;
                self.position[0] += na;
                self.size = (self.size + na).min(self.ring as i64);
                self.tail = (self.tail + na) % self.ring as i64;
                self.head = if self.size < self.ring as i64 {
                    self.tail - self.size
                } else {
                    self.tail
                };
            }
            if nb > 0 {
                let n = nb as usize * self.stride;
                self.buffer[..n].copy_from_slice(&src_buf[*src..*src + n]);
                *src += n;
                self.position[0] += nb;
                self.size = (self.size + nb).min(self.ring as i64);
                self.tail = (self.tail + nb) % self.ring as i64;
                self.head = if self.size < self.ring as i64 {
                    self.tail - self.size
                } else {
                    self.tail
                };
            }
        }
        if self.position[0] == stop_here { 0 } else { EAGAIN }
    }

    fn load_frag(&mut self, src: Option<(&mut usize, usize, &[u8])>) -> i32 {
        let cur = self.nfrag as usize % 2;
        let stop_here = self.frag[cur].position[0] + self.window as i64;
        if let Some((s, end, buf)) = src {
            if self.load_data(s, end, buf, stop_here) != 0 {
                return EAGAIN;
            }
        }
        let missing = if stop_here > self.position[0] {
            stop_here - self.position[0]
        } else {
            0
        };
        let nsamples = if missing < self.window as i64 {
            (self.window as i64 - missing) as usize
        } else {
            0
        };
        self.frag[cur].nsamples = nsamples;
        let start = self.position[0] - self.size;
        let zeros = if self.frag[cur].position[0] < start {
            (start - self.frag[cur].position[0]).min(nsamples as i64)
        } else {
            0
        };
        if zeros == nsamples as i64 {
            return 0;
        }
        let stride = self.stride;
        let frag = &mut self.frag[cur];
        let mut dst = 0usize;
        if frag.position[0] < start {
            let n = zeros as usize * stride;
            frag.data[..n].fill(0);
            dst += n;
        }
        let na = if self.head < self.tail {
            self.tail - self.head
        } else {
            self.ring as i64 - self.head
        };
        let _nb = if self.head < self.tail { 0 } else { self.tail };
        let i0 = frag.position[0] + zeros - start;
        let i1 = if i0 < na { 0 } else { i0 - na };
        let n0 = if i0 < na {
            (na - i0).min(nsamples as i64 - zeros)
        } else {
            0
        };
        let n1 = nsamples as i64 - zeros - n0;
        if n0 > 0 {
            let off = (self.head + i0) as usize * stride;
            let n = n0 as usize * stride;
            frag.data[dst..dst + n].copy_from_slice(&self.buffer[off..off + n]);
            dst += n;
        }
        if n1 > 0 {
            let off = i1 as usize * stride;
            let n = n1 as usize * stride;
            frag.data[dst..dst + n].copy_from_slice(&self.buffer[off..off + n]);
        }
        0
    }

    fn downmix(format: i32, channels: usize, frag: &mut Frag) {
        let st = match SampleType::from_fmt(format) {
            Some(s) => s,
            None => return,
        };
        frag.xdat_in.fill(0.0);
        let ss = st.bps();
        let mut src = 0usize;
        let src_end = frag.nsamples * channels * ss;
        let mut xi = 0usize;
        if channels == 1 {
            while src < src_end {
                frag.xdat_in[xi] = st.read_f32(&frag.data, src);
                src += ss;
                xi += 1;
            }
        } else {
            let smax = st.scalar_max();
            while src < src_end {
                let mut mx = st.read_f32(&frag.data, src);
                src += ss;
                let mut s = smax.min(mx.abs());
                for _ in 1..channels {
                    let ti = st.read_f32(&frag.data, src);
                    src += ss;
                    let si = smax.min(ti.abs());
                    if s < si {
                        s = si;
                        mx = ti;
                    }
                }
                frag.xdat_in[xi] = mx;
                xi += 1;
            }
        }
    }

    fn frag_forward(&mut self) {
        let cur = self.nfrag as usize % 2;
        let input = self.frag[cur].xdat_in.clone();
        self.fft.forward(&input, &mut self.frag[cur].xdat);
    }

    fn advance(&mut self) {
        let fragment_step = self.tempo * (self.window / 2) as f64;
        self.nfrag += 1;
        let prev = (self.nfrag as usize + 1) % 2;
        let cur = self.nfrag as usize % 2;
        let p0 = self.frag[prev].position[0];
        let p1 = self.frag[prev].position[1];
        self.frag[cur].position[0] = p0 + fragment_step as i64;
        self.frag[cur].position[1] = p1 + (self.window / 2) as i64;
        self.frag[cur].nsamples = 0;
    }

    fn align(&self, frag_i: usize, prev_i: usize, delta_max: i32, drift: i32) -> i32 {
        let window = self.window;
        let xa = &self.frag[prev_i].xdat;
        let xb = &self.frag[frag_i].xdat;
        let mut xcorr_in = vec![0f32; 2 * (window + 1)];
        for k in 0..=window {
            let (ar, ai) = (xa[2 * k], xa[2 * k + 1]);
            let (br, bi) = (xb[2 * k], xb[2 * k + 1]);
            xcorr_in[2 * k] = ar * br + ai * bi;
            xcorr_in[2 * k + 1] = ai * br - ar * bi;
        }
        let mut correlation = vec![0f32; 2 * window];
        self.fft.inverse(&xcorr_in, &mut correlation);

        let mut best_offset = -drift;
        let mut best_metric = -f32::MAX;
        let mut i0 = (window as i32 / 2 - delta_max - drift).max(0);
        i0 = i0.min(window as i32);
        let mut i1 = (window as i32 / 2 + delta_max - drift).min(window as i32 - window as i32 / 16);
        i1 = i1.max(0);
        for i in i0..i1 {
            let mut metric = correlation[i as usize];
            let drifti = (drift + i) as f32;
            metric = metric * drifti;
            metric = metric * (i - i0) as f32;
            metric = metric * (i1 - i) as f32;
            if metric > best_metric {
                best_metric = metric;
                best_offset = i - window as i32 / 2;
            }
        }
        best_offset
    }

    fn adjust_position(&mut self) -> i32 {
        let prev_i = (self.nfrag as usize + 1) % 2;
        let frag_i = self.nfrag as usize % 2;
        let prev_output_position = (self.frag[prev_i].position[1] - self.origin[1]
            + self.window as i64 / 2) as f64
            * self.tempo;
        let ideal_output_position = (self.frag[prev_i].position[0] - self.origin[0]
            + self.window as i64 / 2) as f64;
        let drift = (prev_output_position - ideal_output_position) as i32;
        let delta_max = self.window as i32 / 2;
        let correction = self.align(frag_i, prev_i, delta_max, drift);
        if correction != 0 {
            self.frag[frag_i].position[0] -= correction as i64;
            self.frag[frag_i].nsamples = 0;
        }
        correction
    }

    fn overlap_add(&mut self, dst: &mut Vec<u8>) -> i32 {
        let prev_i = (self.nfrag as usize + 1) % 2;
        let frag_i = self.nfrag as usize % 2;
        let start_here = self.position[1].max(self.frag[frag_i].position[1]);
        let stop_here = (self.frag[prev_i].position[1] + self.frag[prev_i].nsamples as i64).min(
            self.frag[frag_i].position[1] + self.frag[frag_i].nsamples as i64,
        );
        let overlap = stop_here - start_here;
        let ia = start_here - self.frag[prev_i].position[1];
        let ib = start_here - self.frag[frag_i].position[1];
        if ia < 0 || ib < 0 {
            return EAGAIN;
        }
        let mut wa = ia as usize;
        let mut wb = ib as usize;
        let mut a_off = wa * self.stride;
        let mut b_off = wb * self.stride;
        let frag_pos0 = self.frag[frag_i].position[0];
        let st = match SampleType::from_fmt(self.format) {
            Some(s) => s,
            None => return EAGAIN,
        };
        let ss = st.bps();
        let mut i: i64 = 0;
        while i < overlap {
            if wa >= self.hann.len() || wb >= self.hann.len() {
                break;
            }
            let w0 = self.hann[wa];
            let w1 = self.hann[wb];
            for _ in 0..self.channels {
                if frag_pos0 + i < 0 {
                    dst.extend_from_slice(&self.frag[prev_i].data[a_off..a_off + ss]);
                } else {
                    let t0 = st.read_f32(&self.frag[prev_i].data, a_off);
                    let t1 = st.read_f32(&self.frag[frag_i].data, b_off);
                    st.append_f32(dst, t0 * w0 + t1 * w1);
                }
                a_off += ss;
                b_off += ss;
            }
            self.position[1] += 1;
            wa += 1;
            wb += 1;
            i += 1;
        }
        if self.position[1] == stop_here { 0 } else { EAGAIN }
    }

    fn apply(&mut self, src: &mut usize, src_end: usize, src_buf: &[u8], dst: &mut Vec<u8>) {
        loop {
            if self.state == AtState::LoadFragment {
                if self.load_frag(Some((src, src_end, src_buf))) != 0 {
                    break;
                }
                let cur = self.nfrag as usize % 2;
                Self::downmix(self.format, self.channels, &mut self.frag[cur]);
                self.frag_forward();
                if self.nfrag == 0 {
                    self.advance();
                    continue;
                }
                self.state = AtState::AdjustPosition;
            }
            if self.state == AtState::AdjustPosition {
                if self.adjust_position() != 0 {
                    self.state = AtState::ReloadFragment;
                } else {
                    self.state = AtState::OutputOverlapAdd;
                }
            }
            if self.state == AtState::ReloadFragment {
                if self.load_frag(Some((src, src_end, src_buf))) != 0 {
                    break;
                }
                let cur = self.nfrag as usize % 2;
                Self::downmix(self.format, self.channels, &mut self.frag[cur]);
                self.frag_forward();
                self.state = AtState::OutputOverlapAdd;
            }
            if self.state == AtState::OutputOverlapAdd {
                if self.overlap_add(dst) != 0 {
                    break;
                }
                self.advance();
                self.state = AtState::LoadFragment;
            }
        }
    }

    fn flush(&mut self, dst: &mut Vec<u8>) -> i32 {
        self.state = AtState::FlushOutput;
        let cur = self.nfrag as usize % 2;
        if self.nfrag == 0 {
            return 0;
        }
        if self.position[0] == self.frag[cur].position[0] + self.frag[cur].nsamples as i64
            && self.position[1] == self.frag[cur].position[1] + self.frag[cur].nsamples as i64
        {
            return 0;
        }
        if self.frag[cur].position[0] + (self.frag[cur].nsamples as i64) < self.position[0] {
            self.load_frag(None);
            if self.nfrag != 0 {
                Self::downmix(self.format, self.channels, &mut self.frag[cur]);
                self.frag_forward();
                if self.adjust_position() != 0 {
                    self.load_frag(None);
                }
            }
        }
        let overlap_end = self.frag[cur].position[1]
            + (self.window / 2).min(self.frag[cur].nsamples) as i64;
        while self.position[1] < overlap_end {
            if self.overlap_add(dst) != 0 {
                return EAGAIN;
            }
        }
        if self.frag[cur].position[0] + (self.frag[cur].nsamples as i64) < self.position[0] {
            self.advance();
            return EAGAIN;
        }
        let start_here = self.position[1].max(overlap_end);
        let stop_here = self.frag[cur].position[1] + self.frag[cur].nsamples as i64;
        let offset = start_here - self.frag[cur].position[1];
        if offset < 0 || stop_here < start_here {
            return EAGAIN;
        }
        let n = (stop_here - start_here) as usize;
        let so = offset as usize * self.stride;
        dst.extend_from_slice(&self.frag[cur].data[so..so + n * self.stride]);
        self.position[1] += n as i64;
        if self.position[1] == stop_here { 0 } else { EAGAIN }
    }

    fn make_out(&self, src: &AVFrame, dst: Vec<u8>, channels: usize) -> AVFrame {
        let bps = if self.stride > 0 && channels > 0 {
            self.stride / channels
        } else {
            0
        };
        let ns = if self.stride > 0 { dst.len() / self.stride } else { 0 };
        let mut out = src.clone();
        for slot in out.buf.iter_mut() {
            *slot = None;
        }
        out.linesize = [0; 8];
        out.width = 0;
        out.height = 0;
        out.nb_samples = ns as i32;
        if av_sample_fmt_is_planar(src.format) && channels > 0 && bps > 0 {
            // de-interleave the packed WSOLA output back to planar planes
            for ch in 0..channels {
                let mut plane = vec![0u8; ns * bps];
                for i in 0..ns {
                    let si = (i * channels + ch) * bps;
                    plane[i * bps..i * bps + bps].copy_from_slice(&dst[si..si + bps]);
                }
                out.linesize[ch] = plane.len() as i32;
                out.buf[ch] = Some(AVBuffer::from_bytes(&plane));
            }
        } else {
            out.linesize[0] = dst.len() as i32;
            out.buf[0] = Some(AVBuffer::from_bytes(&dst));
        }
        out
    }
}

/// Interleave a (possibly planar) audio frame into packed samples.
fn frame_to_packed(
    f: &AVFrame,
    n: usize,
    channels: usize,
    packed_fmt: i32,
) -> Result<Vec<u8>, i32> {
    let bps = av_get_bytes_per_sample(packed_fmt) as usize;
    if bps == 0 || channels == 0 {
        return Err(EINVAL);
    }
    let need = n * channels * bps;
    if !av_sample_fmt_is_planar(f.format) {
        let src = f.plane(0);
        if src.len() < need {
            return Err(AVERROR_INVALIDDATA);
        }
        return Ok(src[..need].to_vec());
    }
    let per = n * bps;
    let mut out = vec![0u8; need];
    for ch in 0..channels {
        if f.buf[ch].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let data = f.plane(ch);
        if data.len() < per {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..n {
            let di = (i * channels + ch) * bps;
            out[di..di + bps].copy_from_slice(&data[i * bps..i * bps + bps]);
        }
    }
    Ok(out)
}

impl FilterInstance for ATempoFilter {
    fn name(&self) -> &str {
        "atempo"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.sample_rate > 0 && in_link.channels > 0 {
            let packed = av_get_packed_sample_fmt(in_link.format);
            self.reset(packed, in_link.sample_rate, in_link.channels as usize)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let channels = if f.channels > 0 {
            f.channels as usize
        } else if link.channels > 0 {
            link.channels as usize
        } else {
            self.channels
        };
        if f.nb_samples <= 0 {
            // End-of-stream drain (upstream request_frame): flush the tail.
            let mut dst = Vec::new();
            let mut err = EAGAIN;
            let mut guard = 0usize;
            while err == EAGAIN {
                err = self.flush(&mut dst);
                guard += 1;
                if guard > 100_000 {
                    break;
                }
            }
            return Ok(self.make_out(&f, dst, channels));
        }
        let packed = av_get_packed_sample_fmt(f.format);
        if SampleType::from_fmt(packed).is_none() || channels == 0 {
            return Err(EINVAL);
        }
        let rate = if f.sample_rate > 0 {
            f.sample_rate
        } else {
            link.sample_rate
        };
        if rate <= 0 {
            return Err(EINVAL);
        }
        if self.format != packed || self.channels != channels || self.sample_rate != rate {
            self.reset(packed, rate, channels)?;
        }
        let n_in = f.nb_samples as usize;
        let src_buf = frame_to_packed(&f, n_in, channels, packed)?;
        let src_end = n_in * self.stride;
        let mut src = 0usize;
        let mut dst = Vec::new();
        while src < src_end {
            self.apply(&mut src, src_end, &src_buf[..src_end], &mut dst);
        }
        Ok(self.make_out(&f, dst, channels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_basic() {
        let names = ["n", "t"];
        let vals = [2.0, 0.5];
        assert_eq!(eval_expr("1 + 2*3", &names, &vals).unwrap(), 7.0);
        assert_eq!(eval_expr("n*t", &names, &vals).unwrap(), 1.0);
        assert_eq!(eval_expr("max(3, n)", &names, &vals).unwrap(), 3.0);
        assert_eq!(eval_expr("clip(5, 0, 1)", &names, &vals).unwrap(), 1.0);
        assert!(eval_expr("n +", &names, &vals).is_err());
        assert!(eval_expr("bogus", &names, &vals).is_err());
    }

    #[test]
    fn hq_coefs_offset() {
        let ct = hq_precalc_coefs(4.0, 8);
        assert_eq!(ct.len(), 512 << 4);
        assert_eq!(ct[0], 1);
        assert_eq!(hq_precalc_coefs(0.0, 8)[0], 0);
        // lowpass with equal prev/cur reads the centre coefficient.
        let c = hq_precalc_coefs(4.0, 8);
        let v = hq_lowpass(12345, 12345, &c, 256 << 4, 4);
        assert_eq!(v, 12345 + c[256 << 4] as u32);
        // ... which is zero when the strength is zero.
        let c0 = hq_precalc_coefs(0.0, 8);
        assert_eq!(hq_lowpass(12345, 12345, &c0, 256 << 4, 4), 12345);
    }

    #[test]
    fn atempo_planar_interleave_roundtrip() {
        let mut f = ATempoFilter::parse("tempo=1").unwrap();
        f.reset(AV_SAMPLE_FMT_FLT, 8000, 2).unwrap();
        let l = [0.25f32, -0.5f32];
        let r = [0.75f32, 1.5f32];
        let to_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut fr = AVFrame::new();
        fr.format = AV_SAMPLE_FMT_FLTP;
        fr.channels = 2;
        fr.sample_rate = 8000;
        fr.nb_samples = 2;
        fr.buf[0] = Some(AVBuffer::from_bytes(&to_bytes(&l)));
        fr.buf[1] = Some(AVBuffer::from_bytes(&to_bytes(&r)));
        fr.linesize[0] = 8;
        fr.linesize[1] = 8;
        let packed = frame_to_packed(&fr, 2, 2, AV_SAMPLE_FMT_FLT).unwrap();
        let expect: Vec<f32> = vec![0.25, 0.75, -0.5, 1.5];
        assert_eq!(packed, to_bytes(&expect));
        let out = f.make_out(&fr, packed, 2);
        assert_eq!(out.plane(0), &to_bytes(&l)[..]);
        assert_eq!(out.plane(1), &to_bytes(&r)[..]);
    }

    #[test]
    fn atempo_window_pow2() {
        let mut f = ATempoFilter::parse("tempo=0.8").unwrap();
        f.reset(AV_SAMPLE_FMT_FLT, 44100, 1).unwrap();
        assert_eq!(f.window, 2048);
        assert_eq!(f.fft.n, 4096);
        f.reset(AV_SAMPLE_FMT_S16, 8000, 2).unwrap();
        assert_eq!(f.window, 512);
        assert_eq!(f.fft.n, 1024);
    }
}
