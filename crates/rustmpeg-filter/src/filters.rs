//! Concrete filters: null/anull, format/aformat, scale, aresample.
//! Option handling mirrors upstream AVOption names/defaults for the
//! implemented subset; argument parsing uses graphparser-style
//! `key=value:key=value` with upstream escaping for the simple forms.

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_AUDIO, MEDIA_VIDEO};
use rustmpeg_swresample::context::SwrContext;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{av_get_bytes_per_sample, av_get_packed_sample_fmt, av_get_planar_sample_fmt, AVFrame};

fn parse_kv(args: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = args.chars().peekable();
    let mut escaped = false;
    while let Some(c) = chars.next() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        if c == '\\' {
            escaped = true;
            continue;
        }
        if c == ':' {
            // push segment
            if let Some((k, v)) = cur.split_once('=') {
                out.push((k.to_string(), v.to_string()));
            } else if !cur.is_empty() {
                out.push((cur.clone(), String::new()));
            }
            cur.clear();
            continue;
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        if let Some((k, v)) = cur.split_once('=') {
            out.push((k.to_string(), v.to_string()));
        } else {
            out.push((cur, String::new()));
        }
    }
    out
}

fn opt_get<'a>(opts: &'a [(String, String)], key: &str) -> Option<&'a str> {
    opts.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

// ---------------------------------------------------------------- null / anull

pub struct NullFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
}

impl NullFilter {
    pub fn video() -> Box<Self> {
        Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
        })
    }
    pub fn audio() -> Box<Self> {
        Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
        })
    }
}

impl FilterInstance for NullFilter {
    fn name(&self) -> &str {
        if self.in_pads[0].media_type == MEDIA_VIDEO { "null" } else { "anull" }
    }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, _l: &Link, f: AVFrame) -> Result<AVFrame, i32> { Ok(f) }
}

// ---------------------------------------------------------------- format / aformat

pub struct FormatFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub formats: Vec<i32>,
}

impl FormatFilter {
    /// `format=pix_fmts=...` (video) / `aformat=sample_fmts=...` (audio).
    pub fn parse(args: &str, audio: bool) -> Result<Box<Self>, i32> {
        let opts = parse_kv(args);
        let key = if audio { "sample_fmts" } else { "pix_fmts" };
        let val_owned: String;
        let val: &str = match opt_get(&opts, key) {
            Some(v) => v,
            None => {
                // positional form: format=rgb24|yuv420p (upstream first-arg shorthand)
                val_owned = args.split(':').next().unwrap_or("").replace('=', "|");
                // handle "pix_fmts" omitted but "rgb24" present as first segment without '=':
                if args.contains('=') && !args.starts_with("pix_fmts") && !args.starts_with("sample_fmts") {
                    // e.g. "format=rgb24" already stripped to args="rgb24" by factory? factory splits on first '=' so args here is rhs.
                    &val_owned
                } else {
                    &val_owned
                }
            }
        };
        let mut formats = Vec::new();
        for tok in val.split('|') {
            let tok = tok.trim();
            if audio {
                let f = av_get_sample_fmt(tok);
                if f < 0 {
                    return Err(-22);
                }
                formats.push(f);
            } else {
                let f = rustmpeg_util::av_pix_fmt_from_name(tok).ok_or(-22)?;
                formats.push(f);
            }
        }
        let mt = if audio { MEDIA_AUDIO } else { MEDIA_VIDEO };
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", mt)],
            out_pads: vec![FilterPad::with_formats("default", mt, &formats)],
            formats,
        }))
    }
}

impl FilterInstance for FormatFilter {
    fn name(&self) -> &str {
        if self.in_pads[0].media_type == MEDIA_VIDEO { "format" } else { "aformat" }
    }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn query_formats(&self, _in_fmt: i32) -> Vec<i32> { self.formats.clone() }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if f.format == link.format {
            return Ok(f);
        }
        if link.media_type == MEDIA_VIDEO {
            rustmpeg_swscale::convert_frame(&f, link.format).map_err(|e| -22)
        } else {
            // audio format conversion via swresample single-context
            let ch = f.channels.max(1);
            let mut ctx = SwrContext::alloc_set_opts(
                (1u64 << ch) - 1,
                link.format,
                f.sample_rate.max(1),
                (1u64 << ch) - 1,
                f.format,
                f.sample_rate.max(1),
            )
            .map_err(|_| -22)?;
            let in_bps = av_get_bytes_per_sample(f.format) as usize;
            let out_bps = av_get_bytes_per_sample(link.format) as usize;
            let n = f.nb_samples.max(0) as usize;
            let mut buf = vec![0u8; n * ch as usize * out_bps];
            ctx.convert(&mut [&mut buf], f.nb_samples, &[f.plane(0)], f.nb_samples)
                .map_err(|_| -22)?;
            let mut out = AVFrame::new();
            out.format = link.format;
            out.nb_samples = f.nb_samples;
            out.channels = ch;
            out.sample_rate = f.sample_rate;
            out.pts = f.pts;
            out.time_base = f.time_base;
            out.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&buf));
            out.linesize[0] = buf.len() as i32;
            let _ = in_bps;
            Ok(out)
        }
        .map_err(|_| -22)
    }
}

// ---------------------------------------------------------------- scale

pub struct ScaleFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub w_expr: String,
    pub h_expr: String,
    pub flags: i32,
    out_w: i32,
    out_h: i32,
    out_fmt: i32,
}

impl ScaleFilter {
    /// `scale=w=h[:flags=...]` — dimension expressions support literals,
    /// `-1`/`-2` aspect scaling, and `iw`/`ih`/`in_w`/`in_h` primaries
    /// (upstream vf_scale eval subset).
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        // upstream scale args: w:h[:flags[:param]] positional or key=value
        let mut w_expr = "iw".to_string();
        let mut h_expr = "ih".to_string();
        let mut flags = rustmpeg_swscale::SWS_BICUBIC;
        if args.contains('=') {
            let opts = parse_kv(args);
            if let Some(v) = opt_get(&opts, "w") { w_expr = v.to_string(); }
            if let Some(v) = opt_get(&opts, "h") { h_expr = v.to_string(); }
            if let Some(v) = opt_get(&opts, "flags") {
                flags = parse_scale_flags(v);
            }
        } else if !args.is_empty() {
            let parts: Vec<&str> = args.split(':').collect();
            if parts.len() >= 1 && !parts[0].is_empty() { w_expr = parts[0].to_string(); }
            if parts.len() >= 2 && !parts[1].is_empty() { h_expr = parts[1].to_string(); }
            if parts.len() >= 3 && !parts[2].is_empty() { flags = parse_scale_flags(parts[2]); }
        }
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            w_expr,
            h_expr,
            flags,
            out_w: 0,
            out_h: 0,
            out_fmt: -1,
        }))
    }

    fn eval_dim(expr: &str, iw: i32, ih: i32, is_w: bool) -> i32 {
        let e = expr.trim();
        let other = if is_w { ih } else { iw };
        let this = if is_w { iw } else { ih };
        match e {
            "-1" => {
                // keep aspect: other_dim * (this/other) computed by caller ratio; here approximate via other operand identity handled in configure
                this
            }
            "-2" => this,
            "iw" | "in_w" => iw,
            "ih" | "in_h" => ih,
            _ => {
                // simple arithmetic over iw/ih/numbers with + - * / ()
                eval_simple(e, iw, ih).unwrap_or(this)
            }
        }
        .max(1).min(i32::MAX - 8)
        // note: -1/-2 aspect finishing in configure()
    }

    fn resolve_dims(&mut self, iw: i32, ih: i32) {
        let mut w = Self::eval_dim(&self.w_expr, iw, ih, true);
        let mut h = Self::eval_dim(&self.h_expr, iw, ih, false);
        if self.w_expr.trim() == "-1" || self.w_expr.trim() == "-2" {
            w = ((h as f64) * (iw as f64 / ih.max(1) as f64)).round() as i32;
            if self.w_expr.trim() == "-2" {
                w = (w / 2 * 2).max(2);
            }
        }
        if self.h_expr.trim() == "-1" || self.h_expr.trim() == "-2" {
            h = ((w as f64) * (ih as f64 / iw.max(1) as f64)).round() as i32;
            if self.h_expr.trim() == "-2" {
                h = (h / 2 * 2).max(2);
            }
        }
        self.out_w = w.max(1);
        self.out_h = h.max(1);
        let _ = other_unused(iw, ih);
    }
}

fn other_unused(a: i32, b: i32) -> i32 { a + b }

fn parse_scale_flags(s: &str) -> i32 {
    let mut f = 0i32;
    for tok in s.split('+') {
        f |= match tok.trim() {
            "bilinear" => rustmpeg_swscale::SWS_BILINEAR,
            "bicubic" => rustmpeg_swscale::SWS_BICUBIC,
            "neighbor" | "point" => rustmpeg_swscale::SWS_POINT,
            "fast_bilinear" => rustmpeg_swscale::SWS_FAST_BILINEAR,
            "area" => rustmpeg_swscale::SWS_AREA,
            "lanczos" => rustmpeg_swscale::SWS_LANCZOS,
            _ => 0,
        };
    }
    if f == 0 { rustmpeg_swscale::SWS_BICUBIC } else { f }
}

/// Tiny expression evaluator for scale dims (numbers, iw/ih, + - * / parens).
fn eval_simple(expr: &str, iw: i32, ih: i32) -> Option<i32> {
    let tokens: Vec<String> = tokenize(expr);
    let mut pos = 0usize;
    fn peek<'x>(t: &'x [String], p: &mut usize) -> Option<&'x str> { t.get(*p).map(|s| s.as_str()) }
    fn parse_expr(t: &[String], p: &mut usize, iw: i32, ih: i32) -> Option<f64> {
        let mut v = parse_term(t, p, iw, ih)?;
        loop {
            match peek(t, p) {
                Some("+") => { *p += 1; v += parse_term(t, p, iw, ih)?; }
                Some("-") => { *p += 1; v -= parse_term(t, p, iw, ih)?; }
                _ => break,
            }
        }
        Some(v)
    }
    fn parse_term(t: &[String], p: &mut usize, iw: i32, ih: i32) -> Option<f64> {
        let mut v = parse_atom(t, p, iw, ih)?;
        loop {
            match peek(t, p) {
                Some("*") => { *p += 1; v *= parse_atom(t, p, iw, ih)?; }
                Some("/") => { *p += 1; let d = parse_atom(t, p, iw, ih)?; if d == 0.0 { return None; } v /= d; }
                _ => break,
            }
        }
        Some(v)
    }
    fn parse_atom(t: &[String], p: &mut usize, iw: i32, ih: i32) -> Option<f64> {
        match peek(t, p)?.to_string().as_str() {
            "(" => { *p += 1; let v = parse_expr(t, p, iw, ih)?; if peek(t, p) == Some(")") { *p += 1; } Some(v) }
            "-" => { *p += 1; Some(-parse_atom(t, p, iw, ih)?) }
            s => {
                let name = s.to_string();
                *p += 1;
                match name.as_str() {
                    "iw" | "in_w" => Some(iw as f64),
                    "ih" | "in_h" => Some(ih as f64),
                    _ => name.parse::<f64>().ok(),
                }
            }
        }
    }
    fn tokenize(s: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        for c in s.chars() {
            if c.is_alphanumeric() || c == '.' || c == '_' {
                cur.push(c);
            } else {
                if !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
                if !c.is_whitespace() { out.push(c.to_string()); }
            }
        }
        if !cur.is_empty() { out.push(cur); }
        out
    }
    let toks = tokens;
    let v = parse_expr(&toks, &mut pos, iw, ih)?;
    Some(v.round() as i32)
}

impl FilterInstance for ScaleFilter {
    fn name(&self) -> &str { "scale" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn query_formats(&self, in_fmt: i32) -> Vec<i32> {
        vec![in_fmt]
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        self.resolve_dims(in_link.w, in_link.h);
        // out link dims are conveyed via out_link in graph (graph reads in_link.w/h of next node? chain uses same link cloned) -
        // store on self; graph's out_link w/h updated by CLI via scale_dims() accessor convention:
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if self.out_w == 0 {
            self.resolve_dims(f.width, f.height);
        }
        let ctx = rustmpeg_swscale::SwsContext {
            src_w: f.width,
            src_h: f.height,
            src_fmt: f.format,
            dst_w: self.out_w,
            dst_h: self.out_h,
            dst_fmt: f.format,
            flags: self.flags,
            param: [0.0, 0.6],
        };
        let _ = link;
        rustmpeg_swscale::sws_scale_frame(&f, &ctx).map_err(|_| -22).map(|mut out| {
            out.format = f.format;
            out
        })
    }
}

impl ScaleFilter {
    pub fn dims(&self) -> (i32, i32) { (self.out_w, self.out_h) }
}

// ---------------------------------------------------------------- aresample

pub struct AresampleFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub sample_rate: i32,
    pub out_fmt: i32,
    pub channel_layout: String,
}

impl AresampleFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let opts = parse_kv(args);
        let rate = opt_get(&opts, "sample_rate")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let out_fmt = opt_get(&opts, "sample_fmts").map(|s| av_get_sample_fmt(s.trim())).unwrap_or(-1);
        let layout = opt_get(&opts, "channel_layout").unwrap_or("").to_string();
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            out_pads: vec![FilterPad::new("default", MEDIA_AUDIO)],
            sample_rate: rate,
            out_fmt,
            channel_layout: layout,
        }))
    }
}

impl FilterInstance for AresampleFilter {
    fn name(&self) -> &str { "aresample" }
    fn inputs(&self) -> &[FilterPad] { &self.in_pads }
    fn outputs(&self) -> &[FilterPad] { &self.out_pads }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        let out_rate = if self.sample_rate > 0 { self.sample_rate } else { f.sample_rate };
        let out_fmt = if self.out_fmt >= 0 { self.out_fmt } else { f.format };
        let out_ch = f.channels.max(1);
        let mut ctx = SwrContext::alloc_set_opts(
            (1u64 << out_ch) - 1,
            out_fmt,
            out_rate,
            (1u64 << out_ch) - 1,
            f.format,
            f.sample_rate.max(1),
        )
        .map_err(|_| -22)?;
        let out_bps = av_get_bytes_per_sample(out_fmt) as usize;
        let n = f.nb_samples.max(0) as usize;
        let mut buf = vec![0u8; n * out_ch as usize * out_bps * 2 + 8192];
        let produced = ctx
            .convert(&mut [&mut buf], f.nb_samples, &[f.plane(0)], f.nb_samples)
            .map_err(|_| -22)?;
        buf.truncate((produced.max(0) as usize) * out_ch as usize * out_bps);
        let mut out = AVFrame::new();
        out.format = out_fmt;
        out.nb_samples = produced;
        out.channels = out_ch;
        out.sample_rate = out_rate;
        out.pts = f.pts;
        out.time_base = link.time_base;
        out.buf[0] = Some(rustmpeg_util::AVBuffer::from_bytes(&buf));
        out.linesize[0] = buf.len() as i32;
        let _ = av_get_packed_sample_fmt(out_fmt);
        let _ = av_get_planar_sample_fmt(out_fmt);
        Ok(out)
    }
}

/// Factory by filter name (graphparser subset).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "null" => Ok(NullFilter::video() as Box<dyn FilterInstance>),
        "anull" => Ok(NullFilter::audio() as Box<dyn FilterInstance>),
        "format" => Ok(FormatFilter::parse(args, false)? as Box<dyn FilterInstance>),
        "aformat" => Ok(FormatFilter::parse(args, true)? as Box<dyn FilterInstance>),
        "scale" => Ok(ScaleFilter::parse(args)? as Box<dyn FilterInstance>),
        "aresample" => Ok(AresampleFilter::parse(args)? as Box<dyn FilterInstance>),
        "crop" => Ok(crate::filters2::CropFilter::parse(args)? as Box<dyn FilterInstance>),
        "pad" => Ok(crate::filters2::PadFilter::parse(args)? as Box<dyn FilterInstance>),
        "hflip" => Ok(crate::filters2::HFlipFilter::parse(args)? as Box<dyn FilterInstance>),
        "vflip" => Ok(crate::filters2::VFlipFilter::parse(args)? as Box<dyn FilterInstance>),
        "transpose" => {
            Ok(crate::filters2::TransposeFilter::parse(args)? as Box<dyn FilterInstance>)
        }
        "volume" => Ok(crate::filters2::VolumeFilter::parse(args)? as Box<dyn FilterInstance>),
        "negate" => Ok(crate::filters3::NegateFilter::parse(args)? as Box<dyn FilterInstance>),
        "colorlevels" => {
            Ok(crate::filters3::ColorLevelsFilter::parse(args)? as Box<dyn FilterInstance>)
        }
        "highpass" => {
            Ok(crate::filters3::BiquadFilter::parse_highpass(args)? as Box<dyn FilterInstance>)
        }
        "lowpass" => {
            Ok(crate::filters3::BiquadFilter::parse_lowpass(args)? as Box<dyn FilterInstance>)
        }
        "afade" => Ok(crate::filters3::AFadeFilter::parse(args)? as Box<dyn FilterInstance>),
        "eq" => Ok(crate::filters4::EqFilter::parse(args)? as Box<dyn FilterInstance>),
        "hue" => Ok(crate::filters4::HueFilter::parse(args)? as Box<dyn FilterInstance>),
        "hqdn3d" => Ok(crate::filters4::Hqdn3dFilter::parse(args)? as Box<dyn FilterInstance>),
        "atempo" => Ok(crate::filters4::ATempoFilter::parse(args)? as Box<dyn FilterInstance>),
        "unsharp" => Ok(crate::filters5::UnsharpFilter::parse(args)? as Box<dyn FilterInstance>),
        "gblur" => Ok(crate::filters5::GBlurFilter::parse(args)? as Box<dyn FilterInstance>),
        "compand" => Ok(crate::filters5::CompandFilter::parse(args)? as Box<dyn FilterInstance>),
        "aecho" => Ok(crate::filters5::AechoFilter::parse(args)? as Box<dyn FilterInstance>),
        "fps" | "setsar" | "settb" | "trim" | "atrim" => Err(-22),
        _ => Err(-22),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::MEDIA_VIDEO;
    use rustmpeg_util::pixfmt::*;
    use rustmpeg_util::AVBuffer;

    fn test_frame() -> AVFrame {
        let mut f = AVFrame::new();
        f.width = 4;
        f.height = 4;
        f.format = AV_PIX_FMT_YUV420P;
        f.linesize[0] = 4;
        f.linesize[1] = 2;
        f.linesize[2] = 2;
        f.buf[0] = Some(AVBuffer::from_bytes(&vec![100u8; 16]));
        f.buf[1] = Some(AVBuffer::from_bytes(&vec![128u8; 4]));
        f.buf[2] = Some(AVBuffer::from_bytes(&vec![128u8; 4]));
        f
    }

    #[test]
    fn scale_parse_and_run() {
        let mut f = ScaleFilter::parse("w=8:h=8:flags=bilinear").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 4;
        link.h = 4;
        link.format = AV_PIX_FMT_YUV420P;
        f.configure(&link).unwrap();
        assert_eq!(f.dims(), (8, 8));
        let out = f.filter_frame(&link, test_frame()).unwrap();
        assert_eq!((out.width, out.height), (8, 8));
        assert!(out.plane(0).iter().all(|&x| x == 100));
    }

    #[test]
    fn scale_aspect() {
        let mut f = ScaleFilter::parse("w=8:h=-1").unwrap();
        let mut link = Link::new(MEDIA_VIDEO);
        link.w = 16;
        link.h = 9;
        let _ = f.configure(&link);
        assert_eq!(f.dims().0, 8);
        // h = round(8 * 9/16) = 5 (round half up? 4.5 -> 5)
        assert_eq!(f.dims().1, 5);
        let mut f2 = ScaleFilter::parse("-2:-2").unwrap();
        let mut l2 = Link::new(MEDIA_VIDEO);
        l2.w = 100;
        l2.h = 100;
        let _ = f2.configure(&l2);
        assert_eq!(f2.dims(), (100, 100));
    }

    #[test]
    fn factory_and_format_parse() {
        assert!(create_filter("null").is_ok());
        assert!(create_filter("format=pix_fmts=rgb24|yuv420p").is_ok());
        assert!(create_filter("aformat=sample_fmts=s16").is_ok());
        assert!(create_filter("scale=iw/2:ih/2").is_ok());
        assert!(create_filter("bogusfilter").is_err());
    }

    #[test]
    fn kv_parsing() {
        let kv = parse_kv("w=128:h=720:flags=lanczos");
        assert_eq!(opt_get(&kv, "h"), Some("720"));
        let kv2 = parse_kv("sample_fmts=s16\\:fltp");
        assert_eq!(kv2.len(), 1);
    }
}
