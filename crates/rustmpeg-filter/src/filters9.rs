//! Filter batch 9: rotate, perspective, curves, blend (wave-59).
//!
//! Clean-room ports of `libavfilter/vf_rotate.c`,
//! `libavfilter/vf_perspective.c`, `libavfilter/vf_curves.c` and
//! `libavfilter/vf_blend.c` (+ `blend_modes.c` / `vf_blend_init.h`) against
//! FFmpeg release/9.1.
//!
//! The filters are exposed through [`create_filter`] in this module (the
//! module itself is registered in `lib.rs`; the shared factory in
//! `filters.rs` is outside this agent's write scope).
//!
//! # Port notes / limits
//!
//! * Sample formats: 8 bits per component only (one byte per sample). The C
//!   rotate/perspective/blend templates also cover 9..16 bit and float;
//!   those paths are not ported here.
//! * `rotate`: the C matrix is the integer Taylor `int_sin` at FIXP2 input
//!   scale; positions, clipping, the `simple_rotate` fast paths and the
//!   bilinear fixed-point interpolation are literal ports. Fill colours go
//!   through the `ff_draw_color` RGB->YUV (SMPTE170M, MPEG range) conversion.
//!   Expressions support the variables of the C `var_names` table plus
//!   `rotw()`/`roth()`.
//! * `perspective`: planar formats only (like C: no packed RGB). `pv` LUT
//!   construction (`calc_persp_luts`), the linear and cubic resamplers with
//!   their clipped border sampling are literal ports (`lrint` =
//!   round-to-nearest-even).
//! * `curves`: natural cubic spline only (`interp=natural`; PCHIP is
//!   rejected), `preset`, `red`/`green`/`blue`/`master`/`all` key points and
//!   the master post-map. RGB-family formats only (upstream pix_fmts list);
//!   `psfile`/`plot` are not implemented.
//! * `blend`: two-input filter. The dual-input API is
//!   [`BlendFilter::filter_pair`]; the single-input `FilterInstance` path
//!   behaves like `tblend` (blend with the previous frame). All integer
//!   modes of `blend_modes.c` for depth 8 are ported with the C operator
//!   order (including the float ones), `c0..c3_mode`, `all_mode`,
//!   `c0..c3_opacity` and `all_opacity`. Expression options are rejected.
//! * The expression evaluator is a port of `libavutil/eval.c` for the
//!   grammar/precedence and the common functions; SI postfixes and dB in
//!   numeric literals are not implemented.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::{AVERROR_INVALIDDATA, AV_NOPTS_VALUE};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip, av_clip_uint8, av_pix_fmt_count_planes, av_pix_fmt_desc_get, AVBuffer, AVFrame,
    AVRational, PixDesc,
};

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

// -------------------------------------------------------------- expr core
//
// Port of libavutil/eval.c grammar and evaluation for the functions used by
// these filters. Whitespace is removed before parsing (eval.c does the
// same), so the parser itself never skips spaces.

#[derive(Clone, Copy)]
enum Fn1 {
    Sin,
    Cos,
    Tan,
    Atan,
    Asin,
    Acos,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Log,
    Abs,
    Squish,
    Gauss,
    IsNan,
    IsInf,
    Floor,
    Ceil,
    Trunc,
    Round,
    Sqrt,
    Not,
    Sgn,
}

#[derive(Clone, Copy)]
enum Fn2 {
    Mod,
    Max,
    Min,
    Eq,
    Gt,
    Gte,
    Lt,
    Lte,
    Pow,
    Hypot,
    Gcd,
    Atan2,
    BitAnd,
    BitOr,
}

#[derive(Clone, Copy)]
enum BinKind {
    Add,
    Mul,
    Div,
    Pow,
    Last,
}

enum ENode {
    Value(f64),
    Var(usize),
    /// Function reference from the filter (`rotw`/`roth` in rotate).
    FuncRef(usize, Box<ENode>),
    Neg(Box<ENode>),
    Bin(BinKind, Box<ENode>, Box<ENode>),
    F1(Fn1, Box<ENode>),
    F2(Fn2, Box<ENode>, Box<ENode>),
    Clip(Box<ENode>, Box<ENode>, Box<ENode>),
    Between(Box<ENode>, Box<ENode>, Box<ENode>),
    Lerp(Box<ENode>, Box<ENode>, Box<ENode>),
    If(Box<ENode>, Box<ENode>, Option<Box<ENode>>),
    IfNot(Box<ENode>, Box<ENode>, Option<Box<ENode>>),
    St(Box<ENode>, Box<ENode>),
    Ld(Box<ENode>),
}

/// Parsed expression, reusable across frames.
#[derive(Clone)]
pub struct Expr {
    node: std::rc::Rc<ENode>,
}

impl Expr {
    fn parse(s: &str, names: &[&str], nfuncs: usize) -> Result<Self, i32> {
        let cleaned: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let mut p = ExprParser {
            s: &cleaned,
            pos: 0,
            depth: 256,
            names,
            nfuncs,
        };
        let node = p.parse_expr()?;
        if p.pos != cleaned.len() {
            return Err(EINVAL);
        }
        Ok(Self {
            node: std::rc::Rc::new(node),
        })
    }

    fn eval(&self, cv: &[f64], st: &mut [f64; 10]) -> f64 {
        eval_node(&self.node, cv, st)
    }
}

fn eval_node(n: &ENode, cv: &[f64], st: &mut [f64; 10]) -> f64 {
    match n {
        ENode::Value(v) => *v,
        ENode::Var(i) => cv.get(*i).copied().unwrap_or(f64::NAN),
        ENode::FuncRef(i, x) => {
            let angle = eval_node(x, cv, st);
            let inw = cv[0];
            let inh = cv[2];
            let sinx = (angle.sin() as f32) as f64;
            let cosx = (angle.cos() as f32) as f64;
            let ffmax = |a: f64, b: f64| if a > b { a } else { b };
            match i {
                0 => {
                    ffmax(0.0, inh * sinx)
                        + ffmax(0.0, -inw * cosx)
                        + ffmax(0.0, inw * cosx)
                        + ffmax(0.0, -inh * sinx)
                }
                _ => {
                    ffmax(0.0, -inh * cosx)
                        + ffmax(0.0, -inw * sinx)
                        + ffmax(0.0, inh * cosx)
                        + ffmax(0.0, inw * sinx)
                }
            }
        }
        ENode::Neg(x) => -eval_node(x, cv, st),
        ENode::Bin(op, a, b) => {
            let d = eval_node(a, cv, st);
            let d2 = eval_node(b, cv, st);
            match op {
                BinKind::Add => d + d2,
                BinKind::Mul => d * d2,
                BinKind::Div => {
                    if d2 != 0.0 {
                        d / d2
                    } else {
                        d * f64::INFINITY
                    }
                }
                BinKind::Pow => d.powf(d2),
                BinKind::Last => d2,
            }
        }
        ENode::F1(f, x) => {
            let v = eval_node(x, cv, st);
            match f {
                Fn1::Sin => v.sin(),
                Fn1::Cos => v.cos(),
                Fn1::Tan => v.tan(),
                Fn1::Atan => v.atan(),
                Fn1::Asin => v.asin(),
                Fn1::Acos => v.acos(),
                Fn1::Sinh => v.sinh(),
                Fn1::Cosh => v.cosh(),
                Fn1::Tanh => v.tanh(),
                Fn1::Exp => v.exp(),
                Fn1::Log => v.ln(),
                Fn1::Abs => v.abs(),
                Fn1::Squish => 1.0 / (1.0 + (4.0 * v).exp()),
                Fn1::Gauss => (-v * v / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt(),
                Fn1::IsNan => f64::from(u8::from(v.is_nan())),
                Fn1::IsInf => f64::from(u8::from(v.is_infinite())),
                Fn1::Floor => v.floor(),
                Fn1::Ceil => v.ceil(),
                Fn1::Trunc => v.trunc(),
                Fn1::Round => v.round(),
                Fn1::Sqrt => v.sqrt(),
                Fn1::Not => f64::from(u8::from(v == 0.0)),
                Fn1::Sgn => {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
            }
        }
        ENode::F2(f, a, b) => {
            let d = eval_node(a, cv, st);
            let d2 = eval_node(b, cv, st);
            match f {
                Fn2::Mod => {
                    d - (if d2 != 0.0 {
                        d / d2
                    } else {
                        d * f64::INFINITY
                    })
                    .floor()
                        * d2
                }
                Fn2::Max => {
                    if d > d2 {
                        d
                    } else {
                        d2
                    }
                }
                Fn2::Min => {
                    if d < d2 {
                        d
                    } else {
                        d2
                    }
                }
                Fn2::Eq => f64::from(u8::from(d == d2)),
                Fn2::Gt => f64::from(u8::from(d > d2)),
                Fn2::Gte => f64::from(u8::from(d >= d2)),
                Fn2::Lt => f64::from(u8::from(d < d2)),
                Fn2::Lte => f64::from(u8::from(d <= d2)),
                Fn2::Pow => d.powf(d2),
                Fn2::Hypot => d.hypot(d2),
                Fn2::Gcd => rustmpeg_util::av_gcd(d as i64, d2 as i64) as f64,
                Fn2::Atan2 => d.atan2(d2),
                Fn2::BitAnd => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        ((d as i32) & (d2 as i32)) as f64
                    }
                }
                Fn2::BitOr => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        ((d as i32) | (d2 as i32)) as f64
                    }
                }
            }
        }
        ENode::Clip(x, mn, mx) => {
            let x = eval_node(x, cv, st);
            let mn = eval_node(mn, cv, st);
            let mx = eval_node(mx, cv, st);
            if mn.is_nan() || mx.is_nan() || x.is_nan() || mn > mx {
                f64::NAN
            } else if x < mn {
                mn
            } else if x > mx {
                mx
            } else {
                x
            }
        }
        ENode::Between(x, mn, mx) => {
            let d = eval_node(x, cv, st);
            f64::from(u8::from(
                d >= eval_node(mn, cv, st) && d <= eval_node(mx, cv, st),
            ))
        }
        ENode::Lerp(v0, v1, f) => {
            let v0 = eval_node(v0, cv, st);
            let v1 = eval_node(v1, cv, st);
            let f = eval_node(f, cv, st);
            v0 + (v1 - v0) * f
        }
        ENode::If(c, a, b) => {
            if eval_node(c, cv, st) != 0.0 {
                eval_node(a, cv, st)
            } else if let Some(b) = b {
                eval_node(b, cv, st)
            } else {
                0.0
            }
        }
        ENode::IfNot(c, a, b) => {
            if eval_node(c, cv, st) == 0.0 {
                eval_node(a, cv, st)
            } else if let Some(b) = b {
                eval_node(b, cv, st)
            } else {
                0.0
            }
        }
        ENode::St(i, v) => {
            let index = av_clip(eval_node(i, cv, st) as i32, 0, 9) as usize;
            let v = eval_node(v, cv, st);
            st[index] = v;
            v
        }
        ENode::Ld(i) => {
            let index = av_clip(eval_node(i, cv, st) as i32, 0, 9) as usize;
            st[index]
        }
    }
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

fn strmatch(s: &str, pos: usize, prefix: &str) -> bool {
    let rest = &s.as_bytes()[pos.min(s.len())..];
    if !rest.starts_with(prefix.as_bytes()) {
        return false;
    }
    !is_ident_char(rest.get(prefix.len()).copied().unwrap_or(0))
}

/// `av_strtod` numeric prefix (strtod: leading whitespace skipped, longest
/// valid prefix; hex integer accepted). SI postfixes are not handled here.
fn parse_double_at(s: &str, pos: &mut usize) -> f64 {
    let b = s.as_bytes();
    let mut i = *pos;
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    if b.get(i) == Some(&b'0') && matches!(b.get(i + 1), Some(b'x') | Some(b'X')) {
        let mut j = i + 2;
        while j < b.len() && b[j].is_ascii_hexdigit() {
            j += 1;
        }
        if j > i + 2 {
            let v = u64::from_str_radix(&s[i + 2..j], 16).unwrap_or(0) as f64;
            *pos = j;
            return v;
        }
    }
    let rest = &s[i..];
    for end in (1..=rest.len()).rev() {
        if !rest.is_char_boundary(end) {
            continue;
        }
        if let Ok(v) = rest[..end].parse::<f64>() {
            *pos = i + end;
            return v;
        }
    }
    *pos = i;
    0.0
}

struct ExprParser<'a> {
    s: &'a str,
    pos: usize,
    depth: i32,
    names: &'a [&'a str],
    nfuncs: usize,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<ENode, i32> {
        if self.depth <= 0 {
            return Err(EINVAL);
        }
        self.depth -= 1;
        let mut e0 = self.parse_subexpr()?;
        while self.peek() == Some(b';') {
            self.pos += 1;
            let e2 = self.parse_subexpr()?;
            e0 = ENode::Bin(BinKind::Last, Box::new(e0), Box::new(e2));
        }
        self.depth += 1;
        Ok(e0)
    }

    fn parse_subexpr(&mut self) -> Result<ENode, i32> {
        let mut e0 = self.parse_term()?;
        while matches!(self.peek(), Some(b'+') | Some(b'-')) {
            let e2 = self.parse_term()?;
            e0 = ENode::Bin(BinKind::Add, Box::new(e0), Box::new(e2));
        }
        Ok(e0)
    }

    fn parse_term(&mut self) -> Result<ENode, i32> {
        let mut e0 = self.parse_factor()?;
        while matches!(self.peek(), Some(b'*') | Some(b'/')) {
            let mul = self.peek() == Some(b'*');
            self.pos += 1;
            let e2 = self.parse_factor()?;
            e0 = ENode::Bin(
                if mul { BinKind::Mul } else { BinKind::Div },
                Box::new(e0),
                Box::new(e2),
            );
        }
        Ok(e0)
    }

    fn parse_factor(&mut self) -> Result<ENode, i32> {
        let (mut e0, sign) = self.parse_db()?;
        while self.peek() == Some(b'^') {
            self.pos += 1;
            let (e2, sign2) = self.parse_db()?;
            let e2 = if sign2 < 0 {
                ENode::Neg(Box::new(e2))
            } else {
                e2
            };
            e0 = ENode::Bin(BinKind::Pow, Box::new(e0), Box::new(e2));
        }
        if sign < 0 {
            e0 = ENode::Neg(Box::new(e0));
        }
        Ok(e0)
    }

    fn parse_db(&mut self) -> Result<(ENode, i32), i32> {
        // eval.c: a leading negative number followed by "dB" is a level.
        if self.peek() == Some(b'-') {
            let mut next = self.pos;
            let _ = parse_double_at(self.s, &mut next);
            let b = self.s.as_bytes();
            if next != self.pos && b.get(next) == Some(&b'd') && b.get(next + 1) == Some(&b'B') {
                let e = self.parse_primary()?;
                return Ok((e, 0));
            }
        }
        self.parse_pow()
    }

    fn parse_pow(&mut self) -> Result<(ENode, i32), i32> {
        let sign = match self.peek() {
            Some(b'+') => 1,
            Some(b'-') => -1,
            _ => 0,
        };
        if sign != 0 {
            self.pos += 1;
        }
        let e = self.parse_primary()?;
        Ok((e, sign))
    }

    fn parse_primary(&mut self) -> Result<ENode, i32> {
        // number (av_strtod accepts a numeric prefix)
        {
            let save = self.pos;
            let v = parse_double_at(self.s, &mut self.pos);
            if self.pos != save {
                return Ok(ENode::Value(v));
            }
            self.pos = save;
        }
        // named variables of the filter
        for (i, n) in self.names.iter().enumerate() {
            if strmatch(self.s, self.pos, n) {
                self.pos += n.len();
                return Ok(ENode::Var(i));
            }
        }
        // built-in constants
        for (n, v) in [
            ("E", std::f64::consts::E),
            ("PI", std::f64::consts::PI),
            ("PHI", 1.618_033_988_749_894_8),
            ("QP2LAMBDA", 32.0),
        ] {
            if strmatch(self.s, self.pos, n) {
                self.pos += n.len();
                return Ok(ENode::Value(v));
            }
        }
        // function call
        let Some(paren) = self.s[self.pos..].find('(').map(|i| self.pos + i) else {
            return Err(EINVAL);
        };
        let next = self.pos;
        self.pos = paren + 1;
        if self.s.as_bytes().get(next) == Some(&b'(') {
            let d = self.parse_expr()?;
            if self.peek() != Some(b')') {
                return Err(EINVAL);
            }
            self.pos += 1;
            return Ok(d);
        }
        let mut params: [Option<Box<ENode>>; 3] = [None, None, None];
        params[0] = Some(Box::new(self.parse_expr()?));
        if self.peek() == Some(b',') {
            self.pos += 1;
            params[1] = Some(Box::new(self.parse_expr()?));
        }
        if self.peek() == Some(b',') {
            self.pos += 1;
            params[2] = Some(Box::new(self.parse_expr()?));
        }
        if self.peek() != Some(b')') {
            return Err(EINVAL);
        }
        self.pos += 1;
        self.build_func(next, &mut params)
    }

    fn build_func(
        &self,
        token: usize,
        p: &mut [Option<Box<ENode>>; 3],
    ) -> Result<ENode, i32> {
        let m = |name: &str| strmatch(self.s, token, name);
        let one = |p: &mut [Option<Box<ENode>>; 3]| -> Result<Box<ENode>, i32> {
            p[0].take().ok_or(EINVAL)
        };
        let two = |p: &mut [Option<Box<ENode>>; 3]| -> Result<(Box<ENode>, Box<ENode>), i32> {
            let a = p[0].take().ok_or(EINVAL)?;
            let b = p[1].take().ok_or(EINVAL)?;
            Ok((a, b))
        };
        let three = |p: &mut [Option<Box<ENode>>; 3]| -> Result<
            (Box<ENode>, Box<ENode>, Box<ENode>),
            i32,
        > {
            let a = p[0].take().ok_or(EINVAL)?;
            let b = p[1].take().ok_or(EINVAL)?;
            let c = p[2].take().ok_or(EINVAL)?;
            Ok((a, b, c))
        };
        // filter-provided functions first (rotate's rotw/roth)
        for i in 0..self.nfuncs {
            let name = if i == 0 { "rotw" } else { "roth" };
            if m(name) {
                return Ok(ENode::FuncRef(i, one(p)?));
            }
        }
        let f1 = if m("sinh") {
            Some(Fn1::Sinh)
        } else if m("cosh") {
            Some(Fn1::Cosh)
        } else if m("tanh") {
            Some(Fn1::Tanh)
        } else if m("sin") {
            Some(Fn1::Sin)
        } else if m("cos") {
            Some(Fn1::Cos)
        } else if m("tan") {
            Some(Fn1::Tan)
        } else if m("atan") {
            Some(Fn1::Atan)
        } else if m("asin") {
            Some(Fn1::Asin)
        } else if m("acos") {
            Some(Fn1::Acos)
        } else if m("exp") {
            Some(Fn1::Exp)
        } else if m("log") {
            Some(Fn1::Log)
        } else if m("abs") {
            Some(Fn1::Abs)
        } else if m("squish") {
            Some(Fn1::Squish)
        } else if m("gauss") {
            Some(Fn1::Gauss)
        } else if m("isnan") {
            Some(Fn1::IsNan)
        } else if m("isinf") {
            Some(Fn1::IsInf)
        } else if m("floor") {
            Some(Fn1::Floor)
        } else if m("ceil") {
            Some(Fn1::Ceil)
        } else if m("trunc") {
            Some(Fn1::Trunc)
        } else if m("round") {
            Some(Fn1::Round)
        } else if m("sqrt") {
            Some(Fn1::Sqrt)
        } else if m("not") {
            Some(Fn1::Not)
        } else if m("sgn") {
            Some(Fn1::Sgn)
        } else {
            None
        };
        if let Some(f) = f1 {
            return Ok(ENode::F1(f, one(p)?));
        }
        let f2 = if m("mod") {
            Some(Fn2::Mod)
        } else if m("max") {
            Some(Fn2::Max)
        } else if m("min") {
            Some(Fn2::Min)
        } else if m("eq") {
            Some(Fn2::Eq)
        } else if m("gte") {
            Some(Fn2::Gte)
        } else if m("gt") {
            Some(Fn2::Gt)
        } else if m("lte") {
            Some(Fn2::Lte)
        } else if m("lt") {
            Some(Fn2::Lt)
        } else if m("pow") {
            Some(Fn2::Pow)
        } else if m("hypot") {
            Some(Fn2::Hypot)
        } else if m("gcd") {
            Some(Fn2::Gcd)
        } else if m("atan2") {
            Some(Fn2::Atan2)
        } else if m("bitand") {
            Some(Fn2::BitAnd)
        } else if m("bitor") {
            Some(Fn2::BitOr)
        } else {
            None
        };
        if let Some(f) = f2 {
            let (a, b) = two(p)?;
            return Ok(ENode::F2(f, a, b));
        }
        if m("clip") {
            let (a, b, c) = three(p)?;
            return Ok(ENode::Clip(a, b, c));
        }
        if m("between") {
            let (a, b, c) = three(p)?;
            return Ok(ENode::Between(a, b, c));
        }
        if m("lerp") {
            let (a, b, c) = three(p)?;
            return Ok(ENode::Lerp(a, b, c));
        }
        if m("if") {
            let a = p[0].take().ok_or(EINVAL)?;
            let b = p[1].take().ok_or(EINVAL)?;
            return Ok(ENode::If(a, b, p[2].take()));
        }
        if m("ifnot") {
            let a = p[0].take().ok_or(EINVAL)?;
            let b = p[1].take().ok_or(EINVAL)?;
            return Ok(ENode::IfNot(a, b, p[2].take()));
        }
        if m("st") {
            let (a, b) = two(p)?;
            return Ok(ENode::St(a, b));
        }
        if m("ld") {
            return Ok(ENode::Ld(one(p)?));
        }
        Err(EINVAL)
    }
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

/// Byte step between horizontally adjacent elements of plane `p`
/// (`FFDrawContext.pixelstep` / the component step).
fn plane_step(d: &PixDesc, p: usize) -> usize {
    let mut step = 1usize;
    for i in 0..d.nb_components.max(0) as usize {
        if d.comp[i].plane as usize == p {
            step = step.max(d.comp[i].step as usize);
        }
    }
    step
}


/// Validated view of one source plane (8-bit samples).
struct VPlane<'a> {
    data: &'a [u8],
    linesize: usize,
    pw: usize,
    ph: usize,
}

fn get_plane<'a>(f: &'a AVFrame, p: usize, d: &PixDesc) -> Result<VPlane<'a>, i32> {
    if f.width <= 0 || f.height <= 0 || p >= 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    let depth = d.comp[p.min(3)].depth;
    if depth != 8 {
        return Err(EINVAL);
    }
    let (pw, ph) = plane_dims(d, f.width, f.height, p);
    let row = pw;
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

fn ceil_rshift(a: i32, sub: i32) -> i32 {
    if sub <= 0 {
        a
    } else {
        (a + (1 << sub) - 1) >> sub
    }
}

fn av_q2d(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

fn lrint(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// `ff_draw_color` for 8-bit formats: RGBA option colour -> per-plane bytes,
/// following the SMPTE170M RGB->YUV matrix and MPEG range for YUV formats
/// (`AVCOL_SPC_SMPTE170M` / `AVCOL_RANGE_MPEG` defaults of the link).
fn draw_color_bytes(d: &PixDesc, rgba: [u8; 4]) -> [[u8; 8]; 4] {
    let mut comp = [[0u8; 8]; 4];
    let mut rgbad = [0f64; 4];
    for i in 0..4 {
        rgbad[i] = rgba[i] as f64 / 255.0;
    }
    let mut yuvad = [0f64; 4];
    if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
        yuvad[..3].copy_from_slice(&rgbad[..3]);
    } else {
        let (cr, cg, cb) = (0.299f64, 0.587f64, 0.114f64);
        let bscale = 0.5 / (cb - 1.0);
        let rscale = 0.5 / (cr - 1.0);
        let mat = [
            [cr, cg, cb],
            [bscale * cr, bscale * cg, 0.5],
            [0.5, rscale * cg, rscale * cb],
        ];
        for m in 0..3 {
            yuvad[m] = rgbad[0] * mat[m][0] + rgbad[1] * mat[m][1] + rgbad[2] * mat[m][2];
        }
    }
    yuvad[3] = rgbad[3];
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        let jpeg = d.name.starts_with("yuvj");
        for i in 0..3 {
            let chroma = i > 0;
            if jpeg {
                if chroma {
                    yuvad[i] += 0.5;
                }
            } else {
                yuvad[i] *= if chroma { 224.0 } else { 219.0 } / 255.0;
                yuvad[i] += if chroma { 128.0 } else { 16.0 } / 255.0;
            }
        }
    }
    if d.nb_components <= 2 {
        yuvad[1] = yuvad[3];
    }
    for i in 0..d.nb_components.max(0) as usize {
        let depth = d.comp[i].depth;
        let shift = d.comp[i].shift;
        if depth != 8 || shift != 0 {
            continue;
        }
        let val = (yuvad[i] * 255.0 + 0.5) as u32;
        comp[d.comp[i].plane as usize][d.comp[i].offset as usize] = val as u8;
    }
    comp
}

// ------------------------------------------------------------------ rotate

const FIXP: i32 = 1 << 16;
const INT_PI: i64 = 3294199;

const ROT_NAMES: &[&str] = &[
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "hsub", "vsub", "n", "t",
];

/// `int_sin` from vf_rotate.c: integer sine, input scaled by FIXP2, output
/// scaled by FIXP (Taylor series to the fifth term).
fn int_sin(mut a: i64) -> i64 {
    const FIXP2: i64 = 1 << 20;
    if a < 0 {
        a = INT_PI - a;
    }
    a %= 2 * INT_PI;
    if a >= INT_PI * 3 / 2 {
        a -= 2 * INT_PI;
    }
    if a >= INT_PI / 2 {
        a = INT_PI - a;
    }
    let a2 = (a * a) / FIXP2;
    let mut res: i64 = 0;
    let mut i: i64 = 2;
    while i < 11 {
        res += a;
        a = -a * a2 / (FIXP2 * i * (i + 1));
        i += 2;
    }
    (res + 8) >> 4
}

/// `interpolate_bilinear8`: fixed-point bilinear fetch of `step` bytes.
fn interp_bilinear8(
    src: &[u8],
    src_linesize: usize,
    src_linestep: usize,
    x: i32,
    y: i32,
    max_x: i32,
    max_y: i32,
) -> [u8; 8] {
    let int_x = av_clip(x >> 16, 0, max_x) as usize;
    let int_y = av_clip(y >> 16, 0, max_y) as usize;
    let frac_x = x & 0xFFFF;
    let frac_y = y & 0xFFFF;
    let int_x1 = (int_x + 1).min(max_x as usize);
    let int_y1 = (int_y + 1).min(max_y as usize);
    let mut dst = [0u8; 8];
    for i in 0..src_linestep.min(8) {
        let s00 = src[src_linestep * int_x + i + src_linesize * int_y] as i32;
        let s01 = src[src_linestep * int_x1 + i + src_linesize * int_y] as i32;
        let s10 = src[src_linestep * int_x + i + src_linesize * int_y1] as i32;
        let s11 = src[src_linestep * int_x1 + i + src_linesize * int_y1] as i32;
        let s0 = ((1 << 16) - frac_x) * s00 + frac_x * s01;
        let s1 = ((1 << 16) - frac_x) * s10 + frac_x * s11;
        dst[i] = ((((1i64 << 16) - frac_y as i64) * s0 as i64 + frac_y as i64 * s1 as i64)
            >> 32) as u8;
    }
    dst
}

/// The rotate filter (`vf_rotate.c`).
pub struct RotateFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    angle_str: String,
    outw_str: String,
    outh_str: String,
    fillcolor_str: String,
    fillcolor_enable: bool,
    use_bilinear: bool,
    angle_expr: Option<Expr>,
    outw_expr: Option<Expr>,
    outh_expr: Option<Expr>,
    format: i32,
    in_w: i32,
    in_h: i32,
    out_w: i32,
    out_h: i32,
    hsub: i32,
    vsub: i32,
    nb_planes: usize,
    frame_count: i64,
}

impl RotateFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            angle_str: "0".to_string(),
            outw_str: "iw".to_string(),
            outh_str: "ih".to_string(),
            fillcolor_str: "black".to_string(),
            fillcolor_enable: true,
            use_bilinear: true,
            angle_expr: None,
            outw_expr: None,
            outh_expr: None,
            format: -1,
            in_w: 0,
            in_h: 0,
            out_w: 0,
            out_h: 0,
            hsub: 0,
            vsub: 0,
            nb_planes: 0,
            frame_count: 0,
        };
        let positional = ["angle", "out_w", "out_h", "fillcolor", "bilinear"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "angle" | "a" => s.angle_str = val.to_string(),
                "out_w" | "ow" => s.outw_str = val.to_string(),
                "out_h" | "oh" => s.outh_str = val.to_string(),
                "fillcolor" | "c" => s.fillcolor_str = val.to_string(),
                "bilinear" => s.use_bilinear = parse_bool(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init(): "none" disables the background fill, anything else must
        // parse as a colour.
        if s.fillcolor_str == "none" {
            s.fillcolor_enable = false;
        } else {
            crate::filters2::parse_color(&s.fillcolor_str)?;
            s.fillcolor_enable = true;
        }
        Ok(Box::new(s))
    }

    fn base_vars(&self) -> [f64; 12] {
        [
            self.in_w as f64,
            self.in_w as f64,
            self.in_h as f64,
            self.in_h as f64,
            self.out_w as f64,
            self.out_w as f64,
            self.out_h as f64,
            self.out_h as f64,
            (1 << self.hsub) as f64,
            (1 << self.vsub) as f64,
            f64::NAN,
            f64::NAN,
        ]
    }

    /// Evaluate a size expression and store it (`SET_SIZE_EXPR` checks:
    /// finite and strictly positive).
    fn eval_size(expr: &Expr, vars: &mut [f64; 12], out_w: bool) -> Result<f64, i32> {
        let mut st = [0f64; 10];
        let res = expr.eval(vars, &mut st);
        if res.is_nan() || res.is_infinite() || res <= 0.0 {
            return Err(EINVAL);
        }
        let (i, j) = if out_w { (4, 5) } else { (6, 7) };
        vars[i] = res;
        vars[j] = res;
        Ok(res)
    }

    /// Angle of the frame and the fixed-point sin/cos pair the C computes.
    fn frame_angle(&mut self, link: &Link, frame: &AVFrame) -> Result<f64, i32> {
        let t = if frame.pts == AV_NOPTS_VALUE {
            f64::NAN
        } else {
            let tb = if link.time_base.den != 0 {
                link.time_base
            } else {
                frame.time_base
            };
            frame.pts as f64 * av_q2d(tb)
        };
        let mut vars = self.base_vars();
        vars[10] = self.frame_count as f64;
        vars[11] = t;
        self.frame_count += 1;
        let mut st = [0f64; 10];
        Ok(self
            .angle_expr
            .as_ref()
            .ok_or(EINVAL)?
            .eval(&vars, &mut st))
    }

    fn rotate_plane(
        &self,
        dst: &mut [u8],
        dst_ls: usize,
        src: &[u8],
        src_ls: usize,
        outw: i32,
        outh: i32,
        inw: i32,
        inh: i32,
        step: usize,
        c: i32,
        s: i32,
        angle: f64,
        bilinear: bool,
    ) {
        let xi = (-(outw - 1) * c) / 2;
        let yi = ((outw - 1) * s) / 2;
        let mut xprime = (-(outh - 1) * s) / 2;
        let mut yprime = (-(outh - 1) * c) / 2;
        let eps = f32::EPSILON as f64;
        for j in 0..outh {
            let mut x = xprime + xi + (FIXP * (inw - 1)) / 2;
            let mut y = yprime + yi + (FIXP * (inh - 1)) / 2;
            let row = j as usize * dst_ls;
            if (angle - 0.0).abs() < eps && outw == inw && outh == inh {
                let len = outw as usize * step;
                let so = j as usize * src_ls;
                dst[row..row + len].copy_from_slice(&src[so..so + len]);
            } else if (angle - std::f64::consts::PI / 2.0).abs() < eps
                && outw == inh
                && outh == inw
            {
                for i in 0..outw as usize {
                    let si = j as usize * step + (outw as usize - i - 1) * src_ls;
                    dst[row + i * step..row + i * step + step]
                        .copy_from_slice(&src[si..si + step]);
                }
            } else if (angle - std::f64::consts::PI).abs() < eps && outw == inw && outh == inh {
                let base = (outh - j - 1) as usize * src_ls;
                for i in 0..outw as usize {
                    let si = base + (outw as usize - i - 1) * step;
                    dst[row + i * step..row + i * step + step]
                        .copy_from_slice(&src[si..si + step]);
                }
            } else if (angle - 3.0 * std::f64::consts::PI / 2.0).abs() < eps
                && outw == inh
                && outh == inw
            {
                let base = (outh - j - 1) as usize * step;
                for i in 0..outw as usize {
                    let si = base + i * src_ls;
                    dst[row + i * step..row + i * step + step]
                        .copy_from_slice(&src[si..si + step]);
                }
            } else {
                for i in 0..outw {
                    let x1 = x >> 16;
                    let y1 = y >> 16;
                    // the out-of-range values avoid border artifacts
                    if x1 >= -1 && x1 <= inw && y1 >= -1 && y1 <= inh {
                        let po = row + i as usize * step;
                        if bilinear {
                            let sample =
                                interp_bilinear8(src, src_ls, step, x, y, inw - 1, inh - 1);
                            dst[po..po + step].copy_from_slice(&sample[..step]);
                        } else {
                            let x2 = av_clip(x1, 0, inw - 1) as usize;
                            let y2 = av_clip(y1, 0, inh - 1) as usize;
                            let si = y2 * src_ls + x2 * step;
                            dst[po..po + step].copy_from_slice(&src[si..si + step]);
                        }
                    }
                    x += c;
                    y -= s;
                }
            }
            xprime += s;
            yprime += c;
        }
    }
}

impl FilterInstance for RotateFilter {
    fn name(&self) -> &str {
        "rotate"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        // ff_draw_init2 accepts only these descriptor flags.
        if d.flags & !(AV_PIX_FMT_FLAG_PLANAR | AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_ALPHA) != 0 {
            return Err(EINVAL);
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.in_w = link.w;
        self.in_h = link.h;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| AVERROR_INVALIDDATA)?
            as usize;

        let angle_expr = Expr::parse(&self.angle_str, ROT_NAMES, 2)?;
        let outw_expr = Expr::parse(&self.outw_str, ROT_NAMES, 2)?;
        let outh_expr = Expr::parse(&self.outh_str, ROT_NAMES, 2)?;
        self.angle_expr = Some(angle_expr);
        self.outw_expr = Some(outw_expr);
        self.outh_expr = Some(outh_expr);

        let mut vars = self.base_vars();
        // first out_w evaluation (the C does not check its return)
        {
            let mut st = [0f64; 10];
            let res = self.outw_expr.as_ref().unwrap().eval(&vars, &mut st);
            vars[4] = res;
            vars[5] = res;
            self.out_w = (res + 0.5) as i32;
        }
        let res = Self::eval_size(self.outh_expr.as_ref().unwrap(), &mut vars, false)?;
        self.out_h = (res + 0.5) as i32;
        let res = Self::eval_size(self.outw_expr.as_ref().unwrap(), &mut vars, true)?;
        self.out_w = (res + 0.5) as i32;
        if self.out_w <= 0 || self.out_h <= 0 {
            return Err(EINVAL);
        }
        Ok(())
    }

    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let angle = self.frame_angle(link, &frame)?;
        let angle_int = (angle * FIXP as f64 * 16.0) as i32;
        let s = int_sin(angle_int as i64) as i32;
        let c = int_sin(angle_int as i64 + INT_PI / 2) as i32;

        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(self.nb_planes);
        let mut linesizes: Vec<i32> = Vec::with_capacity(self.nb_planes);
        for plane in 0..self.nb_planes {
            let (pw, ph) = plane_dims(&d, self.out_w, self.out_h, plane);
            let step = plane_step(&d, plane);
            planes.push(vec![0u8; pw * ph * step]);
            linesizes.push((pw * step) as i32);
        }

        if self.fillcolor_enable {
            let color = draw_color_bytes(&d, crate::filters2::parse_color(&self.fillcolor_str)?);
            for plane in 0..self.nb_planes {
                let hsub = if plane == 1 || plane == 2 { self.hsub } else { 0 };
                let vsub = if plane == 1 || plane == 2 { self.vsub } else { 0 };
                let wp = ceil_rshift(self.out_w, hsub) as usize;
                let hp = ceil_rshift(self.out_h, vsub) as usize;
                if hp == 0 {
                    continue;
                }
                let step = plane_step(&d, plane);
                let col = &color[plane];
                let buf = &mut planes[plane];
                for y in 0..hp {
                    for x in 0..wp {
                        let o = (y * wp + x) * step;
                        buf[o..o + step].copy_from_slice(&col[..step]);
                    }
                }
            }
        }

        for plane in 0..self.nb_planes {
            let pl = get_plane(&frame, plane, &d)?;
            let hsub = if plane == 1 || plane == 2 { self.hsub } else { 0 };
            let vsub = if plane == 1 || plane == 2 { self.vsub } else { 0 };
            let outw = ceil_rshift(self.out_w, hsub);
            let outh = ceil_rshift(self.out_h, vsub);
            let inw = ceil_rshift(self.in_w, hsub);
            let inh = ceil_rshift(self.in_h, vsub);
            let step = plane_step(&d, plane);
            let dst_ls = linesizes[plane] as usize;
            let mut dst = std::mem::take(&mut planes[plane]);
            self.rotate_plane(
                &mut dst,
                dst_ls,
                pl.data,
                pl.linesize,
                outw,
                outh,
                inw,
                inh,
                step,
                c,
                s,
                angle,
                self.use_bilinear,
            );
            planes[plane] = dst;
        }

        Ok(make_video_output(
            &frame,
            self.out_w,
            self.out_h,
            planes,
            &linesizes,
        ))
    }
}

// ------------------------------------------------------------- perspective

const SUB_PIXEL_BITS: i32 = 8;
const SUB_PIXELS: i32 = 1 << SUB_PIXEL_BITS;
const COEFF_BITS: i32 = 11;

const PERSP_NAMES: &[&str] = &["W", "H", "in", "on"];

/// `get_coeff` (Catmull-Rom-like kernel with A = -0.60).
fn get_coeff(d: f64) -> f64 {
    let a = -0.60f64;
    let d = d.abs();
    if d < 1.0 {
        1.0 - (a + 3.0) * d * d + (a + 2.0) * d * d * d
    } else if d < 2.0 {
        -4.0 * a + 8.0 * a * d - 5.0 * a * d * d + a * d * d * d
    } else {
        0.0
    }
}

/// The perspective filter (`vf_perspective.c`).
pub struct PerspectiveFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    expr_str: [[String; 2]; 4],
    interpolation: i32,
    sense: i32,
    eval_mode: i32,
    expr: Option<[[Expr; 2]; 4]>,
    w: i32,
    h: i32,
    hsub: i32,
    vsub: i32,
    nb_planes: usize,
    linesize: [i32; 4],
    height: [i32; 4],
    pv: Vec<[i32; 2]>,
    coeff: [[i32; 4]; SUB_PIXELS as usize],
    frame_count: i64,
}

impl PerspectiveFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            expr_str: [
                ["0".to_string(), "0".to_string()],
                ["W".to_string(), "0".to_string()],
                ["0".to_string(), "H".to_string()],
                ["W".to_string(), "H".to_string()],
            ],
            interpolation: 0,
            sense: 0,
            eval_mode: 0,
            expr: None,
            w: 0,
            h: 0,
            hsub: 0,
            vsub: 0,
            nb_planes: 0,
            linesize: [0; 4],
            height: [0; 4],
            pv: Vec::new(),
            coeff: [[0; 4]; SUB_PIXELS as usize],
            frame_count: 0,
        };
        let positional = [
            "x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3", "interpolation", "sense", "eval",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "x0" | "y0" | "x1" | "y1" | "x2" | "y2" | "x3" | "y3" => {
                    let idx = (key.as_bytes()[1] - b'0') as usize;
                    let comp = if key.starts_with('x') { 0 } else { 1 };
                    s.expr_str[idx][comp] = val.to_string();
                }
                "interpolation" => {
                    s.interpolation = match val.trim() {
                        "linear" => 0,
                        "cubic" => 1,
                        other => parse_i32(other)?,
                    };
                    if !(0..=1).contains(&s.interpolation) {
                        return Err(EINVAL);
                    }
                }
                "sense" => {
                    s.sense = match val.trim() {
                        "source" => 0,
                        "destination" => 1,
                        other => parse_i32(other)?,
                    };
                    if !(0..=1).contains(&s.sense) {
                        return Err(EINVAL);
                    }
                }
                "eval" => {
                    s.eval_mode = match val.trim() {
                        "init" => 0,
                        "frame" => 1,
                        other => parse_i32(other)?,
                    };
                    if !(0..=1).contains(&s.eval_mode) {
                        return Err(EINVAL);
                    }
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    /// `calc_persp_luts`: corner expressions -> inverse mapping table.
    fn calc_persp_luts(&mut self) -> Result<(), i32> {
        let values = [
            self.w as f64,
            self.h as f64,
            self.frame_count as f64 + 1.0,
            self.frame_count as f64 + 1.0,
        ];
        let mut r = [[0f64; 2]; 4];
        for i in 0..4 {
            for j in 0..2 {
                let mut st = [0f64; 10];
                r[i][j] = self.expr.as_ref().ok_or(EINVAL)?[i][j].eval(&values, &mut st);
            }
        }
        let (h, w) = (self.h, self.w);
        let (x0, x1, x2, x3, x4, x5, x6, x7, x8);
        match self.sense {
            0 => {
                x6 = ((r[0][0] - r[1][0] - r[2][0] + r[3][0]) * (r[2][1] - r[3][1])
                    - (r[0][1] - r[1][1] - r[2][1] + r[3][1]) * (r[2][0] - r[3][0]))
                    * h as f64;
                x7 = ((r[0][1] - r[1][1] - r[2][1] + r[3][1]) * (r[1][0] - r[3][0])
                    - (r[0][0] - r[1][0] - r[2][0] + r[3][0]) * (r[1][1] - r[3][1]))
                    * w as f64;
                let q = (r[1][0] - r[3][0]) * (r[2][1] - r[3][1])
                    - (r[2][0] - r[3][0]) * (r[1][1] - r[3][1]);
                x0 = q * (r[1][0] - r[0][0]) * h as f64 + x6 * r[1][0];
                x1 = q * (r[2][0] - r[0][0]) * w as f64 + x7 * r[2][0];
                x2 = q * r[0][0] * w as f64 * h as f64;
                x3 = q * (r[1][1] - r[0][1]) * h as f64 + x6 * r[1][1];
                x4 = q * (r[2][1] - r[0][1]) * w as f64 + x7 * r[2][1];
                x5 = q * r[0][1] * w as f64 * h as f64;
                x8 = q * w as f64 * h as f64;
            }
            _ => {
                let t0 = r[0][0] * (r[3][1] - r[1][1])
                    + r[1][0] * (r[0][1] - r[3][1])
                    + r[3][0] * (r[1][1] - r[0][1]);
                let t1 = r[1][0] * (r[2][1] - r[3][1])
                    + r[2][0] * (r[3][1] - r[1][1])
                    + r[3][0] * (r[1][1] - r[2][1]);
                let t2 = r[0][0] * (r[3][1] - r[2][1])
                    + r[2][0] * (r[0][1] - r[3][1])
                    + r[3][0] * (r[2][1] - r[0][1]);
                let t3 = r[0][0] * (r[1][1] - r[2][1])
                    + r[1][0] * (r[2][1] - r[0][1])
                    + r[2][0] * (r[0][1] - r[1][1]);
                x0 = t0 * t1 * w as f64 * (r[2][1] - r[0][1]);
                x1 = t0 * t1 * w as f64 * (r[0][0] - r[2][0]);
                x2 = t0 * t1 * w as f64 * (r[0][1] * r[2][0] - r[0][0] * r[2][1]);
                x3 = t1 * t2 * h as f64 * (r[1][1] - r[0][1]);
                x4 = t1 * t2 * h as f64 * (r[0][0] - r[1][0]);
                x5 = t1 * t2 * h as f64 * (r[0][1] * r[1][0] - r[0][0] * r[1][1]);
                x6 = t1 * t2 * (r[1][1] - r[0][1]) + t0 * t3 * (r[2][1] - r[3][1]);
                x7 = t1 * t2 * (r[0][0] - r[1][0]) + t0 * t3 * (r[3][0] - r[2][0]);
                x8 = t1 * t2 * (r[0][1] * r[1][0] - r[0][0] * r[1][1])
                    + t0 * t3 * (r[2][0] * r[3][1] - r[2][1] * r[3][0]);
            }
        }
        for y in 0..h {
            for x in 0..w {
                let u = lrint(
                    SUB_PIXELS as f64 * (x0 * x as f64 + x1 * y as f64 + x2)
                        / (x6 * x as f64 + x7 * y as f64 + x8),
                ) as i32;
                let v = lrint(
                    SUB_PIXELS as f64 * (x3 * x as f64 + x4 * y as f64 + x5)
                        / (x6 * x as f64 + x7 * y as f64 + x8),
                ) as i32;
                self.pv[(x + y * w) as usize] = [u, v];
            }
        }
        Ok(())
    }

    fn resample_linear(
        &self,
        dst: &mut [u8],
        dst_ls: usize,
        src: &[u8],
        src_ls: i32,
        w: usize,
        h: usize,
        hsub: i32,
        vsub: i32,
    ) {
        for y in 0..h {
            let sy = (y as i32) << vsub;
            for x in 0..w {
                let sx = (x as i32) << hsub;
                let pv = self.pv[(sx + sy * self.linesize[0]) as usize];
                let mut u = pv[0] >> hsub;
                let mut v = pv[1] >> vsub;
                let subu = u & (SUB_PIXELS - 1);
                let subv = v & (SUB_PIXELS - 1);
                u >>= SUB_PIXEL_BITS;
                v >>= SUB_PIXEL_BITS;
                let index = u + v * src_ls;
                let subui = SUB_PIXELS - subu;
                let subvi = SUB_PIXELS - subv;
                let sum: i32;
                if (u as u32) < ((w as i32 - 1) as u32) {
                    if (v as u32) < ((h as i32 - 1) as u32) {
                        let i0 = index as usize;
                        let sl = src_ls as usize;
                        let mut t = subui * src[i0] as i32 + subu * src[i0 + 1] as i32;
                        let t2 = subui * src[i0 + sl] as i32 + subu * src[i0 + sl + 1] as i32;
                        t = subvi * t + subv * t2;
                        sum = (t + (1 << (SUB_PIXEL_BITS * 2 - 1))) >> (SUB_PIXEL_BITS * 2);
                    } else {
                        v = if v < 0 { 0 } else { h as i32 - 1 };
                        let i0 = (u + v * src_ls) as usize;
                        let t = subui * src[i0] as i32 + subu * src[i0 + 1] as i32;
                        sum = (t + (1 << (SUB_PIXEL_BITS - 1))) >> SUB_PIXEL_BITS;
                    }
                } else if (v as u32) < ((h as i32 - 1) as u32) {
                    u = if u < 0 { 0 } else { w as i32 - 1 };
                    let i0 = (u + v * src_ls) as usize;
                    let t = subvi * src[i0] as i32 + subv * src[i0 + src_ls as usize] as i32;
                    sum = (t + (1 << (SUB_PIXEL_BITS - 1))) >> SUB_PIXEL_BITS;
                } else {
                    u = if u < 0 { 0 } else { w as i32 - 1 };
                    v = if v < 0 { 0 } else { h as i32 - 1 };
                    sum = src[(u + v * src_ls) as usize] as i32;
                }
                dst[x + y * dst_ls] = av_clip_uint8(sum);
            }
        }
    }

    fn resample_cubic(
        &self,
        dst: &mut [u8],
        dst_ls: usize,
        src: &[u8],
        src_ls: i32,
        w: usize,
        h: usize,
        hsub: i32,
        vsub: i32,
    ) {
        let sl = src_ls as usize;
        for y in 0..h {
            let sy = (y as i32) << vsub;
            for x in 0..w {
                let sx = (x as i32) << hsub;
                let pv = self.pv[(sx + sy * self.linesize[0]) as usize];
                let mut u = pv[0] >> hsub;
                let mut v = pv[1] >> vsub;
                let subu = (u & (SUB_PIXELS - 1)) as usize;
                let subv = (v & (SUB_PIXELS - 1)) as usize;
                u >>= SUB_PIXEL_BITS;
                v >>= SUB_PIXEL_BITS;
                let sum: i32;
                if u > 0 && v > 0 && u < w as i32 - 2 && v < h as i32 - 2 {
                    let index = (u + v * src_ls) as usize;
                    let a = self.coeff[subu][0];
                    let b = self.coeff[subu][1];
                    let c = self.coeff[subu][2];
                    let dd = self.coeff[subu][3];
                    let inner = |off: isize| -> i32 {
                        let p = |k: isize| src[(index as isize + off + k) as usize] as i32;
                        a.wrapping_mul(p(-1))
                            .wrapping_add(b.wrapping_mul(p(0)))
                            .wrapping_add(c.wrapping_mul(p(1)))
                            .wrapping_add(dd.wrapping_mul(p(2)))
                    };
                    let ca = self.coeff[subv][0];
                    let cb = self.coeff[subv][1];
                    let cc = self.coeff[subv][2];
                    let cd = self.coeff[subv][3];
                    sum = ca
                        .wrapping_mul(inner(-(sl as isize)))
                        .wrapping_add(cb.wrapping_mul(inner(0)))
                        .wrapping_add(cc.wrapping_mul(inner(sl as isize)))
                        .wrapping_add(cd.wrapping_mul(inner(2 * sl as isize)));
                } else {
                    let mut acc = 0i32;
                    for dy in 0..4 {
                        let mut iy = v + dy - 1;
                        if iy < 0 {
                            iy = 0;
                        } else if iy >= h as i32 {
                            iy = h as i32 - 1;
                        }
                        for dx in 0..4 {
                            let mut ix = u + dx - 1;
                            if ix < 0 {
                                ix = 0;
                            } else if ix >= w as i32 {
                                ix = w as i32 - 1;
                            }
                            acc = acc.wrapping_add(
                                self.coeff[subu][dx as usize]
                                    .wrapping_mul(self.coeff[subv][dy as usize])
                                    .wrapping_mul(src[(ix + iy * src_ls) as usize] as i32),
                            );
                        }
                    }
                    sum = acc;
                }
                let shifted = sum.wrapping_add(1 << (COEFF_BITS * 2 - 1)) >> (COEFF_BITS * 2);
                dst[x + y * dst_ls] = av_clip_uint8(shifted);
            }
        }
    }
}

impl FilterInstance for PerspectiveFilter {
    fn name(&self) -> &str {
        "perspective"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        if d.flags & AV_PIX_FMT_FLAG_PLANAR == 0 {
            return Err(EINVAL);
        }
        for i in 0..d.nb_components.max(0) as usize {
            if d.comp[i].step != 1 {
                return Err(EINVAL);
            }
        }
        if link.w <= 0 || link.h <= 0 {
            return Err(EINVAL);
        }
        self.w = link.w;
        self.h = link.h;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.nb_planes = av_pix_fmt_count_planes(link.format).map_err(|_| AVERROR_INVALIDDATA)?
            as usize;
        self.linesize =
            rustmpeg_util::av_image_fill_linesizes(link.format, link.w).map_err(|_| EINVAL)?;
        self.height[1] = ceil_rshift(link.h, self.vsub);
        self.height[2] = ceil_rshift(link.h, self.vsub);
        self.height[0] = link.h;
        self.height[3] = link.h;
        self.pv = vec![[0i32; 2]; (link.w as usize) * (link.h as usize)];

        let mut ex = [
            [Expr::parse("0", PERSP_NAMES, 0)?, Expr::parse("0", PERSP_NAMES, 0)?],
            [Expr::parse("0", PERSP_NAMES, 0)?, Expr::parse("0", PERSP_NAMES, 0)?],
            [Expr::parse("0", PERSP_NAMES, 0)?, Expr::parse("0", PERSP_NAMES, 0)?],
            [Expr::parse("0", PERSP_NAMES, 0)?, Expr::parse("0", PERSP_NAMES, 0)?],
        ];
        for i in 0..4 {
            for j in 0..2 {
                ex[i][j] = Expr::parse(&self.expr_str[i][j], PERSP_NAMES, 0)?;
            }
        }
        self.expr = Some(ex);

        if self.eval_mode == 0 {
            self.calc_persp_luts()?;
        }

        for i in 0..SUB_PIXELS as usize {
            let dd = i as f64 / SUB_PIXELS as f64;
            let mut temp = [0f64; 4];
            for j in 0..4 {
                temp[j] = get_coeff(j as f64 - dd - 1.0);
            }
            let mut sum = 0.0;
            for t in temp {
                sum += t;
            }
            for j in 0..4 {
                self.coeff[i][j] = lrint((1 << COEFF_BITS) as f64 * temp[j] / sum) as i32;
            }
        }
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        let d = av_pix_fmt_desc_get(frame.format).ok_or(AVERROR_INVALIDDATA)?;
        if self.eval_mode == 1 {
            self.calc_persp_luts()?;
        }
        let mut planes = Vec::new();
        let mut linesizes = Vec::new();
        for plane in 0..self.nb_planes {
            let pl = get_plane(&frame, plane, &d)?;
            let hsub = if plane == 1 || plane == 2 { self.hsub } else { 0 };
            let vsub = if plane == 1 || plane == 2 { self.vsub } else { 0 };
            let w = self.linesize[plane] as usize;
            let h = self.height[plane] as usize;
            let mut dst = vec![0u8; w * h];
            match self.interpolation {
                1 => self.resample_cubic(
                    &mut dst,
                    w,
                    pl.data,
                    pl.linesize as i32,
                    w,
                    h,
                    hsub,
                    vsub,
                ),
                _ => self.resample_linear(
                    &mut dst,
                    w,
                    pl.data,
                    pl.linesize as i32,
                    w,
                    h,
                    hsub,
                    vsub,
                ),
            }
            planes.push(dst);
            linesizes.push(w as i32);
        }
        self.frame_count += 1;
        Ok(make_video_output(
            &frame,
            frame.width,
            frame.height,
            planes,
            &linesizes,
        ))
    }
}

// ------------------------------------------------------------------ curves

const CURVES_PRESETS: [Option<[Option<&'static str>; 4]>; 11] = [
    None,
    Some([
        Some("0.129/1 0.466/0.498 0.725/0"),
        Some("0.109/1 0.301/0.498 0.517/0"),
        Some("0.098/1 0.235/0.498 0.423/0"),
        None,
    ]),
    Some([
        Some("0/0 0.25/0.156 0.501/0.501 0.686/0.745 1/1"),
        Some("0/0 0.25/0.188 0.38/0.501 0.745/0.815 1/0.815"),
        Some("0/0 0.231/0.094 0.709/0.874 1/1"),
        None,
    ]),
    Some([None, None, None, Some("0/0 0.5/0.4 1/1")]),
    Some([None, None, None, Some("0/0 0.149/0.066 0.831/0.905 0.905/0.98 1/1")]),
    Some([None, None, None, Some("0/0 0.4/0.5 1/1")]),
    Some([None, None, None, Some("0/0 0.305/0.286 0.694/0.713 1/1")]),
    Some([None, None, None, Some("0/0 0.286/0.219 0.639/0.643 1/1")]),
    Some([None, None, None, Some("0/1 1/0")]),
    Some([None, None, None, Some("0/0 0.301/0.196 0.592/0.6 0.686/0.737 1/1")]),
    Some([
        Some("0/0.11 0.42/0.51 1/0.95"),
        Some("0/0 0.50/0.48 1/1"),
        Some("0/0.22 0.49/0.44 1/0.8"),
        None,
    ]),
];

#[derive(Clone, Copy, Debug)]
struct KeyPoint {
    x: f64,
    y: f64,
}

/// `parse_points_str`: `x/y` list, validated to the unit square and strictly
/// increasing on the x axis after scaling to the LUT.
fn parse_points_str(s: &str, lut_size: usize) -> Result<Vec<KeyPoint>, i32> {
    let scale = (lut_size - 1) as f64;
    let mut points: Vec<KeyPoint> = Vec::new();
    let mut pos = 0usize;
    while pos < s.len() {
        let x = parse_double_at(s, &mut pos);
        if pos < s.len() {
            pos += 1;
        }
        let y = parse_double_at(s, &mut pos);
        if pos < s.len() {
            pos += 1;
        }
        if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
            return Err(EINVAL);
        }
        if let Some(last) = points.last() {
            if (last.x * scale) as i32 >= (x * scale) as i32 {
                return Err(EINVAL);
            }
        }
        points.push(KeyPoint { x, y });
    }
    Ok(points)
}

/// `CLIP()` in vf_curves.c for 8-bit: `av_clip_uint8` after C truncation of
/// the double to int.
fn clip8(v: f64) -> u16 {
    av_clip_uint8(v as i32) as u16
}

/// Natural cubic spline interpolation exactly as `interpolate()` in
/// vf_curves.c (8-bit LUT).
fn interpolate_spline(y: &mut [u16], points: &[KeyPoint]) {
    let lut_size = y.len();
    let scale = (lut_size - 1) as f64;
    let n = points.len();
    if n == 0 {
        for (i, v) in y.iter_mut().enumerate() {
            *v = i as u16;
        }
        return;
    }
    if n == 1 {
        let val = clip8(points[0].y * scale);
        y.fill(val);
        return;
    }

    let mut matrix = vec![[0f64; 3]; n];
    let mut h = vec![0f64; n - 1];
    let mut r = vec![0f64; n];

    // h(i) = x(i+1) - x(i)
    let mut i: i32 = -1;
    let mut xprev = 0.0;
    for p in points {
        if i != -1 {
            h[i as usize] = p.x - xprev;
        }
        xprev = p.x;
        i += 1;
    }

    // right-hand side
    for i in 1..n - 1 {
        r[i] = 6.0 * ((points[i + 1].y - points[i].y) / h[i]
            - (points[i].y - points[i - 1].y) / h[i - 1]);
    }

    // tridiagonal matrix
    matrix[0][1] = 1.0;
    matrix[n - 1][1] = 1.0;
    for i in 1..n - 1 {
        matrix[i][0] = h[i - 1];
        matrix[i][1] = 2.0 * (h[i - 1] + h[i]);
        matrix[i][2] = h[i];
    }

    // tridiagonal solving
    for i in 1..n {
        let den = matrix[i][1] - matrix[i][0] * matrix[i - 1][2];
        let k = if den != 0.0 { 1.0 / den } else { 1.0 };
        matrix[i][2] *= k;
        r[i] = (r[i] - matrix[i][0] * r[i - 1]) * k;
    }
    for i in (0..=n - 2).rev() {
        r[i] -= matrix[i][2] * r[i + 1];
    }

    // left padding
    let left = (points[0].x * scale) as i32;
    for v in y.iter_mut().take(left.max(0) as usize) {
        *v = clip8(points[0].y * scale);
    }

    // graph over the spline segments
    let mut k = 0usize;
    while k + 1 < n {
        let yc = points[k].y;
        let yn = points[k + 1].y;
        let a = yc;
        let b = (yn - yc) / h[k] - h[k] * r[k] / 2.0 - h[k] * (r[k + 1] - r[k]) / 6.0;
        let c = r[k] / 2.0;
        let dd = (r[k + 1] - r[k]) / (6.0 * h[k]);
        let x_start = (points[k].x * scale) as i32;
        let x_end = (points[k + 1].x * scale) as i32;
        for x in x_start..=x_end {
            // C: (x - x_start) * 1./scale  ==  ((x - x_start) * 1.) / scale
            let xx = (x - x_start) as f64 / scale;
            let yy = a + b * xx + c * xx * xx + dd * xx * xx * xx;
            y[x as usize] = clip8(yy * scale);
        }
        k += 1;
    }

    // right padding
    let start = (points[n - 1].x * scale) as i32;
    let val = clip8(points[n - 1].y * scale);
    for v in y.iter_mut().skip(start.max(0) as usize) {
        *v = val;
    }
}

/// The curves filter (`vf_curves.c`), 8-bit RGB formats.
pub struct CurvesFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    preset: i32,
    points: [Option<String>; 4],
    all: Option<String>,
    interp: i32,
    graph: [[u16; 256]; 4],
    rgba_map: [u8; 4],
    step: usize,
    format: i32,
    planar: bool,
    configured: bool,
}

impl CurvesFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            preset: 0,
            points: [None, None, None, None],
            all: None,
            interp: 0,
            graph: [[0u16; 256]; 4],
            rgba_map: [0, 1, 2, 3],
            step: 1,
            format: -1,
            planar: false,
            configured: false,
        };
        let positional = ["preset", "master", "red", "green", "blue", "all", "interp"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "preset" => s.preset = parse_preset(val)?,
                "master" | "m" => s.points[3] = Some(val.to_string()),
                "red" | "r" => s.points[0] = Some(val.to_string()),
                "green" | "g" => s.points[1] = Some(val.to_string()),
                "blue" | "b" => s.points[2] = Some(val.to_string()),
                "all" => s.all = Some(val.to_string()),
                "interp" => {
                    s.interp = match val.trim() {
                        "natural" => 0,
                        "pchip" => 1,
                        other => parse_i32(other)?,
                    };
                    if s.interp != 0 {
                        // PCHIP interpolation is not ported.
                        return Err(EINVAL);
                    }
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    /// `curves_init` + `config_input`: build the four 256-entry LUTs.
    fn build_graphs(&mut self) -> Result<(), i32> {
        let mut pts = self.points.clone();
        if let Some(all) = &self.all {
            for p in pts.iter_mut().take(3) {
                if p.is_none() {
                    *p = Some(all.clone());
                }
            }
        }
        if self.preset != 0 {
            let table = CURVES_PRESETS
                .get(self.preset as usize)
                .and_then(|t| *t)
                .ok_or(EINVAL)?;
            for i in 0..4 {
                if pts[i].is_none() {
                    if let Some(v) = table[i] {
                        pts[i] = Some(v.to_string());
                    }
                }
            }
        }
        let mut parsed: [Vec<KeyPoint>; 4] = Default::default();
        for i in 0..4 {
            if let Some(str_pts) = &pts[i] {
                parsed[i] = parse_points_str(str_pts, 256)?;
            }
            interpolate_spline(&mut self.graph[i], &parsed[i]);
        }
        if pts[3].is_some() {
            for i in 0..3 {
                for j in 0..256 {
                    self.graph[i][j] = self.graph[3][self.graph[i][j] as usize];
                }
            }
        }
        Ok(())
    }
}

fn parse_preset(s: &str) -> Result<i32, i32> {
    let name = strip_quotes(s).trim().to_ascii_lowercase();
    let idx = match name.as_str() {
        "none" => 0,
        "color_negative" => 1,
        "cross_process" => 2,
        "darker" => 3,
        "increase_contrast" => 4,
        "lighter" => 5,
        "linear_contrast" => 6,
        "medium_contrast" => 7,
        "negative" => 8,
        "strong_contrast" => 9,
        "vintage" => 10,
        other => parse_i32(other)? as usize,
    };
    if idx >= CURVES_PRESETS.len() {
        return Err(EINVAL);
    }
    Ok(idx as i32)
}

impl FilterInstance for CurvesFilter {
    fn name(&self) -> &str {
        "curves"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        let map = fill_rgba_map(&d)?;
        self.rgba_map = map;
        self.format = link.format;
        self.planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        self.step = (rustmpeg_util::av_get_padded_bits_per_pixel(link.format) >> 3) as usize;
        self.build_graphs()?;
        self.configured = true;
        Ok(())
    }

    fn filter_frame(&mut self, _link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(self.format).ok_or(AVERROR_INVALIDDATA)?;
        let r = self.rgba_map[0] as usize;
        let g = self.rgba_map[1] as usize;
        let b = self.rgba_map[2] as usize;
        let a = self.rgba_map[3] as usize;
        let step = self.step;
        let mut planes = Vec::new();
        let mut linesizes = Vec::new();
        if !self.planar {
            let pl = get_plane(&frame, 0, &d)?;
            let mut dst = vec![0u8; pl.linesize * pl.ph];
            for y in 0..pl.ph {
                let src_row = &pl.data[y * pl.linesize..];
                let dst_row = &mut dst[y * pl.linesize..];
                let mut x = 0usize;
                while x < pl.pw * step {
                    dst_row[x + r] = self.graph[0][src_row[x + r] as usize] as u8;
                    dst_row[x + g] = self.graph[1][src_row[x + g] as usize] as u8;
                    dst_row[x + b] = self.graph[2][src_row[x + b] as usize] as u8;
                    if step == 4 {
                        dst_row[x + a] = src_row[x + a];
                    }
                    x += step;
                }
            }
            planes.push(dst);
            linesizes.push(pl.linesize as i32);
        } else {
            for p in 0..plane_count(&d) {
                let pl = get_plane(&frame, p, &d)?;
                let mut dst = vec![0u8; pl.linesize * pl.ph];
                for y in 0..pl.ph {
                    let src_row = &pl.data[y * pl.linesize..y * pl.linesize + pl.pw];
                    let dst_row = &mut dst[y * pl.linesize..y * pl.linesize + pl.pw];
                    for x in 0..pl.pw {
                        let v = src_row[x] as usize;
                        dst_row[x] = if p == r {
                            self.graph[0][v] as u8
                        } else if p == g {
                            self.graph[1][v] as u8
                        } else if p == b {
                            self.graph[2][v] as u8
                        } else if p == a && step == 4 {
                            src_row[x]
                        } else {
                            src_row[x]
                        };
                    }
                }
                planes.push(dst);
                linesizes.push(pl.linesize as i32);
            }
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

/// `ff_fill_rgba_map` for RGB formats (component -> byte/plane index).
fn fill_rgba_map(d: &PixDesc) -> Result<[u8; 4], i32> {
    if d.flags & AV_PIX_FMT_FLAG_RGB == 0 {
        return Err(EINVAL);
    }
    let mut map = [0u8; 4];
    if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
        if d.nb_components != plane_count(d) as i32 {
            return Err(EINVAL);
        }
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
        let mut depthb = 0u32;
        for i in 0..d.nb_components.max(0) as usize {
            let db = ((d.comp[i].depth + 7) / 8) as u32;
            if depthb != 0 && depthb != db {
                return Err(-38);
            }
            if d.comp[i].offset as u32 % db != 0 {
                return Err(-38);
            }
            let pos = (d.comp[i].offset as u32 / db) as u8;
            had0 |= pos == 0;
            map[i] = pos;
            depthb = db;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    if map[0] == map[1] || map[1] == map[2] || map[2] == map[0] || map[0] == map[3]
        || map[1] == map[3] || map[2] == map[3]
    {
        return Err(EINVAL);
    }
    Ok(map)
}

// ------------------------------------------------------------------- blend

// enum BlendMode values from blend.h (option values must match upstream).
const BLEND_NORMAL: i32 = 0;
const BLEND_ADDITION: i32 = 1;
const BLEND_AND: i32 = 2;
const BLEND_AVERAGE: i32 = 3;
const BLEND_BURN: i32 = 4;
const BLEND_DARKEN: i32 = 5;
const BLEND_DIFFERENCE: i32 = 6;
const BLEND_GRAINEXTRACT: i32 = 7;
const BLEND_DIVIDE: i32 = 8;
const BLEND_DODGE: i32 = 9;
const BLEND_EXCLUSION: i32 = 10;
const BLEND_HARDLIGHT: i32 = 11;
const BLEND_LIGHTEN: i32 = 12;
const BLEND_MULTIPLY: i32 = 13;
const BLEND_NEGATION: i32 = 14;
const BLEND_OR: i32 = 15;
const BLEND_OVERLAY: i32 = 16;
const BLEND_PHOENIX: i32 = 17;
const BLEND_PINLIGHT: i32 = 18;
const BLEND_REFLECT: i32 = 19;
const BLEND_SCREEN: i32 = 20;
const BLEND_SOFTLIGHT: i32 = 21;
const BLEND_SUBTRACT: i32 = 22;
const BLEND_VIVIDLIGHT: i32 = 23;
const BLEND_XOR: i32 = 24;
const BLEND_HARDMIX: i32 = 25;
const BLEND_LINEARLIGHT: i32 = 26;
const BLEND_GLOW: i32 = 27;
const BLEND_GRAINMERGE: i32 = 28;
const BLEND_MULTIPLY128: i32 = 29;
const BLEND_HEAT: i32 = 30;
const BLEND_FREEZE: i32 = 31;
const BLEND_EXTREMITY: i32 = 32;
const BLEND_SOFTDIFFERENCE: i32 = 33;
const BLEND_GEOMETRIC: i32 = 34;
const BLEND_HARMONIC: i32 = 35;
const BLEND_BLEACH: i32 = 36;
const BLEND_STAIN: i32 = 37;
const BLEND_INTERPOLATE: i32 = 38;
const BLEND_HARDOVERLAY: i32 = 39;

const BLEND_MODE_NAMES: &[(&str, i32)] = &[
    ("normal", BLEND_NORMAL),
    ("addition", BLEND_ADDITION),
    ("and", BLEND_AND),
    ("average", BLEND_AVERAGE),
    ("burn", BLEND_BURN),
    ("darken", BLEND_DARKEN),
    ("difference", BLEND_DIFFERENCE),
    ("grainextract", BLEND_GRAINEXTRACT),
    ("divide", BLEND_DIVIDE),
    ("dodge", BLEND_DODGE),
    ("exclusion", BLEND_EXCLUSION),
    ("hardlight", BLEND_HARDLIGHT),
    ("lighten", BLEND_LIGHTEN),
    ("multiply", BLEND_MULTIPLY),
    ("negation", BLEND_NEGATION),
    ("or", BLEND_OR),
    ("overlay", BLEND_OVERLAY),
    ("phoenix", BLEND_PHOENIX),
    ("pinlight", BLEND_PINLIGHT),
    ("reflect", BLEND_REFLECT),
    ("screen", BLEND_SCREEN),
    ("softlight", BLEND_SOFTLIGHT),
    ("subtract", BLEND_SUBTRACT),
    ("vividlight", BLEND_VIVIDLIGHT),
    ("xor", BLEND_XOR),
    ("hardmix", BLEND_HARDMIX),
    ("linearlight", BLEND_LINEARLIGHT),
    ("glow", BLEND_GLOW),
    ("grainmerge", BLEND_GRAINMERGE),
    ("addition128", BLEND_GRAINMERGE),
    ("multiply128", BLEND_MULTIPLY128),
    ("heat", BLEND_HEAT),
    ("freeze", BLEND_FREEZE),
    ("extremity", BLEND_EXTREMITY),
    ("softdifference", BLEND_SOFTDIFFERENCE),
    ("geometric", BLEND_GEOMETRIC),
    ("harmonic", BLEND_HARMONIC),
    ("bleach", BLEND_BLEACH),
    ("stain", BLEND_STAIN),
    ("interpolate", BLEND_INTERPOLATE),
    ("hardoverlay", BLEND_HARDOVERLAY),
    ("difference128", BLEND_GRAINEXTRACT),
];

fn parse_blend_mode(s: &str) -> Result<i32, i32> {
    let t = strip_quotes(s).trim().to_ascii_lowercase();
    for (name, v) in BLEND_MODE_NAMES {
        if t == *name {
            return Ok(*v);
        }
    }
    let v = parse_i32(&t)?;
    if (0..=BLEND_HARDOVERLAY).contains(&v) {
        Ok(v)
    } else {
        Err(EINVAL)
    }
}

#[derive(Clone, Copy)]
struct BlendParam {
    mode: i32,
    opacity: f64,
}

/// `lrintf` (round to nearest even).
fn lrintf(v: f32) -> i32 {
    v.round_ties_even() as i32
}

/// C float -> `uint8_t` store: cvttss2si (truncation) then wrap.
fn c_cast_u8(v: f32) -> u8 {
    (v as i32) as u8
}

/// One pixel of a blend mode (`blend_modes.c` at DEPTH 8): the mode
/// expression, before opacity mixing.
fn blend_expr(mode: i32, a: u8, b: u8) -> i32 {
    const MAX: i32 = 255;
    const HALF: i32 = 128;
    let (aa, bb) = (a as i32, b as i32);
    let burn = |x: i32, y: i32| -> i32 {
        if x == 0 {
            x
        } else {
            (MAX - ((MAX - y) << 8) / x).max(0)
        }
    };
    let dodge = |x: i32, y: i32| -> i32 {
        if x == MAX {
            x
        } else {
            MAX.min((y << 8) / (MAX - x))
        }
    };
    match mode {
        BLEND_ADDITION => (aa + bb).min(MAX),
        BLEND_GRAINMERGE => av_clip_uint8(aa + bb - HALF) as i32,
        BLEND_AND => aa & bb,
        BLEND_AVERAGE => (aa + bb) / 2,
        BLEND_BURN => burn(aa, bb),
        BLEND_DARKEN => aa.min(bb),
        BLEND_DIFFERENCE => (aa - bb).abs(),
        BLEND_GRAINEXTRACT => av_clip_uint8(HALF + aa - bb) as i32,
        BLEND_DIVIDE => av_clip_uint8(if bb == 0 { MAX } else { MAX * aa / bb }) as i32,
        BLEND_DODGE => dodge(aa, bb),
        BLEND_EXCLUSION => aa + bb - 2 * aa * bb / MAX,
        BLEND_HARDLIGHT => {
            if bb < HALF {
                2 * ((bb * aa) / MAX)
            } else {
                MAX - 2 * ((MAX - bb) * (MAX - aa) / MAX)
            }
        }
        BLEND_LIGHTEN => aa.max(bb),
        BLEND_MULTIPLY => aa * bb / MAX,
        BLEND_NEGATION => MAX - (MAX - aa - bb).abs(),
        BLEND_OR => aa | bb,
        BLEND_OVERLAY => {
            if aa < HALF {
                2 * ((aa * bb) / MAX)
            } else {
                MAX - 2 * ((MAX - aa) * (MAX - bb) / MAX)
            }
        }
        BLEND_PHOENIX => aa.min(bb) - aa.max(bb) + MAX,
        BLEND_PINLIGHT => {
            if bb < HALF {
                aa.min(2 * bb)
            } else {
                aa.max(2 * (bb - HALF))
            }
        }
        BLEND_REFLECT => {
            if bb == MAX {
                bb
            } else {
                MAX.min(aa * aa / (MAX - bb))
            }
        }
        BLEND_SCREEN => MAX - ((MAX - aa) * (MAX - bb) / MAX),
        BLEND_SOFTLIGHT => av_clip_uint8(
            aa * aa / MAX + 2 * (bb * ((aa * (MAX - aa)) / MAX) / MAX),
        ) as i32,
        BLEND_SUBTRACT => (aa - bb).max(0),
        BLEND_VIVIDLIGHT => {
            if aa < HALF {
                burn(2 * aa, bb)
            } else {
                dodge(2 * (aa - HALF), bb)
            }
        }
        BLEND_XOR => aa ^ bb,
        BLEND_HARDMIX => {
            if aa < MAX - bb {
                0
            } else {
                MAX
            }
        }
        BLEND_LINEARLIGHT => av_clip_uint8(if bb < HALF {
            bb + 2 * aa - MAX
        } else {
            bb + 2 * (aa - HALF)
        }) as i32,
        BLEND_GLOW => {
            if aa == MAX {
                aa
            } else {
                MAX.min(bb * bb / (MAX - aa))
            }
        }
        BLEND_MULTIPLY128 => {
            let x = ((aa - HALF) * bb) as f32 / 32.0f32 + HALF as f32;
            av_clip_uint8(x as i32) as i32
        }
        BLEND_HEAT => {
            if aa == 0 {
                0
            } else {
                MAX - (((MAX - bb) * (MAX - bb)) / aa).min(MAX)
            }
        }
        BLEND_FREEZE => {
            if bb == 0 {
                0
            } else {
                MAX - (((MAX - aa) * (MAX - aa)) / bb).min(MAX)
            }
        }
        BLEND_EXTREMITY => (MAX - aa - bb).abs(),
        BLEND_SOFTDIFFERENCE => av_clip_uint8(if aa > bb {
            if bb == MAX {
                0
            } else {
                (aa - bb) * MAX / (MAX - bb)
            }
        } else if bb == 0 {
            0
        } else {
            (bb - aa) * MAX / bb
        }) as i32,
        BLEND_GEOMETRIC => lrintf((((aa as u32) * (bb as u32)) as f32).sqrt()),
        BLEND_HARMONIC => {
            if aa == 0 && bb == 0 {
                0
            } else {
                (2i64 * aa as i64 * bb as i64 / (aa as i64 + bb as i64)) as i32
            }
        }
        BLEND_BLEACH => (MAX - bb) + (MAX - aa) - MAX,
        BLEND_STAIN => 2 * MAX - aa - bb,
        BLEND_INTERPOLATE => {
            let ca = (aa as f64 * std::f64::consts::PI / MAX as f64) as f32;
            let cb = (bb as f64 * std::f64::consts::PI / MAX as f64) as f32;
            lrintf(MAX as f32 * (2.0f32 - ca.cos() - cb.cos()) * 0.25f32)
        }
        BLEND_HARDOVERLAY => {
            if aa == MAX {
                MAX
            } else {
                MAX.min(
                    (MAX * bb / (2 * MAX - 2 * aa)) * i32::from(aa > HALF)
                        + (2 * aa * bb / MAX) * i32::from(aa <= HALF),
                )
            }
        }
        _ => bb, // BLEND_NORMAL is handled by the caller
    }
}

/// One plane of the blend: the C `fn()` wrapper (opacity mixing).
fn blend_plane(
    mode: i32,
    opacity: f64,
    top: &[u8],
    top_ls: usize,
    bottom: &[u8],
    bottom_ls: usize,
    dst: &mut [u8],
    dst_ls: usize,
    width: usize,
    height: usize,
) {
    let op = opacity as f32;
    // ff_blend_init() special cases
    if opacity == 0.0 && mode != BLEND_NORMAL {
        for y in 0..height {
            dst[y * dst_ls..y * dst_ls + width]
                .copy_from_slice(&top[y * top_ls..y * top_ls + width]);
        }
        return;
    }
    if mode == BLEND_NORMAL {
        if opacity == 1.0 {
            for y in 0..height {
                dst[y * dst_ls..y * dst_ls + width]
                    .copy_from_slice(&top[y * top_ls..y * top_ls + width]);
            }
            return;
        }
        if opacity == 0.0 {
            for y in 0..height {
                dst[y * dst_ls..y * dst_ls + width]
                    .copy_from_slice(&bottom[y * bottom_ls..y * bottom_ls + width]);
            }
            return;
        }
        for y in 0..height {
            for x in 0..width {
                let t = top[y * top_ls + x] as f32;
                let b = bottom[y * bottom_ls + x] as f32;
                dst[y * dst_ls + x] = c_cast_u8(t * op + b * (1.0f32 - op));
            }
        }
        return;
    }
    for y in 0..height {
        for x in 0..width {
            let t = top[y * top_ls + x];
            let b = bottom[y * bottom_ls + x];
            let e = blend_expr(mode, t, b);
            let v = t as f32 + ((e - t as i32) as f32) * op;
            dst[y * dst_ls + x] = c_cast_u8(v);
        }
    }
}

/// The blend filter (`vf_blend.c`). Two inputs: `top` (input 0) and
/// `bottom` (input 1).
pub struct BlendFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    params: [BlendParam; 4],
    all_mode: i32,
    all_opacity: f64,
    format: i32,
    width: i32,
    height: i32,
    configured: bool,
    prev: Option<AVFrame>,
}

impl BlendFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![
                FilterPad::new("top", MEDIA_VIDEO),
                FilterPad::new("bottom", MEDIA_VIDEO),
            ],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            params: [
                BlendParam {
                    mode: BLEND_NORMAL,
                    opacity: 1.0,
                },
                BlendParam {
                    mode: BLEND_NORMAL,
                    opacity: 1.0,
                },
                BlendParam {
                    mode: BLEND_NORMAL,
                    opacity: 1.0,
                },
                BlendParam {
                    mode: BLEND_NORMAL,
                    opacity: 1.0,
                },
            ],
            all_mode: -1,
            all_opacity: 1.0,
            format: -1,
            width: 0,
            height: 0,
            configured: false,
            prev: None,
        };
        let positional = [
            "c0_mode",
            "c1_mode",
            "c2_mode",
            "c3_mode",
            "all_mode",
            "c0_expr",
            "c1_expr",
            "c2_expr",
            "c3_expr",
            "all_expr",
            "c0_opacity",
            "c1_opacity",
            "c2_opacity",
            "c3_opacity",
            "all_opacity",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "c0_mode" => s.params[0].mode = parse_blend_mode(val)?,
                "c1_mode" => s.params[1].mode = parse_blend_mode(val)?,
                "c2_mode" => s.params[2].mode = parse_blend_mode(val)?,
                "c3_mode" => s.params[3].mode = parse_blend_mode(val)?,
                "all_mode" => s.all_mode = parse_blend_mode(val)?,
                "c0_opacity" => s.params[0].opacity = parse_f64(val)?,
                "c1_opacity" => s.params[1].opacity = parse_f64(val)?,
                "c2_opacity" => s.params[2].opacity = parse_f64(val)?,
                "c3_opacity" => s.params[3].opacity = parse_f64(val)?,
                "all_opacity" => s.all_opacity = parse_f64(val)?,
                "c0_expr" | "c1_expr" | "c2_expr" | "c3_expr" | "all_expr" => {
                    // Expression blending is not ported.
                    return Err(EINVAL);
                }
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        for p in &s.params {
            if !(0.0..=1.0).contains(&p.opacity) {
                return Err(EINVAL);
            }
        }
        if !(0.0..=1.0).contains(&s.all_opacity) {
            return Err(EINVAL);
        }
        Ok(Box::new(s))
    }

    fn param_for_plane(&self, plane: usize) -> BlendParam {
        let mut p = self.params[plane.min(3)];
        if self.all_mode >= 0 {
            p.mode = self.all_mode;
        }
        if self.all_opacity < 1.0 {
            p.opacity = self.all_opacity;
        }
        p
    }

    /// Two-input entry point: blend `top` (input 0) with `bottom` (input 1).
    pub fn filter_pair(&mut self, top: &AVFrame, bottom: &AVFrame) -> Result<AVFrame, i32> {
        if top.width != bottom.width || top.height != bottom.height {
            return Err(EINVAL);
        }
        if top.format != bottom.format {
            return Err(EINVAL);
        }
        let d = av_pix_fmt_desc_get(top.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.comp[0].depth != 8 || d.flags & AV_PIX_FMT_FLAG_BE != 0 {
            return Err(EINVAL);
        }
        // upstream pix_fmts are planar (or gray): the C sample loop advances
        // one element per "pixel", which only matches packed RGB for 1 plane
        // of 1 component.
        if d.flags & AV_PIX_FMT_FLAG_PLANAR == 0 && d.nb_components != 1 {
            return Err(EINVAL);
        }
        let nb_planes = av_pix_fmt_count_planes(top.format).map_err(|_| AVERROR_INVALIDDATA)?
            as usize;
        let hsub = d.log2_chroma_w;
        let vsub = d.log2_chroma_h;
        let mut planes = Vec::new();
        let mut linesizes = Vec::new();
        for plane in 0..nb_planes {
            let hs = if plane == 1 || plane == 2 { hsub } else { 0 };
            let vs = if plane == 1 || plane == 2 { vsub } else { 0 };
            let outw = ceil_rshift(top.width, hs) as usize;
            let outh = ceil_rshift(top.height, vs) as usize;
            let tp = get_plane(top, plane, &d)?;
            let bp = get_plane(bottom, plane, &d)?;
            let mut dst = vec![0u8; outw * outh];
            let param = self.param_for_plane(plane);
            blend_plane(
                param.mode,
                param.opacity,
                tp.data,
                tp.linesize,
                bp.data,
                bp.linesize,
                &mut dst,
                outw,
                outw,
                outh,
            );
            planes.push(dst);
            linesizes.push(outw as i32);
        }
        Ok(make_video_output(
            top,
            top.width,
            top.height,
            planes,
            &linesizes,
        ))
    }
}

impl FilterInstance for BlendFilter {
    fn name(&self) -> &str {
        "blend"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }

    fn configure(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        if d.comp[0].depth != 8 {
            return Err(EINVAL);
        }
        self.format = link.format;
        self.width = link.w;
        self.height = link.h;
        self.configured = true;
        Ok(())
    }

    /// Single-input (`tblend`-like) path: blend the frame with the previous
    /// one; the first frame passes through.
    fn filter_frame(&mut self, link: &Link, frame: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            self.configure(link)?;
        }
        let out = match self.prev.take() {
            None => frame.clone_ref(),
            Some(prev) => self.filter_pair(&frame, &prev)?,
        };
        self.prev = Some(frame);
        Ok(out)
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
        "rotate" => Ok(RotateFilter::parse(args)? as Box<dyn FilterInstance>),
        "perspective" => Ok(PerspectiveFilter::parse(args)? as Box<dyn FilterInstance>),
        "curves" => Ok(CurvesFilter::parse(args)? as Box<dyn FilterInstance>),
        "blend" => Ok(BlendFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str, names: &[&str], vals: &[f64]) -> f64 {
        let e = Expr::parse(s, names, 0).unwrap();
        let mut st = [0f64; 10];
        e.eval(vals, &mut st)
    }

    #[test]
    fn expr_grammar_matches_eval_c() {
        assert_eq!(ev("1+2*3", &[], &[]), 7.0);
        assert_eq!(ev("(1+2)*3", &[], &[]), 9.0);
        // '^' is left-associative in eval.c
        assert_eq!(ev("2^3^2", &[], &[]), 64.0);
        // the sign is applied after the power
        assert_eq!(ev("-2^2", &[], &[]), -4.0);
        assert!(ev("1/0", &[], &[]).is_infinite());
        assert_eq!(ev("PI", &[], &[]), std::f64::consts::PI);
        assert_eq!(ev("max(3,1+2)", &[], &[]), 3.0);
        assert_eq!(ev("if(1,7,9)", &[], &[]), 7.0);
        assert_eq!(ev("clip(9,0,5)", &[], &[]), 5.0);
        assert_eq!(ev("bitand(6,3)", &[], &[]), 2.0);
    }

    #[test]
    fn rotate_option_parsing() {
        let f = RotateFilter::parse("").unwrap();
        assert_eq!(f.angle_str, "0");
        assert_eq!(f.outw_str, "iw");
        assert!(f.use_bilinear);
        let f = RotateFilter::parse("PI/2:32:16:none:0").unwrap();
        assert_eq!(f.angle_str, "PI/2");
        assert_eq!(f.outw_str, "32");
        assert_eq!(f.outh_str, "16");
        assert!(!f.fillcolor_enable);
        assert!(!f.use_bilinear);
        let f = RotateFilter::parse("ow=rotw(PI/4):oh=roth(PI/4)").unwrap();
        assert_eq!(f.outw_str, "rotw(PI/4)");
        assert_eq!(f.outh_str, "roth(PI/4)");
    }

    #[test]
    fn int_sin_values() {
        assert_eq!(int_sin(0), 0);
        assert_eq!(int_sin(INT_PI / 4), 46341);
        assert_eq!(int_sin(INT_PI / 2), 65536);
        assert_eq!(int_sin(INT_PI), 0);
    }

    #[test]
    fn curves_identity_and_spline() {
        let mut y = [0u16; 256];
        interpolate_spline(&mut y, &[]);
        assert!((0..256).all(|i| y[i] == i as u16));
        // master "0/0 0.3/0.8 1/1" at two indices (C double arithmetic)
        let pts = parse_points_str("0/0 0.3/0.8 1/1", 256).unwrap();
        let mut m = [0u16; 256];
        interpolate_spline(&mut m, &pts);
        assert_eq!(m[73], 196);
        assert_eq!(m[74], 199);
        assert_eq!(m[255], 255);
        // invalid: non-increasing x after scaling
        assert!(parse_points_str("0.5/0 0.5/1", 256).is_err());
        assert!(parse_points_str("0/0 1.5/1", 256).is_err());
    }

    #[test]
    fn blend_mode_math() {
        assert_eq!(blend_expr(BLEND_ADDITION, 200, 100), 255);
        assert_eq!(blend_expr(BLEND_MULTIPLY, 128, 128), 64);
        assert_eq!(blend_expr(BLEND_SCREEN, 128, 128), 192);
        assert_eq!(blend_expr(BLEND_OVERLAY, 100, 200), 156);
        assert_eq!(blend_expr(BLEND_DIFFERENCE, 10, 200), 190);
        assert_eq!(blend_expr(BLEND_XOR, 0xF0, 0x0F), 255);
        assert_eq!(blend_expr(BLEND_AVERAGE, 100, 201), 150);
        assert_eq!(blend_expr(BLEND_HARDOVERLAY, 255, 30), 255);
        assert_eq!(blend_expr(BLEND_GRAINMERGE, 200, 100), 172);
    }

    #[test]
    fn draw_color_black_yuv420p() {
        let d = av_pix_fmt_desc_get(AV_PIX_FMT_YUV420P).unwrap();
        let c = draw_color_bytes(&d, [0, 0, 0, 255]);
        assert_eq!(c[0][0], 16);
        assert_eq!(c[1][0], 128);
        assert_eq!(c[2][0], 128);
    }

    #[test]
    fn perspective_coeff_table() {
        let mut coeff = [[0i32; 4]; SUB_PIXELS as usize];
        for i in 0..SUB_PIXELS as usize {
            let dd = i as f64 / SUB_PIXELS as f64;
            let mut temp = [0f64; 4];
            for j in 0..4 {
                temp[j] = get_coeff(j as f64 - dd - 1.0);
            }
            let mut sum = 0.0;
            for t in temp {
                sum += t;
            }
            for j in 0..4 {
                coeff[i][j] = lrint((1 << COEFF_BITS) as f64 * temp[j] / sum) as i32;
            }
        }
        // central row of the kernel table
        assert_eq!(coeff[0], [0, 2048, 0, 0]);
        assert_eq!(coeff[1], [-5, 2048, 5, 0]);
    }
}