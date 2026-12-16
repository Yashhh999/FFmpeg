//! `av_expr` expression engine (`libavutil/eval.c`), used by the `noise`
//! bitstream filter.
//!
//! Self-contained port of the grammar, precedence, SI suffixes, `st`/`ld`
//! state and SFC64 `random()` of `libavutil/eval.c` (same code as the
//! workspace's filter expression port, kept local so this crate has no
//! dependency on an actively developed sibling crate).
//!
//! Two ordering details follow the C `default:` case exactly: both operands
//! of a binary node are evaluated before the operation (`st()` therefore
//! evaluates its value before resetting the PRNG counter), and `print()`
//! evaluates its level argument for its side effects. `time()` returns 0
//! (wall clock is not reproducible; documented limit).

use rustmpeg_util::av_gcd;

const EINVAL: i32 = -22;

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

// ------------------------------------------------------ expression engine

/// SFC64 PRNG (`libavutil/sfc64.h`), used by `random()`/`randomi()`.
#[derive(Clone, Copy, Default)]
struct Sfc64 {
    a: u64,
    b: u64,
    c: u64,
    counter: u64,
}

impl Sfc64 {
    fn get(&mut self) -> u64 {
        let tmp = self
            .a
            .wrapping_add(self.b)
            .wrapping_add(self.counter);
        self.counter = self.counter.wrapping_add(1);
        self.a = self.b ^ (self.b >> 11);
        self.b = self.c.wrapping_add(self.c << 3);
        self.c = (self.c << 24 | self.c >> 40).wrapping_add(tmp);
        tmp
    }

    fn init(&mut self, seed: u64, rounds: i32) {
        self.a = seed;
        self.b = seed;
        self.c = seed;
        self.counter = 1;
        for _ in 0..rounds {
            self.get();
        }
    }
}

/// `AVExprRoot` mutable state: 10 scratch variables + PRNG states.
#[derive(Clone, Default)]
struct EvalState {
    var: [f64; 10],
    prng: [Sfc64; 10],
}

#[derive(Clone, Copy)]
enum Fun0 {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Log,
    Abs,
}

impl Fun0 {
    fn apply(self, x: f64) -> f64 {
        match self {
            Fun0::Sin => x.sin(),
            Fun0::Cos => x.cos(),
            Fun0::Tan => x.tan(),
            Fun0::Asin => x.asin(),
            Fun0::Acos => x.acos(),
            Fun0::Atan => x.atan(),
            Fun0::Sinh => x.sinh(),
            Fun0::Cosh => x.cosh(),
            Fun0::Tanh => x.tanh(),
            Fun0::Exp => x.exp(),
            Fun0::Log => x.ln(),
            Fun0::Abs => x.abs(),
        }
    }
}

#[derive(Clone, Copy)]
enum UnOp {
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
enum BinOp {
    Mod,
    Max,
    Min,
    Eq,
    Gt,
    Gte,
    Lt,
    Lte,
    Pow,
    Mul,
    Div,
    Add,
    Last,
    Hypot,
    Gcd,
    Atan2,
    BitAnd,
    BitOr,
}

enum ExprNode {
    Value(f64),
    ConstRef(usize),
    Func0(Fun0, Box<ExprNode>),
    Unary(UnOp, Box<ExprNode>),
    Neg(Box<ExprNode>),
    Binary(BinOp, Box<ExprNode>, Box<ExprNode>),
    If(Box<ExprNode>, Box<ExprNode>, Option<Box<ExprNode>>),
    IfNot(Box<ExprNode>, Box<ExprNode>, Option<Box<ExprNode>>),
    Clip(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
    Between(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
    Lerp(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
    St(Box<ExprNode>, Box<ExprNode>),
    Ld(Box<ExprNode>),
    Random(Box<ExprNode>),
    Randomi(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>),
    While(Box<ExprNode>, Box<ExprNode>),
    Taylor(Box<ExprNode>, Box<ExprNode>, Option<Box<ExprNode>>),
    Root(Box<ExprNode>, Box<ExprNode>),
    Print(Box<ExprNode>, Option<Box<ExprNode>>),
    Time,
}

fn eval_node(n: &ExprNode, cv: &[f64], st: &mut EvalState) -> f64 {
    match n {
        ExprNode::Value(v) => *v,
        ExprNode::ConstRef(i) => cv.get(*i).copied().unwrap_or(f64::NAN),
        ExprNode::Func0(f, x) => f.apply(eval_node(x, cv, st)),
        ExprNode::Unary(op, x) => {
            let v = eval_node(x, cv, st);
            match op {
                UnOp::Squish => 1.0 / (1.0 + (4.0 * v).exp()),
                UnOp::Gauss => (-v * v / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt(),
                UnOp::IsNan => f64::from(u8::from(v.is_nan())),
                UnOp::IsInf => f64::from(u8::from(v.is_infinite())),
                UnOp::Floor => v.floor(),
                UnOp::Ceil => v.ceil(),
                UnOp::Trunc => v.trunc(),
                UnOp::Round => v.round(),
                UnOp::Sqrt => v.sqrt(),
                UnOp::Not => f64::from(u8::from(v == 0.0)),
                UnOp::Sgn => {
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
        ExprNode::Neg(x) => -eval_node(x, cv, st),
        ExprNode::Binary(op, a, b) => {
            let d = eval_node(a, cv, st);
            let d2 = eval_node(b, cv, st);
            match op {
                BinOp::Mod => d - (if d2 != 0.0 { d / d2 } else { d * f64::INFINITY }).floor() * d2,
                BinOp::Max => {
                    if d > d2 {
                        d
                    } else {
                        d2
                    }
                }
                BinOp::Min => {
                    if d < d2 {
                        d
                    } else {
                        d2
                    }
                }
                BinOp::Eq => f64::from(u8::from(d == d2)),
                BinOp::Gt => f64::from(u8::from(d > d2)),
                BinOp::Gte => f64::from(u8::from(d >= d2)),
                BinOp::Lt => f64::from(u8::from(d < d2)),
                BinOp::Lte => f64::from(u8::from(d <= d2)),
                BinOp::Pow => d.powf(d2),
                BinOp::Mul => d * d2,
                BinOp::Div => {
                    if d2 != 0.0 {
                        d / d2
                    } else {
                        d * f64::INFINITY
                    }
                }
                BinOp::Add => d + d2,
                BinOp::Last => d2,
                BinOp::Hypot => d.hypot(d2),
                BinOp::Gcd => av_gcd(d as i64, d2 as i64) as f64,
                BinOp::Atan2 => d.atan2(d2),
                BinOp::BitAnd => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        // `long` is 32-bit in the reference (Windows) build.
                        ((d as i32) & (d2 as i32)) as f64
                    }
                }
                BinOp::BitOr => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        ((d as i32) | (d2 as i32)) as f64
                    }
                }
            }
        }
        ExprNode::If(c, a, b) => {
            if eval_node(c, cv, st) != 0.0 {
                eval_node(a, cv, st)
            } else if let Some(b) = b {
                eval_node(b, cv, st)
            } else {
                0.0
            }
        }
        ExprNode::IfNot(c, a, b) => {
            if eval_node(c, cv, st) == 0.0 {
                eval_node(a, cv, st)
            } else if let Some(b) = b {
                eval_node(b, cv, st)
            } else {
                0.0
            }
        }
        ExprNode::Clip(x, mn, mx) => {
            let x = eval_node(x, cv, st);
            let mn = eval_node(mn, cv, st);
            let mx = eval_node(mx, cv, st);
            if mn.is_nan() || mx.is_nan() || x.is_nan() || mn > mx {
                f64::NAN
            } else {
                av_clipd(x, mn, mx)
            }
        }
        ExprNode::Between(x, mn, mx) => {
            let d = eval_node(x, cv, st);
            f64::from(u8::from(
                d >= eval_node(mn, cv, st) && d <= eval_node(mx, cv, st),
            ))
        }
        ExprNode::Lerp(v0, v1, f) => {
            let v0 = eval_node(v0, cv, st);
            let v1 = eval_node(v1, cv, st);
            let f = eval_node(f, cv, st);
            v0 + (v1 - v0) * f
        }
        ExprNode::St(i, v) => {
            // C evaluates d = param[0] and d2 = param[1] before the switch.
            let d = eval_node(i, cv, st);
            let d2 = eval_node(v, cv, st);
            let index = av_clip(d, 0, 9) as usize;
            st.prng[index].counter = 0;
            st.var[index] = d2;
            d2
        }
        ExprNode::Ld(i) => {
            let index = av_clip(eval_node(i, cv, st), 0, 9) as usize;
            st.var[index]
        }
        ExprNode::Random(i) => {
            let idx = av_clip(eval_node(i, cv, st), 0, 9) as usize;
            let s = &mut st.prng[idx];
            if s.counter == 0 {
                let seed = if st.var[idx].is_nan() {
                    0u64
                } else {
                    st.var[idx] as u64
                };
                s.init(seed, 12);
            }
            let r = s.get();
            st.var[idx] = r as f64;
            r as f64 * (1.0 / u64::MAX as f64)
        }
        ExprNode::Randomi(i, mn, mx) => {
            let min = eval_node(mn, cv, st);
            let max = eval_node(mx, cv, st);
            let idx = av_clip(eval_node(i, cv, st), 0, 9) as usize;
            let s = &mut st.prng[idx];
            if s.counter == 0 {
                let seed = if st.var[idx].is_nan() {
                    0u64
                } else {
                    st.var[idx] as u64
                };
                s.init(seed, 12);
            }
            let r = s.get();
            st.var[idx] = r as f64;
            min + (max - min) * r as f64 / u64::MAX as f64
        }
        ExprNode::While(c, b) => {
            let mut d = f64::NAN;
            while eval_node(c, cv, st) != 0.0 {
                d = eval_node(b, cv, st);
            }
            d
        }
        ExprNode::Taylor(f, x, id) => {
            let mut t = 1.0;
            let mut d = 0.0;
            let x = eval_node(x, cv, st);
            let id = match id {
                Some(e) => av_clip(eval_node(e, cv, st), 0, 9) as usize,
                None => 0,
            };
            let var0 = st.var[id];
            for i in 0..1000 {
                let ld = d;
                st.var[id] = i as f64;
                let v = eval_node(f, cv, st);
                d += t * v;
                if ld == d && v != 0.0 {
                    break;
                }
                t *= x / (i + 1) as f64;
            }
            st.var[id] = var0;
            d
        }
        ExprNode::Root(f, x_max) => {
            let var0 = st.var[0];
            let x_max = eval_node(x_max, cv, st);
            let mut low = -1.0;
            let mut high = -1.0;
            let mut low_v = -f64::MAX;
            let mut high_v = f64::MAX;
            for i in -1..1024 {
                if i < 255 {
                    let rev = ((i & 255) as u8).reverse_bits() as f64;
                    st.var[0] = rev * x_max / 255.0;
                } else {
                    st.var[0] = x_max * 0.9f64.powi(i - 255);
                    if i & 1 != 0 {
                        st.var[0] *= -1.0;
                    }
                    if i & 2 != 0 {
                        st.var[0] += low;
                    } else {
                        st.var[0] += high;
                    }
                }
                let v = eval_node(f, cv, st);
                if v <= 0.0 && v > low_v {
                    low = st.var[0];
                    low_v = v;
                }
                if v >= 0.0 && v < high_v {
                    high = st.var[0];
                    high_v = v;
                }
                if low >= 0.0 && high >= 0.0 {
                    for _ in 0..1000 {
                        st.var[0] = (low + high) * 0.5;
                        if low == st.var[0] || high == st.var[0] {
                            break;
                        }
                        let v = eval_node(f, cv, st);
                        if v <= 0.0 {
                            low = st.var[0];
                        }
                        if v >= 0.0 {
                            high = st.var[0];
                        }
                        if v.is_nan() {
                            low = v;
                            high = v;
                            break;
                        }
                    }
                    break;
                }
            }
            st.var[0] = var0;
            if -low_v < high_v { low } else { high }
        }
        ExprNode::Print(x, level) => {
            let x = eval_node(x, cv, st);
            if let Some(level) = level {
                // av_clip(eval_expr(level), INT_MIN, INT_MAX): evaluate for
                // its side effects; logging is the caller's concern.
                let _ = eval_node(level, cv, st);
            }
            x
        }
        ExprNode::Time => 0.0,
    }
}

fn av_clip(a: f64, amin: i32, amax: i32) -> i32 {
    // C converts the double argument to int before clipping (truncation).
    let a = a as i32;
    a.clamp(amin, amax)
}

const EXPR_CONSTANTS: &[(&str, f64)] = &[
    ("E", std::f64::consts::E),
    ("PI", std::f64::consts::PI),
    ("PHI", 1.618_033_988_749_894_8),
    ("QP2LAMBDA", 32.0),
];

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

fn si_prefix(c: u8) -> (i8, f64, f64) {
    // (exponent, binary multiplier, decimal multiplier)
    match c {
        b'y' => (-24, 8.271806125530276749e-25, 1e-24),
        b'z' => (-21, 8.4703294725430034e-22, 1e-21),
        b'a' => (-18, 8.6736173798840355e-19, 1e-18),
        b'f' => (-15, 8.8817841970012523e-16, 1e-15),
        b'p' => (-12, 9.0949470177292824e-13, 1e-12),
        b'n' => (-9, 9.3132257461547852e-10, 1e-9),
        b'u' => (-6, 9.5367431640625e-7, 1e-6),
        b'm' => (-3, 9.765625e-4, 1e-3),
        b'c' => (-2, 9.8431332023036951e-3, 1e-2),
        b'd' => (-1, 9.921256574801246e-2, 1e-1),
        b'h' => (2, 1.0159366732596479e2, 1e2),
        b'k' | b'K' => (3, 1.024e3, 1e3),
        b'M' => (6, 1.048576e6, 1e6),
        b'G' => (9, 1.073741824e9, 1e9),
        b'T' => (12, 1.099511627776e12, 1e12),
        b'P' => (15, 1.125899906842624e15, 1e15),
        b'E' => (18, 1.152921504606847e18, 1e18),
        b'Z' => (21, 1.1805916207174113e21, 1e21),
        b'Y' => (24, 1.2089258196146292e24, 1e24),
        _ => (0, 1.0, 1.0),
    }
}

/// `av_strtod`: strtod plus hex, SI postfix and dB handling.
fn av_strtod(s: &str, pos: &mut usize) -> f64 {
    let b = s.as_bytes();
    let mut d: f64;
    let mut next: usize;
    // Hex integer form (strtoul base 16).
    if b.get(*pos) == Some(&b'0') && matches!(b.get(*pos + 1), Some(b'x') | Some(b'X')) {
        let mut j = *pos + 2;
        while j < b.len() && b[j].is_ascii_hexdigit() {
            j += 1;
        }
        if j > *pos + 2 {
            d = u64::from_str_radix(&s[*pos + 2..j], 16).unwrap_or(0) as f64;
            next = j;
        } else {
            return 0.0;
        }
    } else {
        // Longest prefix accepted by strtod.
        let rest = &s[*pos..];
        let mut parsed: Option<(f64, usize)> = None;
        for end in (1..=rest.len()).rev() {
            if !rest.is_char_boundary(end) {
                continue;
            }
            if let Ok(v) = rest[..end].parse::<f64>() {
                parsed = Some((v, end));
                break;
            }
        }
        let Some((v, len)) = parsed else {
            return 0.0;
        };
        d = v;
        next = *pos + len;
    }
    if b.get(next) == Some(&b'd') && b.get(next + 1) == Some(&b'B') {
        d = 10f64.powf(d / 20.0);
        next += 2;
    } else if let Some(&c) = b.get(next) {
        if c.is_ascii() && (b'E'..=b'z').contains(&c) {
            let (exp, bin, dec) = si_prefix(c);
            if exp != 0 {
                if b.get(next + 1) == Some(&b'i') {
                    d *= bin;
                    next += 2;
                } else {
                    d *= dec;
                    next += 1;
                }
            }
        }
    }
    if b.get(next) == Some(&b'B') {
        d *= 8.0;
        next += 1;
    }
    *pos = next;
    d
}

struct ExprParser<'a> {
    s: &'a str,
    pos: usize,
    depth: i32,
}

impl<'a> ExprParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.pos).copied()
    }

    fn parse_expr(&mut self, names: &[&str]) -> Result<ExprNode, i32> {
        if self.depth <= 0 {
            return Err(EINVAL);
        }
        self.depth -= 1;
        let mut e0 = self.parse_subexpr(names)?;
        while self.peek() == Some(b';') {
            self.pos += 1;
            let e2 = self.parse_subexpr(names)?;
            e0 = ExprNode::Binary(BinOp::Last, Box::new(e0), Box::new(e2));
        }
        self.depth += 1;
        Ok(e0)
    }

    fn parse_subexpr(&mut self, names: &[&str]) -> Result<ExprNode, i32> {
        let mut e0 = self.parse_term(names)?;
        // The sign is consumed by parse_term -> parse_factor -> parse_pow
        // (eval.c does not advance past it here).
        while matches!(self.peek(), Some(b'+') | Some(b'-')) {
            let e2 = self.parse_term(names)?;
            e0 = ExprNode::Binary(BinOp::Add, Box::new(e0), Box::new(e2));
        }
        Ok(e0)
    }

    fn parse_term(&mut self, names: &[&str]) -> Result<ExprNode, i32> {
        let mut e0 = self.parse_factor(names)?;
        while matches!(self.peek(), Some(b'*') | Some(b'/')) {
            let mul = self.peek() == Some(b'*');
            self.pos += 1;
            let e2 = self.parse_factor(names)?;
            e0 = ExprNode::Binary(
                if mul { BinOp::Mul } else { BinOp::Div },
                Box::new(e0),
                Box::new(e2),
            );
        }
        Ok(e0)
    }

    fn parse_factor(&mut self, names: &[&str]) -> Result<ExprNode, i32> {
        let (mut e0, sign) = self.parse_db(names)?;
        while self.peek() == Some(b'^') {
            self.pos += 1;
            let (e2, sign2) = self.parse_db(names)?;
            let e2 = if sign2 < 0 {
                ExprNode::Neg(Box::new(e2))
            } else {
                e2
            };
            e0 = ExprNode::Binary(BinOp::Pow, Box::new(e0), Box::new(e2));
        }
        if sign < 0 {
            e0 = ExprNode::Neg(Box::new(e0));
        }
        Ok(e0)
    }

    fn parse_db(&mut self, names: &[&str]) -> Result<(ExprNode, i32), i32> {
        if self.peek() == Some(b'-') {
            let mut next = self.pos;
            let _ = av_strtod(self.s, &mut next);
            let b = self.s.as_bytes();
            if next != self.pos && b.get(next) == Some(&b'd') && b.get(next + 1) == Some(&b'B') {
                let e = self.parse_primary(names)?;
                return Ok((e, 0));
            }
        }
        self.parse_pow(names)
    }

    fn parse_pow(&mut self, names: &[&str]) -> Result<(ExprNode, i32), i32> {
        let sign = match self.peek() {
            Some(b'+') => 1,
            Some(b'-') => -1,
            _ => 0,
        };
        if sign != 0 {
            self.pos += 1;
        }
        let e = self.parse_primary(names)?;
        Ok((e, sign))
    }

    fn parse_primary(&mut self, names: &[&str]) -> Result<ExprNode, i32> {
        // number
        if let Some(&c) = self.s.as_bytes().get(self.pos) {
            let numeric = c.is_ascii_digit()
                || c == b'.'
                || c == b'+'
                || c == b'-'
                || ((c | 0x20) == b'i' && self.s[self.pos..].starts_with("inf"))
                || ((c | 0x20) == b'n' && self.s[self.pos..].to_ascii_lowercase().starts_with("nan"));
            if numeric {
                let save = self.pos;
                let v = av_strtod(self.s, &mut self.pos);
                if self.pos != save {
                    return Ok(ExprNode::Value(v));
                }
                self.pos = save;
            }
        }
        // named constants (filter variables)
        for (i, n) in names.iter().enumerate() {
            if strmatch(self.s, self.pos, n) {
                self.pos += n.len();
                return Ok(ExprNode::ConstRef(i));
            }
        }
        for (n, v) in EXPR_CONSTANTS {
            if strmatch(self.s, self.pos, n) {
                self.pos += n.len();
                return Ok(ExprNode::Value(*v));
            }
        }
        // function call
        let Some(paren) = self.s[self.pos..].find('(').map(|i| self.pos + i) else {
            return Err(EINVAL);
        };
        let next = self.pos;
        self.pos = paren + 1;
        if self.s.as_bytes().get(next) == Some(&b'(') {
            let d = self.parse_expr(names)?;
            if self.peek() != Some(b')') {
                return Err(EINVAL);
            }
            self.pos += 1;
            return Ok(d);
        }
        let mut params: [Option<Box<ExprNode>>; 3] = [None, None, None];
        params[0] = Some(Box::new(self.parse_expr(names)?));
        if self.peek() == Some(b',') {
            self.pos += 1;
            params[1] = Some(Box::new(self.parse_expr(names)?));
        }
        if self.peek() == Some(b',') {
            self.pos += 1;
            params[2] = Some(Box::new(self.parse_expr(names)?));
        }
        if self.peek() != Some(b')') {
            return Err(EINVAL);
        }
        self.pos += 1;
        let mut p = params.map(|x| x.map(|b| *b));
        build_func(self.s, next, &mut p)
    }
}

fn build_func(
    s: &str,
    token: usize,
    p: &mut [Option<ExprNode>; 3],
) -> Result<ExprNode, i32> {
    let m = |name: &str| strmatch(s, token, name);
    let one = |p: &mut [Option<ExprNode>; 3]| -> Result<Box<ExprNode>, i32> {
        p[0].take().map(Box::new).ok_or(EINVAL)
    };
    let two = |p: &mut [Option<ExprNode>; 3]| -> Result<(Box<ExprNode>, Box<ExprNode>), i32> {
        let a = p[0].take().map(Box::new).ok_or(EINVAL)?;
        let b = p[1].take().map(Box::new).ok_or(EINVAL)?;
        Ok((a, b))
    };
    let three =
        |p: &mut [Option<ExprNode>; 3]| -> Result<(Box<ExprNode>, Box<ExprNode>, Box<ExprNode>), i32> {
            let a = p[0].take().map(Box::new).ok_or(EINVAL)?;
            let b = p[1].take().map(Box::new).ok_or(EINVAL)?;
            let c = p[2].take().map(Box::new).ok_or(EINVAL)?;
            Ok((a, b, c))
        };
    // Unary pure math functions (checked in the same order as eval.c).
    let f0 = if m("sinh") {
        Some(Fun0::Sinh)
    } else if m("cosh") {
        Some(Fun0::Cosh)
    } else if m("tanh") {
        Some(Fun0::Tanh)
    } else if m("sin") {
        Some(Fun0::Sin)
    } else if m("cos") {
        Some(Fun0::Cos)
    } else if m("tan") {
        Some(Fun0::Tan)
    } else if m("atan") {
        Some(Fun0::Atan)
    } else if m("asin") {
        Some(Fun0::Asin)
    } else if m("acos") {
        Some(Fun0::Acos)
    } else if m("exp") {
        Some(Fun0::Exp)
    } else if m("log") {
        Some(Fun0::Log)
    } else if m("abs") {
        Some(Fun0::Abs)
    } else {
        None
    };
    if let Some(f) = f0 {
        return Ok(ExprNode::Func0(f, one(p)?));
    }
    if m("time") {
        return Ok(ExprNode::Time);
    }
    let un = if m("squish") {
        Some(UnOp::Squish)
    } else if m("gauss") {
        Some(UnOp::Gauss)
    } else if m("isnan") {
        Some(UnOp::IsNan)
    } else if m("isinf") {
        Some(UnOp::IsInf)
    } else if m("floor") {
        Some(UnOp::Floor)
    } else if m("ceil") {
        Some(UnOp::Ceil)
    } else if m("trunc") {
        Some(UnOp::Trunc)
    } else if m("round") {
        Some(UnOp::Round)
    } else if m("sqrt") {
        Some(UnOp::Sqrt)
    } else if m("not") {
        Some(UnOp::Not)
    } else if m("sgn") {
        Some(UnOp::Sgn)
    } else {
        None
    };
    if let Some(op) = un {
        return Ok(ExprNode::Unary(op, one(p)?));
    }
    if m("st") {
        let (a, b) = two(p)?;
        return Ok(ExprNode::St(a, b));
    }
    if m("ld") {
        return Ok(ExprNode::Ld(one(p)?));
    }
    if m("random") {
        return Ok(ExprNode::Random(one(p)?));
    }
    if m("randomi") {
        let (a, b, c) = three(p)?;
        return Ok(ExprNode::Randomi(a, b, c));
    }
    if m("while") {
        let (a, b) = two(p)?;
        return Ok(ExprNode::While(a, b));
    }
    if m("taylor") {
        let a = p[0].take().map(Box::new).ok_or(EINVAL)?;
        let b = p[1].take().map(Box::new).ok_or(EINVAL)?;
        let c = p[2].take().map(Box::new);
        return Ok(ExprNode::Taylor(a, b, c));
    }
    if m("root") {
        let (a, b) = two(p)?;
        return Ok(ExprNode::Root(a, b));
    }
    if m("print") {
        let a = p[0].take().map(Box::new).ok_or(EINVAL)?;
        let b = p[1].take().map(Box::new);
        return Ok(ExprNode::Print(a, b));
    }
    if m("if") {
        let c = p[0].take().map(Box::new).ok_or(EINVAL)?;
        let a = p[1].take().map(Box::new).ok_or(EINVAL)?;
        let b = p[2].take().map(Box::new);
        return Ok(ExprNode::If(c, a, b));
    }
    if m("ifnot") {
        let c = p[0].take().map(Box::new).ok_or(EINVAL)?;
        let a = p[1].take().map(Box::new).ok_or(EINVAL)?;
        let b = p[2].take().map(Box::new);
        return Ok(ExprNode::IfNot(c, a, b));
    }
    if m("between") {
        let (a, b, c) = three(p)?;
        return Ok(ExprNode::Between(a, b, c));
    }
    if m("clip") {
        let (a, b, c) = three(p)?;
        return Ok(ExprNode::Clip(a, b, c));
    }
    if m("lerp") {
        let (a, b, c) = three(p)?;
        return Ok(ExprNode::Lerp(a, b, c));
    }
    let bin = if m("mod") {
        Some(BinOp::Mod)
    } else if m("max") {
        Some(BinOp::Max)
    } else if m("min") {
        Some(BinOp::Min)
    } else if m("eq") {
        Some(BinOp::Eq)
    } else if m("gte") {
        Some(BinOp::Gte)
    } else if m("gt") {
        Some(BinOp::Gt)
    } else if m("lte") {
        Some(BinOp::Lte)
    } else if m("lt") {
        Some(BinOp::Lt)
    } else if m("pow") {
        Some(BinOp::Pow)
    } else if m("hypot") {
        Some(BinOp::Hypot)
    } else if m("gcd") {
        Some(BinOp::Gcd)
    } else if m("atan2") {
        Some(BinOp::Atan2)
    } else if m("bitand") {
        Some(BinOp::BitAnd)
    } else if m("bitor") {
        Some(BinOp::BitOr)
    } else {
        None
    };
    if let Some(op) = bin {
        let (a, b) = two(p)?;
        return Ok(ExprNode::Binary(op, a, b));
    }
    Err(EINVAL)
}

/// A parsed `AVExpr`; evaluation state persists across `eval` calls exactly
/// like `AVExprRoot::var`/`prng_state` upstream.
pub struct Expr {
    root: ExprNode,
    state: EvalState,
}

impl Expr {
    pub fn parse(s: &str, names: &[&str]) -> Result<Self, i32> {
        let cleaned: String = s.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        let mut p = ExprParser {
            s: &cleaned,
            pos: 0,
            depth: 100,
        };
        let root = p.parse_expr(names)?;
        if p.pos != cleaned.len() {
            return Err(EINVAL);
        }
        Ok(Self {
            root,
            state: EvalState::default(),
        })
    }

    pub fn eval(&mut self, const_values: &[f64]) -> f64 {
        eval_node(&self.root, const_values, &mut self.state)
    }
}
