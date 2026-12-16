//! Filter batch 6: fade, drawbox, vignette, colorbalance (wave-57d).
//!
//! Ports of `libavfilter/vf_fade.c`, `vf_drawbox.c`, `vf_vignette.c` and
//! `vf_colorbalance.c` against FFmpeg release/9.1. Arithmetic follows the C
//! source literally: integer planes in the sample type of the format, the
//! float paths in f32, LUT/dither generation in f64.
//!
//! The filters are exposed through [`create_filter`] in this module (the
//! module itself is registered in `lib.rs`; the shared factory in
//! `filters.rs` is outside this agent's write scope).
//!
//! # Port notes / limits
//!
//! * `fade`: 8-bit YUV/RGB(A) paths plus the 16-bit planar template. `gray`
//!   works as a luma-only extension, but upstream does not accept it (ffmpeg
//!   converts it to yuv420p first), so there is no byte-exact oracle for it;
//!   the test checks the documented luma formula instead. Non-black `color`
//!   on a non-RGB input is not converted (format negotiation/conversion is
//!   the graph/CLI layer's job upstream).
//! * `drawbox`: 8-bit packed RGB(A) and planar YUV. `box_source` (frame side
//!   data) is accepted but not implemented. Colors come from the shared
//!   `filters2::parse_color` subset, with the upstream truncating alpha
//!   (`@0.5` -> 127, not 128) reproduced here.
//! * `vignette`: 8-bit only, as upstream. The 9.1 dither is NOT AVLFG: the
//!   `uint32_t dither` field starts at zero and advances with the LCG
//!   `dither = dither * 1664525 + 1013904223` (mod 2^32), one step per
//!   processed sample; the oracle proves the exact sequence. `aspect` is
//!   honoured; `Link` has no sample-aspect-ratio or frame-rate fields, so SAR
//!   is assumed 1:1 and `r` is derived as 1/time_base.
//! * `colorbalance`: upstream only accepts RGB-family formats (packed and
//!   GBRP/GBRAP planar, 8..16 bit); all four scalar kernels are ported.
//! * expression evaluator: av_expr.c subset with the same grammar,
//!   precedence, SI suffixes, `st`/`ld` state and SFC64 `random()`.
//!   `time()` returns 0 (wall clock is not reproducible). `bitand`/`bitor`
//!   emulate the 32-bit `long` of the Windows reference build.
//! * `lrintf` uses round-to-nearest-even (default FP environment), matching
//!   the C library.

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use crate::graph::{FilterInstance, FilterPad, Link, MEDIA_VIDEO};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{
    av_clip_uint8, av_gcd, av_pix_fmt_desc_get, av_rescale_q, AVBuffer, AVFrame, AVRational,
    PixDesc,
};

const EINVAL: i32 = -22;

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

fn frame_time_base_valid(f: &AVFrame) -> bool {
    f.time_base.num != 0 && f.time_base.den != 0
}

/// Validated view of one planar source plane.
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

/// Mutable row `y` of a plane view (tight `bytes` prefix of the stride).
fn row_mut<'a>(data: &'a mut [u8], ls: usize, y: usize, bytes: usize) -> Option<&'a mut [u8]> {
    let off = y.checked_mul(ls)?;
    let end = off.checked_add(bytes)?;
    data.get_mut(off..end)
}

/// `av_get_bits_per_pixel`: sum of component depths with chroma subsampling.
fn bits_per_pixel(d: &PixDesc) -> i32 {
    let log2_pixels = d.log2_chroma_w + d.log2_chroma_h;
    let mut bits = 0i32;
    for c in 0..d.nb_components.max(0) as usize {
        let s = if c == 1 || c == 2 { 0 } else { log2_pixels };
        bits += d.comp[c].depth << s;
    }
    bits >> log2_pixels
}

/// `ff_fill_rgba_map` for RGB formats (returns the component -> byte offset
/// map; `map[A]` is the alpha offset, or the unused slot for 3 components).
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
            let pos = (d.comp[i].offset / db as i32) as u8;
            if depthb != 0 && depthb != db {
                return Err(-38);
            }
            if d.comp[i].offset % db as i32 != 0 {
                return Err(-38);
            }
            had0 |= pos == 0;
            map[i] = pos;
            depthb = db;
        }
        if d.nb_components == 3 {
            map[3] = if had0 { 3 } else { 0 };
        }
    }
    Ok(map)
}

/// `av_clip_uintp2_c`.
fn av_clip_uintp2(a: i32, p: i32) -> u32 {
    if a & !((1i32 << p) - 1) != 0 {
        ((!a) >> 31) as u32 & ((1u32 << p) - 1)
    } else {
        a as u32
    }
}

/// `av_clipf` (FFMIN(FFMAX(a, amin), amax), all f32).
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

/// `lrintf` under the default round-to-nearest-even FP environment.
fn lrintf(v: f32) -> i32 {
    v.round_ties_even() as i32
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
            let index = av_clip(eval_node(i, cv, st), 0, 9) as usize;
            st.prng[index].counter = 0;
            let v = eval_node(v, cv, st);
            st.var[index] = v;
            v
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
        ExprNode::Print(x, _level) => eval_node(x, cv, st),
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

// --------------------------------------------------------- argument parsing

/// Split a filter argument string on ':' outside quotes/escapes.
fn split_args(args: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let (mut in_single, mut in_double, mut escaped) = (false, false, false);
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

/// Walk `args`, letting bare segments consume `positional` in declaration
/// order (avfilter's shorthand convention).
fn walk_opts<F>(args: &str, positional: &[&str], mut set: F) -> Result<(), i32>
where
    F: FnMut(&str, &str) -> Result<(), i32>,
{
    let mut pos = 0usize;
    for seg in split_args(args.trim()) {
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

fn parse_i32(v: &str) -> Result<i32, i32> {
    strip_quotes(v).trim().parse::<i32>().map_err(|_| EINVAL)
}

fn parse_bool(v: &str) -> Result<i32, i32> {
    let t = strip_quotes(v);
    let t = t.trim();
    match t.to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" => Ok(1),
        "false" | "no" | "off" => Ok(0),
        _ => parse_i32(t),
    }
}

/// `av_parse_ratio`: `a:b` / `a/b`, else expression value -> av_d2q(max).
fn parse_rational(v: &str, max: i32) -> Result<AVRational, i32> {
    let t = strip_quotes(v);
    let t = t.trim();
    for sep in [':', '/'] {
        if let Some((a, b)) = t.split_once(sep) {
            if let (Ok(n), Ok(d)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
                return Ok(AVRational::new(n, d));
            }
        }
    }
    let d: f64 = t.parse().map_err(|_| EINVAL)?;
    Ok(rustmpeg_util::av_d2q(d, max))
}

fn parse_f32(v: &str) -> Result<f32, i32> {
    strip_quotes(v).trim().parse::<f32>().map_err(|_| EINVAL)
}

/// `av_parse_time` for AV_OPT_TYPE_DURATION: value in microseconds.
fn parse_duration(v: &str) -> Result<u64, i32> {
    let s = strip_quotes(v);
    let mut p = s.trim();
    let mut negative = false;
    if let Some(rest) = p.strip_prefix('-') {
        negative = true;
        p = rest;
    }
    let mut t: i64;
    let rest: &str;
    let parts: Vec<&str> = p.split(':').collect();
    if (2..=3).contains(&parts.len()) {
        let mut vals = [0i64; 3];
        let off = 3 - parts.len();
        for (i, part) in parts.iter().enumerate() {
            let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
            if digits.is_empty() {
                return Err(EINVAL);
            }
            if i < parts.len() - 1 && digits.len() != part.len() {
                return Err(EINVAL);
            }
            vals[off + i] = digits.parse().map_err(|_| EINVAL)?;
        }
        t = vals[0] * 3600 + vals[1] * 60 + vals[2];
        let last = parts[parts.len() - 1];
        let digits = last.chars().take_while(|c| c.is_ascii_digit()).count();
        rest = &last[digits..];
    } else {
        let digits: String = p.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            return Err(EINVAL);
        }
        t = digits.parse().map_err(|_| EINVAL)?;
        rest = &p[digits.len()..];
    }
    let mut microseconds = 0i64;
    let mut q = rest;
    if let Some(frac) = q.strip_prefix('.') {
        let mut n = 100000i64;
        let mut idx = 0;
        while n >= 1 {
            match frac.as_bytes().get(idx) {
                Some(c) if c.is_ascii_digit() => {
                    microseconds += n * (*c - b'0') as i64;
                    n /= 10;
                    idx += 1;
                }
                _ => break,
            }
        }
        q = &frac[idx..];
    }
    let mut suffix = 1_000_000i64;
    if let Some(r) = q.strip_prefix("ms") {
        suffix = 1000;
        microseconds /= 1000;
        q = r;
    } else if let Some(r) = q.strip_prefix("us") {
        suffix = 1;
        microseconds = 0;
        q = r;
    } else if let Some(r) = q.strip_prefix('s') {
        q = r;
    }
    if !q.is_empty() {
        return Err(EINVAL);
    }
    let total = t
        .checked_mul(suffix)
        .and_then(|x| x.checked_add(microseconds))
        .ok_or(EINVAL)?;
    t = total;
    Ok(if negative {
        (-t) as u64
    } else {
        t as u64
    })
}

/// `av_parse_color` for the subset used by these filters. RGB comes from the
/// shared parser; the alpha suffix follows the C truncating conversion.
fn parse_color_rgba(s: &str) -> Result<[u8; 4], i32> {
    let text = strip_quotes(s);
    let (body, alpha) = match text.split_once('@') {
        Some((b, a)) => (b.to_string(), Some(a.to_string())),
        None => (text, None),
    };
    let mut rgba = crate::filters2::parse_color(&body)?;
    if let Some(a) = alpha {
        let a = a.trim();
        let alpha_val = if let Some(h) = a.strip_prefix("0x") {
            u32::from_str_radix(h, 16).map_err(|_| EINVAL)? as f64
        } else {
            a.parse::<f64>().map_err(|_| EINVAL)?
        };
        let alpha = if !(0.0..=1.0).contains(&alpha_val) {
            256.0
        } else {
            255.0 * alpha_val
        };
        if !(0.0..=255.0).contains(&alpha) {
            return Err(EINVAL);
        }
        rgba[3] = alpha as u8; // C truncates the double
    }
    Ok(rgba)
}

// -------------------------------------------------------------------- fade

const FADE_IN: i32 = 0;
const FADE_OUT: i32 = 1;
const VF_FADE_WAITING: i32 = 0;
const VF_FADE_FADING: i32 = 1;
const VF_FADE_DONE: i32 = 2;

/// `studio_level_pix_fmts[]` membership (limited-range luma black = 16).
fn is_studio_level(fmt: i32) -> bool {
    let name = rustmpeg_util::av_pix_fmt_name(fmt).unwrap_or("");
    if name.starts_with("yuv") && !name.starts_with("yuvj") && !name.starts_with("yuva") {
        return true;
    }
    matches!(
        name,
        "yuva420p9le"
            | "yuva420p9be"
            | "yuva422p9le"
            | "yuva422p9be"
            | "yuva444p9le"
            | "yuva444p9be"
            | "yuva420p10le"
            | "yuva420p10be"
            | "yuva422p10le"
            | "yuva422p10be"
            | "yuva444p10le"
            | "yuva444p10be"
            | "yuva422p12le"
            | "yuva422p12be"
            | "yuva444p12le"
            | "yuva444p12be"
            | "yuva420p16le"
            | "yuva420p16be"
            | "yuva422p16le"
            | "yuva422p16be"
            | "yuva444p16le"
            | "yuva444p16be"
    )
}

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

fn fade_luma8(p: u8, factor: i32, black_level: u32, black_level_scaled: u32) -> u8 {
    ((p as u32)
        .wrapping_sub(black_level)
        .wrapping_mul(factor as u32)
        .wrapping_add(black_level_scaled)
        >> 16) as u8
}

fn fade_chroma8(p: u8, factor: i32) -> u8 {
    (((p as i32) - 128)
        .wrapping_mul(factor)
        .wrapping_add(8421367)
        >> 16) as u8
}

fn fade_luma16(p: u16, factor: i32, black_level: u32, black_level_scaled: u32) -> u16 {
    ((p as u32)
        .wrapping_sub(black_level)
        .wrapping_mul(factor as u32)
        .wrapping_add(black_level_scaled)
        >> 16) as u16
}

fn fade_chroma16(p: u16, factor: i32, depth: i32) -> u16 {
    let mid = 1i32 << (depth - 1);
    let add = ((mid << 1) + 1) << 15;
    (((p as i32) - mid)
        .wrapping_mul(factor)
        .wrapping_add(add)
        >> 16) as u16
}

fn interp16(src: u8, c: u8, factor: i32) -> u8 {
    // av_clip_uint8(((c<<16) + (src - c) * factor + (1<<15)) >> 16)
    let v = ((c as i32) << 16)
        .wrapping_add(((src as i32) - (c as i32)).wrapping_mul(factor))
        .wrapping_add(1 << 15)
        >> 16;
    av_clip_uint8(v)
}

pub struct FadeFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub type_: i32,
    pub start_frame: i32,
    pub nb_frames: i32,
    pub alpha: i32,
    pub start_time: u64,
    pub duration: u64,
    pub color_rgba: [u8; 4],
    factor: i32,
    fade_per_frame: i32,
    hsub: i32,
    vsub: i32,
    bpp: i32,
    depth: i32,
    black_level: u32,
    black_level_scaled: u32,
    is_rgb: bool,
    is_packed_rgb: bool,
    rgba_map: [u8; 4],
    is_planar: bool,
    start_time_pts: u64,
    duration_pts: u64,
    fade_state: i32,
    black_fade: bool,
    frame_count: i64,
    width: i32,
    height: i32,
    format: i32,
    tb: AVRational,
    configured: bool,
}

impl FadeFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            type_: FADE_IN,
            start_frame: 0,
            nb_frames: 25,
            alpha: 0,
            start_time: 0,
            duration: 0,
            color_rgba: [0, 0, 0, 255],
            factor: 0,
            fade_per_frame: 0,
            hsub: 0,
            vsub: 0,
            bpp: 1,
            depth: 8,
            black_level: 0,
            black_level_scaled: 0,
            is_rgb: false,
            is_packed_rgb: false,
            rgba_map: [0, 1, 2, 3],
            is_planar: false,
            start_time_pts: 0,
            duration_pts: 0,
            fade_state: VF_FADE_WAITING,
            black_fade: true,
            frame_count: 0,
            width: 0,
            height: 0,
            format: -1,
            tb: AVRational::new(0, 1),
            configured: false,
        };
        let positional = [
            "type",
            "start_frame",
            "nb_frames",
            "alpha",
            "start_time",
            "duration",
            "color",
        ];
        walk_opts(args, &positional, |key, val| {
            match key {
                "type" | "t" => {
                    s.type_ = match val.trim() {
                        "in" => FADE_IN,
                        "out" => FADE_OUT,
                        v => parse_i32(v)?,
                    };
                    if !(FADE_IN..=FADE_OUT).contains(&s.type_) {
                        return Err(EINVAL);
                    }
                }
                "start_frame" | "s" => {
                    s.start_frame = parse_i32(val)?;
                    if s.start_frame < 0 {
                        return Err(EINVAL);
                    }
                }
                "nb_frames" | "n" => {
                    s.nb_frames = parse_i32(val)?;
                    if s.nb_frames < 1 {
                        return Err(EINVAL);
                    }
                }
                "alpha" => {
                    let v = parse_bool(val)?;
                    if !(0..=1).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.alpha = v;
                }
                "start_time" | "st" => s.start_time = parse_duration(val)?,
                "duration" | "d" => s.duration = parse_duration(val)?,
                "color" | "c" => s.color_rgba = parse_color_rgba(val)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init()
        s.fade_per_frame = (1 << 16) / s.nb_frames;
        s.fade_state = VF_FADE_WAITING;
        if s.duration != 0 {
            s.nb_frames = 0;
        }
        s.black_fade = s.color_rgba == [0, 0, 0, 255];
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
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
        if fully_planar(d) && (1..=4).contains(&d.nb_components) {
            return true;
        }
        // Packed RGB(A) is only offered at 8 bits by upstream.
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0
            && d.flags & AV_PIX_FMT_FLAG_PLANAR == 0
            && depth == 8
            && (d.nb_components == 3 || d.nb_components == 4)
        {
            return true;
        }
        // Single-plane gray (port extension; upstream converts it away).
        d.nb_components == 1 && depth == 8
    }

    fn setup(&mut self, format: i32, w: i32, h: i32, tb: AVRational) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.depth = d.comp[0].depth;
        self.bpp = if d.flags & AV_PIX_FMT_FLAG_PLANAR != 0 {
            1
        } else {
            bits_per_pixel(d) >> 3
        };
        self.alpha &= i32::from(d.flags & AV_PIX_FMT_FLAG_ALPHA != 0);
        self.is_planar = d.flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        self.is_rgb = d.flags & AV_PIX_FMT_FLAG_RGB != 0;
        self.is_packed_rgb = !self.is_planar && self.is_rgb;
        if self.is_rgb {
            self.rgba_map = fill_rgba_map(d).unwrap_or([0, 1, 2, 3]);
        }
        self.black_level = if is_studio_level(format) && self.alpha == 0 {
            (16i32 << (self.depth - 8)) as u32
        } else {
            0
        };
        self.black_level_scaled = (self.black_level << 16) + 32768;
        self.tb = tb;
        if tb.num != 0 && tb.den != 0 {
            if self.duration != 0 {
                self.duration_pts =
                    av_rescale_q(self.duration as i64, AVRational::new(1, 1_000_000), tb) as u64;
            }
            if self.start_time != 0 {
                self.start_time_pts =
                    av_rescale_q(self.start_time as i64, AVRational::new(1, 1_000_000), tb) as u64;
            }
        }
        self.format = format;
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }

    fn apply_luma(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let kcount = 1 + if self.is_planar && self.is_rgb { 2 } else { 0 };
        let width = frame.width.max(0) as usize;
        let height = frame.height.max(0) as usize;
        let factor = self.factor;
        let bl = self.black_level;
        let bls = self.black_level_scaled;
        if self.depth <= 8 {
            let bytes = width * self.bpp as usize;
            for k in 0..kcount {
                if frame.buf[k].is_none() {
                    continue;
                }
                let ls = frame.linesize[k];
                if ls <= 0 {
                    continue;
                }
                let data = frame.plane_mut(k);
                for y in 0..height {
                    let row = row_mut(data, ls as usize, y, bytes).ok_or(AVERROR_INVALIDDATA)?;
                    for p in row.iter_mut() {
                        *p = fade_luma8(*p, factor, bl, bls);
                    }
                }
            }
        } else {
            let samples = width * self.bpp as usize;
            for k in 0..kcount {
                if frame.buf[k].is_none() {
                    continue;
                }
                let ls = frame.linesize[k];
                if ls <= 0 {
                    continue;
                }
                let data = frame.plane_mut(k);
                for y in 0..height {
                    let row = row_mut(data, ls as usize, y, samples * 2)
                        .ok_or(AVERROR_INVALIDDATA)?;
                    for x in 0..samples {
                        let o = 2 * x;
                        let v = u16::from_le_bytes([row[o], row[o + 1]]);
                        let v = fade_luma16(v, factor, bl, bls);
                        row[o..o + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_chroma(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let w = if self.hsub > 0 {
            ((frame.width as usize) + (1usize << self.hsub) - 1) >> self.hsub
        } else {
            frame.width.max(0) as usize
        };
        let h = if self.vsub > 0 {
            ((frame.height as usize) + (1usize << self.vsub) - 1) >> self.vsub
        } else {
            frame.height.max(0) as usize
        };
        for plane in 1..3 {
            if frame.buf[plane].is_none() {
                continue;
            }
            let ls = frame.linesize[plane];
            if ls <= 0 {
                continue;
            }
            let data = frame.plane_mut(plane);
            for y in 0..h {
                if self.depth <= 8 {
                    let row = row_mut(data, ls as usize, y, w).ok_or(AVERROR_INVALIDDATA)?;
                    for p in row.iter_mut() {
                        *p = fade_chroma8(*p, self.factor);
                    }
                } else {
                    let row = row_mut(data, ls as usize, y, w * 2).ok_or(AVERROR_INVALIDDATA)?;
                    for x in 0..w {
                        let o = 2 * x;
                        let v = u16::from_le_bytes([row[o], row[o + 1]]);
                        let v = fade_chroma16(v, self.factor, self.depth);
                        row[o..o + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_alpha(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let plane = if self.is_packed_rgb { 0 } else { 3 };
        if frame.buf[plane].is_none() {
            return Ok(());
        }
        let ls = frame.linesize[plane];
        if ls <= 0 {
            return Ok(());
        }
        let off = if self.is_packed_rgb {
            self.rgba_map[3] as usize
        } else {
            0
        };
        let step = if self.is_packed_rgb { 4 } else { 1 };
        let width = frame.width.max(0) as usize;
        let height = frame.height.max(0) as usize;
        let data = frame.plane_mut(plane);
        for y in 0..height {
            if self.depth <= 8 {
                let row = row_mut(data, ls as usize, y, width * step)
                    .ok_or(AVERROR_INVALIDDATA)?;
                let mut j = off;
                for _ in 0..width {
                    row[j] = fade_luma8(
                        row[j],
                        self.factor,
                        self.black_level,
                        self.black_level_scaled,
                    );
                    j += step;
                }
            } else {
                let row = row_mut(data, ls as usize, y, width * 2).ok_or(AVERROR_INVALIDDATA)?;
                for x in 0..width {
                    let o = 2 * x;
                    let v = u16::from_le_bytes([row[o], row[o + 1]]);
                    let v = fade_luma16(
                        v,
                        self.factor,
                        self.black_level,
                        self.black_level_scaled,
                    );
                    row[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    fn apply_rgb_color(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let width = frame.width.max(0) as usize;
        let height = frame.height.max(0) as usize;
        let c = self.color_rgba;
        let factor = self.factor;
        let map = self.rgba_map;
        if self.is_planar {
            // filter_rgb_planar: data[0]=G, [1]=B, [2]=R, [3]=A
            for (plane, cidx) in [(2usize, 0usize), (0, 1), (1, 2)] {
                if frame.buf[plane].is_none() {
                    continue;
                }
                let ls = frame.linesize[plane];
                if ls <= 0 {
                    continue;
                }
                let data = frame.plane_mut(plane);
                for y in 0..height {
                    let row =
                        row_mut(data, ls as usize, y, width).ok_or(AVERROR_INVALIDDATA)?;
                    for x in row.iter_mut() {
                        *x = interp16(*x, c[cidx], factor);
                    }
                }
            }
            if self.alpha != 0 && frame.buf[3].is_some() {
                let ls = frame.linesize[3];
                if ls > 0 {
                    let data = frame.plane_mut(3);
                    for y in 0..height {
                        let row = row_mut(data, ls as usize, y, width)
                            .ok_or(AVERROR_INVALIDDATA)?;
                        for x in row.iter_mut() {
                            *x = interp16(*x, c[3], factor);
                        }
                    }
                }
            }
            return Ok(());
        }
        if frame.buf[0].is_none() {
            return Ok(());
        }
        let ls = frame.linesize[0];
        if ls <= 0 {
            return Ok(());
        }
        let step = self.bpp as usize;
        let data = frame.plane_mut(0);
        for y in 0..height {
            let row = row_mut(data, ls as usize, y, width * step).ok_or(AVERROR_INVALIDDATA)?;
            for j in 0..width {
                let base = j * step;
                row[base + map[0] as usize] = interp16(row[base + map[0] as usize], c[0], factor);
                row[base + map[1] as usize] = interp16(row[base + map[1] as usize], c[1], factor);
                row[base + map[2] as usize] = interp16(row[base + map[2] as usize], c[2], factor);
                if self.alpha != 0 {
                    row[base + map[3] as usize] =
                        interp16(row[base + map[3] as usize], c[3], factor);
                }
            }
        }
        Ok(())
    }
}

impl FilterInstance for FadeFilter {
    fn name(&self) -> &str {
        "fade"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link.format, in_link.w, in_link.h, in_link.time_base)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured || self.format != f.format || self.width != f.width || self.height != f.height
        {
            let tb = if link.time_base.den != 0 {
                link.time_base
            } else {
                f.time_base
            };
            self.setup(f.format, f.width, f.height, tb)?;
        }
        // If the link had no time base at configure time, use the frame's now.
        if (self.duration != 0 || self.start_time != 0)
            && (self.tb.num == 0 || self.tb.den == 0)
            && frame_time_base_valid(&f)
        {
            self.tb = f.time_base;
            if self.duration != 0 {
                self.duration_pts =
                    av_rescale_q(self.duration as i64, AVRational::new(1, 1_000_000), self.tb)
                        as u64;
            }
            if self.start_time != 0 {
                self.start_time_pts =
                    av_rescale_q(self.start_time as i64, AVRational::new(1, 1_000_000), self.tb)
                        as u64;
            }
        }
        let mut frame = f;
        frame.make_writable();

        // fade factor for this frame
        if self.fade_state == VF_FADE_WAITING {
            self.factor = 0;
            let pts = frame.pts as u64;
            if pts >= self.start_time_pts && self.frame_count >= self.start_frame as i64 {
                self.fade_state = VF_FADE_FADING;
                if self.start_time_pts == 0 && self.start_frame != 0 {
                    self.start_time_pts = frame.pts as u64;
                }
                if self.start_time_pts != 0 && self.start_frame == 0 {
                    self.start_frame = self.frame_count as i32;
                }
            }
        }
        if self.fade_state == VF_FADE_FADING {
            if self.duration_pts == 0 {
                self.factor = (self
                    .frame_count
                    .wrapping_sub(self.start_frame as i64)
                    .wrapping_mul(self.fade_per_frame as i64)) as i32;
                if self.frame_count > self.start_frame as i64 + self.nb_frames as i64 {
                    self.fade_state = VF_FADE_DONE;
                }
            } else {
                let d = (frame.pts as u64).wrapping_sub(self.start_time_pts);
                self.factor = d
                    .wrapping_mul(65535)
                    .wrapping_div(self.duration_pts) as i32;
                if (frame.pts as u64)
                    > self.start_time_pts.wrapping_add(self.duration_pts)
                {
                    self.fade_state = VF_FADE_DONE;
                }
            }
        }
        if self.fade_state == VF_FADE_DONE {
            self.factor = 65535;
        }
        self.factor = self.factor.clamp(0, 65535);
        if self.type_ == FADE_OUT {
            self.factor = 65535 - self.factor;
        }

        if self.factor < 65535 {
            if self.alpha != 0 {
                self.apply_alpha(&mut frame)?;
            } else if self.is_rgb && !self.black_fade {
                self.apply_rgb_color(&mut frame)?;
            } else {
                self.apply_luma(&mut frame)?;
                if frame.buf[1].is_some() && frame.buf[2].is_some() && !self.is_rgb {
                    self.apply_chroma(&mut frame)?;
                }
            }
        }
        self.frame_count = self.frame_count.wrapping_add(1);
        Ok(frame)
    }
}

// ----------------------------------------------------------------- drawbox

const DRAWBOX_VAR_NAMES: &[&str] = &[
    "dar", "hsub", "vsub", "in_h", "ih", "in_w", "iw", "sar", "x", "y", "h", "w", "t", "fill",
];

fn fix(x: f64) -> i32 {
    (x * 1024.0 + 0.5) as i32
}

/// `RGB_TO_Y_CCIR` / `RGB_TO_U_CCIR` / `RGB_TO_V_CCIR` (colorspace.h).
fn rgb_to_yuv_ccir(rgba: [u8; 4]) -> [u8; 4] {
    let (r, g, b) = (rgba[0] as i32, rgba[1] as i32, rgba[2] as i32);
    let y = (fix(0.29900 * 219.0 / 255.0) * r
        + fix(0.58700 * 219.0 / 255.0) * g
        + fix(0.11400 * 219.0 / 255.0) * b
        + (512 + (16 << 10)))
        >> 10;
    let u = ((-fix(0.16874 * 224.0 / 255.0) * r - fix(0.33126 * 224.0 / 255.0) * g
        + fix(0.50000 * 224.0 / 255.0) * b
        + 512
        - 1)
        >> 10)
        + 128;
    let v = ((fix(0.50000 * 224.0 / 255.0) * r - fix(0.41869 * 224.0 / 255.0) * g
        - fix(0.08131 * 224.0 / 255.0) * b
        + 512
        - 1)
        >> 10)
        + 128;
    [y as u8, u as u8, v as u8, rgba[3]]
}

pub struct DrawBoxFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub thickness: i32,
    pub color_str: String,
    pub replace: i32,
    pub x_expr: String,
    pub y_expr: String,
    pub w_expr: String,
    pub h_expr: String,
    pub t_expr: String,
    rgba_map: [u8; 4],
    rgba_color: [u8; 4],
    yuv_color: [u8; 4],
    invert_color: bool,
    vsub: i32,
    hsub: i32,
    have_alpha: bool,
    step: i32,
    width: i32,
    height: i32,
    configured: bool,
}

impl DrawBoxFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            thickness: 3,
            color_str: "black".into(),
            replace: 0,
            x_expr: "0".into(),
            y_expr: "0".into(),
            w_expr: "0".into(),
            h_expr: "0".into(),
            t_expr: "3".into(),
            rgba_map: [0, 1, 2, 3],
            rgba_color: [0, 0, 0, 255],
            yuv_color: [0, 0, 0, 0],
            invert_color: false,
            vsub: 0,
            hsub: 0,
            have_alpha: false,
            step: 0,
            width: 0,
            height: 0,
            configured: false,
        };
        let positional = ["x", "y", "width", "height", "color", "thickness", "replace", "box_source"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "x" => s.x_expr = val.to_string(),
                "y" => s.y_expr = val.to_string(),
                "width" | "w" => s.w_expr = val.to_string(),
                "height" | "h" => s.h_expr = val.to_string(),
                "color" | "c" => s.color_str = val.to_string(),
                "thickness" | "t" => s.t_expr = val.to_string(),
                "replace" => {
                    let v = parse_bool(&val)?;
                    if !(0..=1).contains(&v) {
                        return Err(EINVAL);
                    }
                    s.replace = v;
                }
                // Side-data driven boxes are out of scope for the frame model.
                "box_source" => {}
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        // init()
        if s.color_str == "invert" {
            s.invert_color = true;
        } else {
            s.rgba_color = parse_color_rgba(&s.color_str)?;
        }
        if !s.invert_color {
            s.yuv_color = rgb_to_yuv_ccir(s.rgba_color);
        }
        Ok(Box::new(s))
    }

    fn eval_expr(
        expr: &str,
        values: &mut [f64; 14],
        last: bool,
    ) -> Result<f64, i32> {
        match Expr::parse(expr, DRAWBOX_VAR_NAMES) {
            Ok(mut e) => {
                let res = e.eval(values);
                if res.is_nan() && last {
                    Err(EINVAL)
                } else {
                    Ok(res)
                }
            }
            Err(e) => {
                if last {
                    Err(e)
                } else {
                    Ok(f64::NAN)
                }
            }
        }
    }

    fn setup(&mut self, link: &Link) -> Result<(), i32> {
        let d = av_pix_fmt_desc_get(link.format).ok_or(AVERROR_INVALIDDATA)?;
        let (w, h) = (link.w.max(0), link.h.max(0));
        self.rgba_map = fill_rgba_map(d).unwrap_or([0, 1, 2, 3]);
        self.step = rustmpeg_util::av_get_padded_bits_per_pixel(link.format) >> 3;
        self.hsub = d.log2_chroma_w;
        self.vsub = d.log2_chroma_h;
        self.have_alpha = d.flags & AV_PIX_FMT_FLAG_ALPHA != 0;

        let mut values = [f64::NAN; 14];
        values[0] = w as f64 / h.max(1) as f64; // dar, sar = 1
        values[1] = self.hsub as f64;
        values[2] = self.vsub as f64;
        values[3] = h as f64;
        values[4] = h as f64;
        values[5] = w as f64;
        values[6] = w as f64;
        values[7] = 1.0;
        for i in 0..=5 {
            let last = i == 5;
            values[13] = w as f64;
            let res = Self::eval_expr(&self.x_expr, &mut values, last)?;
            values[8] = res;
            values[13] = h as f64;
            let res = Self::eval_expr(&self.y_expr, &mut values, last)?;
            values[9] = res;
            values[13] = w as f64 - values[8].trunc();
            let res = Self::eval_expr(&self.w_expr, &mut values, last)?;
            values[11] = res;
            values[13] = h as f64 - values[9].trunc();
            let res = Self::eval_expr(&self.h_expr, &mut values, last)?;
            values[10] = res;
            values[13] = i32::MAX as f64;
            let res = Self::eval_expr(&self.t_expr, &mut values, last)?;
            values[12] = res;
        }
        let lim = i32::MAX as f64 / 4.0;
        if !(values[8].abs() <= lim
            && values[9].abs() <= lim
            && values[11].abs() <= lim
            && values[10].abs() <= lim
            && values[12].abs() <= i32::MAX as f64)
        {
            return Err(EINVAL);
        }
        self.x = values[8] as i32;
        self.y = values[9] as i32;
        self.w = values[11] as i32;
        self.h = values[10] as i32;
        self.thickness = values[12] as i32;
        self.w = if self.w > 0 { self.w } else { w };
        self.h = if self.h > 0 { self.h } else { h };
        if self.w < 0 || self.h < 0 {
            return Err(EINVAL);
        }
        self.width = w;
        self.height = h;
        self.configured = true;
        Ok(())
    }

    fn pixel_belongs(&self, x: i32, y: i32) -> bool {
        (y.wrapping_sub(self.y) < self.thickness)
            || (self.y.wrapping_add(self.h).wrapping_sub(1).wrapping_sub(y) < self.thickness)
            || (x.wrapping_sub(self.x) < self.thickness)
            || (self.x.wrapping_add(self.w).wrapping_sub(1).wrapping_sub(x) < self.thickness)
    }

    fn draw_yuv(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let width = frame.width.max(0) as usize;
        let height = frame.height.max(0) as usize;
        let left = self.x.max(0);
        let top = self.y.max(0);
        let right = self.x.wrapping_add(self.w).min(width as i32);
        let down = self.y.wrapping_add(self.h).min(height as i32);
        if right <= left || down <= top {
            return Ok(());
        }
        let replace_alpha = self.have_alpha && self.replace != 0 && frame.buf[3].is_some();
        let alpha = self.yuv_color[3] as f64 / 255.0;
        let hsub = self.hsub.max(0) as usize;
        let vsub = self.vsub.max(0) as usize;
        let planes = if replace_alpha { 4 } else { 3 };
        for plane in 0..planes {
            if frame.buf[plane].is_none() {
                continue;
            }
            let ls = frame.linesize[plane];
            if ls <= 0 {
                continue;
            }
            let chroma = plane == 1 || plane == 2;
            let pw = if chroma {
                (width + (1usize << hsub) - 1) >> hsub
            } else {
                width
            };
            let color = self.yuv_color[plane] as i32;
            let data = frame.plane_mut(plane);
            for y in top..down {
                let py = if chroma { (y as usize) >> vsub } else { y as usize };
                let Some(row) = row_mut(data, ls as usize, py, pw) else {
                    return Err(AVERROR_INVALIDDATA);
                };
                for x in left..right {
                    if !self.pixel_belongs(x, y) {
                        continue;
                    }
                    let px = if chroma { (x as usize) >> hsub } else { x as usize };
                    if self.invert_color {
                        if plane == 0 {
                            row[px] = 0xff - row[px];
                        }
                    } else if replace_alpha {
                        row[px] = color as u8;
                    } else {
                        row[px] = ((1.0 - alpha) * row[px] as f64 + alpha * color as f64) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn draw_rgb_packed(&self, frame: &mut AVFrame) -> Result<(), i32> {
        let left = self.x.max(0);
        let top = self.y.max(0);
        let right = self.x.wrapping_add(self.w).min(frame.width);
        let down = self.y.wrapping_add(self.h).min(frame.height);
        if right <= left || down <= top {
            return Ok(());
        }
        if frame.buf[0].is_none() {
            return Ok(());
        }
        let ls = frame.linesize[0];
        if ls <= 0 {
            return Ok(());
        }
        let c = self.step as usize;
        let replace_alpha = self.have_alpha && self.replace != 0;
        let alpha = self.rgba_color[3] as f32 / 255.0;
        let map = self.rgba_map;
        let color = self.rgba_color;
        let data = frame.plane_mut(0);
        for y in top..down {
            let Some(row) = row_mut(data, ls as usize, y as usize, (right as usize) * c) else {
                return Err(AVERROR_INVALIDDATA);
            };
            for x in left..right {
                if !self.pixel_belongs(x, y) {
                    continue;
                }
                let base = x as usize * c;
                if self.invert_color {
                    for k in 0..3 {
                        row[base + map[k] as usize] = 0xff - row[base + map[k] as usize];
                    }
                } else if replace_alpha {
                    for k in 0..4 {
                        row[base + map[k] as usize] = color[k];
                    }
                } else {
                    for k in 0..3 {
                        let idx = base + map[k] as usize;
                        row[idx] = ((1.0f32 - alpha) * row[idx] as f32
                            + alpha * color[k] as f32) as u8;
                    }
                }
            }
        }
        Ok(())
    }
}

impl FilterInstance for DrawBoxFilter {
    fn name(&self) -> &str {
        "drawbox"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format >= 0 && in_link.w > 0 && in_link.h > 0 {
            self.setup(in_link)?;
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            let mut l = link.clone();
            if l.format < 0 {
                l.format = f.format;
            }
            if l.w <= 0 {
                l.w = f.width;
            }
            if l.h <= 0 {
                l.h = f.height;
            }
            self.setup(&l)?;
        }
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        let mut frame = f;
        frame.make_writable();
        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            self.draw_rgb_packed(&mut frame)?;
        } else {
            self.draw_yuv(&mut frame)?;
        }
        Ok(frame)
    }
}

// ---------------------------------------------------------------- vignette

const VIGNETTE_VAR_NAMES: &[&str] = &["w", "h", "n", "pts", "r", "t", "tb"];
const EVAL_MODE_INIT: i32 = 0;
const EVAL_MODE_FRAME: i32 = 1;

pub struct VignetteFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub backward: i32,
    pub eval_mode: i32,
    pub angle_expr: String,
    pub x0_expr: String,
    pub y0_expr: String,
    pub do_dither: i32,
    pub aspect: AVRational,
    angle_pexpr: Expr,
    x0_pexpr: Expr,
    y0_pexpr: Expr,
    angle: f64,
    x0: f64,
    y0: f64,
    var_values: [f64; 7],
    fmap: Vec<f32>,
    fmap_linesize: usize,
    dmax: f64,
    xscale: f32,
    yscale: f32,
    dither: u32,
    format: i32,
    width: i32,
    height: i32,
    frame_count: i64,
    configured: bool,
}

impl VignetteFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut angle_expr = "PI/5".to_string();
        let mut x0_expr = "w/2".to_string();
        let mut y0_expr = "h/2".to_string();
        let mut backward = 0i32;
        let mut eval_mode = EVAL_MODE_INIT;
        let mut do_dither = 1i32;
        let mut aspect = AVRational::new(1, 1);
        let positional = ["angle", "x0", "y0", "mode", "eval", "dither", "aspect"];
        walk_opts(args, &positional, |key, val| {
            match key {
                "angle" | "a" => angle_expr = val.to_string(),
                "x0" => x0_expr = val.to_string(),
                "y0" => y0_expr = val.to_string(),
                "mode" => {
                    backward = match val.trim() {
                        "forward" => 0,
                        "backward" => 1,
                        v => parse_i32(v)?,
                    };
                    if !(0..=1).contains(&backward) {
                        return Err(EINVAL);
                    }
                }
                "eval" => {
                    eval_mode = match val.trim() {
                        "init" => EVAL_MODE_INIT,
                        "frame" => EVAL_MODE_FRAME,
                        v => parse_i32(v)?,
                    };
                    if !(EVAL_MODE_INIT..=EVAL_MODE_FRAME).contains(&eval_mode) {
                        return Err(EINVAL);
                    }
                }
                "dither" => do_dither = parse_bool(&val)?,
                "aspect" => aspect = parse_rational(&val, 100_000)?,
                _ => return Err(EINVAL),
            }
            Ok(())
        })?;
        let angle_pexpr = Expr::parse(&angle_expr, VIGNETTE_VAR_NAMES)?;
        let x0_pexpr = Expr::parse(&x0_expr, VIGNETTE_VAR_NAMES)?;
        let y0_pexpr = Expr::parse(&y0_expr, VIGNETTE_VAR_NAMES)?;
        Ok(Box::new(Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            backward,
            eval_mode,
            angle_expr,
            x0_expr,
            y0_expr,
            do_dither,
            aspect,
            angle_pexpr,
            x0_pexpr,
            y0_pexpr,
            angle: 0.0,
            x0: 0.0,
            y0: 0.0,
            var_values: [f64::NAN; 7],
            fmap: Vec::new(),
            fmap_linesize: 0,
            dmax: 0.0,
            xscale: 1.0,
            yscale: 1.0,
            dither: 0,
            format: -1,
            width: 0,
            height: 0,
            frame_count: 0,
            configured: false,
        }))
    }

    fn format_ok(d: &PixDesc) -> bool {
        if d.flags
            & (AV_PIX_FMT_FLAG_BE
                | AV_PIX_FMT_FLAG_HWACCEL
                | AV_PIX_FMT_FLAG_BAYER
                | AV_PIX_FMT_FLAG_PALETTE
                | AV_PIX_FMT_FLAG_BITSTREAM
                | AV_PIX_FMT_FLAG_FLOAT)
            != 0
        {
            return false;
        }
        if d.comp[0].depth != 8 {
            return false;
        }
        // yuv444p/yuv422p/yuv420p/yuv411p/yuv410p/yuv440p, rgb24/bgr24, gray
        (d.nb_components == 3 && fully_planar(d))
            || (d.nb_components == 3 && d.flags & AV_PIX_FMT_FLAG_RGB != 0 && !fully_planar(d))
            || d.nb_components == 1
    }

    fn natural_factor(&self, x: i32, y: i32) -> f64 {
        let xx = ((x as f64 - self.x0) * self.xscale as f64) as i32;
        let yy = ((y as f64 - self.y0) * self.yscale as f64) as i32;
        let dnorm = (xx as f64).hypot(yy as f64) / self.dmax;
        if dnorm > 1.0 {
            0.0
        } else {
            let c = (self.angle * dnorm).cos();
            (c * c) * (c * c)
        }
    }

    fn update_context(&mut self, frame: Option<&AVFrame>) {
        if let Some(f) = frame {
            self.var_values[2] = self.frame_count as f64;
            if f.pts == rustmpeg_util::error::AV_NOPTS_VALUE {
                self.var_values[5] = f64::NAN;
                self.var_values[3] = f64::NAN;
            } else {
                let tb = self.var_values[6];
                self.var_values[5] = f.pts as f64 * tb;
                self.var_values[3] = f.pts as f64;
            }
        } else {
            self.var_values[2] = f64::NAN;
            self.var_values[5] = f64::NAN;
            self.var_values[3] = f64::NAN;
        }
        let vals = self.var_values;
        self.angle = self.angle_pexpr.eval(&vals);
        self.x0 = self.x0_pexpr.eval(&vals);
        self.y0 = self.y0_pexpr.eval(&vals);
        if self.x0.is_nan() || self.y0.is_nan() || self.angle.is_nan() {
            self.eval_mode = EVAL_MODE_FRAME;
        }
        // av_clipf takes f32 arguments: the angle is rounded through float.
        self.angle = av_clipf(
            self.angle as f32,
            0.0,
            std::f32::consts::FRAC_PI_2,
        ) as f64;

        let width = self.width.max(0) as usize;
        let height = self.height.max(0) as usize;
        let ls = self.fmap_linesize;
        for y in 0..height {
            for x in 0..width {
                let f = self.natural_factor(x as i32, y as i32);
                self.fmap[y * ls + x] = if self.backward != 0 {
                    if f > 1.0 / 256.0 { (1.0 / f) as f32 } else { 256.0 }
                } else {
                    f as f32
                };
            }
        }
    }

    fn next_dither(&mut self) -> f64 {
        if self.do_dither == 0 {
            return 0.0;
        }
        let dv = self.dither as f64 / (1u64 << 32) as f64;
        self.dither = self
            .dither
            .wrapping_mul(1664525)
            .wrapping_add(1013904223);
        dv
    }
}

/// `av_clip_uint8` applied to a double: C converts to int first.
fn clip_u8_double(v: f64) -> u8 {
    av_clip_uint8(v as i32)
}

impl FilterInstance for VignetteFilter {
    fn name(&self) -> &str {
        "vignette"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 || in_link.w <= 0 || in_link.h <= 0 {
            return Ok(());
        }
        let d = av_pix_fmt_desc_get(in_link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.var_values[0] = in_link.w as f64;
        self.var_values[1] = in_link.h as f64;
        self.var_values[6] = in_link.time_base.q2d();
        // Link carries no frame_rate; derive it from the time base (matches
        // the rawvideo/25 fps oracle).
        self.var_values[4] = if in_link.time_base.num != 0 && in_link.time_base.den != 0 {
            1.0 / in_link.time_base.q2d()
        } else {
            f64::NAN
        };
        // Link carries no sample_aspect_ratio: assume 1:1 like upstream's
        // default for rawvideo.
        let sar = AVRational::new(1, 1);
        if sar.num > sar.den {
            self.xscale = av_q2d_local(rustmpeg_util::av_div_q(sar, self.aspect)) as f32;
            self.yscale = 1.0;
        } else {
            self.yscale = av_q2d_local(rustmpeg_util::av_div_q(self.aspect, sar)) as f32;
            self.xscale = 1.0;
        }
        self.dmax = (in_link.w as f64 / 2.0).hypot(in_link.h as f64 / 2.0);
        self.fmap_linesize = ((in_link.w as usize) + 31) & !31;
        self.fmap = vec![0f32; self.fmap_linesize * in_link.h.max(0) as usize];
        self.format = in_link.format;
        self.width = in_link.w;
        self.height = in_link.h;
        self.configured = true;
        if self.eval_mode == EVAL_MODE_INIT {
            self.update_context(None);
        }
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured {
            let mut l = link.clone();
            if l.format < 0 {
                l.format = f.format;
            }
            if l.w <= 0 {
                l.w = f.width;
            }
            if l.h <= 0 {
                l.h = f.height;
            }
            self.configure(&l)?;
        }
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut frame = f;
        frame.make_writable();
        if self.eval_mode == EVAL_MODE_FRAME {
            self.update_context(Some(&frame));
        }
        let width = frame.width.max(0) as usize;
        let height = frame.height.max(0) as usize;
        let fmap_ls = self.fmap_linesize;

        if d.flags & AV_PIX_FMT_FLAG_RGB != 0 {
            if frame.buf[0].is_none() || frame.linesize[0] <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let ls = frame.linesize[0] as usize;
            let data = frame.plane_mut(0);
            for y in 0..height {
                let row = row_mut(data, ls, y, width * 3).ok_or(AVERROR_INVALIDDATA)?;
                for x in 0..width {
                    let f = self.fmap[y * fmap_ls + x];
                    let base = 3 * x;
                    for k in 0..3 {
                        let dv = self.next_dither();
                        row[base + k] = clip_u8_double((row[base + k] as f32 * f) as f64 + dv);
                    }
                }
            }
        } else {
            let dh = d.log2_chroma_w.max(0) as usize;
            let dv = d.log2_chroma_h.max(0) as usize;
            for plane in 0..4 {
                // C stops at the first absent plane (data[plane] && linesize).
                if frame.buf[plane].is_none() || frame.linesize[plane] <= 0 {
                    break;
                }
                let chroma = plane == 1 || plane == 2;
                let hsub = if chroma { dh } else { 0 };
                let vsub = if chroma { dv } else { 0 };
                let ph = if chroma {
                    (height + (1usize << vsub) - 1) >> vsub
                } else {
                    height
                };
                let pw = if chroma {
                    (width + (1usize << hsub) - 1) >> hsub
                } else {
                    width
                };
                let ls = frame.linesize[plane] as usize;
                let data = frame.plane_mut(plane);
                for y in 0..ph {
                    let Some(row) = row_mut(data, ls, y, pw) else {
                        return Err(AVERROR_INVALIDDATA);
                    };
                    let frow = (y << vsub) * fmap_ls;
                    for x in 0..pw {
                        let dv = self.next_dither();
                        row[x] = if chroma {
                            clip_u8_double(
                                (self.fmap[frow + (x << hsub)] * (row[x] as i32 - 127) as f32
                                    + 127.0f32) as f64
                                    + dv,
                            )
                        } else {
                            clip_u8_double((self.fmap[frow + x] * row[x] as f32) as f64 + dv)
                        };
                    }
                }
            }
        }
        self.frame_count = self.frame_count.wrapping_add(1);
        Ok(frame)
    }
}

fn av_q2d_local(q: AVRational) -> f64 {
    q.num as f64 / q.den as f64
}

// ------------------------------------------------------------ colorbalance

#[derive(Clone, Copy, Default)]
pub struct ColorRange {
    pub shadows: f32,
    pub midtones: f32,
    pub highlights: f32,
}

fn get_component(v: f32, l: f32, s0: f32, m0: f32, h0: f32) -> f32 {
    const A: f32 = 4.0;
    const B: f32 = 0.333;
    const SCALE: f32 = 0.7;
    let s = s0 * (av_clipf((B - l) * A + 0.5, 0.0, 1.0) * SCALE);
    let m = m0 * (av_clipf((l - B) * A + 0.5, 0.0, 1.0)
        * av_clipf((1.0 - l - B) * A + 0.5, 0.0, 1.0)
        * SCALE);
    let h = h0 * (av_clipf((l + B - 1.0) * A + 0.5, 0.0, 1.0) * SCALE);
    let mut v = v;
    v += s;
    v += m;
    v += h;
    av_clipf(v, 0.0, 1.0)
}

fn c_fmodf(x: f32, y: f32) -> f32 {
    x - (x / y).trunc() * y
}

fn hfun(n: f32, h: f32, s: f32, l: f32) -> f32 {
    let a = s * l.min(1.0 - l);
    let k = c_fmodf(n + h / 30.0, 12.0);
    av_clipf(
        l - a * (k - 3.0).min(9.0 - k).min(1.0).max(-1.0),
        0.0,
        1.0,
    )
}

fn preservel(r: &mut f32, g: &mut f32, b: &mut f32, l: f32) {
    let max = (*r).max(*g).max(*b);
    let min = (*r).min(*g).min(*b);
    let l = l * 0.5;
    let mut h;
    if *r == *g && *g == *b {
        h = 0.0;
    } else if max == *r {
        h = 60.0 * (0.0 + (*g - *b) / (max - min));
    } else if max == *g {
        h = 60.0 * (2.0 + (*b - *r) / (max - min));
    } else if max == *b {
        h = 60.0 * (4.0 + (*r - *g) / (max - min));
    } else {
        h = 0.0;
    }
    if h < 0.0 {
        h += 360.0;
    }
    let s = if max == 1.0 || min == 0.0 {
        0.0
    } else {
        (max - min) / (1.0 - (2.0 * l - 1.0).abs())
    };
    *r = hfun(0.0, h, s, l);
    *g = hfun(8.0, h, s, l);
    *b = hfun(4.0, h, s, l);
}

pub struct ColorBalanceFilter {
    in_pads: Vec<FilterPad>,
    out_pads: Vec<FilterPad>,
    pub cyan_red: ColorRange,
    pub magenta_green: ColorRange,
    pub yellow_blue: ColorRange,
    pub preserve_lightness: i32,
    rgba_map: [u8; 4],
    depth: i32,
    max: i32,
    step: i32,
    format: i32,
    configured: bool,
}

impl ColorBalanceFilter {
    pub fn parse(args: &str) -> Result<Box<Self>, i32> {
        let mut s = Self {
            in_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            out_pads: vec![FilterPad::new("default", MEDIA_VIDEO)],
            cyan_red: ColorRange::default(),
            magenta_green: ColorRange::default(),
            yellow_blue: ColorRange::default(),
            preserve_lightness: 0,
            rgba_map: [0, 1, 2, 3],
            depth: 8,
            max: 255,
            step: 0,
            format: -1,
            configured: false,
        };
        let positional = ["rs", "gs", "bs", "rm", "gm", "bm", "rh", "gh", "bh", "pl"];
        walk_opts(args, &positional, |key, val| {
            if key == "pl" {
                s.preserve_lightness = parse_bool(&val)?;
                if !(0..=1).contains(&s.preserve_lightness) {
                    return Err(EINVAL);
                }
                return Ok(());
            }
            let v = parse_f32(val)?;
            if !(-1.0..=1.0).contains(&v) {
                return Err(EINVAL);
            }
            let target = match key {
                "rs" => &mut s.cyan_red.shadows,
                "gs" => &mut s.magenta_green.shadows,
                "bs" => &mut s.yellow_blue.shadows,
                "rm" => &mut s.cyan_red.midtones,
                "gm" => &mut s.magenta_green.midtones,
                "bm" => &mut s.yellow_blue.midtones,
                "rh" => &mut s.cyan_red.highlights,
                "gh" => &mut s.magenta_green.highlights,
                "bh" => &mut s.yellow_blue.highlights,
                _ => return Err(EINVAL),
            };
            *target = v;
            Ok(())
        })?;
        Ok(Box::new(s))
    }

    fn format_ok(d: &PixDesc) -> bool {
        d.flags & AV_PIX_FMT_FLAG_RGB != 0
            && d.flags
                & (AV_PIX_FMT_FLAG_BE
                    | AV_PIX_FMT_FLAG_HWACCEL
                    | AV_PIX_FMT_FLAG_BAYER
                    | AV_PIX_FMT_FLAG_PALETTE
                    | AV_PIX_FMT_FLAG_BITSTREAM
                    | AV_PIX_FMT_FLAG_FLOAT)
                == 0
            && (8..=16).contains(&d.comp[0].depth)
    }

    fn process_planar8(&self, f: &AVFrame, d: &PixDesc) -> Result<AVFrame, i32> {
        let g = get_plane(f, 0, d)?;
        let b = get_plane(f, 1, d)?;
        let r = get_plane(f, 2, d)?;
        let a = if f.buf[3].is_some() {
            Some(get_plane(f, 3, d)?)
        } else {
            None
        };
        let (w, h) = (g.pw, g.ph);
        let max = self.max as f32;
        let (mut og, mut ob, mut or, mut oa) = (
            vec![0u8; w * h],
            vec![0u8; w * h],
            vec![0u8; w * h],
            vec![0u8; w * h],
        );
        for y in 0..h {
            for x in 0..w {
                let rv = r.data[y * r.linesize + x] as f32 / max;
                let gv = g.data[y * g.linesize + x] as f32 / max;
                let bv = b.data[y * b.linesize + x] as f32 / max;
                let l = rv.max(gv).max(bv) + rv.min(gv).min(bv);
                let mut rr = get_component(
                    rv,
                    l,
                    self.cyan_red.shadows,
                    self.cyan_red.midtones,
                    self.cyan_red.highlights,
                );
                let mut gg = get_component(
                    gv,
                    l,
                    self.magenta_green.shadows,
                    self.magenta_green.midtones,
                    self.magenta_green.highlights,
                );
                let mut bb = get_component(
                    bv,
                    l,
                    self.yellow_blue.shadows,
                    self.yellow_blue.midtones,
                    self.yellow_blue.highlights,
                );
                if self.preserve_lightness != 0 {
                    preservel(&mut rr, &mut gg, &mut bb, l);
                }
                let o = y * w + x;
                or[o] = av_clip_uint8(lrintf(rr * max));
                og[o] = av_clip_uint8(lrintf(gg * max));
                ob[o] = av_clip_uint8(lrintf(bb * max));
                if let Some(a) = &a {
                    oa[o] = a.data[y * a.linesize + x];
                }
            }
        }
        let mut planes = vec![og, ob, or];
        if a.is_some() {
            planes.push(oa);
        }
        let ls = vec![w as i32; planes.len()];
        Ok(make_video_output(f, f.width, f.height, planes, &ls))
    }

    fn process_planar16(&self, f: &AVFrame, d: &PixDesc) -> Result<AVFrame, i32> {
        let g = get_plane(f, 0, d)?;
        let b = get_plane(f, 1, d)?;
        let r = get_plane(f, 2, d)?;
        let a = if f.buf[3].is_some() {
            Some(get_plane(f, 3, d)?)
        } else {
            None
        };
        let (w, h) = (g.pw, g.ph);
        let max = self.max as f32;
        let rd = |data: &[u8], ls: usize, y: usize, x: usize| -> u16 {
            let o = y * ls + 2 * x;
            u16::from_le_bytes([data[o], data[o + 1]])
        };
        let (mut og, mut ob, mut or, mut oa) = (
            vec![0u16; w * h],
            vec![0u16; w * h],
            vec![0u16; w * h],
            vec![0u16; w * h],
        );
        for y in 0..h {
            for x in 0..w {
                let rv = rd(r.data, r.linesize, y, x) as f32 / max;
                let gv = rd(g.data, g.linesize, y, x) as f32 / max;
                let bv = rd(b.data, b.linesize, y, x) as f32 / max;
                let l = rv.max(gv).max(bv) + rv.min(gv).min(bv);
                let mut rr = get_component(
                    rv,
                    l,
                    self.cyan_red.shadows,
                    self.cyan_red.midtones,
                    self.cyan_red.highlights,
                );
                let mut gg = get_component(
                    gv,
                    l,
                    self.magenta_green.shadows,
                    self.magenta_green.midtones,
                    self.magenta_green.highlights,
                );
                let mut bb = get_component(
                    bv,
                    l,
                    self.yellow_blue.shadows,
                    self.yellow_blue.midtones,
                    self.yellow_blue.highlights,
                );
                if self.preserve_lightness != 0 {
                    preservel(&mut rr, &mut gg, &mut bb, l);
                }
                let o = y * w + x;
                or[o] = av_clip_uintp2(lrintf(rr * max), self.depth) as u16;
                og[o] = av_clip_uintp2(lrintf(gg * max), self.depth) as u16;
                ob[o] = av_clip_uintp2(lrintf(bb * max), self.depth) as u16;
                if let Some(a) = &a {
                    oa[o] = rd(a.data, a.linesize, y, x);
                }
            }
        }
        let mut planes = Vec::new();
        for p in [og, ob, or] {
            let mut v = Vec::with_capacity(p.len() * 2);
            for s in p {
                v.extend_from_slice(&s.to_le_bytes());
            }
            planes.push(v);
        }
        if a.is_some() {
            let mut v = Vec::with_capacity(oa.len() * 2);
            for s in oa {
                v.extend_from_slice(&s.to_le_bytes());
            }
            planes.push(v);
        }
        let ls = vec![(w * 2) as i32; planes.len()];
        Ok(make_video_output(f, f.width, f.height, planes, &ls))
    }

    fn process_packed(&self, f: &AVFrame, d: &PixDesc) -> Result<AVFrame, i32> {
        let pl = get_plane(f, 0, d)?;
        let w = pl.pw;
        let h = pl.ph;
        let step = (self.step >> if self.depth > 8 { 1 } else { 0 }) as usize;
        let bps = if self.depth > 8 { 2 } else { 1 };
        let row = w * step * bps;
        let mut out = vec![0u8; row * h];
        let max = self.max as f32;
        let map = self.rgba_map;
        let read = |data: &[u8], off: usize| -> u32 {
            if bps == 1 {
                data[off] as u32
            } else {
                u16::from_le_bytes([data[off], data[off + 1]]) as u32
            }
        };
        for y in 0..h {
            for x in 0..w {
                let base = y * pl.linesize + x * step * bps;
                let rv = read(pl.data, base + map[0] as usize * bps) as f32 / max;
                let gv = read(pl.data, base + map[1] as usize * bps) as f32 / max;
                let bv = read(pl.data, base + map[2] as usize * bps) as f32 / max;
                let l = rv.max(gv).max(bv) + rv.min(gv).min(bv);
                let mut rr = get_component(
                    rv,
                    l,
                    self.cyan_red.shadows,
                    self.cyan_red.midtones,
                    self.cyan_red.highlights,
                );
                let mut gg = get_component(
                    gv,
                    l,
                    self.magenta_green.shadows,
                    self.magenta_green.midtones,
                    self.magenta_green.highlights,
                );
                let mut bb = get_component(
                    bv,
                    l,
                    self.yellow_blue.shadows,
                    self.yellow_blue.midtones,
                    self.yellow_blue.highlights,
                );
                if self.preserve_lightness != 0 {
                    preservel(&mut rr, &mut gg, &mut bb, l);
                }
                let o = y * row + x * step * bps;
                let write = |buf: &mut [u8], off: usize, v: u32| {
                    if bps == 1 {
                        buf[off] = av_clip_uint8(v as i32);
                    } else {
                        let v = av_clip_uintp2(v as i32, self.depth) as u16;
                        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
                    }
                };
                write(&mut out, o + map[0] as usize * bps, lrintf(rr * max) as u32);
                write(&mut out, o + map[1] as usize * bps, lrintf(gg * max) as u32);
                write(&mut out, o + map[2] as usize * bps, lrintf(bb * max) as u32);
                if step == 4 {
                    let a = map[3] as usize * bps;
                    out[o + a..o + a + bps]
                        .copy_from_slice(&pl.data[base + a..base + a + bps]);
                }
            }
        }
        Ok(make_video_output(f, f.width, f.height, vec![out], &[row as i32]))
    }
}

impl FilterInstance for ColorBalanceFilter {
    fn name(&self) -> &str {
        "colorbalance"
    }
    fn inputs(&self) -> &[FilterPad] {
        &self.in_pads
    }
    fn outputs(&self) -> &[FilterPad] {
        &self.out_pads
    }
    fn configure(&mut self, in_link: &Link) -> Result<(), i32> {
        if in_link.format < 0 {
            return Ok(());
        }
        let d = av_pix_fmt_desc_get(in_link.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(EINVAL);
        }
        self.depth = d.comp[0].depth;
        self.max = (1i32 << self.depth) - 1;
        self.rgba_map = fill_rgba_map(d).unwrap_or([0, 1, 2, 3]);
        self.step = rustmpeg_util::av_get_padded_bits_per_pixel(in_link.format) >> 3;
        self.format = in_link.format;
        self.configured = true;
        Ok(())
    }
    fn filter_frame(&mut self, link: &Link, f: AVFrame) -> Result<AVFrame, i32> {
        if !self.configured || self.format != f.format {
            let mut l = link.clone();
            l.format = f.format;
            self.configure(&l)?;
        }
        let d = av_pix_fmt_desc_get(f.format).ok_or(AVERROR_INVALIDDATA)?;
        if !Self::format_ok(d) {
            return Err(AVERROR_INVALIDDATA);
        }
        let planar = plane_count(d) > 1;
        if planar {
            if self.depth <= 8 {
                self.process_planar8(&f, d)
            } else {
                self.process_planar16(&f, d)
            }
        } else {
            self.process_packed(&f, d)
        }
    }
}

// ---------------------------------------------------------------- factory

/// Factory for this batch (the crate-wide factory in `filters.rs` is
/// outside this module's write scope).
pub fn create_filter(spec: &str) -> Result<Box<dyn FilterInstance>, i32> {
    let (name, args) = match spec.split_once('=') {
        Some((n, a)) => (n.trim(), a),
        None => (spec.trim(), ""),
    };
    match name {
        "fade" => Ok(FadeFilter::parse(args)? as Box<dyn FilterInstance>),
        "drawbox" => Ok(DrawBoxFilter::parse(args)? as Box<dyn FilterInstance>),
        "vignette" => Ok(VignetteFilter::parse(args)? as Box<dyn FilterInstance>),
        "colorbalance" => Ok(ColorBalanceFilter::parse(args)? as Box<dyn FilterInstance>),
        _ => Err(EINVAL),
    }
}
