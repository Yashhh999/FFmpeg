//! `libavutil/eval.c` + `eval.h`: the arithmetic expression parser/evaluator.
//!
//! Port of FFmpeg 9.1 `eval.c` (855 lines). The C tree of `AVExpr` nodes maps
//! to [`AVExpr`] (root node plus the `AVExprRoot` state: ten scratch variables
//! and ten SFC64 PRNG states). `av_expr_parse`, `av_expr_eval`,
//! `av_expr_parse_and_eval`, `av_expr_count_vars`, `av_expr_count_func` and
//! `av_expr_free` keep their upstream names and semantics; error values are
//! the exact `AVERROR(EINVAL)` / `AVERROR(ENOMEM)` codes.
//!
//! # Version note (branch head vs the 9.1 release)
//!
//! The `release/9.1` branch head fetched for this port differs from the
//! `n9.1` release tag (which the installed ffmpeg 9.1 oracle is built from)
//! in exactly five return statements: `random()`, `randomi()`, `while()`,
//! `taylor()` and `root()` gained an `e->value` unary-sign factor after the
//! 9.1 release. This port follows the oracle (`n9.1`): the sign multiplier is
//! ignored by those five functions, documented at each site. Every other
//! line is identical to both versions.
//!
//! Grammar (exactly what 9.1 implements - nothing more):
//!
//! * primary: number (`av_strtod`, incl. SI postfixes), named constant,
//!   builtin constant, `(expr)`, or `name(arg[,arg[,arg]])`.
//! * `^` is left-associative and binds tighter than `* /`, which bind tighter
//!   than `+ -`. `;` is the sequence operator (value of the last subexpr).
//! * unary `+`/`-` are handled by `parse_pow`; `%`, `&&`, `||`, `?:`, the
//!   comma operator, unary `~` and unary `!` do **not** exist in 9.1
//!   `eval.c` (verified against the fetched source) - `mod()`, `eq()`, ...
//!   are functions instead.
//!
//! Builtin constants: `E`, `PI`, `PHI`, `QP2LAMBDA` (=118, from
//! `libavutil/avutil.h`). There is no `Q` constant in 9.1. Builtin functions:
//! `sinh cosh tanh sin cos tan atan asin acos exp log abs time squish gauss
//! mod max min eq gte gt lte lt ld isnan isinf st while taylor root floor ceil
//! trunc round sqrt not pow print random randomi hypot gcd if ifnot bitand
//! bitor between clip atan2 lerp sgn`.
//!
//! Also **not** in 9.1 `eval.c` (some of them appear in other FFmpeg
//! expression contexts or documentation): `gmtime`, `localtime`, `gmean`,
//! `harmonic_mean`.
//!
//! # Documented deviations / limits
//!
//! * `av_log` output (parse errors, `print()`) is not reproduced: there is no
//!   log context in this crate. Return values and error codes are identical.
//! * `time()` reads the wall clock (upstream `av_gettime()*1e-6`), so it is
//!   not reproducible and is excluded from oracle tests.
//! * C UB is replaced by defined Rust behaviour: out-of-range `double` to
//!   integer conversions saturate (Rust `as`), C would be undefined. In-range
//!   values are identical.
//! * `bitand`/`bitor` cast to C `long` ([`core::ffi::c_long`]): 32-bit on
//!   Windows (LLP64), 64-bit on Unix - exactly like the C build on the host.
//! * `av_strtod` decimal parsing is the C `strtod` grammar (longest valid
//!   prefix) evaluated by Rust's correctly-rounded parser; hex floats are
//!   converted by exact big-mantissa rounding. Hex *integer* literals go
//!   through `strtoul`, i.e. through C `unsigned long` ([`core::ffi::c_ulong`])
//!   exactly as upstream, including its 32-bit width on Windows.
//! * Allocation failure aborts in Rust; the `AVERROR(ENOMEM)` paths that
//!   remain observable (expression depth) are preserved.
//! * C leaves the evaluation order of `func2` arguments unspecified; the
//!   Rust port evaluates the first argument, then the second (as written).
//!   Builtin nodes follow the C order exactly (verified by the oracle).

use core::any::Any;
use core::ffi::{c_long, c_ulong};

use crate::char::av_clip;
use crate::mathematics::av_gcd;

/// `MAX_DEPTH` in eval.c.
const MAX_DEPTH: i16 = 100;
/// `VARS` in eval.c: number of scratch variables / PRNG states.
const VARS: usize = 10;
/// `AVERROR(EINVAL)`.
const EINVAL: i32 = crate::error::averror(22);
/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = crate::error::averror(12);
/// `AV_LOG_INFO` (libavutil/log.h).
const AV_LOG_INFO: i32 = 32;

/// `M_PHI` from libavutil/mathematics.h.
#[allow(clippy::excessive_precision)]
const M_PHI: f64 = 1.618_033_988_749_894_848_20;

// ---------------------------------------------------------------- utilities

/// C `isspace` in the "C" locale (also FFmpeg's `av_isspace`).
#[inline]
fn is_c_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// `av_clipd` (libavutil/common.h).
#[inline]
fn av_clipd(a: f64, amin: f64, amax: f64) -> f64 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `ff_exp10(x) = exp2(M_LOG2_10 * x)` (libavutil/ffmath.h).
#[inline]
fn ff_exp10(x: f64) -> f64 {
    (core::f64::consts::LOG2_10 * x).exp2()
}

/// `etime(v)`: `av_gettime() * 0.000001`; the argument is ignored.
fn etime(_v: f64) -> f64 {
    let us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0);
    us as f64 * 0.000001
}

// -------------------------------------------------------------- av_strtod

/// The SI prefix table from eval.c: `(exp, bin_val, dec_val)` per letter.
/// Letters that are absent from the C table have `exp == 0` and are treated
/// as "no prefix" (the C code only consumes a postfix when `exp` is nonzero).
fn si_prefix(c: u8) -> Option<(i8, f64, f64)> {
    Some(match c {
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
        _ => return None,
    })
}

/// `av_strtod`: C `strtod` (or `strtoul` for a leading `0x`), then the
/// SI/binary/byte/dB postfixes. `tail` receives the index one past the last
/// parsed character (C `char **tail`, which may be NULL upstream).
pub fn av_strtod(numstr: &str, tail: Option<&mut usize>) -> f64 {
    let (d, next) = av_strtod_bytes(numstr.as_bytes());
    if let Some(t) = tail {
        *t = next;
    }
    d
}

/// Byte-slice form used by the parser; returns `(value, end_index)`.
fn av_strtod_bytes(b: &[u8]) -> (f64, usize) {
    let (mut d, mut next) =
        if b.first() == Some(&b'0') && b.get(1).is_some_and(|c| (c | 0x20) == b'x') {
            strtoul16(b)
        } else {
            strtod_prefix(b)
        };

    // If parsing succeeded, check for and interpret postfixes.
    if next != 0 {
        if b.get(next) == Some(&b'd') && b.get(next + 1) == Some(&b'B') {
            // Treat dB as decibels instead of decibytes.
            d = ff_exp10(d / 20.0);
            next += 2;
        } else if let Some(&c) = b.get(next) {
            if (b'E'..=b'z').contains(&c) {
                if let Some((e, bin, dec)) = si_prefix(c) {
                    if e != 0 {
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
        }

        if b.get(next) == Some(&b'B') {
            d *= 8.0;
            next += 1;
        }
    }
    (d, next)
}

/// C `strtoul(s, &next, 16)` for a string that starts with `0x`/`0X`.
///
/// `unsigned long` is 32-bit on Windows and 64-bit on Unix; the value is
/// accumulated in `c_ulong` so overflow saturates to `ULONG_MAX` on every
/// host exactly like the C library.
fn strtoul16(b: &[u8]) -> (f64, usize) {
    // av_strtod only takes this path when b[0] == '0' and b[1] is 'x'/'X',
    // so there is no leading whitespace or sign for strtoul to skip.
    let mut i = 2;
    let mut val: c_ulong = 0;
    let mut any = false;
    while let Some(&c) = b.get(i) {
        let digit = match c {
            b'0'..=b'9' => (c - b'0') as c_ulong,
            b'a'..=b'f' => (c - b'a' + 10) as c_ulong,
            b'A'..=b'F' => (c - b'A' + 10) as c_ulong,
            _ => break,
        };
        any = true;
        val = val
            .saturating_mul(16)
            .saturating_add(digit)
            .min(c_ulong::MAX);
        i += 1;
    }
    if !any {
        // strtoul consumes the leading '0' (a valid hex digit) but not the
        // 'x' when no hex digit follows the prefix.
        return (0.0, 1);
    }
    (val as f64, i)
}

/// C `strtod` prefix parsing: longest valid prefix of the C grammar.
/// Returns `(value, end_index)`, `end_index == 0` when no conversion exists.
fn strtod_prefix(b: &[u8]) -> (f64, usize) {
    let mut i = 0;
    while i < b.len() && is_c_space(b[i]) {
        i += 1;
    }
    let mut sign = 1.0f64;
    match b.get(i) {
        Some(&b'+') => i += 1,
        Some(&b'-') => {
            sign = -1.0;
            i += 1;
        }
        _ => {}
    }
    // inf / infinity
    if starts_with_ci(&b[i..], b"inf") {
        let mut j = i + 3;
        if starts_with_ci(&b[j..], b"inity") {
            j += 5;
        }
        return (sign * f64::INFINITY, j);
    }
    // nan / nan(n-char-sequence)
    if starts_with_ci(&b[i..], b"nan") {
        let mut j = i + 3;
        if b.get(j) == Some(&b'(') {
            let mut k = j + 1;
            while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') {
                k += 1;
            }
            if b.get(k) == Some(&b')') {
                j = k + 1;
            }
        }
        return (f64::NAN, j);
    }
    // Hexadecimal float (only reachable here with a sign or whitespace before
    // it, since av_strtod intercepts a leading "0x" with strtoul).
    if b.get(i) == Some(&b'0') && b.get(i + 1).is_some_and(|&c| c == b'x' || c == b'X') {
        if let Some(r) = strtod_hex(b, i, sign) {
            return r;
        }
        // No hex digit after the prefix: strtod falls back to the decimal
        // form ("0"), leaving the tail at the 'x'.
    }
    // Decimal.
    let int_start = i;
    while b.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
    }
    let int_end = i;
    let mut frac_start = i;
    let mut frac_end = i;
    let mut dot = false;
    if b.get(i) == Some(&b'.') {
        dot = true;
        i += 1;
        frac_start = i;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        frac_end = i;
    }
    if int_end == int_start && frac_end == frac_start {
        // No digits at all: no conversion (tail is the original pointer).
        return (0.0, 0);
    }
    let mut end = i;
    if matches!(b.get(i), Some(b'e' | b'E')) {
        let mut k = i + 1;
        if matches!(b.get(k), Some(b'+' | b'-')) {
            k += 1;
        }
        if b.get(k).is_some_and(u8::is_ascii_digit) {
            while b.get(k).is_some_and(u8::is_ascii_digit) {
                k += 1;
            }
            end = k;
        }
    }
    // Normalise to a form Rust's correctly-rounded parser always accepts
    // (C allows "1." / ".5" / "1.e3").
    let mut t = String::new();
    if sign < 0.0 {
        t.push('-');
    }
    if int_end == int_start {
        t.push('0');
    } else {
        t.push_str(core::str::from_utf8(&b[int_start..int_end]).unwrap_or("0"));
    }
    if dot {
        t.push('.');
        if frac_end == frac_start {
            t.push('0');
        } else {
            t.push_str(core::str::from_utf8(&b[frac_start..frac_end]).unwrap_or("0"));
        }
    }
    if end > i {
        t.push_str(core::str::from_utf8(&b[i..end]).unwrap_or(""));
    }
    (t.parse::<f64>().unwrap_or(0.0), end)
}

/// C `strtod` for hexadecimal floats: `[sign] 0x hexdigits [. hexdigits]
/// [p [sign] digits]`, converted to the nearest `f64` (round-to-nearest-even)
/// via an exact big-mantissa representation. `None` when the prefix has no
/// hex digit (strtod then falls back to the plain `0`).
fn strtod_hex(b: &[u8], mut i: usize, sign: f64) -> Option<(f64, usize)> {
    i += 2; // "0x"
    let mut nibbles: Vec<u8> = Vec::new();
    let mut frac_nibbles: i64 = 0;
    let mut any = false;
    while let Some(&c) = b.get(i) {
        match (c as char).to_digit(16) {
            Some(d) => {
                nibbles.push(d as u8);
                any = true;
                i += 1;
            }
            None => break,
        }
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        while let Some(&c) = b.get(i) {
            match (c as char).to_digit(16) {
                Some(d) => {
                    nibbles.push(d as u8);
                    frac_nibbles += 1;
                    any = true;
                    i += 1;
                }
                None => break,
            }
        }
    }
    if !any {
        return None;
    }
    let mut pexp: i64 = 0;
    if matches!(b.get(i), Some(b'p' | b'P')) {
        let mut k = i + 1;
        let mut esign = 1i64;
        match b.get(k) {
            Some(b'+') => k += 1,
            Some(b'-') => {
                esign = -1;
                k += 1;
            }
            _ => {}
        }
        if b.get(k).is_some_and(u8::is_ascii_digit) {
            let mut v: i64 = 0;
            while let Some(&c) = b.get(k) {
                if !c.is_ascii_digit() {
                    break;
                }
                v = v.saturating_mul(10).saturating_add((c - b'0') as i64);
                k += 1;
            }
            pexp = esign * v;
            i = k;
        }
    }
    let exp2 = pexp.saturating_sub(frac_nibbles.saturating_mul(4));
    Some((sign * mantissa_to_f64(&nibbles, exp2), i))
}

/// Convert `M * 2^exp2` (M given as hex nibbles, most significant first) to
/// the nearest f64, ties to even.
fn mantissa_to_f64(nibbles: &[u8], exp2: i64) -> f64 {
    let Some(first) = nibbles.iter().position(|&d| d != 0) else {
        return 0.0;
    };
    let digits = &nibbles[first..];
    // Keep the top 128 bits exactly; everything below contributes a sticky
    // bit and a power-of-two exponent adjustment.
    let take = digits.len().min(32);
    let mut acc: u128 = 0;
    for &d in &digits[..take] {
        acc = (acc << 4) | d as u128;
    }
    let dropped = (digits.len() - take) as i64;
    let sticky = digits[take..].iter().any(|&d| d != 0);
    let exp2 = exp2.saturating_add(dropped.saturating_mul(4));
    round_mantissa_to_f64(acc, sticky, exp2)
}

/// Extract the integer part of `acc >> shift` plus the round bit and sticky
/// information. `shift` may be negative (left shift), zero, or larger than
/// the width of `acc`.
fn extract_bits(acc: u128, sticky_in: bool, shift: i32) -> (u64, bool, bool) {
    if shift > 0 {
        let sh = shift as u32;
        let q = if sh >= 128 { 0 } else { (acc >> sh) as u64 };
        let round = if (1..=128).contains(&sh) {
            ((acc >> (sh - 1)) & 1) != 0
        } else {
            false
        };
        let low = if sh >= 2 {
            if sh - 1 >= 128 {
                u128::MAX
            } else {
                (1u128 << (sh - 1)) - 1
            }
        } else {
            0
        };
        (q, round, sticky_in || (acc & low) != 0)
    } else if shift == 0 {
        (acc as u64, false, sticky_in)
    } else {
        // Fewer than 53 significant bits so far: the left shift fits u64.
        ((acc << (-shift)) as u64, false, sticky_in)
    }
}

/// Round `(acc + fraction) * 2^exp2` to f64, where `sticky` says the fraction
/// is nonzero. `acc != 0`. Rounding is done once, directly at the target
/// precision (53 bits for normals, fewer for subnormals), ties to even.
fn round_mantissa_to_f64(acc: u128, sticky_in: bool, exp2: i64) -> f64 {
    debug_assert!(acc != 0);
    let msb = 127 - acc.leading_zeros() as i32; // 0-based position of top bit
    let e_top = exp2.saturating_add(msb as i64); // exponent of the leading bit
    if e_top >= -1022 {
        // Normal: 53 significant bits.
        let shift = msb - 52;
        let (q, round, sticky) = extract_bits(acc, sticky_in, shift);
        let mut q = q;
        let mut k = exp2.saturating_add(shift as i64);
        if round && (sticky || (q & 1) != 0) {
            q += 1;
            if q == 1u64 << 53 {
                q >>= 1;
                k += 1;
            }
        }
        let e = k + 52;
        if e >= 1024 {
            return f64::INFINITY;
        }
        let bits = (((e + 1023) as u64) << 52) | (q - (1u64 << 52));
        f64::from_bits(bits)
    } else {
        // Subnormal: the encodable precision shrinks as the exponent drops;
        // the rounded value is the subnormal mantissa field itself (a carry
        // to 2^52 is exactly the smallest normal).
        let prec = (e_top + 1075).max(0) as i32;
        let shift = msb - (prec - 1);
        let (q, round, sticky) = extract_bits(acc, sticky_in, shift);
        let mut m = q;
        if round && (sticky || (m & 1) != 0) {
            m += 1;
        }
        f64::from_bits(m)
    }
}

fn starts_with_ci(hay: &[u8], needle: &[u8]) -> bool {
    hay.len() >= needle.len()
        && hay[..needle.len()]
            .iter()
            .zip(needle)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
}

// --------------------------------------------------------------- SFC64 PRNG

/// `FFSFC64` (libavutil/sfc64.h) - the PRNG behind `random()`/`randomi()`.
#[derive(Clone, Copy, Default)]
struct FFSFC64 {
    a: u64,
    b: u64,
    c: u64,
    counter: u64,
}

impl FFSFC64 {
    /// `ff_sfc64_get`.
    fn get(&mut self) -> u64 {
        let tmp = self.a.wrapping_add(self.b).wrapping_add(self.counter);
        self.counter = self.counter.wrapping_add(1);
        self.a = self.b ^ (self.b >> 11);
        self.b = self.c.wrapping_add(self.c << 3);
        self.c = (self.c << 24 | self.c >> 40).wrapping_add(tmp);
        tmp
    }

    /// `ff_sfc64_init`.
    fn init(&mut self, seeda: u64, seedb: u64, seedc: u64, mut rounds: i32) {
        self.a = seeda;
        self.b = seedb;
        self.c = seedc;
        self.counter = 1;
        while rounds > 0 {
            self.get();
            rounds -= 1;
        }
    }
}

// ------------------------------------------------------------- expression IR

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ExprType {
    Value,
    Const,
    Func0,
    Func1,
    Func2,
    Squish,
    Gauss,
    Ld,
    IsNan,
    IsInf,
    Mod,
    Max,
    Min,
    Eq,
    Gt,
    Gte,
    Lte,
    Lt,
    Pow,
    Mul,
    Div,
    Add,
    Last,
    St,
    While,
    Taylor,
    Root,
    Floor,
    Ceil,
    Trunc,
    Round,
    Sqrt,
    Not,
    Random,
    Hypot,
    Gcd,
    If,
    IfNot,
    Print,
    BitAnd,
    BitOr,
    Between,
    Clip,
    Atan2,
    Lerp,
    Sgn,
    Randomi,
}

/// Builtin zero-argument-name math functions (`e_func0`).
#[derive(Clone, Copy)]
enum Func0 {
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
    Time,
}

/// User function with one argument: C `double (*)(void *, double)`.
pub type ExprFunc1 = fn(&mut (dyn Any + 'static), f64) -> f64;
/// User function with two arguments: C `double (*)(void *, double, double)`.
pub type ExprFunc2 = fn(&mut (dyn Any + 'static), f64, f64) -> f64;

/// One node of the expression tree (C `struct AVExpr` without the root
/// fields; the union of function pointers is split into typed options).
struct Node {
    ty: ExprType,
    depth: i16,
    const_index: i32,
    /// Number value, or sign multiplier for the other node types.
    value: f64,
    func0: Option<Func0>,
    func1: Option<ExprFunc1>,
    func2: Option<ExprFunc2>,
    param: [Option<Box<Node>>; 3],
}

impl Node {
    fn new() -> Self {
        Node {
            ty: ExprType::Value,
            depth: 0,
            const_index: 0,
            value: 0.0,
            func0: None,
            func1: None,
            func2: None,
            param: [None, None, None],
        }
    }
}

/// Parsed expression (C opaque `AVExpr`; the root also owns
/// `AVExprRoot::var` and `prng_state`, which persist across evaluations).
pub struct AVExpr {
    root: Node,
    var: [f64; VARS],
    prng_state: [FFSFC64; VARS],
}

impl core::fmt::Debug for AVExpr {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // Opaque upstream; expose just the type name.
        f.debug_struct("AVExpr").finish_non_exhaustive()
    }
}

// ------------------------------------------------------------------- parser

struct Parser<'a> {
    /// `p.stack_index`: recursion guard, starts at 100.
    stack_index: i32,
    /// Cleaned expression bytes (`p.s`, NUL-terminated in C).
    s: &'a [u8],
    /// Current byte offset (`p.s`).
    pos: usize,
    const_names: &'a [&'a str],
    func1_names: &'a [&'a str],
    funcs1: &'a [ExprFunc1],
    func2_names: &'a [&'a str],
    funcs2: &'a [ExprFunc2],
}

impl Parser<'_> {
    #[inline]
    fn at(&self, i: usize) -> u8 {
        self.s.get(i).copied().unwrap_or(0)
    }

    #[inline]
    fn cur(&self) -> u8 {
        self.at(self.pos)
    }
}

/// `IS_IDENTIFIER_CHAR(c)`.
#[inline]
fn is_identifier_char(c: u8) -> bool {
    c.is_ascii_digit() || c.is_ascii_lowercase() || c.is_ascii_uppercase() || c == b'_'
}

/// `strmatch(s, prefix)`: prefix match that must end on a non-identifier.
fn strmatch(s: &[u8], prefix: &str) -> bool {
    let pb = prefix.as_bytes();
    for (i, &c) in pb.iter().enumerate() {
        if s.get(i).copied().unwrap_or(0) != c {
            return false;
        }
    }
    !is_identifier_char(s.get(pb.len()).copied().unwrap_or(0))
}

/// Builtin constants in eval.c order.
const CONSTANTS: &[(&str, f64)] = &[
    ("E", core::f64::consts::E),
    ("PI", core::f64::consts::PI),
    ("PHI", M_PHI),
    ("QP2LAMBDA", 118.0),
];

fn make_eval_expr(
    ty: ExprType,
    value: f64,
    p0: Box<Node>,
    p1: Box<Node>,
) -> Result<Box<Node>, i32> {
    let depth = p0.depth.max(p1.depth) + 1;
    if depth > MAX_DEPTH {
        // The C code returns NULL here; callers map that to AVERROR(ENOMEM).
        return Err(ENOMEM);
    }
    let mut e = Box::new(Node::new());
    e.ty = ty;
    e.value = value;
    e.param[0] = Some(p0);
    e.param[1] = Some(p1);
    e.depth = depth;
    Ok(e)
}

fn parse_expr(p: &mut Parser) -> Result<Box<Node>, i32> {
    // Protect against stack overflows.
    if p.stack_index <= 0 {
        return Err(EINVAL);
    }
    p.stack_index -= 1;

    let mut e0 = parse_subexpr(p)?;
    while p.cur() == b';' {
        p.pos += 1;
        let e1 = e0;
        let e2 = parse_subexpr(p)?;
        e0 = make_eval_expr(ExprType::Last, 1.0, e1, e2)?;
    }

    p.stack_index += 1;
    Ok(e0)
}

fn parse_subexpr(p: &mut Parser) -> Result<Box<Node>, i32> {
    let mut e0 = parse_term(p)?;
    // The sign is consumed by parse_term -> parse_factor -> parse_pow;
    // eval.c does not advance here.
    while p.cur() == b'+' || p.cur() == b'-' {
        let e1 = e0;
        let e2 = parse_term(p)?;
        e0 = make_eval_expr(ExprType::Add, 1.0, e1, e2)?;
    }
    Ok(e0)
}

fn parse_term(p: &mut Parser) -> Result<Box<Node>, i32> {
    let mut e0 = parse_factor(p)?;
    while p.cur() == b'*' || p.cur() == b'/' {
        let c = p.cur();
        p.pos += 1;
        let e1 = e0;
        let e2 = parse_factor(p)?;
        e0 = make_eval_expr(
            if c == b'*' {
                ExprType::Mul
            } else {
                ExprType::Div
            },
            1.0,
            e1,
            e2,
        )?;
    }
    Ok(e0)
}

fn parse_factor(p: &mut Parser) -> Result<Box<Node>, i32> {
    let (mut e0, sign) = parse_db(p)?;
    while p.cur() == b'^' {
        p.pos += 1;
        let (e2, sign2) = parse_db(p)?;
        let mut pow = make_eval_expr(ExprType::Pow, 1.0, e0, e2)?;
        if let Some(rhs) = pow.param[1].as_mut() {
            rhs.value *= (sign2 | 1) as f64;
        }
        e0 = pow;
    }
    e0.value *= (sign | 1) as f64;
    Ok(e0)
}

fn parse_pow(p: &mut Parser) -> Result<(Box<Node>, i32), i32> {
    let sign = if p.cur() == b'+' {
        1
    } else if p.cur() == b'-' {
        -1
    } else {
        0
    };
    // *sign & 1 advances exactly one byte for +/-.
    if sign != 0 {
        p.pos += 1;
    }
    Ok((parse_primary(p)?, sign))
}

fn parse_db(p: &mut Parser) -> Result<(Box<Node>, i32), i32> {
    // Do not filter out the negative sign when parsing a dB value:
    // -3dB is not -(3dB).
    if p.cur() == b'-' {
        let (_, used) = strtod_prefix(&p.s[p.pos..]);
        let next = p.pos + used;
        if next != p.pos && p.at(next) == b'd' && p.at(next + 1) == b'B' {
            return Ok((parse_primary(p)?, 0));
        }
    }
    parse_pow(p)
}

fn parse_primary(p: &mut Parser) -> Result<Box<Node>, i32> {
    let mut d = Box::new(Node::new());
    let next = p.pos; // token start (`char *next`)

    // number
    let (num, used) = av_strtod_bytes(&p.s[p.pos..]);
    if used != 0 {
        d.value = num;
        d.ty = ExprType::Value;
        p.pos += used;
        return Ok(d);
    }
    d.value = 1.0;

    // named constants (caller-provided)
    for (i, name) in p.const_names.iter().enumerate() {
        if strmatch(&p.s[p.pos..], name) {
            p.pos += name.len();
            d.ty = ExprType::Const;
            d.const_index = i as i32;
            return Ok(d);
        }
    }
    // builtin constants
    for (name, value) in CONSTANTS {
        if strmatch(&p.s[p.pos..], name) {
            p.pos += name.len();
            d.ty = ExprType::Value;
            d.value = *value;
            return Ok(d);
        }
    }

    let Some(paren) = p.s[p.pos..].iter().position(|&c| c == b'(') else {
        // Undefined constant or missing '('.
        p.pos = next;
        return Err(EINVAL);
    };
    p.pos += paren + 1; // "("

    if p.at(next) == b'(' {
        // Special case: parenthesised expression.
        let inner = parse_expr(p)?;
        if p.cur() != b')' {
            return Err(EINVAL);
        }
        p.pos += 1; // ")"
        return Ok(inner);
    }

    d.param[0] = Some(parse_expr(p)?);
    if p.cur() == b',' {
        p.pos += 1;
        // Upstream ignores the return value for the 2nd/3rd arguments; a
        // failed parse leaves the parameter NULL.
        if let Ok(arg) = parse_expr(p) {
            d.param[1] = Some(arg);
        }
    }
    if p.cur() == b',' {
        p.pos += 1;
        if let Ok(arg) = parse_expr(p) {
            d.param[2] = Some(arg);
        }
    }
    if p.cur() != b')' {
        // Missing ')' or too many args.
        return Err(EINVAL);
    }
    p.pos += 1; // ")"

    for i in 0..3 {
        if let Some(pi) = d.param[i].as_ref() {
            d.depth = d.depth.max(pi.depth + 1);
        }
    }
    if d.depth > MAX_DEPTH {
        return Err(EINVAL);
    }

    let tok = &p.s[next..];
    let m = |name: &str| strmatch(tok, name);

    d.ty = ExprType::Func0;
    if m("sinh") {
        d.func0 = Some(Func0::Sinh);
    } else if m("cosh") {
        d.func0 = Some(Func0::Cosh);
    } else if m("tanh") {
        d.func0 = Some(Func0::Tanh);
    } else if m("sin") {
        d.func0 = Some(Func0::Sin);
    } else if m("cos") {
        d.func0 = Some(Func0::Cos);
    } else if m("tan") {
        d.func0 = Some(Func0::Tan);
    } else if m("atan") {
        d.func0 = Some(Func0::Atan);
    } else if m("asin") {
        d.func0 = Some(Func0::Asin);
    } else if m("acos") {
        d.func0 = Some(Func0::Acos);
    } else if m("exp") {
        d.func0 = Some(Func0::Exp);
    } else if m("log") {
        d.func0 = Some(Func0::Log);
    } else if m("abs") {
        d.func0 = Some(Func0::Abs);
    } else if m("time") {
        d.func0 = Some(Func0::Time);
    } else if m("squish") {
        d.ty = ExprType::Squish;
    } else if m("gauss") {
        d.ty = ExprType::Gauss;
    } else if m("mod") {
        d.ty = ExprType::Mod;
    } else if m("max") {
        d.ty = ExprType::Max;
    } else if m("min") {
        d.ty = ExprType::Min;
    } else if m("eq") {
        d.ty = ExprType::Eq;
    } else if m("gte") {
        d.ty = ExprType::Gte;
    } else if m("gt") {
        d.ty = ExprType::Gt;
    } else if m("lte") {
        d.ty = ExprType::Lte;
    } else if m("lt") {
        d.ty = ExprType::Lt;
    } else if m("ld") {
        d.ty = ExprType::Ld;
    } else if m("isnan") {
        d.ty = ExprType::IsNan;
    } else if m("isinf") {
        d.ty = ExprType::IsInf;
    } else if m("st") {
        d.ty = ExprType::St;
    } else if m("while") {
        d.ty = ExprType::While;
    } else if m("taylor") {
        d.ty = ExprType::Taylor;
    } else if m("root") {
        d.ty = ExprType::Root;
    } else if m("floor") {
        d.ty = ExprType::Floor;
    } else if m("ceil") {
        d.ty = ExprType::Ceil;
    } else if m("trunc") {
        d.ty = ExprType::Trunc;
    } else if m("round") {
        d.ty = ExprType::Round;
    } else if m("sqrt") {
        d.ty = ExprType::Sqrt;
    } else if m("not") {
        d.ty = ExprType::Not;
    } else if m("pow") {
        d.ty = ExprType::Pow;
    } else if m("print") {
        d.ty = ExprType::Print;
    } else if m("random") {
        d.ty = ExprType::Random;
    } else if m("randomi") {
        d.ty = ExprType::Randomi;
    } else if m("hypot") {
        d.ty = ExprType::Hypot;
    } else if m("gcd") {
        d.ty = ExprType::Gcd;
    } else if m("if") {
        d.ty = ExprType::If;
    } else if m("ifnot") {
        d.ty = ExprType::IfNot;
    } else if m("bitand") {
        d.ty = ExprType::BitAnd;
    } else if m("bitor") {
        d.ty = ExprType::BitOr;
    } else if m("between") {
        d.ty = ExprType::Between;
    } else if m("clip") {
        d.ty = ExprType::Clip;
    } else if m("atan2") {
        d.ty = ExprType::Atan2;
    } else if m("lerp") {
        d.ty = ExprType::Lerp;
    } else if m("sgn") {
        d.ty = ExprType::Sgn;
    } else {
        for (i, name) in p.func1_names.iter().enumerate() {
            if strmatch(tok, name) {
                let Some(f) = p.funcs1.get(i).copied() else {
                    // C would store an out-of-bounds function pointer.
                    return Err(EINVAL);
                };
                d.func1 = Some(f);
                d.ty = ExprType::Func1;
                return Ok(d);
            }
        }
        for (i, name) in p.func2_names.iter().enumerate() {
            if strmatch(tok, name) {
                let Some(f) = p.funcs2.get(i).copied() else {
                    return Err(EINVAL);
                };
                d.func2 = Some(f);
                d.ty = ExprType::Func2;
                return Ok(d);
            }
        }
        // Unknown function.
        return Err(EINVAL);
    }

    Ok(d)
}

/// `verify_expr`: rejects trees with missing/extra arguments.
fn verify_expr(e: Option<&Node>) -> bool {
    let Some(e) = e else {
        return false;
    };
    match e.ty {
        ExprType::Value | ExprType::Const => true,
        ExprType::Func0
        | ExprType::Func1
        | ExprType::Squish
        | ExprType::Ld
        | ExprType::Gauss
        | ExprType::IsNan
        | ExprType::IsInf
        | ExprType::Floor
        | ExprType::Ceil
        | ExprType::Trunc
        | ExprType::Round
        | ExprType::Sqrt
        | ExprType::Not
        | ExprType::Random
        | ExprType::Sgn => verify_expr(e.param[0].as_deref()) && e.param[1].is_none(),
        ExprType::Print => {
            verify_expr(e.param[0].as_deref())
                && (e.param[1].is_none() || verify_expr(e.param[1].as_deref()))
        }
        ExprType::If | ExprType::IfNot | ExprType::Taylor => {
            verify_expr(e.param[0].as_deref())
                && verify_expr(e.param[1].as_deref())
                && (e.param[2].is_none() || verify_expr(e.param[2].as_deref()))
        }
        ExprType::Between | ExprType::Clip | ExprType::Lerp | ExprType::Randomi => {
            verify_expr(e.param[0].as_deref())
                && verify_expr(e.param[1].as_deref())
                && verify_expr(e.param[2].as_deref())
        }
        _ => {
            verify_expr(e.param[0].as_deref())
                && verify_expr(e.param[1].as_deref())
                && e.param[2].is_none()
        }
    }
}

// --------------------------------------------------------------- public API

/// `av_expr_parse`: parse `s` into an expression tree.
///
/// `const_names` are the identifiers accepted as variables (values are passed
/// to [`av_expr_eval`] in the same order); `func1_names`/`funcs1` and
/// `func2_names`/`funcs2` are parallel name/function arrays of user
/// functions. The C `log_offset`/`log_ctx` parameters only affect logging and
/// are dropped.
///
/// Returns `Err(AVERROR(EINVAL))` for syntax errors and
/// `Err(AVERROR(ENOMEM))` when the expression nests deeper than `MAX_DEPTH`
/// in a binary/sequence operator (upstream maps its NULL to ENOMEM).
pub fn av_expr_parse(
    s: &str,
    const_names: &[&str],
    func1_names: &[&str],
    funcs1: &[ExprFunc1],
    func2_names: &[&str],
    funcs2: &[ExprFunc2],
) -> Result<AVExpr, i32> {
    // Strip all C whitespace (even inside identifiers/numbers). C operates on
    // a NUL-terminated string, so anything after an embedded NUL is ignored.
    let s = match s.find('\0') {
        Some(i) => &s[..i],
        None => s,
    };
    let cleaned: Vec<u8> = s.bytes().filter(|&c| !is_c_space(c)).collect();
    let mut p = Parser {
        stack_index: 100,
        s: &cleaned,
        pos: 0,
        const_names,
        func1_names,
        funcs1,
        func2_names,
        funcs2,
    };

    let root = parse_expr(&mut p)?;
    if p.pos < p.s.len() {
        // Invalid chars at the end of the expression.
        return Err(EINVAL);
    }
    if !verify_expr(Some(&root)) {
        return Err(EINVAL);
    }
    Ok(AVExpr {
        root: *root,
        var: [0.0; VARS],
        prng_state: [FFSFC64::default(); VARS],
    })
}

/// `av_expr_parse_and_eval`.
///
/// The C function writes `NAN` to `*res` and returns the error; the Rust port
/// returns `Err(code)` instead (the value is implicitly NaN). A successfully
/// parsed expression whose value is NaN also returns `Err(AVERROR(EINVAL))`,
/// exactly like C.
#[allow(clippy::too_many_arguments)]
pub fn av_expr_parse_and_eval(
    s: &str,
    const_names: &[&str],
    const_values: &[f64],
    func1_names: &[&str],
    funcs1: &[ExprFunc1],
    func2_names: &[&str],
    funcs2: &[ExprFunc2],
    opaque: &mut (dyn Any + 'static),
) -> Result<f64, i32> {
    let mut e = av_expr_parse(s, const_names, func1_names, funcs1, func2_names, funcs2)?;
    let d = av_expr_eval(&mut e, const_values, opaque);
    if d.is_nan() { Err(EINVAL) } else { Ok(d) }
}

/// `av_expr_free`: C frees the tree (and, for the root, the variable state).
/// In Rust the value owns everything, so this simply consumes it.
pub fn av_expr_free(_e: AVExpr) {}

/// `av_expr_eval`: evaluate a parsed expression.
///
/// `const_values` are the values of the `const_names` given to
/// [`av_expr_parse`] (indexing past the end panics, like C's out-of-bounds
/// read); `opaque` is forwarded to user functions.
pub fn av_expr_eval(e: &mut AVExpr, const_values: &[f64], opaque: &mut (dyn Any + 'static)) -> f64 {
    let root = &e.root;
    let mut ctx = EvalCtx {
        const_values,
        opaque,
        var: &mut e.var,
        prng_state: &mut e.prng_state,
    };
    eval_node(&mut ctx, root)
}

/// `expr_count` - note the literal upstream recursion rule: a node whose
/// type is the target counts itself and does not descend.
fn expr_count(e: Option<&Node>, counter: &mut [u32], ty: ExprType) -> i32 {
    let Some(e) = e else {
        return EINVAL;
    };
    if counter.is_empty() {
        return EINVAL;
    }
    let mut i = 0;
    while e.ty != ty && i < 3 && e.param[i].is_some() {
        let _ = expr_count(e.param[i].as_deref(), counter, ty);
        i += 1;
    }
    if e.ty == ty && (e.const_index as usize) < counter.len() {
        let idx = e.const_index as usize;
        counter[idx] = counter[idx].wrapping_add(1);
    }
    0
}

/// `av_expr_count_vars`: count occurrences of each named variable. `size` in
/// C is `counter.len()` here.
pub fn av_expr_count_vars(e: &AVExpr, counter: &mut [u32]) -> i32 {
    expr_count(Some(&e.root), counter, ExprType::Const)
}

/// `av_expr_count_func`: count occurrences of user functions with `arg`
/// arguments (0 = variables, 1 = func1, 2 = func2). `size` in C is
/// `counter.len()` here. `arg` outside 0..=2 is undefined behaviour in C; the
/// Rust port returns `AVERROR(EINVAL)`.
pub fn av_expr_count_func(e: &AVExpr, counter: &mut [u32], arg: i32) -> i32 {
    let ty = match arg {
        0 => ExprType::Const,
        1 => ExprType::Func1,
        2 => ExprType::Func2,
        _ => return EINVAL,
    };
    expr_count(Some(&e.root), counter, ty)
}

impl AVExpr {
    /// Convenience: [`av_expr_parse`] with no user functions.
    pub fn parse(s: &str, const_names: &[&str]) -> Result<AVExpr, i32> {
        av_expr_parse(s, const_names, &[], &[], &[], &[])
    }

    /// Convenience: [`av_expr_eval`] with a unit opaque context.
    pub fn eval(&mut self, const_values: &[f64]) -> f64 {
        av_expr_eval(self, const_values, &mut ())
    }
}

// -------------------------------------------------------------- evaluator

struct EvalCtx<'a> {
    const_values: &'a [f64],
    opaque: &'a mut (dyn Any + 'static),
    var: &'a mut [f64; VARS],
    prng_state: &'a mut [FFSFC64; VARS],
}

#[inline]
fn param0(e: &Node) -> &Node {
    e.param[0]
        .as_deref()
        .expect("verify_expr guarantees param[0]")
}

#[inline]
fn param1(e: &Node) -> &Node {
    e.param[1]
        .as_deref()
        .expect("verify_expr guarantees param[1]")
}

/// `eval_expr`: mirrors the C switch, including evaluation order and the
/// exact arithmetic expressions.
fn eval_node(ctx: &mut EvalCtx, e: &Node) -> f64 {
    match e.ty {
        ExprType::Value => e.value,
        ExprType::Const => e.value * ctx.const_values[e.const_index as usize],
        ExprType::Func0 => {
            let x = eval_node(ctx, param0(e));
            let f = e.func0.expect("parser sets func0");
            e.value
                * match f {
                    Func0::Sin => x.sin(),
                    Func0::Cos => x.cos(),
                    Func0::Tan => x.tan(),
                    Func0::Atan => x.atan(),
                    Func0::Asin => x.asin(),
                    Func0::Acos => x.acos(),
                    Func0::Sinh => x.sinh(),
                    Func0::Cosh => x.cosh(),
                    Func0::Tanh => x.tanh(),
                    Func0::Exp => x.exp(),
                    Func0::Log => x.ln(),
                    Func0::Abs => x.abs(),
                    Func0::Time => etime(x),
                }
        }
        ExprType::Func1 => {
            let x = eval_node(ctx, param0(e));
            let f = e.func1.expect("parser sets func1");
            e.value * f(&mut *ctx.opaque, x)
        }
        ExprType::Func2 => {
            let a = eval_node(ctx, param0(e));
            let b = eval_node(ctx, param1(e));
            let f = e.func2.expect("parser sets func2");
            e.value * f(&mut *ctx.opaque, a, b)
        }
        ExprType::Squish => {
            let x = eval_node(ctx, param0(e));
            e.value / (1.0 + (4.0 * x).exp())
        }
        ExprType::Gauss => {
            let d = eval_node(ctx, param0(e));
            e.value * (-d * d / 2.0).exp() / (2.0 * core::f64::consts::PI).sqrt()
        }
        ExprType::Ld => {
            let idx = av_clip(eval_node(ctx, param0(e)) as i32, 0, VARS as i32 - 1) as usize;
            ctx.var[idx]
        }
        ExprType::IsNan => {
            let x = eval_node(ctx, param0(e));
            e.value * if x.is_nan() { 1.0 } else { 0.0 }
        }
        ExprType::IsInf => {
            let x = eval_node(ctx, param0(e));
            e.value * if x.is_infinite() { 1.0 } else { 0.0 }
        }
        ExprType::Floor => {
            let x = eval_node(ctx, param0(e));
            e.value * x.floor()
        }
        ExprType::Ceil => {
            let x = eval_node(ctx, param0(e));
            e.value * x.ceil()
        }
        ExprType::Trunc => {
            let x = eval_node(ctx, param0(e));
            e.value * x.trunc()
        }
        ExprType::Round => {
            let x = eval_node(ctx, param0(e));
            e.value * x.round()
        }
        ExprType::Sgn => {
            let x = eval_node(ctx, param0(e));
            // FFDIFFSIGN(x, 0)
            let s = (x > 0.0) as i32 - (x < 0.0) as i32;
            e.value * s as f64
        }
        ExprType::Sqrt => {
            let x = eval_node(ctx, param0(e));
            e.value * x.sqrt()
        }
        ExprType::Not => {
            let x = eval_node(ctx, param0(e));
            e.value * if x == 0.0 { 1.0 } else { 0.0 }
        }
        ExprType::If => {
            let c = eval_node(ctx, param0(e));
            let r = if c != 0.0 {
                eval_node(ctx, param1(e))
            } else if let Some(p2) = e.param[2].as_deref() {
                eval_node(ctx, p2)
            } else {
                0.0
            };
            e.value * r
        }
        ExprType::IfNot => {
            let c = eval_node(ctx, param0(e));
            let r = if c == 0.0 {
                eval_node(ctx, param1(e))
            } else if let Some(p2) = e.param[2].as_deref() {
                eval_node(ctx, p2)
            } else {
                0.0
            };
            e.value * r
        }
        ExprType::Clip => {
            let x = eval_node(ctx, param0(e));
            let min = eval_node(ctx, param1(e));
            let max = eval_node(ctx, e.param[2].as_deref().expect("clip has 3 args"));
            if min.is_nan() || max.is_nan() || x.is_nan() || min > max {
                return f64::NAN;
            }
            e.value * av_clipd(x, min, max)
        }
        ExprType::Between => {
            let d = eval_node(ctx, param0(e));
            let r = d >= eval_node(ctx, param1(e))
                && d <= eval_node(ctx, e.param[2].as_deref().expect("between has 3 args"));
            e.value * if r { 1.0 } else { 0.0 }
        }
        ExprType::Lerp => {
            let v0 = eval_node(ctx, param0(e));
            let v1 = eval_node(ctx, param1(e));
            let f = eval_node(ctx, e.param[2].as_deref().expect("lerp has 3 args"));
            e.value * (v0 + (v1 - v0) * f)
        }
        ExprType::Print => {
            let x = eval_node(ctx, param0(e));
            let _level = if let Some(p1) = e.param[1].as_deref() {
                av_clip(eval_node(ctx, p1) as i32, i32::MIN, i32::MAX)
            } else {
                AV_LOG_INFO
            };
            // Upstream av_log()s the value; logging is not reproduced.
            e.value * x
        }
        ExprType::Random => {
            let idx = av_clip(eval_node(ctx, param0(e)) as i32, 0, VARS as i32 - 1) as usize;
            let seed = if ctx.var[idx].is_nan() {
                0
            } else {
                ctx.var[idx] as u64
            };
            let s = &mut ctx.prng_state[idx];
            if s.counter == 0 {
                s.init(seed, seed, seed, 12);
            }
            let r = s.get();
            ctx.var[idx] = r as f64;
            // FFmpeg 9.1 (n9.1 tag / the oracle binary) ignores e->value here;
            // the release/9.1 branch head multiplies by it (post-9.1 change).
            (r as f64) * (1.0 / u64::MAX as f64)
        }
        ExprType::Randomi => {
            let min = eval_node(ctx, param1(e));
            let max = eval_node(ctx, e.param[2].as_deref().expect("randomi has 3 args"));
            let idx = av_clip(eval_node(ctx, param0(e)) as i32, 0, VARS as i32 - 1) as usize;
            let seed = if ctx.var[idx].is_nan() {
                0
            } else {
                ctx.var[idx] as u64
            };
            let s = &mut ctx.prng_state[idx];
            if s.counter == 0 {
                s.init(seed, seed, seed, 12);
            }
            let r = s.get();
            ctx.var[idx] = r as f64;
            // 9.1 (n9.1 tag): no e->value factor, see `random` above.
            min + (max - min) * (r as f64) / (u64::MAX as f64)
        }
        ExprType::While => {
            let mut d = f64::NAN;
            while eval_node(ctx, param0(e)) != 0.0 {
                d = eval_node(ctx, param1(e));
            }
            // 9.1 (n9.1 tag): no e->value factor, see `random` above.
            d
        }
        ExprType::Taylor => {
            let mut t = 1.0;
            let mut d = 0.0;
            let x = eval_node(ctx, param1(e));
            let id = if let Some(p2) = e.param[2].as_deref() {
                av_clip(eval_node(ctx, p2) as i32, 0, VARS as i32 - 1) as usize
            } else {
                0
            };
            let var0 = ctx.var[id];
            for i in 0..1000 {
                let ld = d;
                ctx.var[id] = i as f64;
                let v = eval_node(ctx, param0(e));
                d += t * v;
                if ld == d && v != 0.0 {
                    break;
                }
                t *= x / (i + 1) as f64;
            }
            ctx.var[id] = var0;
            // 9.1 (n9.1 tag): no e->value factor, see `random` above.
            d
        }
        ExprType::Root => {
            let mut low = -1.0;
            let mut high = -1.0;
            let mut low_v = -f64::MAX;
            let mut high_v = f64::MAX;
            let var0 = ctx.var[0];
            let x_max = eval_node(ctx, param1(e));
            for i in -1..1024 {
                if i < 255 {
                    // ff_reverse[i & 255] is the bit-reversed byte.
                    ctx.var[0] = ((i & 255) as u8).reverse_bits() as f64 * x_max / 255.0;
                } else {
                    ctx.var[0] = x_max * 0.9f64.powf((i - 255) as f64);
                    if i & 1 != 0 {
                        ctx.var[0] *= -1.0;
                    }
                    if i & 2 != 0 {
                        ctx.var[0] += low;
                    } else {
                        ctx.var[0] += high;
                    }
                }
                let v = eval_node(ctx, param0(e));
                if v <= 0.0 && v > low_v {
                    low = ctx.var[0];
                    low_v = v;
                }
                if v >= 0.0 && v < high_v {
                    high = ctx.var[0];
                    high_v = v;
                }
                if low >= 0.0 && high >= 0.0 {
                    for _ in 0..1000 {
                        ctx.var[0] = (low + high) * 0.5;
                        if low == ctx.var[0] || high == ctx.var[0] {
                            break;
                        }
                        let v = eval_node(ctx, param0(e));
                        if v <= 0.0 {
                            low = ctx.var[0];
                        }
                        if v >= 0.0 {
                            high = ctx.var[0];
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
            ctx.var[0] = var0;
            // 9.1 (n9.1 tag): no e->value factor, see `random` above.
            if -low_v < high_v { low } else { high }
        }
        // default: binary operators; both operands are evaluated first.
        _ => {
            let d = eval_node(ctx, param0(e));
            let d2 = eval_node(ctx, param1(e));
            match e.ty {
                ExprType::Mod => {
                    let q = if d2 != 0.0 { d / d2 } else { d * f64::INFINITY };
                    e.value * (d - q.floor() * d2)
                }
                ExprType::Gcd => e.value * av_gcd(d as i64, d2 as i64) as f64,
                ExprType::Max => e.value * if d > d2 { d } else { d2 },
                ExprType::Min => e.value * if d < d2 { d } else { d2 },
                ExprType::Eq => e.value * if d == d2 { 1.0 } else { 0.0 },
                ExprType::Gt => e.value * if d > d2 { 1.0 } else { 0.0 },
                ExprType::Gte => e.value * if d >= d2 { 1.0 } else { 0.0 },
                ExprType::Lt => e.value * if d < d2 { 1.0 } else { 0.0 },
                ExprType::Lte => e.value * if d <= d2 { 1.0 } else { 0.0 },
                ExprType::Pow => e.value * d.powf(d2),
                ExprType::Mul => e.value * (d * d2),
                ExprType::Div => e.value * if d2 != 0.0 { d / d2 } else { d * f64::INFINITY },
                ExprType::Add => e.value * (d + d2),
                ExprType::Last => e.value * d2,
                ExprType::St => {
                    let index = av_clip(d as i32, 0, VARS as i32 - 1) as usize;
                    ctx.prng_state[index].counter = 0;
                    ctx.var[index] = d2;
                    e.value * d2
                }
                ExprType::Hypot => e.value * d.hypot(d2),
                ExprType::Atan2 => e.value * d.atan2(d2),
                ExprType::BitAnd => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        e.value * ((d as c_long) & (d2 as c_long)) as f64
                    }
                }
                ExprType::BitOr => {
                    if d.is_nan() || d2.is_nan() {
                        f64::NAN
                    } else {
                        e.value * ((d as c_long) | (d2 as c_long)) as f64
                    }
                }
                _ => f64::NAN,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strtod_matches_c_grammar() {
        let mut tail = 0;
        assert_eq!(av_strtod("1.5", Some(&mut tail)), 1.5);
        assert_eq!(tail, 3);
        assert_eq!(av_strtod("1e3", Some(&mut tail)), 1000.0);
        assert_eq!(tail, 3);
        assert_eq!(av_strtod("1E", Some(&mut tail)), 1e18);
        assert_eq!(tail, 2);
        assert_eq!(av_strtod("0x10", Some(&mut tail)), 16.0);
        assert_eq!(tail, 4);
        // "0x" has no hex digits: strtoul converts the leading '0' only.
        assert_eq!(av_strtod("0x", Some(&mut tail)), 0.0);
        assert_eq!(tail, 1);
        assert_eq!(strtod_prefix(b"0x"), (0.0, 1));
        let (v, end) = strtod_prefix(b"-0x");
        assert!(v == 0.0 && v.is_sign_negative());
        assert_eq!(end, 2);
        assert_eq!(av_strtod("1KiB", Some(&mut tail)), 1024.0 * 8.0);
        assert_eq!(tail, 4);
        assert_eq!(av_strtod("1dB", Some(&mut tail)), 10f64.powf(1.0 / 20.0));
        assert_eq!(tail, 3);
        assert_eq!(av_strtod("inf", Some(&mut tail)), f64::INFINITY);
        assert_eq!(tail, 3);
        assert_eq!(av_strtod("abc", Some(&mut tail)), 0.0);
        assert_eq!(tail, 0);
        // A leading "0x" goes through strtoul (C av_strtod), so hex *floats*
        // are only reachable with a sign or whitespace in front.
        assert_eq!(av_strtod("-0x1.8p3", Some(&mut tail)), -12.0);
        assert_eq!(tail, 8);
    }

    #[test]
    fn hex_float_rounding() {
        // 0x1.fffffffffffff8p0 is exactly halfway between the largest double
        // below 2 and 2: ties-to-even gives 2.
        assert_eq!(strtod_prefix(b"0x1.fffffffffffff8p0"), (2.0, 20));
        assert_eq!(strtod_prefix(b"0x1p-1074"), (f64::from_bits(1), 9));
        assert_eq!(strtod_prefix(b"0x1p-1080"), (0.0, 9));
        // Subnormal rounding, done once at the target precision.
        assert_eq!(strtod_prefix(b"0x1.8p-1074"), (f64::from_bits(2), 11)); // tie -> even
        assert_eq!(strtod_prefix(b"0x1.4p-1074"), (f64::from_bits(1), 11));
        assert_eq!(strtod_prefix(b"0x1.8p-1075"), (f64::from_bits(1), 11));
        assert_eq!(strtod_prefix(b"0x1p-1075"), (0.0, 9)); // exact half -> even
        assert_eq!(strtod_prefix(b"0x1.1p-1075"), (f64::from_bits(1), 11));
        // Overflow and the largest finite double.
        assert_eq!(strtod_prefix(b"0x1p1024"), (f64::INFINITY, 8));
        assert_eq!(strtod_prefix(b"0x1.fffffffffffffp1023"), (f64::MAX, 22));
        assert_eq!(
            strtod_prefix(b"0x1.fffffffffffff8p1023"),
            (f64::INFINITY, 23)
        );
    }
}
