//! `av_sscanf()` — literal port of `libavutil/avsscanf.c` (release/9.1,
//! upstream @ 6f15ff6), the musl-derived scanf engine FFmpeg uses to be
//! independent of the libc locale.
//!
//! # API mapping
//!
//! C's `av_sscanf(const char *string, const char *format, ...)` consumes a
//! `va_list` of destination pointers. Rust has no C varargs, so the
//! destinations are an explicit slice of [`SscanfDst`] (or the
//! [`av_sscanf!`] macro, which builds that slice from `&mut` lvalues):
//!
//! ```
//! use rustmpeg_util::avsscanf::{av_sscanf, SscanfDst};
//!
//! let (mut i, mut f, mut s) = (0i32, 0f64, String::new());
//! let n = av_sscanf("12 3.5 hello", "%d %lf %s", &mut [
//!     SscanfDst::I32(&mut i), SscanfDst::F64(&mut f), SscanfDst::Str(&mut s),
//! ]);
//! assert_eq!((n, i, f, s.as_str()), (3, 12, 3.5, "hello"));
//! ```
//!
//! The destination variant is the Rust equivalent of the C pointer type:
//! `hh`→`I8/U8`, `h`→`I16/U16`, default→`I32/U32`, `l`/`ll`/`j`/`z`/`t`→
//! `I64/U64`, float default→`F32`, `l`/`L` float→`F64`, strings→`Str`/`Bytes`,
//! `%p`→`Ptr`. As in C, the *format* selects the width that is stored; passing
//! a destination of the wrong width is undefined behaviour in C and panics
//! here. `L` on an integer conversion stores nothing (C's `store_int` has no
//! `SIZE_L` case) but still consumes the argument.
//!
//! `long` is modelled as 64-bit (LP64, the upstream reference); on Windows
//! C's `long` is 32-bit. `%m` keeps C's behaviour: the argument is consumed
//! and counted as a match, but nothing is allocated or stored.
//!
//! # Limits
//!
//! * The `decfloat()` assembly step `1000000000.0L * y` is evaluated in `f64`
//!   here. On x86-64 Linux C uses 80-bit `long double`, so a last-bit
//!   difference is possible on rare inputs; the tests were generated against
//!   a Windows build where `long double == double`.
//! * Negative `trc`-style undefined indexing does not exist here; the engine
//!   is bounds-safe for every input.
//! * C's global `errno` side effects are not modelled (the return value never
//!   depends on them).

// ---------------------------------------------------------------- constants

const SIZE_HH: i32 = -2;
const SIZE_H: i32 = -1;
const SIZE_DEF: i32 = 0;
const SIZE_L: i32 = 1;
const SIZE_BIG_L: i32 = 2;
const SIZE_LL: i32 = 3;

const EOF: i32 = -1;

const DBL_MANT_DIG: i32 = 53;
const FLT_MANT_DIG: i32 = 24;
const FLT_MIN_EXP: i32 = -125;
const DBL_MIN_EXP: i32 = -1021;

const KMAX: usize = 128;
const MASK: i32 = KMAX as i32 - 1;
const LD_B1B_DIG: i32 = 2;
const LD_B1B_MAX: [u32; 2] = [9007199, 254740991];

/// `av_isspace()` from avstring.h (locale independent).
fn av_isspace(c: i32) -> bool {
    c == i32::from(b' ')
        || c == i32::from(b'\x0c')
        || c == i32::from(b'\n')
        || c == i32::from(b'\r')
        || c == i32::from(b'\t')
        || c == i32::from(b'\x0b')
}

/// `av_isdigit()` from avstring.h.
fn av_isdigit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// Digit value table from avsscanf.c (`table+1` in C): `255` for any
/// non-digit, including EOF (C's table starts with `-1` as `unsigned char`).
fn val(c: i32) -> u32 {
    if c < 0 {
        return 255;
    }
    match c as u8 {
        b'0'..=b'9' => c as u32 - u32::from(b'0'),
        b'A'..=b'Z' => c as u32 - u32::from(b'A') + 10,
        b'a'..=b'z' => c as u32 - u32::from(b'a') + 10,
        _ => 255,
    }
}

// ---------------------------------------------------------------- FFFILE

/// Literal port of the musl `FFFILE` string source from avsscanf.c.
///
/// C's `ffstring_read()` is the only read callback `av_sscanf` installs. The
/// input is kept as a C string (bytes up to and including a NUL terminator),
/// exactly like the pointer C receives.
struct FfFile {
    s: Vec<u8>,
    rpos: usize,
    rend: usize,
    shend: usize,
    shlim: isize,
    shcnt: isize,
    cookie: usize,
}

impl FfFile {
    fn new(input: &str) -> Self {
        let bytes = input.as_bytes();
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        let mut s = bytes[..end].to_vec();
        s.push(0);
        Self {
            s,
            rpos: 0,
            rend: 0,
            shend: 0,
            shlim: 0,
            shcnt: 0,
            cookie: 0,
        }
    }

    /// `shcnt(f) = f->shcnt + (f->rpos - f->buf)` with `buf` at offset 0.
    fn shcnt(&self) -> isize {
        self.shcnt + self.rpos as isize
    }

    /// `ffstring_read(f, buf, 1)`: returns the number of bytes produced.
    fn string_read(&mut self, dst: &mut u8, len: usize) -> usize {
        let src = self.cookie;
        let mut k = len + 256;
        // memchr(src, 0, k) - the buffer is NUL terminated.
        let end = (src + k).min(self.s.len());
        if let Some(p) = self.s[src.min(self.s.len())..end]
            .iter()
            .position(|&b| b == 0)
        {
            k = p;
        }
        let mut len = len;
        if k < len {
            len = k;
        }
        if len > 0 {
            *dst = self.s[src];
        }
        self.rpos = src + len;
        self.rend = src + k;
        self.cookie = src + k;
        len
    }

    /// `ffuflow()`: refill one byte, `EOF` at end of string.
    fn ffuflow(&mut self) -> i32 {
        // fftoread(): rpos = rend = buf + buf_size, and buf_size is 0.
        self.rpos = 0;
        self.rend = 0;
        let mut c = 0u8;
        if self.string_read(&mut c, 1) == 1 {
            i32::from(c)
        } else {
            EOF
        }
    }

    /// `ffshlim()`.
    fn shlim(&mut self, lim: isize) {
        self.shlim = lim;
        self.shcnt = -(self.rpos as isize);
        // If lim is nonzero, rend must be a valid pointer.
        if lim != 0 && self.rend as isize - self.rpos as isize > lim {
            self.shend = (self.rpos as isize + lim) as usize;
        } else {
            self.shend = self.rend;
        }
    }

    /// `ffshgetc()`.
    fn ffshgetc(&mut self) -> i32 {
        let mut cnt = self.shcnt();
        if self.shlim != 0 && cnt >= self.shlim {
            self.shcnt = -(self.rpos as isize) + cnt;
            self.shend = 0;
            return EOF;
        }
        let c = self.ffuflow();
        if c < 0 {
            self.shcnt = -(self.rpos as isize) + cnt;
            self.shend = 0;
            return EOF;
        }
        cnt += 1;
        if self.shlim != 0 && self.rend as isize - self.rpos as isize > self.shlim - cnt {
            self.shend = (self.rpos as isize + (self.shlim - cnt)) as usize;
        } else {
            self.shend = self.rend;
        }
        self.shcnt = -(self.rpos as isize) + cnt;
        c
    }

    /// `shgetc(f)`: buffered byte or `ffshgetc`.
    fn shgetc(&mut self) -> i32 {
        if self.rpos < self.shend {
            let c = self.s[self.rpos];
            self.rpos += 1;
            i32::from(c)
        } else {
            self.ffshgetc()
        }
    }

    /// `shunget(f)`: C decrements the read pointer when the end pointer is
    /// set; saturating at 0 keeps it memory safe.
    fn shunget(&mut self) {
        if self.shend != 0 {
            self.rpos = self.rpos.saturating_sub(1);
        }
    }
}

// ---------------------------------------------------------------- integers

/// `ffintscan()`.
fn ffintscan(f: &mut FfFile, base_in: u32, pok: bool, lim: u64) -> u64 {
    let mut base = base_in;
    let mut c: i32;
    let mut neg = false;
    let mut x: u32;
    let mut y: u64;

    if base > 36 || base == 1 {
        return 0;
    }
    loop {
        c = f.shgetc();
        if !av_isspace(c) {
            break;
        }
    }
    if c == i32::from(b'+') || c == i32::from(b'-') {
        neg = c == i32::from(b'-');
        c = f.shgetc();
    }
    if (base == 0 || base == 16) && c == i32::from(b'0') {
        c = f.shgetc();
        if (c | 32) == i32::from(b'x') {
            c = f.shgetc();
            if val(c) >= 16 {
                f.shunget();
                if pok {
                    f.shunget();
                } else {
                    f.shlim(0);
                }
                return 0;
            }
            base = 16;
        } else if base == 0 {
            base = 8;
        }
    } else {
        if base == 0 {
            base = 10;
        }
        if val(c) >= base {
            f.shunget();
            f.shlim(0);
            return 0;
        }
    }
    if base == 10 {
        x = 0;
        while (c.wrapping_sub(48) as u32) < 10 && x <= u32::MAX / 10 - 1 {
            x = x * 10 + (c - 48) as u32;
            c = f.shgetc();
        }
        y = u64::from(x);
        while (c.wrapping_sub(48) as u32) < 10
            && y <= u64::MAX / 10
            && 10 * y <= u64::MAX - (c - 48) as u64
        {
            y = y * 10 + (c - 48) as u64;
            c = f.shgetc();
        }
        if (c.wrapping_sub(48) as u32) >= 10 {
            return finish_int(f, y, lim, neg);
        }
    } else if base & (base - 1) == 0 {
        let bs = [0u32, 1, 2, 4, 7, 3, 6, 5][((0x17 * base) >> 5 & 7) as usize];
        x = 0;
        while val(c) < base && x <= u32::MAX / 32 {
            x = x << bs | val(c);
            c = f.shgetc();
        }
        y = u64::from(x);
        while val(c) < base && y <= u64::MAX >> bs {
            y = y << bs | u64::from(val(c));
            c = f.shgetc();
        }
    } else {
        x = 0;
        while val(c) < base && x <= u32::MAX / 36 - 1 {
            x = x * base + val(c);
            c = f.shgetc();
        }
        y = u64::from(x);
        while val(c) < base
            && y <= u64::MAX / u64::from(base)
            && u64::from(base) * y <= u64::MAX - u64::from(val(c))
        {
            y = y * u64::from(base) + u64::from(val(c));
            c = f.shgetc();
        }
    }
    if val(c) < base {
        loop {
            if val(c) >= base {
                break;
            }
            c = f.shgetc();
        }
        y = lim;
        if lim & 1 != 0 {
            neg = false;
        }
    }
    finish_int(f, y, lim, neg)
}

fn finish_int(f: &mut FfFile, y: u64, lim: u64, neg: bool) -> u64 {
    f.shunget();
    let mut y = y;
    if y >= lim {
        if lim & 1 == 0 && !neg {
            return lim - 1;
        } else if y > lim {
            return lim;
        }
    }
    if neg {
        y = y.wrapping_neg();
    }
    y
}

/// `scanexp()`.
fn scanexp(f: &mut FfFile, pok: bool) -> i64 {
    let mut c: i32;
    let mut x: i32;
    let mut y: i64;
    let mut neg = false;

    c = f.shgetc();
    if c == i32::from(b'+') || c == i32::from(b'-') {
        neg = c == i32::from(b'-');
        c = f.shgetc();
        if (c.wrapping_sub(48) as u32) >= 10 && pok {
            f.shunget();
        }
    }
    if (c.wrapping_sub(48) as u32) >= 10 {
        f.shunget();
        return i64::MIN;
    }
    x = 0;
    while (c.wrapping_sub(48) as u32) < 10 && x < i32::MAX / 10 {
        x = 10 * x + (c - 48);
        c = f.shgetc();
    }
    y = i64::from(x);
    while (c.wrapping_sub(48) as u32) < 10 && y < i64::MAX / 100 {
        y = 10 * y + i64::from(c - 48);
        c = f.shgetc();
    }
    while (c.wrapping_sub(48) as u32) < 10 {
        c = f.shgetc();
    }
    f.shunget();
    if neg {
        -y
    } else {
        y
    }
}

// ---------------------------------------------------------------- floats

/// `decfloat()`.
fn decfloat(f: &mut FfFile, mut c: i32, bits_in: i32, emin: i32, sign: i32, pok: bool) -> f64 {
    const P10S: [i32; 8] = [10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000];

    let mut x = [0u32; KMAX];
    let mut i: i32;
    let mut j: i32;
    let mut k: i32;
    let mut a: i32;
    let mut z: i32;
    let mut lrp: i64 = 0;
    let mut dc: i64 = 0;
    let mut e10: i64;
    let mut lnz: i32 = 0;
    let mut gotdig = false;
    let mut gotrad = false;
    let mut rp: i32;
    let mut e2: i32;
    let mut bits = bits_in;
    let emax = -emin - bits + 3;
    let mut denormal = false;
    let mut y: f64;
    let mut frac: f64 = 0.0;
    let mut bias: f64 = 0.0;

    j = 0;
    k = 0;

    // Don't let leading zeros consume buffer space.
    while c == i32::from(b'0') {
        gotdig = true;
        c = f.shgetc();
    }
    if c == i32::from(b'.') {
        gotrad = true;
        c = f.shgetc();
        while c == i32::from(b'0') {
            gotdig = true;
            lrp -= 1;
            c = f.shgetc();
        }
    }

    x[0] = 0;
    while (c.wrapping_sub(48) as u32) < 10 || c == i32::from(b'.') {
        if c == i32::from(b'.') {
            if gotrad {
                break;
            }
            gotrad = true;
            lrp = dc;
        } else if (k as usize) < KMAX - 3 {
            dc += 1;
            if c != i32::from(b'0') {
                lnz = dc as i32;
            }
            if j != 0 {
                x[k as usize] = x[k as usize].wrapping_mul(10).wrapping_add((c - 48) as u32);
            } else {
                x[k as usize] = (c - 48) as u32;
            }
            j += 1;
            if j == 9 {
                k += 1;
                j = 0;
            }
            gotdig = true;
        } else {
            dc += 1;
            if c != i32::from(b'0') {
                lnz = (KMAX as i32 - 4) * 9;
                x[KMAX - 4] |= 1;
            }
        }
        c = f.shgetc();
    }
    if !gotrad {
        lrp = dc;
    }

    if gotdig && (c | 32) == i32::from(b'e') {
        e10 = scanexp(f, pok);
        if e10 == i64::MIN {
            if pok {
                f.shunget();
            } else {
                f.shlim(0);
                return 0.0;
            }
            e10 = 0;
        }
        lrp = lrp.wrapping_add(e10);
    } else if c >= 0 {
        f.shunget();
    }
    if !gotdig {
        f.shlim(0);
        return 0.0;
    }

    // Handle zero specially to avoid nasty special cases later.
    if x[0] == 0 {
        // FFmpeg builds with -fno-signed-zeros: C returns +0.0 here.
        return 0.0;
    }

    // Optimize small integers (w/no exponent) and over/under-flow.
    if lrp == dc && dc < 10 && (bits > 30 || (x[0] >> bits) == 0) {
        return f64::from(sign) * f64::from(x[0]);
    }
    if lrp > i64::from(-emin / 2) {
        return f64::from(sign) * f64::MAX * f64::MAX;
    }
    if lrp < i64::from(emin - 2 * DBL_MANT_DIG) {
        // FFmpeg builds with -fno-signed-zeros: the underflowed zero is +0.0.
        return 0.0;
    }

    // Align incomplete final B1B digit.
    if j != 0 {
        while j < 9 {
            x[k as usize] = x[k as usize].wrapping_mul(10);
            j += 1;
        }
        k += 1;
        // C sets j = 0 here; j is not read again.
    }

    a = 0;
    z = k;
    e2 = 0;
    rp = lrp as i32;

    // Optimize small to mid-size integers (even in exp. notation).
    if lnz < 9 && lnz <= rp && rp < 18 {
        if rp == 9 {
            return f64::from(sign) * f64::from(x[0]);
        }
        if (1..9).contains(&rp) {
            return f64::from(sign) * f64::from(x[0]) / f64::from(P10S[(8 - rp) as usize]);
        }
        // rp outside [1, 9] is unreachable with x[0] != 0 (lnz >= 1), but
        // guard the C out-of-bounds read on the safe side.
        if rp >= 10 {
            let bitlim = bits - 3 * (rp - 9);
            if bitlim > 30 || (x[0] >> bitlim) == 0 {
                return f64::from(sign) * f64::from(x[0]) * f64::from(P10S[(rp - 10) as usize]);
            }
        }
    }

    // Drop trailing zeros.
    while z > 0 && x[(z - 1) as usize] == 0 {
        z -= 1;
    }

    // Align radix point to B1B digit boundary.
    if rp % 9 != 0 {
        let rpm9 = if rp >= 0 { rp % 9 } else { rp % 9 + 9 };
        let p10 = P10S[(8 - rpm9) as usize] as u32;
        let mut carry: u32 = 0;
        k = a;
        while k != z {
            let tmp = x[k as usize] % p10;
            x[k as usize] = x[k as usize] / p10 + carry;
            carry = (1000000000u32 / p10).wrapping_mul(tmp);
            if k == a && x[k as usize] == 0 {
                a = (a + 1) & MASK;
                rp -= 9;
            }
            k += 1;
        }
        if carry != 0 {
            x[z as usize] = carry;
            z += 1;
        }
        rp += 9 - rpm9;
    }

    // Upscale until desired number of bits are left of radix point.
    while rp < 9 * LD_B1B_DIG || (rp == 9 * LD_B1B_DIG && x[a as usize] < LD_B1B_MAX[0]) {
        let mut carry: u32 = 0;
        e2 -= 29;
        k = (z - 1) & MASK;
        loop {
            let tmp = (u64::from(x[k as usize]) << 29) + u64::from(carry);
            if tmp > 1000000000 {
                carry = (tmp / 1000000000) as u32;
                x[k as usize] = (tmp % 1000000000) as u32;
            } else {
                carry = 0;
                x[k as usize] = tmp as u32;
            }
            if k == ((z - 1) & MASK) && k != a && x[k as usize] == 0 {
                z = k;
            }
            if k == a {
                break;
            }
            k = (k - 1) & MASK;
        }
        if carry != 0 {
            rp += 9;
            a = (a - 1) & MASK;
            if a == z {
                z = (z - 1) & MASK;
                x[((z - 1) & MASK) as usize] |= x[z as usize];
            }
            x[a as usize] = carry;
        }
    }

    // Downscale until exactly number of bits are left of radix point.
    loop {
        let mut carry: u32 = 0;
        let mut sh = 1;
        i = 0;
        while i < LD_B1B_DIG {
            k = (a + i) & MASK;
            if k == z || x[k as usize] < LD_B1B_MAX[i as usize] {
                i = LD_B1B_DIG;
                break;
            }
            if x[((a + i) & MASK) as usize] > LD_B1B_MAX[i as usize] {
                break;
            }
            i += 1;
        }
        if i == LD_B1B_DIG && rp == 9 * LD_B1B_DIG {
            break;
        }
        // FIXME: find a way to compute optimal sh
        if rp > 9 + 9 * LD_B1B_DIG {
            sh = 9;
        }
        e2 += sh;
        k = a;
        while k != z {
            let tmp = x[k as usize] & ((1u32 << sh) - 1);
            x[k as usize] = (x[k as usize] >> sh) + carry;
            carry = (1000000000u32 >> sh) * tmp;
            if k == a && x[k as usize] == 0 {
                a = (a + 1) & MASK;
                // C does i-- here, but the assembly loop below reinitializes
                // i, so it has no observable effect.
                rp -= 9;
            }
            k = (k + 1) & MASK;
        }
        if carry != 0 {
            if ((z + 1) & MASK) != a {
                x[z as usize] = carry;
                z = (z + 1) & MASK;
            } else {
                x[((z - 1) & MASK) as usize] |= 1;
            }
        }
    }

    // Assemble desired bits into floating point variable.
    y = 0.0;
    i = 0;
    while i < LD_B1B_DIG {
        if ((a + i) & MASK) == z {
            z = (z + 1) & MASK;
            x[((z - 1) & MASK) as usize] = 0;
        }
        y = 1000000000.0 * y + f64::from(x[((a + i) & MASK) as usize]);
        i += 1;
    }

    y *= f64::from(sign);

    // Limit precision for denormal results.
    if bits > DBL_MANT_DIG + e2 - emin {
        bits = DBL_MANT_DIG + e2 - emin;
        if bits < 0 {
            bits = 0;
        }
        denormal = true;
    }

    // Calculate bias term to force rounding, move out lower bits.
    if bits < DBL_MANT_DIG {
        bias = scalbn(1.0, 2 * DBL_MANT_DIG - bits - 1).copysign(y);
        frac = y % scalbn(1.0, DBL_MANT_DIG - bits);
        y -= frac;
        y += bias;
    }

    // Process tail of decimal input so it can affect rounding.
    if ((a + i) & MASK) != z {
        let t = x[((a + i) & MASK) as usize];
        if t < 500000000 && (t != 0 || ((a + i + 1) & MASK) != z) {
            frac += 0.25 * f64::from(sign);
        } else if t > 500000000 {
            frac += 0.75 * f64::from(sign);
        } else if t == 500000000 {
            if ((a + i + 1) & MASK) == z {
                frac += 0.5 * f64::from(sign);
            } else {
                frac += 0.75 * f64::from(sign);
            }
        }
        if DBL_MANT_DIG - bits >= 2 && (frac % 1.0) == 0.0 {
            frac += 1.0;
        }
    }

    y += frac;
    y -= bias;

    if ((e2 + DBL_MANT_DIG) & i32::MAX) > emax - 5 {
        if y.abs() >= 9007199254740992.0 {
            // 2^DBL_MANT_DIG
            if denormal && bits == DBL_MANT_DIG + e2 - emin {
                denormal = false;
            }
            y *= 0.5;
            e2 += 1;
        }
        // errno = ERANGE when e2+DBL_MANT_DIG>emax || (denormal && frac)
    }
    // Only the (unmodelled) errno decision reads `denormal` after this point.
    let _ = denormal;

    scalbn(y, e2)
}

/// `hexfloat()`.
fn hexfloat(f: &mut FfFile, bits_in: i32, emin: i32, sign: i32, pok: bool) -> f64 {
    let mut x: u32 = 0;
    let mut y: f64 = 0.0;
    let mut scale: f64 = 1.0;
    let mut bias: f64 = 0.0;
    let mut gottail = false;
    let mut gotrad = false;
    let mut gotdig = false;
    let mut rp: i64 = 0;
    let mut dc: i64 = 0;
    let mut e2: i64 = 0;
    let mut bits = bits_in;
    let mut c: i32;

    c = f.shgetc();

    // Skip leading zeros.
    while c == i32::from(b'0') {
        gotdig = true;
        c = f.shgetc();
    }

    if c == i32::from(b'.') {
        gotrad = true;
        c = f.shgetc();
        // Count zeros after the radix point before significand.
        rp = 0;
        while c == i32::from(b'0') {
            gotdig = true;
            rp -= 1;
            c = f.shgetc();
        }
    }

    loop {
        let is_digit = (c.wrapping_sub(48) as u32) < 10;
        let is_hex = (((c | 32) - i32::from(b'a')) as u32) < 6;
        if !(is_digit || is_hex || c == i32::from(b'.')) {
            break;
        }
        if c == i32::from(b'.') {
            if gotrad {
                break;
            }
            rp = dc;
            gotrad = true;
        } else {
            gotdig = true;
            let d = if c > i32::from(b'9') {
                (c | 32) + 10 - i32::from(b'a')
            } else {
                c - i32::from(b'0')
            };
            if dc < 8 {
                x = x.wrapping_mul(16).wrapping_add(d as u32);
            } else if dc < i64::from(DBL_MANT_DIG / 4 + 1) {
                scale /= 16.0;
                y += f64::from(d) * scale;
            } else if d != 0 && !gottail {
                y += 0.5 * scale;
                gottail = true;
            }
            dc += 1;
        }
        c = f.shgetc();
    }
    if !gotdig {
        f.shunget();
        if pok {
            f.shunget();
            if gotrad {
                f.shunget();
            }
        } else {
            f.shlim(0);
        }
        // FFmpeg builds with -fno-signed-zeros: C returns +0.0 here.
        return 0.0;
    }
    if !gotrad {
        rp = dc;
    }
    while dc < 8 {
        x = x.wrapping_mul(16);
        dc += 1;
    }
    if (c | 32) == i32::from(b'p') {
        e2 = scanexp(f, pok);
        if e2 == i64::MIN {
            if pok {
                f.shunget();
            } else {
                f.shlim(0);
                return 0.0;
            }
            e2 = 0;
        }
    } else {
        f.shunget();
    }
    e2 += 4 * rp - 32;

    if x == 0 {
        // FFmpeg builds with -fno-signed-zeros: C returns +0.0 here.
        return 0.0;
    }
    if e2 > i64::from(-emin) {
        return f64::from(sign) * f64::MAX * f64::MAX;
    }
    if e2 < i64::from(emin - 2 * DBL_MANT_DIG) {
        // FFmpeg builds with -fno-signed-zeros: the underflowed zero is +0.0.
        return 0.0;
    }

    while x < 0x80000000 {
        if y >= 0.5 {
            x = x.wrapping_add(x).wrapping_add(1);
            y += y - 1.0;
        } else {
            x = x.wrapping_add(x);
            y += y;
        }
        e2 -= 1;
    }

    if bits > 32 + (e2 as i32) - emin {
        bits = 32 + (e2 as i32) - emin;
        if bits < 0 {
            bits = 0;
        }
    }

    if bits < DBL_MANT_DIG {
        bias = scalbn(1.0, 32 + DBL_MANT_DIG - bits - 1).copysign(f64::from(sign));
    }

    if bits < 32 && y != 0.0 && (x & 1) == 0 {
        x = x.wrapping_add(1);
        y = 0.0;
    }

    y = bias + f64::from(sign) * f64::from(x) + f64::from(sign) * y;
    y -= bias;

    scalbn(y, e2 as i32)
}

/// `fffFloatscan()`.
fn fffloatscan(f: &mut FfFile, prec: i32, pok: bool) -> f64 {
    let mut sign: i32 = 1;
    let mut i: usize;
    let bits: i32;
    let emin: i32;
    let mut c: i32;

    match prec {
        0 => {
            bits = FLT_MANT_DIG;
            emin = FLT_MIN_EXP - bits;
        }
        1 | 2 => {
            bits = DBL_MANT_DIG;
            emin = DBL_MIN_EXP - bits;
        }
        _ => return 0.0,
    }

    loop {
        c = f.shgetc();
        if !av_isspace(c) {
            break;
        }
    }

    if c == i32::from(b'+') || c == i32::from(b'-') {
        sign -= 2 * i32::from(c == i32::from(b'-'));
        c = f.shgetc();
    }

    i = 0;
    while i < 8 && (c | 32) == i32::from(b"infinity"[i]) {
        if i < 7 {
            c = f.shgetc();
        }
        i += 1;
    }
    if i == 3 || i == 8 || (i > 3 && pok) {
        if i != 8 {
            f.shunget();
            if pok {
                while i > 3 {
                    i -= 1;
                    f.shunget();
                }
            }
        }
        return f64::from(sign) * f64::INFINITY;
    }

    if i == 0 {
        i = 0;
        while i < 3 && (c | 32) == i32::from(b"nan"[i]) {
            if i < 2 {
                c = f.shgetc();
            }
            i += 1;
        }
    }
    if i == 3 {
        if f.shgetc() != i32::from(b'(') {
            f.shunget();
            return f64::NAN;
        }
        i = 1;
        loop {
            c = f.shgetc();
            if (c.wrapping_sub(48) as u32) < 10
                || (c.wrapping_sub(i32::from(b'A')) as u32) < 26
                || (c.wrapping_sub(i32::from(b'a')) as u32) < 26
                || c == i32::from(b'_')
            {
                i += 1;
                continue;
            }
            if c == i32::from(b')') {
                return f64::NAN;
            }
            f.shunget();
            if !pok {
                f.shlim(0);
                return 0.0;
            }
            while i > 0 {
                i -= 1;
                f.shunget();
            }
            return f64::NAN;
        }
    }

    if i != 0 {
        f.shunget();
        f.shlim(0);
        return 0.0;
    }

    if c == i32::from(b'0') {
        c = f.shgetc();
        if (c | 32) == i32::from(b'x') {
            return hexfloat(f, bits, emin, sign, pok);
        }
        f.shunget();
        c = i32::from(b'0');
    }

    decfloat(f, c, bits, emin, sign, pok)
}

// ---------------------------------------------------------------- scanf

/// One destination argument of [`av_sscanf`], mirroring the pointer type a C
/// caller would pass through `va_list`.
#[derive(Debug)]
pub enum SscanfDst<'a> {
    I8(&'a mut i8),
    I16(&'a mut i16),
    I32(&'a mut i32),
    I64(&'a mut i64),
    U8(&'a mut u8),
    U16(&'a mut u16),
    U32(&'a mut u32),
    U64(&'a mut u64),
    F32(&'a mut f32),
    F64(&'a mut f64),
    /// `%s`, `%c`, `%[...]` stored as a UTF-8 (lossy) string.
    Str(&'a mut String),
    /// `%s`, `%c`, `%[...]` stored as raw bytes (no NUL terminator; the C
    /// terminator for `%s`/`%[` is implied by the length).
    Bytes(&'a mut Vec<u8>),
    /// `%p`.
    Ptr(&'a mut usize),
}

/// Trait used by the [`av_sscanf!`] macro to turn `&mut` lvalues into
/// [`SscanfDst`] values.
pub trait IntoSscanfDst {
    fn as_sscanf_dst(&mut self) -> SscanfDst<'_>;
}

macro_rules! impl_dst {
    ($($t:ty => $v:ident),* $(,)?) => {
        $(
            impl IntoSscanfDst for $t {
                fn as_sscanf_dst(&mut self) -> SscanfDst<'_> {
                    SscanfDst::$v(self)
                }
            }
        )*
    };
}

impl_dst!(
    i8 => I8, i16 => I16, i32 => I32, i64 => I64,
    u8 => U8, u16 => U16, u32 => U32, u64 => U64,
    f32 => F32, f64 => F64,
    String => Str, Vec<u8> => Bytes, usize => Ptr,
);

/// Helper for the [`av_sscanf!`] macro: `dst(&mut x)`.
pub fn dst<T: IntoSscanfDst + ?Sized>(v: &mut T) -> SscanfDst<'_> {
    v.as_sscanf_dst()
}

/// `av_sscanf()` with a slice of typed destinations.
///
/// Returns the number of successfully matched and assigned conversions, or
/// `-1` if input ended before the first conversion could complete (exactly
/// like C's return value). See the module documentation for the API mapping.
pub fn av_sscanf(input: &str, format: &str, dsts: &mut [SscanfDst<'_>]) -> i32 {
    let mut f = FfFile::new(input);
    ff_vfscanf(&mut f, format.as_bytes(), dsts)
}

/// `av_sscanf()` with destinations written as `&mut` lvalues:
///
/// ```
/// use rustmpeg_util::av_sscanf;
///
/// let (mut a, mut b) = (0i32, 0f64);
/// let n = av_sscanf!("7 2.5", "%d %lf", &mut a, &mut b);
/// assert_eq!((n, a, b), (2, 7, 2.5));
/// ```
#[macro_export]
macro_rules! av_sscanf {
    ($input:expr, $format:expr $(, $arg:expr)* $(,)?) => {{
        let mut _dsts = ::std::vec![$($crate::avsscanf::dst($arg)),*];
        $crate::avsscanf::av_sscanf($input, $format, &mut _dsts)
    }};
}

fn fmt_at(fmt: &[u8], i: usize) -> u8 {
    fmt.get(i).copied().unwrap_or(0)
}

fn input_fail(matches: i32) -> i32 {
    if matches == 0 {
        -1
    } else {
        matches
    }
}

fn store_int(dsts: &mut [SscanfDst<'_>], idx: usize, size: i32, x: u64) {
    match (&mut dsts[idx], size) {
        (SscanfDst::I8(v), SIZE_HH) => **v = x as i8,
        (SscanfDst::U8(v), SIZE_HH) => **v = x as u8,
        (SscanfDst::I16(v), SIZE_H) => **v = x as i16,
        (SscanfDst::U16(v), SIZE_H) => **v = x as u16,
        (SscanfDst::I32(v), SIZE_DEF) => **v = x as i32,
        (SscanfDst::U32(v), SIZE_DEF) => **v = x as u32,
        (SscanfDst::I64(v), SIZE_L) => **v = x as i64,
        (SscanfDst::U64(v), SIZE_L) => **v = x,
        (SscanfDst::I64(v), SIZE_LL) => **v = x as i64,
        (SscanfDst::U64(v), SIZE_LL) => **v = x,
        // store_int() has no case for SIZE_L: the argument is consumed but
        // nothing is written.
        (_, SIZE_BIG_L) => {}
        (d, s) => panic!(
            "av_sscanf: destination {:?} cannot store an integer with size modifier {s}",
            d
        ),
    }
}

fn store_float(dsts: &mut [SscanfDst<'_>], idx: usize, size: i32, y: f64) {
    match (&mut dsts[idx], size) {
        (SscanfDst::F32(v), SIZE_DEF) => **v = y as f32,
        (SscanfDst::F64(v), SIZE_L) => **v = y,
        (SscanfDst::F64(v), SIZE_BIG_L) => **v = y,
        // Any other length modifier: parsed, argument consumed, no store.
        (_, SIZE_HH | SIZE_H | SIZE_LL) => {}
        (d, s) => panic!(
            "av_sscanf: destination {:?} cannot store a float with size modifier {s}",
            d
        ),
    }
}

/// Overwrites the first bytes of the destination, like C writing through a
/// fixed-size buffer (the tail of a pre-filled buffer is untouched).
///
/// For `%s`/`%[` C also writes the terminating NUL (`nul == true`), so the
/// `Bytes` variant receives it too; `Str` gets the lossy UTF-8 text without
/// the terminator.
fn store_string_partial(dsts: &mut [SscanfDst<'_>], idx: usize, bytes: &[u8], nul: bool) {
    match &mut dsts[idx] {
        SscanfDst::Bytes(v) => {
            let total = bytes.len() + usize::from(nul);
            for k in 0..total {
                let b = if k < bytes.len() { bytes[k] } else { 0 };
                if k < v.len() {
                    v[k] = b;
                } else {
                    v.push(b);
                }
            }
        }
        SscanfDst::Str(v) => **v = String::from_utf8_lossy(bytes).into_owned(),
        d => panic!("av_sscanf: destination {:?} cannot store a string", d),
    }
}

fn store_ptr(dsts: &mut [SscanfDst<'_>], idx: usize, x: u64) {
    match &mut dsts[idx] {
        SscanfDst::Ptr(v) => **v = x as usize,
        d => panic!("av_sscanf: destination {:?} cannot store %p", d),
    }
}

/// `ff_vfscanf()` with the `va_list` replaced by `dsts`.
fn ff_vfscanf(f: &mut FfFile, fmt: &[u8], dsts: &mut [SscanfDst<'_>]) -> i32 {
    let mut width: i32;
    let mut size: i32;
    let mut base: u32;
    let mut p: usize = 0;
    let mut c: i32;
    let mut t: i32;
    let mut invert: i32;
    let mut matches: i32 = 0;
    let mut pos: isize = 0;
    let mut scanset: [u8; 257];
    let mut dest: Option<usize>;
    let mut next_arg: usize = 0;

    while fmt_at(fmt, p) != 0 {
        if av_isspace(i32::from(fmt_at(fmt, p))) {
            while av_isspace(i32::from(fmt_at(fmt, p + 1))) {
                p += 1;
            }
            f.shlim(0);
            loop {
                c = f.shgetc();
                if !av_isspace(c) {
                    break;
                }
            }
            f.shunget();
            pos += f.shcnt();
            p += 1;
            continue;
        }
        if fmt_at(fmt, p) != b'%' || fmt_at(fmt, p + 1) == b'%' {
            f.shlim(0);
            if fmt_at(fmt, p) == b'%' {
                p += 1;
                loop {
                    c = f.shgetc();
                    if !av_isspace(c) {
                        break;
                    }
                }
            } else {
                c = f.shgetc();
            }
            if c != i32::from(fmt_at(fmt, p)) {
                f.shunget();
                if c < 0 {
                    return input_fail(matches);
                }
                return matches;
            }
            pos += f.shcnt();
            p += 1;
            continue;
        }

        p += 1;
        if fmt_at(fmt, p) == b'*' {
            dest = None;
            p += 1;
        } else if av_isdigit(fmt_at(fmt, p)) && fmt_at(fmt, p + 1) == b'$' {
            // arg_n(): 1-based, and 0 behaves like the first argument.
            let n = usize::from(fmt_at(fmt, p) - b'0');
            let idx = if n == 0 { 0 } else { n - 1 };
            assert!(
                idx < dsts.len(),
                "av_sscanf: positional argument {} out of range",
                idx + 1
            );
            dest = Some(idx);
            p += 2;
        } else {
            dest = Some(next_arg);
            next_arg += 1;
        }
        if dest.is_some() && dest.unwrap() >= dsts.len() {
            panic!("av_sscanf: not enough destinations for format");
        }

        width = 0;
        while av_isdigit(fmt_at(fmt, p)) {
            // C overflows int for absurd widths (UB); wrapping keeps the
            // engine panic-free while matching two's-complement builds.
            width = width
                .wrapping_mul(10)
                .wrapping_add(i32::from(fmt_at(fmt, p) - b'0'));
            p += 1;
        }

        if fmt_at(fmt, p) == b'm' {
            // C sets `s = 0` here, but the string case below reassigns
            // `s = dest`: the modifier has no effect (it does not allocate).
            p += 1;
        }

        size = SIZE_DEF;
        let sc = fmt_at(fmt, p);
        p += 1;
        match sc {
            b'h' => {
                if fmt_at(fmt, p) == b'h' {
                    p += 1;
                    size = SIZE_HH;
                } else {
                    size = SIZE_H;
                }
            }
            b'l' => {
                if fmt_at(fmt, p) == b'l' {
                    p += 1;
                    size = SIZE_LL;
                } else {
                    size = SIZE_L;
                }
            }
            b'j' => size = SIZE_LL,
            b'z' | b't' => size = SIZE_L,
            b'L' => size = SIZE_BIG_L,
            b'd' | b'i' | b'o' | b'u' | b'x' | b'a' | b'e' | b'f' | b'g' | b'A' | b'E' | b'F'
            | b'G' | b'X' | b's' | b'c' | b'[' | b'S' | b'C' | b'p' | b'n' => {
                p -= 1;
            }
            _ => return input_fail(matches), // fmt_fail
        }

        t = i32::from(fmt_at(fmt, p));

        // C or S
        if (t & 0x2f) == 3 {
            t |= 32;
            size = SIZE_L;
        }

        match t as u8 {
            b'c' => {
                if width < 1 {
                    width = 1;
                }
            }
            b'[' => {}
            b'n' => {
                if let Some(idx) = dest {
                    store_int(dsts, idx, size, pos as u64);
                }
                // do not increment match count, etc.
                p += 1;
                continue;
            }
            _ => {
                f.shlim(0);
                loop {
                    c = f.shgetc();
                    if !av_isspace(c) {
                        break;
                    }
                }
                f.shunget();
                pos += f.shcnt();
            }
        }

        f.shlim(width as isize);
        if f.shgetc() < 0 {
            return input_fail(matches);
        }
        f.shunget();

        match t as u8 {
            b's' | b'c' | b'[' => {
                if t as u8 == b'c' || t as u8 == b's' {
                    scanset = [255u8; 257];
                    scanset[0] = 0;
                    if t as u8 == b's' {
                        scanset[1 + usize::from(b'\t')] = 0;
                        scanset[1 + usize::from(b'\n')] = 0;
                        scanset[1 + usize::from(b'\x0b')] = 0;
                        scanset[1 + usize::from(b'\x0c')] = 0;
                        scanset[1 + usize::from(b'\r')] = 0;
                        scanset[1 + usize::from(b' ')] = 0;
                    }
                } else {
                    p += 1; // *++p
                    if fmt_at(fmt, p) == b'^' {
                        p += 1;
                        invert = 1;
                    } else {
                        invert = 0;
                    }
                    scanset = [invert as u8; 257];
                    scanset[0] = 0;
                    if fmt_at(fmt, p) == b'-' {
                        p += 1;
                        scanset[1 + usize::from(b'-')] = (1 - invert) as u8;
                    } else if fmt_at(fmt, p) == b']' {
                        p += 1;
                        scanset[1 + usize::from(b']')] = (1 - invert) as u8;
                    }
                    while fmt_at(fmt, p) != b']' {
                        if fmt_at(fmt, p) == 0 {
                            return input_fail(matches); // fmt_fail
                        }
                        if fmt_at(fmt, p) == b'-'
                            && fmt_at(fmt, p + 1) != 0
                            && fmt_at(fmt, p + 1) != b']'
                        {
                            let mut cc = i32::from(fmt_at(fmt, p - 1));
                            p += 1;
                            let hi = i32::from(fmt_at(fmt, p));
                            while cc < hi {
                                scanset[1 + cc as usize] = (1 - invert) as u8;
                                cc += 1;
                            }
                        }
                        scanset[1 + usize::from(fmt_at(fmt, p))] = (1 - invert) as u8;
                        p += 1;
                    }
                }

                let mut s: Vec<u8> = Vec::new();
                if dest.is_some() {
                    loop {
                        c = f.shgetc();
                        if scanset[(c + 1) as usize] == 0 {
                            break;
                        }
                        s.push(c as u8);
                    }
                } else {
                    loop {
                        c = f.shgetc();
                        if scanset[(c + 1) as usize] == 0 {
                            break;
                        }
                    }
                }
                f.shunget();
                if f.shcnt() == 0 {
                    return matches;
                }
                // C already copied the bytes into the destination while
                // scanning; it checks the %c width afterwards. Store now so
                // the side effect is identical on that failure path.
                if let Some(idx) = dest {
                    store_string_partial(dsts, idx, &s, t as u8 != b'c');
                }
                if t as u8 == b'c' && f.shcnt() != width as isize {
                    return matches;
                }
            }
            b'p' | b'X' | b'x' => {
                base = 16;
                let x = ffintscan(f, base, false, u64::MAX);
                if f.shcnt() == 0 {
                    return matches;
                }
                if let Some(idx) = dest {
                    if t as u8 == b'p' {
                        store_ptr(dsts, idx, x);
                    } else {
                        store_int(dsts, idx, size, x);
                    }
                }
            }
            b'o' | b'd' | b'u' | b'i' => {
                base = match t as u8 {
                    b'o' => 8,
                    b'i' => 0,
                    _ => 10,
                };
                let x = ffintscan(f, base, false, u64::MAX);
                if f.shcnt() == 0 {
                    return matches;
                }
                if let Some(idx) = dest {
                    store_int(dsts, idx, size, x);
                }
            }
            b'a' | b'A' | b'e' | b'E' | b'f' | b'F' | b'g' | b'G' => {
                let y = fffloatscan(f, size, false);
                if f.shcnt() == 0 {
                    return matches;
                }
                if let Some(idx) = dest {
                    store_float(dsts, idx, size, y);
                }
            }
            _ => {}
        }

        pos += f.shcnt();
        if dest.is_some() {
            matches += 1;
        }
        p += 1;
    }
    matches
}

// ---------------------------------------------------------------- scalbn

/// `scalbn()` with IEEE round-to-nearest-even, exactly like the C library
/// (correct gradual underflow and overflow to infinity).
fn scalbn(x: f64, n: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || n == 0 {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;

    let (e, m): (i32, u64) = if exp_field == 0 {
        (-1022, frac) // subnormal: value = frac * 2^(-1074)
    } else {
        (exp_field - 1023, frac | (1u64 << 52))
    };

    // value = m * 2^exp
    let mut exp = e as i64 - 52 + n as i64;
    if m == 0 {
        return x;
    }
    // Normalize m to exactly 53 bits.
    let bl = 64 - m.leading_zeros() as i32;
    let mm = u128::from(m) << (53 - bl);
    exp -= i64::from(53 - bl);

    // Exponent of the value's top bit.
    let top_exp = exp + 52;
    if top_exp > 1023 {
        return f64::from_bits(sign | 0x7ff0_0000_0000_0000); // inf
    }
    if top_exp >= -1022 {
        let efield = (top_exp + 1023) as u64;
        let mant = (mm as u64) & 0x000f_ffff_ffff_ffff;
        return f64::from_bits(sign | (efield << 52) | mant);
    }

    // Subnormal: round mm * 2^exp to a multiple of 2^-1074.
    let shift = -1074 - exp;
    if shift <= 0 {
        // Should have been handled by the normal branch; be safe.
        return f64::from_bits(sign | ((mm as u64) & 0x000f_ffff_ffff_ffff));
    }
    let shift = shift as u32;
    let q = if shift >= 128 {
        0
    } else {
        let mut qq = mm >> shift;
        let rem = mm & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rem > half || (rem == half && (qq & 1) == 1) {
            qq += 1;
        }
        qq
    };
    // q == 2^52 is the smallest normal.
    let qbits = q as u64;
    let bits_out = if qbits >= (1u64 << 52) {
        sign | (1u64 << 52) // exponent field 1, fraction 0
    } else {
        sign | qbits
    };
    f64::from_bits(bits_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalbn_matches_powers_of_two() {
        for n in -1074..=1023 {
            let want = if n >= -1022 {
                f64::from_bits(((n + 1023) as u64) << 52)
            } else {
                f64::from_bits(1u64 << (n + 1074))
            };
            assert_eq!(scalbn(1.0, n).to_bits(), want.to_bits(), "n={n}");
        }
        assert_eq!(scalbn(1.0, 1024), f64::INFINITY);
        assert_eq!(scalbn(1.0, -1075), 0.0);
        // 3 * 2^-1075 is exactly between 1 and 2 ulp -> ties-to-even -> 2
        assert_eq!(scalbn(1.5, -1074).to_bits(), 2);
        // 3 * 2^-1076 = 0.75 ulp -> nearest is 1 ulp
        assert_eq!(scalbn(1.5, -1075).to_bits(), 1);
    }

    #[test]
    fn basic_sscanf() {
        let (mut i, mut f) = (0i32, 0f64);
        let n = av_sscanf(
            "42 2.5",
            "%d %lf",
            &mut [SscanfDst::I32(&mut i), SscanfDst::F64(&mut f)],
        );
        assert_eq!((n, i, f), (2, 42, 2.5));

        let mut s = String::new();
        let n = av_sscanf("hi", "%s", &mut [SscanfDst::Str(&mut s)]);
        assert_eq!((n, s.as_str()), (1, "hi"));

        let n = av_sscanf("", "%d", &mut [SscanfDst::I32(&mut i)]);
        assert_eq!(n, -1);
        let n = av_sscanf("x", "%d", &mut [SscanfDst::I32(&mut i)]);
        assert_eq!(n, 0);
    }
}
