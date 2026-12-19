//! Forward DWT for the JPEG 2000 encoder - literal port of the encode half
//! of `libavcodec/jpeg2000dwt.c` (`ff_jpeg2000_dwt_init`, `ff_dwt_encode`,
//! `sd_1d53`, `sd_1d97_float`, `sd_1d97_int` and the `dwt_encode*` drivers).
//!
//! The C code indexes a line buffer with signed offsets (it positions the
//! pointer in the middle of the allocation). The safe port keeps the same
//! base offsets and bounds every access through [`ld`]/[`st`]: an index the C
//! code would only reach for a well-formed image reads/writes nothing
//! instead of going out of bounds.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]

pub(crate) const FF_DWT97: u8 = 0;
pub(crate) const FF_DWT53: u8 = 1;
pub(crate) const FF_DWT97_INT: u8 = 2;

const DWT_MAX_DECLVLS: usize = 32;

const I_PRESHIFT: i32 = 8;

const F_LFTG_K: f32 = 1.230_174_1;
const F_LFTG_X: f32 = 0.812_893_07;

const I_LFTG_ALPHA_PRIME: i64 = 38413; // alpha - 1.0 in 16.16
const I_LFTG_BETA: i64 = 3472;
const I_LFTG_GAMMA: i64 = 57862;
const I_LFTG_DELTA: i64 = 29066;
const I_LFTG_K: i64 = 80621;
const I_LFTG_X: i64 = 53274;

#[inline]
fn ld(p: &[i32], base: i32, i: i32) -> i32 {
    p.get((base + i) as usize).copied().unwrap_or(0)
}

#[inline]
fn st(p: &mut [i32], base: i32, i: i32, v: i32) {
    if let Some(slot) = p.get_mut((base + i) as usize) {
        *slot = v;
    }
}

#[inline]
fn ldf(p: &[f32], base: i32, i: i32) -> f32 {
    p.get((base + i) as usize).copied().unwrap_or(0.0)
}

#[inline]
fn stf(p: &mut [f32], base: i32, i: i32, v: f32) {
    if let Some(slot) = p.get_mut((base + i) as usize) {
        *slot = v;
    }
}

/// `DWTContext` (the fields the encoder path uses).
pub(crate) struct DwtContext {
    pub linelen: [[i32; 2]; DWT_MAX_DECLVLS],
    pub mods: [[i32; 2]; DWT_MAX_DECLVLS],
    pub ndeclevels: i32,
    pub typ: u8,
    linebuf: Vec<i32>,
    flinebuf: Vec<f32>,
}

/// `extend53`.
fn extend53(p: &mut [i32], base: i32, i0: i32, i1: i32) {
    let v = ld(p, base, i0 + 1);
    st(p, base, i0 - 1, v);
    let v = ld(p, base, i1 - 2);
    st(p, base, i1, v);
    let v = ld(p, base, i0 + 2);
    st(p, base, i0 - 2, v);
    let v = ld(p, base, i1 - 3);
    st(p, base, i1 + 1, v);
}

/// `extend97_float`.
fn extend97_float(p: &mut [f32], base: i32, i0: i32, i1: i32) {
    for i in 1..=4 {
        let v = ldf(p, base, i0 + i);
        stf(p, base, i0 - i, v);
        let v = ldf(p, base, i1 - i - 1);
        stf(p, base, i1 + i - 1, v);
    }
}

/// `extend97_int`.
fn extend97_int(p: &mut [i32], base: i32, i0: i32, i1: i32) {
    for i in 1..=4 {
        let v = ld(p, base, i0 + i);
        st(p, base, i0 - i, v);
        let v = ld(p, base, i1 - i - 1);
        st(p, base, i1 + i - 1, v);
    }
}

/// `sd_1d53`.
fn sd_1d53(p: &mut [i32], base: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let v = ld(p, base, 1);
            st(p, base, 1, v.wrapping_mul(2));
        }
        return;
    }

    extend53(p, base, i0, i1);

    let mut i = ((i0 + 1) >> 1) - 1;
    while i < (i1 + 1) >> 1 {
        let a = ld(p, base, 2 * i);
        let b = ld(p, base, 2 * i + 2);
        let v = ld(p, base, 2 * i + 1);
        st(p, base, 2 * i + 1, v - ((a + b) >> 1));
        i += 1;
    }
    let mut i = (i0 + 1) >> 1;
    while i < (i1 + 1) >> 1 {
        let a = ld(p, base, 2 * i - 1);
        let b = ld(p, base, 2 * i + 1);
        let v = ld(p, base, 2 * i);
        st(p, base, 2 * i, v + ((a + b + 2) >> 2));
        i += 1;
    }
}

/// `dwt_encode53`.
fn dwt_encode53(s: &mut DwtContext, t: &mut [i32]) {
    let w = s.linelen[s.ndeclevels as usize - 1][0];
    let base = 3i32;

    let mut lev = s.ndeclevels - 1;
    while lev >= 0 {
        let lh = s.linelen[lev as usize][0];
        let lv = s.linelen[lev as usize][1];
        let mh = s.mods[lev as usize][0];
        let mv = s.mods[lev as usize][1];

        // VER_SD
        for lp in 0..lh {
            let mut j = 0i32;
            for i in 0..lv {
                let v = t.get((w * i + lp) as usize).copied().unwrap_or(0);
                st(&mut s.linebuf, base + mv, i, v);
            }
            sd_1d53(&mut s.linebuf, base, mv, mv + lv);
            let mut i = mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ld(&s.linebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ld(&s.linebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
        }

        // HOR_SD
        for lp in 0..lv {
            let mut j = 0i32;
            for i in 0..lh {
                let v = t.get((w * lp + i) as usize).copied().unwrap_or(0);
                st(&mut s.linebuf, base + mh, i, v);
            }
            sd_1d53(&mut s.linebuf, base, mh, mh + lh);
            let mut i = mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ld(&s.linebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ld(&s.linebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
        }
        lev -= 1;
    }
}

/// `sd_1d97_float`.
fn sd_1d97_float(p: &mut [f32], base: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let v = ldf(p, base, 1);
            stf(p, base, 1, v * F_LFTG_X * 2.0);
        } else {
            let v = ldf(p, base, 0);
            stf(p, base, 0, v * F_LFTG_K);
        }
        return;
    }

    extend97_float(p, base, i0, i1);
    let i0 = i0 + 1;
    let i1 = i1 + 1;

    for i in (i0 >> 1) - 2..(i1 >> 1) + 1 {
        let v = ldf(p, base, 2 * i + 1);
        let a = ldf(p, base, 2 * i);
        let b = ldf(p, base, 2 * i + 2);
        stf(p, base, 2 * i + 1, v - 1.586_134 * (a + b));
    }
    for i in (i0 >> 1) - 1..(i1 >> 1) + 1 {
        let v = ldf(p, base, 2 * i);
        let a = ldf(p, base, 2 * i - 1);
        let b = ldf(p, base, 2 * i + 1);
        stf(p, base, 2 * i, v - 0.052_980 * (a + b));
    }
    for i in (i0 >> 1) - 1..(i1 >> 1) {
        let v = ldf(p, base, 2 * i + 1);
        let a = ldf(p, base, 2 * i);
        let b = ldf(p, base, 2 * i + 2);
        stf(p, base, 2 * i + 1, v + 0.882_911 * (a + b));
    }
    for i in (i0 >> 1)..(i1 >> 1) {
        let v = ldf(p, base, 2 * i);
        let a = ldf(p, base, 2 * i - 1);
        let b = ldf(p, base, 2 * i + 1);
        stf(p, base, 2 * i, v + 0.443_506 * (a + b));
    }
}

/// `dwt_encode97_float`.
fn dwt_encode97_float(s: &mut DwtContext, t: &mut [f32]) {
    let w = s.linelen[s.ndeclevels as usize - 1][0];
    let base = 5i32;

    let mut lev = s.ndeclevels - 1;
    while lev >= 0 {
        let lh = s.linelen[lev as usize][0];
        let lv = s.linelen[lev as usize][1];
        let mh = s.mods[lev as usize][0];
        let mv = s.mods[lev as usize][1];

        // HOR_SD
        for lp in 0..lv {
            let mut j = 0i32;
            for i in 0..lh {
                let v = t.get((w * lp + i) as usize).copied().unwrap_or(0.0);
                stf(&mut s.flinebuf, base + mh, i, v);
            }
            sd_1d97_float(&mut s.flinebuf, base, mh, mh + lh);
            let mut i = mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ldf(&s.flinebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ldf(&s.flinebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
        }

        // VER_SD
        for lp in 0..lh {
            let mut j = 0i32;
            for i in 0..lv {
                let v = t.get((w * i + lp) as usize).copied().unwrap_or(0.0);
                stf(&mut s.flinebuf, base + mv, i, v);
            }
            sd_1d97_float(&mut s.flinebuf, base, mv, mv + lv);
            let mut i = mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ldf(&s.flinebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ldf(&s.flinebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
        }
        lev -= 1;
    }
}

/// `sd_1d97_int`.
fn sd_1d97_int(p: &mut [i32], base: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let v = ld(p, base, 1);
            st(
                p,
                base,
                1,
                ((i64::from(v) * I_LFTG_X + (1 << 14)) >> 15) as i32,
            );
        } else {
            let v = ld(p, base, 0);
            st(
                p,
                base,
                0,
                ((i64::from(v) * I_LFTG_K + (1 << 15)) >> 16) as i32,
            );
        }
        return;
    }

    extend97_int(p, base, i0, i1);
    let i0 = i0 + 1;
    let i1 = i1 + 1;

    for i in (i0 >> 1) - 2..(i1 >> 1) + 1 {
        let sum = i64::from(ld(p, base, 2 * i)) + i64::from(ld(p, base, 2 * i + 2));
        let mut v = i64::from(ld(p, base, 2 * i + 1));
        v -= sum;
        v -= (I_LFTG_ALPHA_PRIME * sum + (1 << 15)) >> 16;
        st(p, base, 2 * i + 1, v as i32);
    }
    for i in (i0 >> 1) - 1..(i1 >> 1) + 1 {
        let sum = i64::from(ld(p, base, 2 * i - 1)) + i64::from(ld(p, base, 2 * i + 1));
        let v = i64::from(ld(p, base, 2 * i));
        st(
            p,
            base,
            2 * i,
            (v - ((I_LFTG_BETA * sum + (1 << 15)) >> 16)) as i32,
        );
    }
    for i in (i0 >> 1) - 1..(i1 >> 1) {
        let sum = i64::from(ld(p, base, 2 * i)) + i64::from(ld(p, base, 2 * i + 2));
        let v = i64::from(ld(p, base, 2 * i + 1));
        st(
            p,
            base,
            2 * i + 1,
            (v + ((I_LFTG_GAMMA * sum + (1 << 15)) >> 16)) as i32,
        );
    }
    for i in (i0 >> 1)..(i1 >> 1) {
        let sum = i64::from(ld(p, base, 2 * i - 1)) + i64::from(ld(p, base, 2 * i + 1));
        let v = i64::from(ld(p, base, 2 * i));
        st(
            p,
            base,
            2 * i,
            (v + ((I_LFTG_DELTA * sum + (1 << 15)) >> 16)) as i32,
        );
    }
}

/// `dwt_encode97_int`.
fn dwt_encode97_int(s: &mut DwtContext, t: &mut [i32]) {
    let w = s.linelen[s.ndeclevels as usize - 1][0];
    let h = s.linelen[s.ndeclevels as usize - 1][1];
    let base = 5i32;

    for i in 0..(w * h) as usize {
        if let Some(slot) = t.get_mut(i) {
            *slot = slot.wrapping_mul(1 << I_PRESHIFT);
        }
    }

    let mut lev = s.ndeclevels - 1;
    while lev >= 0 {
        let lh = s.linelen[lev as usize][0];
        let lv = s.linelen[lev as usize][1];
        let mh = s.mods[lev as usize][0];
        let mv = s.mods[lev as usize][1];

        // VER_SD
        for lp in 0..lh {
            let mut j = 0i32;
            for i in 0..lv {
                let v = t.get((w * i + lp) as usize).copied().unwrap_or(0);
                st(&mut s.linebuf, base + mv, i, v);
            }
            sd_1d97_int(&mut s.linebuf, base, mv, mv + lv);
            let mut i = mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ld(&s.linebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mv;
            while i < lv {
                if let Some(slot) = t.get_mut((w * j + lp) as usize) {
                    *slot = ld(&s.linebuf, base + mv, i);
                }
                i += 2;
                j += 1;
            }
        }

        // HOR_SD
        for lp in 0..lv {
            let mut j = 0i32;
            for i in 0..lh {
                let v = t.get((w * lp + i) as usize).copied().unwrap_or(0);
                st(&mut s.linebuf, base + mh, i, v);
            }
            sd_1d97_int(&mut s.linebuf, base, mh, mh + lh);
            let mut i = mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ld(&s.linebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
            let mut i = 1 - mh;
            while i < lh {
                if let Some(slot) = t.get_mut((w * lp + j) as usize) {
                    *slot = ld(&s.linebuf, base + mh, i);
                }
                i += 2;
                j += 1;
            }
        }

        lev -= 1;
    }

    for i in 0..(w * h) as usize {
        if let Some(slot) = t.get_mut(i) {
            *slot = (*slot + ((1 << I_PRESHIFT) >> 1)) >> I_PRESHIFT;
        }
    }
}

impl DwtContext {
    /// `ff_jpeg2000_dwt_init` for the integer (encoder) line buffer. The
    /// float variant is only reachable from a decoder path and is rejected.
    pub fn init(border: [[i32; 2]; 2], decomp_levels: i32, typ: u8) -> Result<Self, i32> {
        let mut s = Self {
            linelen: [[0; 2]; DWT_MAX_DECLVLS],
            mods: [[0; 2]; DWT_MAX_DECLVLS],
            ndeclevels: decomp_levels,
            typ,
            linebuf: Vec::new(),
            flinebuf: Vec::new(),
        };

        let mut b = border;
        let maxlen = (b[0][1] - b[0][0]).max(b[1][1] - b[1][0]);
        let mut lev = decomp_levels;
        while {
            lev -= 1;
            lev >= 0
        } {
            for i in 0..2 {
                s.linelen[lev as usize][i] = b[i][1] - b[i][0];
                s.mods[lev as usize][i] = b[i][0] & 1;
                for j in 0..2 {
                    b[i][j] = (b[i][j] + 1) >> 1;
                }
            }
        }

        match typ {
            FF_DWT97 => s.flinebuf = vec![0.0; (maxlen + 12).max(0) as usize],
            FF_DWT97_INT => s.linebuf = vec![0; (maxlen + 12).max(0) as usize],
            FF_DWT53 => s.linebuf = vec![0; (maxlen + 6).max(0) as usize],
            _ => return Err(-1),
        }
        Ok(s)
    }

    /// `ff_dwt_encode` for the integer paths.
    pub fn encode(&mut self, t: &mut [i32]) -> i32 {
        if self.ndeclevels == 0 {
            return 0;
        }
        match self.typ {
            FF_DWT97_INT => dwt_encode97_int(self, t),
            FF_DWT53 => dwt_encode53(self, t),
            _ => return -1,
        }
        0
    }

    /// `ff_dwt_encode` for the float path (not reachable from the encoder's
    /// options, kept for a literal port of the file).
    #[allow(dead_code)]
    pub fn encode_float(&mut self, t: &mut [f32]) -> i32 {
        if self.ndeclevels == 0 {
            return 0;
        }
        match self.typ {
            FF_DWT97 => dwt_encode97_float(self, t),
            _ => return -1,
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_at(x0: i32, y0: i32, w: i32, h: i32, levels: i32, typ: u8) -> Vec<i32> {
        let mut t: Vec<i32> = (0..w * h).map(|i| ((i * 37 + 11) % 101) - 50).collect();
        let mut s = DwtContext::init([[x0, x0 + w], [y0, y0 + h]], levels, typ).unwrap();
        assert_eq!(s.encode(&mut t), 0);
        t
    }

    fn run(w: i32, h: i32, levels: i32, typ: u8) -> Vec<i32> {
        run_at(0, 0, w, h, levels, typ)
    }

    fn check(w: i32, h: i32, levels: i32, typ: u8, expected: &str) {
        let want: Vec<i32> = expected.split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(run(w, h, levels, typ), want, "dwt {w}x{h} levels {levels} type {typ}");
    }

    // Golden vectors computed by the pinned upstream C (gcc, release/9.1).
    #[test]
    fn forward_dwt_matches_c() {
        check(8, 6, 2, FF_DWT53,
            "-20 11 34 -3 13 -50 51 37 19 -13 -16 -6 -44 -62 51 37 23 -18 -33 4 -50 39 38 11 -37 6 0 0 25 0 0 0 0 -12 -12 0 0 -50 0 0 -7 -7 -19 56 0 0 -50 -101");
        check(8, 6, 2, FF_DWT97_INT,
            "-23 5 30 -5 14 -61 58 39 9 -16 -15 -5 -43 -66 60 41 14 -18 -28 12 -58 35 41 7 -30 4 -1 -2 18 4 0 0 1 -14 -14 -1 3 -42 4 5 -6 -5 -14 53 0 2 -37 -88");
        check(7, 5, 2, FF_DWT97_INT,
            "-16 6 42 29 -24 3 35 4 -8 -3 -49 -31 -4 -19 19 -9 39 -10 4 34 6 10 -33 -17 34 -40 89 -17 -4 3 1 3 -63 53 79");
        check(7, 5, 2, FF_DWT53,
            "-8 7 46 33 -25 1 50 5 -4 -19 -39 -32 -6 -25 15 -7 55 -6 13 39 1 26 -37 -25 51 -50 101 0 14 0 -6 1 -75 76 101");
    }

    // Non-zero border origins exercise the `mod` parity handling.
    #[test]
    fn forward_dwt_nonzero_origin_matches_c() {
        let want: Vec<i32> = "0 -8 6 26 -24 51 0 -50 5 26 -13 7 77 44 -6 -62 32 2 -102 -56 64 -13 -63 26 7 7 7 7 0 0 0 0 13 0 0 0 51 0 0 0 -6 39 -19 -25 0 -25 -25 -50"
            .split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(run_at(1, 1, 8, 6, 2, FF_DWT53), want);

        let want: Vec<i32> = "3 2 22 16 25 -35 -24 -36 24 -31 14 34 0 26 -12 5 -8 22 -42 -1 -22 -28 4 -4 87 -48 -57 59 -12 17 -2 82 7 -78 -78"
            .split_whitespace().map(|x| x.parse().unwrap()).collect();
        assert_eq!(run_at(3, 2, 7, 5, 2, FF_DWT97_INT), want);
    }
}