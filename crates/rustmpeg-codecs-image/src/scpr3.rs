//! ScreenPressor version 3 decoder - literal port of
//! `libavcodec/scpr3.c` together with the model types from `scpr3.h`.
//!
//! `scpr.c` `#include`s this file upstream; here it is a sibling module
//! used by [`crate::scpr::ScprContext`]. All model structs keep the exact
//! C layout (fixed 256/512-entry arrays), so the adaptive updates behave
//! identically.

use rustmpeg_util::AVERROR_INVALIDDATA;

use crate::scpr::{ByteCtx, RangeCoder, ScprContext};

/// `FF_ARRAY_ELEMS`.
const FF_ARRAY_ELEMS: usize = 32;

fn av_qsort_u8(v: &mut [u8]) {
    v.sort_unstable();
}

/// `PixelModel3` (scpr3.h).
#[derive(Clone, Copy)]
pub struct PixelModel3 {
    pub type_: u8,
    pub length: u8,
    pub maxpos: u8,
    pub fshift: u8,
    pub size: u16,
    pub cntsum: u32,
    pub symbols: [u8; 256],
    pub freqs: [u16; 256],
    pub freqs1: [u16; 256],
    pub cnts: [u16; 256],
    pub dectab: [u8; 32],
}

impl Default for PixelModel3 {
    fn default() -> Self {
        Self {
            type_: 0,
            length: 0,
            maxpos: 0,
            fshift: 0,
            size: 0,
            cntsum: 0,
            symbols: [0; 256],
            freqs: [0; 256],
            freqs1: [0; 256],
            cnts: [0; 256],
            dectab: [0; 32],
        }
    }
}

macro_rules! model3 {
    ($name:ident, $n:expr) => {
        pub struct $name {
            pub cntsum: u32,
            pub freqs: [[u16; $n]; 2],
            pub cnts: [u16; $n],
            pub dectab: [u8; 32],
        }
        impl Default for $name {
            fn default() -> Self {
                Self {
                    cntsum: 0,
                    freqs: [[0; $n]; 2],
                    cnts: [0; $n],
                    dectab: [0; 32],
                }
            }
        }
    };
}

model3!(FillModel3, 5);
model3!(OpModel3, 6);
model3!(RunModel3, 256);
model3!(SxyModel3, 16);
model3!(MVModel3, 512);

/// `renew_table3()`.
fn renew_table3<const N: usize>(
    nsym: u32,
    cntsum: &mut u32,
    freqs: &mut [[u16; N]; 2],
    cnts: &mut [u16],
    dectab: &mut [u8],
) {
    let mut a: u32 = 0;
    let b: u32 = 4096 / nsym;
    let c: u32 = b - (b >> 1);

    *cntsum = c * nsym;

    for d in 0..nsym as usize {
        freqs[0][d] = b as u16;
        freqs[1][d] = a as u16;
        cnts[d] = c as u16;
        let mut q = ((a + 128 - 1) >> 7) as usize;
        let f = (((a + b - 1) >> 7) + 1) as usize;
        while q < f {
            if q < dectab.len() {
                dectab[q] = d as u8;
            }
            q += 1;
        }

        a += b;
    }
}

/// `reinit_tables3()`.
pub fn reinit_tables3(s: &mut ScprContext) {
    for m in s.pixel_model3.iter_mut() {
        m.type_ = 0;
    }

    for m in s.run_model3.iter_mut() {
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    renew_table3(
        256,
        &mut s.range_model3.cntsum,
        &mut s.range_model3.freqs,
        &mut s.range_model3.cnts,
        &mut s.range_model3.dectab,
    );

    renew_table3(
        5,
        &mut s.fill_model3.cntsum,
        &mut s.fill_model3.freqs,
        &mut s.fill_model3.cnts,
        &mut s.fill_model3.dectab,
    );

    renew_table3(
        256,
        &mut s.count_model3.cntsum,
        &mut s.count_model3.freqs,
        &mut s.count_model3.cnts,
        &mut s.count_model3.dectab,
    );

    for m in s.sxy_model3.iter_mut() {
        renew_table3(16, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    for m in s.mv_model3.iter_mut() {
        renew_table3(512, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }

    for m in s.op_model3.iter_mut() {
        renew_table3(6, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
    }
}

/// `decode3()`.
fn decode3(gb: &mut ByteCtx<'_>, rc: &mut RangeCoder, a: u32, b: u32) {
    let mut code = a
        .wrapping_mul(rc.code >> 12)
        .wrapping_add(rc.code & 0xFFF)
        .wrapping_sub(b);

    while code < 0x800000 && gb.bytes_left() > 0 {
        code = u32::from(gb.get_byteu()) | (code << 8);
    }
    rc.code = code;
}

/// `rescale()`.
fn rescale(m: &mut PixelModel3, totfr: &mut u32) {
    let mut a = 256 - u32::from(m.size);
    for b in 0..m.size as usize {
        m.freqs[b] -= m.freqs[b] >> 1;
        a += u32::from(m.freqs[b]);
    }

    *totfr = a;
}

/// `add_symbol()`.
fn add_symbol(
    m: &mut PixelModel3,
    index: usize,
    symbol: u32,
    totfr: &mut u32,
    max: usize,
) -> i32 {
    if m.size as usize == max {
        return 0;
    }

    let size = m.size as usize;
    let mut c = size;
    while c > index {
        m.symbols[c] = m.symbols[c - 1];
        m.freqs[c] = m.freqs[c - 1];
        c -= 1;
    }

    m.symbols[index] = symbol as u8;
    m.freqs[index] = 50;
    m.size += 1;

    if m.maxpos as usize >= index {
        m.maxpos = m.maxpos.wrapping_add(1);
    }

    *totfr += 50;
    if *totfr + 50 > 4096 {
        rescale(m, totfr);
    }

    1
}

/// `decode_adaptive45()`.
#[allow(clippy::too_many_arguments)]
fn decode_adaptive45(
    m: &mut PixelModel3,
    mut rccode: u32,
    value: &mut u32,
    a: &mut u16,
    b: &mut u16,
    c: &mut u32,
    max: usize,
) -> i32 {
    let mut e = *c;
    let mut totfr = *c;
    let mut d: u32 = 0;

    while e <= 2048 {
        e <<= 1;
        d += 1;
    }
    let maxpos = m.maxpos as usize;
    rccode >>= d;
    *c = u32::from(m.freqs[maxpos]);
    m.freqs[maxpos] = m.freqs[maxpos].wrapping_add(((4096 - e) >> d) as u16);

    let mut g: u32 = 0;
    let mut e2: u32 = 0;
    let mut q: usize = 0;
    while q < m.size as usize {
        let f = u32::from(m.symbols[q]);
        let p = e2.wrapping_add(f).wrapping_sub(g);
        let k = u32::from(m.freqs[q]);

        if rccode < p {
            *value = rccode.wrapping_sub(e2).wrapping_add(g);
            *b = (rccode << d) as u16;
            *a = (1 << d) as u16;
            m.freqs[maxpos] = *c as u16;
            let ret = add_symbol(m, q, *value, &mut totfr, max);
            *c = totfr as u32;
            return ret;
        }

        if p.wrapping_add(k) > rccode {
            *value = f;
            e2 = e2.wrapping_add(*value).wrapping_sub(g);
            *b = (e2 << d) as u16;
            *a = (k << d) as u16;
            m.freqs[maxpos] = *c as u16;
            m.freqs[q] = m.freqs[q].wrapping_add(50);
            totfr += 50;
            if q != maxpos && m.freqs[q] > m.freqs[maxpos] {
                m.maxpos = q as u8;
            }
            if totfr + 50 > 4096 {
                rescale(m, &mut totfr);
            }
            *c = totfr as u32;
            return 1;
        }

        e2 += f - g + k;
        g = f + 1;
        q += 1;
    }

    m.freqs[maxpos] = *c as u16;
    *value = g + rccode - e2;
    *b = (rccode << d) as u16;
    *a = (1 << d) as u16;
    let ret = add_symbol(m, q, *value, &mut totfr, max);
    *c = totfr as u32;
    ret
}

/// `update_model6_to_7()`.
fn update_model6_to_7(m: &mut PixelModel3) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 7;

    let length = m.length as usize;
    n.cntsum = u32::from(m.cnts[length]);
    for i in 0..length {
        if m.cnts[i] == 0 {
            continue;
        }
        let index = m.symbols[i] as usize;
        n.freqs[index] = m.freqs[2 * i];
        n.freqs1[index] = m.freqs[2 * i + 1];
        n.cnts[index] = m.cnts[i];
    }
    let mut c: u32 = 1 << m.fshift;
    let d = c - (c >> 1);
    let mut e: u32 = 0;
    for j in 0..256usize {
        let mut f = u32::from(n.freqs[j]);
        if f == 0 {
            f = c;
            n.freqs[j] = c as u16;
            n.freqs1[j] = e as u16;
            n.cnts[j] = d as u16;
        }
        let p = ((e + 127) >> 7) as usize;
        let k = (((f + e - 1) >> 7) + 1) as usize;
        if k > FF_ARRAY_ELEMS {
            return AVERROR_INVALIDDATA;
        }
        for i in 0..k.saturating_sub(p) {
            n.dectab[p + i] = j as u8;
        }
        e += f;
    }

    *m = n;

    0
}

/// `calc_sum()`.
fn calc_sum(m: &mut PixelModel3) {
    let len = m.length as usize;
    let mut a: u32 = (256 - u32::from(m.size)) << if m.fshift > 0 { m.fshift - 1 } else { 0 };
    for c in 0..len {
        a += u32::from(m.cnts[c]);
    }
    m.cnts[len] = a as u16;
}

/// `rescale_dec()`.
fn rescale_dec(m: &mut PixelModel3) {
    let mut cnts = [0u16; 256];
    let mut freqs = [0u16; 512];
    let mut a: u32;

    let mut b: usize;
    a = 1 << if 0 < m.fshift { m.fshift - 1 } else { 0 };
    for bb in 0..256usize {
        cnts[bb] = a as u16;
    }

    b = m.size as usize;
    for aa in 0..b {
        cnts[m.symbols[aa] as usize] = m.cnts[aa];
    }

    a = 0;
    for bb in 0..256usize {
        freqs[2 * bb] = cnts[bb];
        freqs[2 * bb + 1] = a as u16;
        a += u32::from(cnts[bb]);
    }

    if m.fshift > 0 {
        m.fshift -= 1;
    }

    a = (256 - u32::from(m.size)) << if 0 < m.fshift { m.fshift - 1 } else { 0 };
    let c = m.size as usize;
    for bb in 0..c {
        m.cnts[bb] -= m.cnts[bb] >> 1;
        a += u32::from(m.cnts[bb]);
        let e = m.symbols[bb] as usize;
        let g = freqs[2 * e + 1];
        m.freqs[2 * bb] = freqs[2 * e];
        m.freqs[2 * bb + 1] = g;
    }
    m.cnts[m.length as usize] = a as u16;
}

/// `update_model5_to_6()`.
fn update_model5_to_6(m: &mut PixelModel3, value: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 6;
    n.length = 32;

    let c = m.size as usize;
    let mut d: u32 = 256 - c as u32;
    for e in 0..c {
        d += u32::from(m.freqs[e]);
    }

    let mut e: u32 = 0;
    while d <= 2048 {
        d <<= 1;
        e += 1;
    }

    let mut q: u32 = 0;
    let mut g: usize = 0;
    let mut dd: u32 = 0;
    while g < c {
        let p = u32::from(m.symbols[g]);
        dd = dd.wrapping_add(p).wrapping_sub(q);
        q = u32::from(m.freqs[g]);
        let k = q << e;
        n.freqs[2 * g] = k as u16;
        n.freqs[2 * g + 1] = (dd << e) as u16;
        n.cnts[g] = (k - (k >> 1)) as u16;
        n.symbols[g] = p as u8;
        dd += q;
        q = p + 1;
        g += 1;
    }

    n.fshift = e as u8;
    e = 1 << n.fshift;
    d = 0;
    if value > 0 {
        let mut d2: i32 = -1;
        let mut f: u32 = 0;
        let mut gv: u32 = 0;
        for p in 0..c {
            let k = u32::from(n.symbols[p]);
            if k as i32 > d2 && k < value {
                d2 = k as i32;
                gv = u32::from(n.freqs[2 * p]);
                f = u32::from(n.freqs[2 * p + 1]);
            }
        }
        d = if 0 < gv {
            f + gv + ((value - d2 as u32 - 1) << n.fshift)
        } else {
            value << n.fshift
        };
    }
    n.freqs[2 * c] = e as u16;
    n.freqs[2 * c + 1] = d as u16;
    n.cnts[c] = (e - (e >> 1)) as u16;
    n.symbols[c] = value as u8;
    n.size = c as u16 + 1;
    let e2 = 25 << n.fshift;
    n.cnts[c] = n.cnts[c].wrapping_add(e2 as u16);
    n.cnts[32] = n.cnts[32].wrapping_add(e2 as u16);
    if u32::from(n.cnts[32]) + e2 > 4096 {
        rescale_dec(&mut n);
    }

    calc_sum(&mut n);
    let size = n.size as usize;
    for cc in 0..size.saturating_sub(1) {
        for gg in cc + 1..size {
            let q = n.freqs[2 * gg];
            let k = n.freqs[2 * cc];
            if q > k {
                let l = n.freqs[2 * cc + 1];
                let h = n.freqs[2 * gg + 1];
                n.freqs[2 * cc] = q;
                n.freqs[2 * cc + 1] = h;
                n.freqs[2 * gg] = k;
                n.freqs[2 * gg + 1] = l;
                n.cnts.swap(cc, gg);
                n.symbols.swap(cc, gg);
            }
        }
    }

    *m = n;

    0
}

/// `grow_dec()`.
fn grow_dec(m: &mut PixelModel3) {
    let a = 2 * m.length as usize;
    m.cnts[2 * m.length as usize] = m.cnts[m.length as usize];
    m.length = a as u8;
}

/// `add_dec()`.
fn add_dec(m: &mut PixelModel3, sym: u32, f1: u32, f2: u32) -> i32 {
    if m.size >= 40 || m.size as usize >= m.length as usize {
        return -1;
    }

    let size = m.size as usize;
    m.symbols[size] = sym as u8;
    m.freqs[2 * size] = f1 as u16;
    m.freqs[2 * size + 1] = f2 as u16;
    m.cnts[size] = (f1 - (f1 >> 1)) as u16;
    m.size += 1;

    size as i32
}

/// `incr_cntdec()`.
fn incr_cntdec(m: &mut PixelModel3, a: usize) {
    let b: u32 = 25 << m.fshift;
    let len = m.length as usize;
    m.cnts[a] = m.cnts[a].wrapping_add(b as u16);
    m.cnts[len] = m.cnts[len].wrapping_add(b as u16);
    if a > 0 && m.cnts[a] > m.cnts[a - 1] {
        m.cnts.swap(a, a - 1);
        let d = m.freqs[2 * a];
        let e = m.freqs[2 * a + 1];
        let g = m.freqs[2 * (a - 1) + 1];
        m.freqs[2 * a] = m.freqs[2 * (a - 1)];
        m.freqs[2 * a + 1] = g;
        m.freqs[2 * (a - 1)] = d;
        m.freqs[2 * (a - 1) + 1] = e;
        m.symbols.swap(a, a - 1);
    }

    if u32::from(m.cnts[len]) + b > 4096 {
        rescale_dec(m);
    }
}

/// `decode_adaptive6()`.
fn decode_adaptive6(m: &mut PixelModel3, code: u32, value: &mut u32, a: &mut u16, b: &mut u16) -> i32 {
    let mut c: u32 = 0;
    let mut d: u32 = 0;
    let mut e: u32 = 0;
    let mut f: u32 = 0;
    let mut g: u32 = 0;
    let q = m.size as usize;

    while (g as usize) < q {
        let gi = g as usize;
        let p = u32::from(m.freqs[2 * gi + 1]);

        if p <= code {
            let k = u32::from(m.freqs[2 * gi]);

            if p + k > code {
                *value = u32::from(m.symbols[gi]);
                *a = k as u16;
                *b = p as u16;
                incr_cntdec(m, gi);
                return 1;
            }

            if p >= d {
                c = k;
                d = p;
                e = u32::from(m.symbols[gi]);
            }
        }
        g += 1;
    }

    let g2: u32 = 1 << m.fshift;
    let mut f2: u32 = 0;
    let mut q2: u32 = 0;

    if c > 0 {
        f2 = code.wrapping_sub(d.wrapping_add(c)) >> m.fshift;
        q2 = f2 + e + 1;
        f2 = d + c + (f2 << m.fshift);
    } else {
        q2 = code >> m.fshift;
        f2 = q2 << m.fshift;
    }

    *a = g2 as u16;
    *b = f2 as u16;
    *value = q2;
    let _ = f;

    let cl = add_dec(m, q2, g2, f2);
    let c2 = if cl < 0 {
        if m.length == 64 {
            return 0;
        }
        grow_dec(m);
        let c2 = add_dec(m, q2, g2, f2);
        if c2 < 0 {
            return AVERROR_INVALIDDATA;
        }
        c2
    } else {
        cl
    };

    incr_cntdec(m, c2 as usize);
    1
}

/// `update_model1_to_2()`.
fn update_model1_to_2(m: &mut PixelModel3, val: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 2;
    n.size = m.size + 1;
    let b = m.size as usize;
    for i in 0..b {
        n.symbols[i] = m.symbols[i];
    }
    n.symbols[b] = val as u8;

    *m = n;

    0
}

/// `update_model1_to_4()`.
fn update_model1_to_4(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    let mut n = PixelModel3::default();
    n.type_ = 4;
    n.size = size as u16;
    for i in 0..size {
        n.symbols[i] = m.symbols[i];
    }
    av_qsort_u8(&mut n.symbols[..size]);
    for i in 0..size {
        if val == u32::from(n.symbols[i]) {
            n.freqs[i] = 100;
            n.maxpos = i as u8;
        } else {
            n.freqs[i] = 50;
        }
    }

    *m = n;

    0
}

/// `update_model1_to_5()`.
fn update_model1_to_5(m: &mut PixelModel3, val: u32) -> i32 {
    update_model1_to_4(m, val);
    let size = m.size as usize;
    let mut a: u32 = 256 - size as u32;
    let mut freqs: u32 = 0;
    for i in 0..size {
        freqs = u32::from(m.freqs[i]);
        a += freqs;
    }
    m.type_ = 5;
    m.cntsum = a;

    0
}

/// `decode_static1()`.
fn decode_static1(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            if size <= 4 {
                return update_model1_to_4(m, val);
            } else {
                return update_model1_to_5(m, val);
            }
        }
    }

    if size >= 14 {
        return update_model1_to_2(m, val);
    }

    m.symbols[size] = val as u8;
    m.size += 1;
    0
}

/// `update_model2_to_6()`.
fn update_model2_to_6(m: &mut PixelModel3, value: u32, a4: usize) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 6;
    n.length = a4 as u8;

    for i in 0..a4 {
        n.symbols[i] = 1;
    }

    let c = m.size as usize;
    let mut d: u32 = 256 - c as u32 + (64 * c as u32 + 64);
    let mut e: u32 = 0;
    while d <= 2048 {
        d <<= 1;
        e += 1;
    }

    let mut g: u32 = 0;
    let mut q: u32 = 0;
    av_qsort_u8(&mut m.symbols[..c]);
    let mut dd: u32 = 0;
    for f in 0..c {
        let p = f;
        let k = u32::from(m.symbols[p]);
        let mut l: u32;
        g = g.wrapping_add(k).wrapping_sub(q);

        if k == value {
            dd = p as u32;
            q = 128;
        } else {
            q = 64;
        }
        l = q << e;
        n.freqs[2 * p] = l as u16;
        n.freqs[2 * p + 1] = (g << e) as u16;
        n.symbols[p] = k as u8;
        n.cnts[p] = (l - (l >> 1)) as u16;
        g += q;
        q = k + 1;
    }
    n.size = c as u16;
    n.fshift = e as u8;
    calc_sum(&mut n);

    let dd = dd as usize;
    if dd > 0 {
        let c2 = n.freqs[0];
        let e2 = n.freqs[1];
        let g2 = n.freqs[2 * dd + 1];
        n.freqs[0] = n.freqs[2 * dd];
        n.freqs[1] = g2;
        n.freqs[2 * dd] = c2;
        n.freqs[2 * dd + 1] = e2;
        n.cnts.swap(0, dd);
        n.symbols.swap(0, dd);
    }

    *m = n;

    0
}

/// `update_model2_to_3()`.
fn update_model2_to_3(m: &mut PixelModel3, val: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 3;
    n.size = m.size + 1;

    let size = m.size as usize;
    for i in 0..size {
        n.symbols[i] = m.symbols[i];
    }
    n.symbols[size] = val as u8;

    *m = n;

    0
}

/// `decode_static2()`.
fn decode_static2(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;
    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            let a = if m.size <= 32 { 32 } else { 64 };
            return update_model2_to_6(m, val, a);
        }
    }

    if size >= 64 {
        return update_model2_to_3(m, val);
    }

    m.symbols[size] = val as u8;
    m.size += 1;

    0
}

/// `update_model3_to_7()`.
fn update_model3_to_7(m: &mut PixelModel3, value: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 7;

    for c in 0..256usize {
        n.freqs[c] = 1;
        n.cnts[c] = 1;
    }

    let c = m.size as usize;
    let d: u32 = ((4096 - (256 - c as u32)) / (c as u32 + 1)) | 0;
    let e: u32 = d - (d >> 1);
    let mut g: usize = 0;
    while g < c {
        let q = g;
        g += 1;
        let q = m.symbols[q] as usize;
        n.freqs[q] = d as u16;
        n.cnts[q] = e as u16;
    }
    let vi = value as usize;
    n.freqs[vi] = n.freqs[vi].wrapping_add(d as u16);
    n.cnts[vi] = n.cnts[vi].wrapping_add(16);
    n.cntsum = 0;
    let mut csum: u32 = 0;
    for d2 in 0..256usize {
        n.cntsum = n.cntsum.wrapping_add(u32::from(n.cnts[d2]));
        n.freqs1[d2] = csum as u16;
        let g2 = u32::from(n.freqs[d2]);
        let f = ((csum + g2 - 1) >> 7) + 1;
        if f as usize > FF_ARRAY_ELEMS {
            return AVERROR_INVALIDDATA;
        }
        let mut q = (csum + 128 - 1) >> 7;
        while q < f {
            n.dectab[q as usize] = d2 as u8;
            q += 1;
        }
        csum += g2;
    }

    *m = n;

    0
}

/// `decode_static3()`.
fn decode_static3(m: &mut PixelModel3, val: u32) -> i32 {
    let size = m.size as usize;

    for i in 0..size {
        if val == u32::from(m.symbols[i]) {
            return update_model3_to_7(m, val);
        }
    }

    if size >= 256 {
        return 0;
    }

    m.symbols[size] = val as u8;
    m.size += 1;
    0
}

/// `sync_code3()`.
fn sync_code3(gb: &mut ByteCtx<'_>, rc: &mut RangeCoder) {
    rc.code1 = rc.code1.wrapping_add(1);
    if rc.code1 == 0x20000 {
        rc.code = gb.get_le32();
        rc.code1 = 0;
    }
}

/// `decode_value3()`: `freqs0` is the C `freqs1` parameter (symbol widths)
/// and `freqs1` the C `freqs2` parameter (cumulative starts).
#[allow(clippy::too_many_arguments)]
fn decode_value3(
    rc: &mut RangeCoder,
    gb: &mut ByteCtx<'_>,
    max: u32,
    cntsum: &mut u32,
    freqs0: &mut [u16],
    freqs1: &mut [u16],
    cnts: &mut [u16],
    dectable: &mut [u8; 32],
    value: &mut u32,
) -> i32 {
    let mut r = u32::from(dectable[((rc.code & 0xFFF) >> 7) as usize]);
    if r < max {
        while u32::from(freqs1[r as usize + 1]) <= (rc.code & 0xFFF) {
            r += 1;
            if r >= max {
                break;
            }
        }
    }

    if r > max {
        return AVERROR_INVALIDDATA;
    }

    cnts[r as usize] = cnts[r as usize].wrapping_add(16);
    let a = u32::from(freqs0[r as usize]);
    let b = u32::from(freqs1[r as usize]);
    *cntsum = cntsum.wrapping_add(16);
    if *cntsum + 16 > 4096 {
        *cntsum = 0;
        let mut c: u32 = 0;
        for i in 0..max as usize + 1 {
            let e = u32::from(cnts[i]);
            freqs1[i] = c as u16;
            freqs0[i] = e as u16;
            let g = (c + 127) >> 7;
            c += e;
            let q = ((c - 1) >> 7) + 1;
            if q > g {
                for j in 0..q - g {
                    let idx = (j + g) as usize;
                    if idx < dectable.len() {
                        dectable[idx] = i as u8;
                    }
                }
            }
            let y = e - (e >> 1);
            cnts[i] = y as u16;
            *cntsum += y;
        }
    }

    decode3(gb, rc, a, b);
    sync_code3(gb, rc);

    *value = r;

    0
}

/// `calc_sum5()`.
fn calc_sum5(m: &mut PixelModel3) {
    let mut a: u32 = 256 - u32::from(m.size);
    for b in 0..m.size as usize {
        a += u32::from(m.freqs[b]);
    }
    m.cntsum = a;
}

/// `update_model4_to_5()`.
fn update_model4_to_5(m: &mut PixelModel3, value: u32) -> i32 {
    let mut n = PixelModel3::default();
    n.type_ = 5;

    let mut c = 0usize;
    let mut e: u32 = 0;
    while c < m.size as usize && u32::from(m.symbols[c]) < value {
        n.symbols[c] = m.symbols[c];
        let f = u32::from(m.freqs[c]);
        n.freqs[c] = f as u16;
        e += f;
        c += 1;
    }

    let mut g = c;
    n.symbols[g] = value as u8;
    n.freqs[g] = 50;
    e += 50;
    g += 1;
    while c < m.size as usize {
        n.symbols[g] = m.symbols[c];
        let f = u32::from(m.freqs[c]);
        n.freqs[g] = f as u16;
        e += f;
        g += 1;
        c += 1;
    }
    n.size = m.size + 1;
    if e > 4096 {
        let mut totfr = 0u32;
        rescale(&mut n, &mut totfr);
    }

    calc_sum5(&mut n);

    *m = n;

    0
}

/// `decode_unit3()`.
fn decode_unit3(
    m: &mut PixelModel3,
    rc: &mut RangeCoder,
    gb: &mut ByteCtx<'_>,
    code: u32,
    value: &mut u32,
) -> i32 {
    let mut a: u16 = 0;
    let mut b: u16 = 0;
    let type_ = m.type_;
    match type_ {
        0 => {
            *value = u32::from(gb.get_byte());
            m.type_ = 1;
            m.size = 1;
            m.symbols[0] = *value as u8;
            sync_code3(gb, rc);
        }
        1 => {
            *value = u32::from(gb.get_byte());
            decode_static1(m, *value);
            sync_code3(gb, rc);
        }
        2 => {
            *value = u32::from(gb.get_byte());
            decode_static2(m, *value);
            sync_code3(gb, rc);
        }
        3 => {
            *value = u32::from(gb.get_byte());
            let ret = decode_static3(m, *value);
            if ret < 0 {
                return AVERROR_INVALIDDATA;
            }
            sync_code3(gb, rc);
        }
        4 => {
            let mut param = u32::from(m.freqs[0])
                + u32::from(m.freqs[1])
                + u32::from(m.freqs[2])
                + u32::from(m.freqs[3])
                + 256
                - u32::from(m.size);
            if decode_adaptive45(m, code, value, &mut a, &mut b, &mut param, 4) == 0 {
                update_model4_to_5(m, *value);
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        5 => {
            // C passes &m->cntsum straight in; a model transition replaces
            // the whole struct (so the updated sum is only kept when no
            // transition happens).
            let mut cntsum = m.cntsum;
            let ret = decode_adaptive45(m, code, value, &mut a, &mut b, &mut cntsum, 16);
            m.cntsum = cntsum;
            if ret == 0 {
                update_model5_to_6(m, *value);
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        6 => {
            let mut ret = decode_adaptive6(m, code, value, &mut a, &mut b);
            if ret == 0 {
                ret = update_model6_to_7(m);
            }
            if ret < 0 {
                return ret;
            }
            decode3(gb, rc, u32::from(a), u32::from(b));
            sync_code3(gb, rc);
        }
        _ => {
            // type 7: C passes m->freqs as freqs1 and m->freqs1 as freqs2.
            return decode_value3(
                rc,
                gb,
                255,
                &mut m.cntsum,
                &mut m.freqs,
                &mut m.freqs1,
                &mut m.cnts,
                &mut m.dectab,
                value,
            );
        }
    }

    if *value > 255 {
        return AVERROR_INVALIDDATA;
    }

    0
}

/// `decode_units3()`.
fn decode_units3(
    s: &mut ScprContext,
    gb: &mut ByteCtx<'_>,
    red: &mut u32,
    green: &mut u32,
    blue: &mut u32,
    cx: &mut i32,
    cx1: &mut i32,
) -> i32 {
    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.pixel_model3[idx], &mut s.rc, gb, code, red);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*red >> 2) as i32;

    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.pixel_model3[4096 + idx], &mut s.rc, gb, code, green);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*green >> 2) as i32;

    let code = s.rc.code & 0xFFF;
    let idx = (*cx + *cx1) as usize;
    let ret = decode_unit3(&mut s.pixel_model3[8192 + idx], &mut s.rc, gb, code, blue);
    if ret < 0 {
        return ret;
    }

    *cx1 = (*cx << 6) & 0xFC0;
    *cx = (*blue >> 2) as i32;

    0
}

fn init_rangecoder3(rc: &mut RangeCoder, gb: &mut ByteCtx<'_>) {
    rc.code = gb.get_le32();
    rc.code1 = 0;
}

macro_rules! model3_decode {
    ($ty:ty) => {
        impl $ty {
            fn decode(
                &mut self,
                rc: &mut RangeCoder,
                gb: &mut ByteCtx<'_>,
                max: u32,
                value: &mut u32,
            ) -> i32 {
                let (fa, fb) = self.freqs.split_at_mut(1);
                decode_value3(
                    rc,
                    gb,
                    max,
                    &mut self.cntsum,
                    &mut fa[0],
                    &mut fb[0],
                    &mut self.cnts,
                    &mut self.dectab,
                    value,
                )
            }
        }
    };
}

model3_decode!(FillModel3);
model3_decode!(OpModel3);
model3_decode!(RunModel3);
model3_decode!(SxyModel3);
model3_decode!(MVModel3);

/// `decompress_i3()`.
pub fn decompress_i3(s: &mut ScprContext, gb: &mut ByteCtx<'_>) -> i32 {
    let width = s.width;
    let height = s.height;
    let linesize = s.linesize;
    let backstep = linesize as u32 - width as u32;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let mut k = 0i32;
    let mut y = 0i32;
    let mut x = 0i32;
    let mut clr = 0u32;
    let mut lx = 0u32;
    let mut ly = 0u32;

    gb.skip(1);
    init_rangecoder3(&mut s.rc, gb);
    reinit_tables3(s);

    while k < width + 1 {
        let mut r = 0;
        let mut g = 0;
        let mut b = 0;
        let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
        if ret < 0 {
            return ret;
        }
        let mut run = 0u32;
        let ret = s.run_model3[0].decode(&mut s.rc, gb, 255, &mut run);
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        clr = (b << 16) + (g << 8) + r;
        k += run as i32;
        while run > 0 {
            run -= 1;
            if y >= height {
                return AVERROR_INVALIDDATA;
            }
            let idx = y as usize * linesize as usize + x as usize;
            if idx >= s.cur.len() {
                return AVERROR_INVALIDDATA;
            }
            s.cur[idx] = clr;
            lx = x as u32;
            ly = y as u32;
            x += 1;
            if x >= width {
                x = 0;
                y += 1;
            }
        }
    }
    let off = -linesize - 1;
    let mut ptype = 0u32;

    while x < width && y < height {
        let ret = s.op_model3[ptype as usize].decode(&mut s.rc, gb, 5, &mut ptype);
        if ret < 0 {
            return ret;
        }
        if ptype == 0 {
            let mut r = 0;
            let mut g = 0;
            let mut b = 0;
            let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
            if ret < 0 {
                return ret;
            }
            clr = (b << 16) + (g << 8) + r;
        }
        if ptype > 5 {
            return AVERROR_INVALIDDATA;
        }
        let mut run = 0u32;
        let ret = s.run_model3[ptype as usize].decode(&mut s.rc, gb, 255, &mut run);
        if ret < 0 {
            return ret;
        }
        if run == 0 {
            return AVERROR_INVALIDDATA;
        }

        let ret = crate::scpr::decode_run_i(
            width,
            height,
            s.bits_per_coded_sample,
            ptype,
            run as i32,
            &mut x,
            &mut y,
            clr,
            &mut s.cur,
            linesize,
            &mut lx,
            &mut ly,
            backstep,
            off,
            &mut cx,
            &mut cx1,
        );
        if ret < 0 {
            return ret;
        }
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The initial tables partition the 12-bit code space exactly: widths
    /// sum to 4096, `freqs[1]` is their prefix sum and every decision-table
    /// slot points at the symbol owning that 128-code bucket.
    #[test]
    fn renew_table3_builds_partition() {
        let mut m = RunModel3::default();
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        assert_eq!(m.freqs[0].iter().map(|&f| u32::from(f)).sum::<u32>(), 4096);
        let mut acc = 0u32;
        for i in 0..256 {
            assert_eq!(u32::from(m.freqs[1][i]), acc);
            acc += u32::from(m.freqs[0][i]);
        }
        for (bucket, &sym) in m.dectab.iter().enumerate() {
            let lo = (bucket as u32) << 7;
            let sym = sym as usize;
            assert!(u32::from(m.freqs[1][sym]) <= lo);
            assert!(lo < u32::from(m.freqs[1][sym]) + u32::from(m.freqs[0][sym]));
        }
    }

    /// A type-7 pixel model keeps `cntsum`, the cumulative table and the
    /// bucket table mutually consistent.
    #[test]
    fn pixel_model_type7_partition() {
        let mut m = PixelModel3::default();
        // First occurrence appends the symbol; the second promotes to type 7.
        assert_eq!(decode_static3(&mut m, 42), 0);
        assert_eq!(decode_static3(&mut m, 42), 0);
        assert_eq!(m.type_, 7);
        assert_eq!(
            m.cnts.iter().map(|&c| u32::from(c)).sum::<u32>(),
            m.cntsum
        );
        let mut acc = 0u32;
        for i in 0..256 {
            assert_eq!(u32::from(m.freqs1[i]), acc);
            acc += u32::from(m.freqs[i]);
        }
        for (bucket, &sym) in m.dectab.iter().enumerate() {
            let lo = (bucket as u32) << 7;
            let sym = sym as usize;
            assert!(u32::from(m.freqs1[sym]) <= lo);
            assert!(lo < u32::from(m.freqs1[sym]) + u32::from(m.freqs[sym]));
        }
    }

    /// Uniform-model symbol search resolves the code to the right bucket.
    #[test]
    fn decode_value3_uniform_search() {
        let mut m = RunModel3::default();
        renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
        let mut rc = RangeCoder::default();
        let mut gb = ByteCtx::new(&[0u8; 16]);
        for (probe, want) in [(0u32, 0u32), (0x7FF, 127), (0x800, 128), (0xFFF, 255)] {
            rc.code = probe;
            let mut v = 0;
            let mut m = RunModel3::default();
            renew_table3(256, &mut m.cntsum, &mut m.freqs, &mut m.cnts, &mut m.dectab);
            assert_eq!(
                m.decode(&mut rc, &mut gb, 255, &mut v),
                0,
                "probe {probe:#x}"
            );
            assert_eq!(v, want, "probe {probe:#x}");
        }
    }
}

/// `decompress_p3()`.
pub fn decompress_p3(s: &mut ScprContext, gb: &mut ByteCtx<'_>) -> i32 {
    let width = s.width;
    let height = s.height;
    let linesize = s.linesize;
    let backstep = linesize - width;
    let mut cx = 0i32;
    let mut cx1 = 0i32;
    let mut mvx = 0i32;
    let mut mvy = 0i32;

    if gb.get_byte() == 0 {
        return 1;
    }
    init_rangecoder3(&mut s.rc, gb);

    let mut min = 0u32;
    let mut max = 0u32;
    let mut temp = 0u32;
    let mut ret = s.range_model3.decode(&mut s.rc, gb, 255, &mut min);
    ret |= s.range_model3.decode(&mut s.rc, gb, 255, &mut temp);
    if ret < 0 {
        return ret;
    }

    min += temp << 8;
    ret = s.range_model3.decode(&mut s.rc, gb, 255, &mut max);
    ret |= s.range_model3.decode(&mut s.rc, gb, 255, &mut temp);
    if ret < 0 {
        return ret;
    }

    max += temp << 8;
    if min > max || min >= s.nbcount {
        return AVERROR_INVALIDDATA;
    }

    s.blocks.iter_mut().for_each(|b| *b = 0);

    while min <= max {
        let mut fill = 0u32;
        let mut count = 0u32;

        let mut ret = s.fill_model3.decode(&mut s.rc, gb, 4, &mut fill);
        ret |= s.count_model3.decode(&mut s.rc, gb, 255, &mut count);
        if ret < 0 {
            return ret;
        }
        if count == 0 {
            return AVERROR_INVALIDDATA;
        }

        while min < s.nbcount && count > 0 {
            s.blocks[min as usize] = fill;
            min += 1;
            count -= 1;
        }
    }

    s.cur.copy_from_slice(&s.last);

    for y in 0..s.nby as i32 {
        for x in 0..s.nbx as i32 {
            let mut sy1 = 0i32;
            let mut sy2 = 16i32;
            let mut sx1 = 0i32;
            let mut sx2 = 16i32;

            if s.blocks[y as usize * s.nbx as usize + x as usize] == 0 {
                continue;
            }

            if ((s.blocks[y as usize * s.nbx as usize + x as usize].wrapping_add(1)) & 1) > 0 {
                let (mut vx1, mut vy1, mut vx2, mut vy2) = (0u32, 0u32, 0u32, 0u32);
                let mut ret = s.sxy_model3[0].decode(&mut s.rc, gb, 15, &mut vx1);
                ret |= s.sxy_model3[1].decode(&mut s.rc, gb, 15, &mut vy1);
                ret |= s.sxy_model3[2].decode(&mut s.rc, gb, 15, &mut vx2);
                ret |= s.sxy_model3[3].decode(&mut s.rc, gb, 15, &mut vy2);
                if ret < 0 {
                    return ret;
                }
                sx1 = vx1 as i32;
                sy1 = vy1 as i32;
                sx2 = vx2 as i32;
                sy2 = vy2 as i32;

                sx2 += 1;
                sy2 += 1;
            }
            if ((s.blocks[y as usize * s.nbx as usize + x as usize].wrapping_add(3)) & 2) > 0 {
                let by = y * 16;
                let bx = x * 16;

                let a = s.rc.code & 0xFFF;
                let mut c = 1;
                if a < 0x800 {
                    c = 0;
                }
                let b = if c == 0 { 0 } else { 2048 };

                let mut code = a.wrapping_add((s.rc.code >> 1) & 0xFFFFF800).wrapping_sub(b);
                while code < 0x800000 && gb.bytes_left() > 0 {
                    code = u32::from(gb.get_byteu()) | (code << 8);
                }
                s.rc.code = code;

                sync_code3(gb, &mut s.rc);

                if c == 0 {
                    let mut ux = 0u32;
                    let mut uy = 0u32;
                    let mut ret = s.mv_model3[0].decode(&mut s.rc, gb, 511, &mut ux);
                    ret |= s.mv_model3[1].decode(&mut s.rc, gb, 511, &mut uy);
                    if ret < 0 {
                        return ret;
                    }
                    mvx = ux as i32 - 256;
                    mvy = uy as i32 - 256;
                }

                if by + mvy + sy1 < 0
                    || bx + mvx + sx1 < 0
                    || by + mvy + sy1 >= height
                    || bx + mvx + sx1 >= width
                {
                    return AVERROR_INVALIDDATA;
                }

                let mut i = 0i32;
                while i < sy2 - sy1 && (by + sy1 + i) < height && (by + mvy + sy1 + i) < height {
                    let mut j = 0i32;
                    while j < sx2 - sx1 && (bx + sx1 + j) < width && (bx + mvx + sx1 + j) < width
                    {
                        let di = (by + i + sy1) as usize * linesize as usize + (bx + sx1 + j) as usize;
                        let si = (by + mvy + sy1 + i) as usize * linesize as usize
                            + (bx + sx1 + mvx + j) as usize;
                        let v = s.last.get(si).copied().unwrap_or(0);
                        if di >= s.cur.len() {
                            return AVERROR_INVALIDDATA;
                        }
                        s.cur[di] = v;
                        j += 1;
                    }
                    i += 1;
                }
            } else {
                let mut bx = (x * 16 + sx1) as u32;
                let mut by = (y * 16 + sy1) as u32;
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut clr = 0u32;
                let mut ptype = 0u32;

                if bx as i32 >= width {
                    return AVERROR_INVALIDDATA;
                }

                while (by as i32) < y * 16 + sy2 && (by as i32) < height {
                    let ret = s.op_model3[ptype as usize].decode(&mut s.rc, gb, 5, &mut ptype);
                    if ret < 0 {
                        return ret;
                    }
                    if ptype == 0 {
                        let ret = decode_units3(s, gb, &mut r, &mut g, &mut b, &mut cx, &mut cx1);
                        if ret < 0 {
                            return ret;
                        }
                        clr = (b << 16) + (g << 8) + r;
                    }
                    if ptype > 5 {
                        return AVERROR_INVALIDDATA;
                    }
                    let mut run = 0u32;
                    let ret = s.run_model3[ptype as usize].decode(&mut s.rc, gb, 255, &mut run);
                    if ret < 0 {
                        return ret;
                    }
                    if run == 0 {
                        return AVERROR_INVALIDDATA;
                    }

                    let bits = s.bits_per_coded_sample;
                    let ret = crate::scpr::decode_run_p(
                        width,
                        height,
                        bits,
                        ptype,
                        run as i32,
                        x,
                        y,
                        clr,
                        &mut s.cur,
                        &s.last,
                        linesize,
                        linesize,
                        &mut bx,
                        &mut by,
                        backstep as u32,
                        sx1,
                        sx2,
                        &mut cx,
                        &mut cx1,
                    );
                    if ret < 0 {
                        return ret;
                    }
                }
            }
        }
    }

    0
}
