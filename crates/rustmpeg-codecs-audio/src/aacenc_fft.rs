//! AAC encoder MDCT sub-FFT - bit-exact emulation of the AVX2 split-radix
//! FFT used by FFmpeg's `AV_TX_FLOAT_MDCT` forward path on x86-64.
//!
//! The reference build selects `ff_tx_fft_sr_ns_float_avx2` for the in-place,
//! pre-shuffled sub-transform (`libavutil/x86/tx_float.asm`).  That routine is
//! hand-written assembly using 256-bit vectors, but every operation is a
//! lane-wise IEEE single-precision op, a shuffle, or a fused multiply-add, so
//! it can be reproduced exactly with a `[f32; 8]` vector type.  This module is
//! a literal macro-level transcription of the assembly paths used by the AAC
//! encoder: the 512-point (long window) and 64-point (short window) transforms.
//!
//! AVX2 in FFmpeg's x86 macro system implies the FMA3 cpuflag
//! (`cpuflags_avx2 = ... | cpuflags_fma3`), hence `mul_add` below: the fused
//! operations are part of the reference arithmetic, not an optimisation.

use std::sync::OnceLock;

type V = [f32; 8];

const M_SQRT1_2: f32 = 0.707106781186547524401;
const COS16_1: f32 = 0.92387950420379638671875;
const COS16_3: f32 = 0.3826834261417388916015625;

const NEG: u32 = 0x8000_0000;
const POS: u32 = 0;

const MASK_PMMPPMMP: [u32; 8] = [POS, NEG, NEG, POS, POS, NEG, NEG, POS];
const MASK_MMMMPPPM: [u32; 8] = [NEG, NEG, NEG, NEG, POS, POS, POS, NEG];
const MASK_PPMPMMPM: [u32; 8] = [POS, POS, NEG, POS, NEG, NEG, POS, NEG];
const MASK_MPMPPMPM: [u32; 8] = [NEG, POS, NEG, POS, POS, NEG, POS, NEG];
const MASK_MPPMMPMP: [u32; 8] = [NEG, POS, POS, NEG, NEG, POS, NEG, POS];
const MASK_PMPMPMPM: [u32; 8] = [POS, NEG, POS, NEG, POS, NEG, POS, NEG];

const D8_MULT_ODD: V = [
    M_SQRT1_2,
    -M_SQRT1_2,
    -M_SQRT1_2,
    M_SQRT1_2,
    M_SQRT1_2,
    -M_SQRT1_2,
    -M_SQRT1_2,
    M_SQRT1_2,
];

const S8_MULT_ODD: V = [
    1.0,
    1.0,
    -1.0,
    1.0,
    -M_SQRT1_2,
    -M_SQRT1_2,
    M_SQRT1_2,
    M_SQRT1_2,
];

const S8_PERM_EVEN: [u32; 8] = [1, 3, 0, 2, 1, 3, 2, 0];
const S8_PERM_ODD1: [u32; 8] = [3, 3, 1, 1, 1, 1, 3, 3];
const S8_PERM_ODD2: [u32; 8] = [1, 2, 0, 3, 1, 0, 0, 1];

const S16_MULT_EVEN: V = [
    1.0,
    1.0,
    M_SQRT1_2,
    M_SQRT1_2,
    1.0,
    -1.0,
    M_SQRT1_2,
    -M_SQRT1_2,
];
const S16_MULT_ODD1: V = [
    COS16_1,
    COS16_1,
    COS16_3,
    COS16_3,
    COS16_1,
    -COS16_1,
    COS16_3,
    -COS16_3,
];
const S16_MULT_ODD2: V = [
    COS16_3,
    -COS16_3,
    COS16_1,
    -COS16_1,
    -COS16_3,
    -COS16_3,
    -COS16_1,
    -COS16_1,
];
const S16_PERM: [u32; 8] = [0, 1, 2, 3, 1, 0, 3, 2];

/// `shufps` immediate from four element selectors (dst0, dst1 from a; dst2,
/// dst3 from b), exactly like nasm's `qXXXX` notation.
const fn q(a: u32, b: u32, c: u32, d: u32) -> u32 {
    d | (c << 2) | (b << 4) | (a << 6)
}

#[inline]
fn vadd(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a[i] + b[i];
    }
    r
}

#[inline]
fn vsub(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a[i] - b[i];
    }
    r
}

#[inline]
fn vmul(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a[i] * b[i];
    }
    r
}

#[inline]
fn vfmadd(a: V, b: V, c: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = a[i].mul_add(b[i], c[i]);
    }
    r
}

#[inline]
fn vxor(a: V, m: [u32; 8]) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = f32::from_bits(a[i].to_bits() ^ m[i]);
    }
    r
}

#[inline]
fn shufps(a: V, b: V, imm: u32) -> V {
    let mut r = [0.0f32; 8];
    for lane in 0..2 {
        let o = lane * 4;
        r[o] = a[o + ((imm >> 0) & 3) as usize];
        r[o + 1] = a[o + ((imm >> 2) & 3) as usize];
        r[o + 2] = b[o + ((imm >> 4) & 3) as usize];
        r[o + 3] = b[o + ((imm >> 6) & 3) as usize];
    }
    r
}

#[inline]
fn movsldup(a: V) -> V {
    [a[0], a[0], a[2], a[2], a[4], a[4], a[6], a[6]]
}

#[inline]
fn movshdup(a: V) -> V {
    [a[1], a[1], a[3], a[3], a[5], a[5], a[7], a[7]]
}

#[inline]
fn addsubps(a: V, b: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = if i & 1 == 0 { a[i] - b[i] } else { a[i] + b[i] };
    }
    r
}

#[inline]
fn unpcklpd(a: V, b: V) -> V {
    [a[0], a[1], b[0], b[1], a[4], a[5], b[4], b[5]]
}

#[inline]
fn unpckhpd(a: V, b: V) -> V {
    [a[2], a[3], b[2], b[3], a[6], a[7], b[6], b[7]]
}

#[inline]
fn vperm2f128(a: V, b: V, imm: u32) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..2u32 {
        if (imm >> (3 + 4 * i)) & 1 != 0 {
            continue;
        }
        let sel = (imm >> (4 * i)) & 3;
        let (s, o): (&V, usize) = match sel {
            0 => (&a, 0),
            1 => (&a, 4),
            2 => (&b, 0),
            _ => (&b, 4),
        };
        for j in 0..4 {
            r[i as usize * 4 + j] = s[o + j];
        }
    }
    r
}

#[inline]
fn vpermilps_idx(a: V, idx: [u32; 8]) -> V {
    let mut r = [0.0f32; 8];
    for lane in 0..2 {
        let o = lane * 4;
        for j in 0..4 {
            r[o + j] = a[o + (idx[o + j] & 3) as usize];
        }
    }
    r
}

#[inline]
fn fmaddsub(a: V, b: V, c: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = if i & 1 == 0 {
            a[i].mul_add(b[i], -c[i])
        } else {
            a[i].mul_add(b[i], c[i])
        };
    }
    r
}

#[inline]
fn fmsubadd(a: V, b: V, c: V) -> V {
    let mut r = [0.0f32; 8];
    for i in 0..8 {
        r[i] = if i & 1 == 0 {
            a[i].mul_add(b[i], c[i])
        } else {
            a[i].mul_add(b[i], -c[i])
        };
    }
    r
}

#[inline]
fn load_v(buf: &[f32], v: usize) -> V {
    assert!(v * 8 + 8 <= buf.len(), "load_v {v} of {}", buf.len() / 8);
    let mut r = [0.0f32; 8];
    r.copy_from_slice(&buf[v * 8..v * 8 + 8]);
    r
}

#[inline]
fn store_v(buf: &mut [f32], v: usize, x: V) {
    buf[v * 8..v * 8 + 8].copy_from_slice(&x);
}

#[inline]
fn load_vf(buf: &[f32], f: usize) -> V {
    let mut r = [0.0f32; 8];
    r.copy_from_slice(&buf[f..f + 8]);
    r
}

#[inline]
fn addoff(x: usize, off: isize) -> usize {
    (x as isize + off) as usize
}

/// Store the low 128 bits (4 floats) at byte offset `off` inside vector slot
/// `v`.
fn store_lo(out: &mut [f32], v: usize, off: usize, x: V) {
    let f = v * 8 + off / 4;
    out[f..f + 4].copy_from_slice(&x[0..4]);
}

/// Store the high 128 bits of `x` at byte offset `off` inside vector slot `v`.
fn store_hi(out: &mut [f32], v: usize, off: usize, x: V) {
    let f = v * 8 + off / 4;
    out[f..f + 4].copy_from_slice(&x[4..8]);
}

fn sr_tab_init(len: usize) -> Vec<f32> {
    let freq = 2.0 * std::f64::consts::PI / len as f64;
    let mut tab = vec![0f32; len / 4 + 1];
    for (i, t) in tab.iter_mut().take(len / 4).enumerate() {
        *t = (i as f64 * freq).cos() as f32;
    }
    tab
}

fn tab(len: usize) -> &'static [f32] {
    static T8: OnceLock<Vec<f32>> = OnceLock::new();
    static T16: OnceLock<Vec<f32>> = OnceLock::new();
    static T32: OnceLock<Vec<f32>> = OnceLock::new();
    static T64: OnceLock<Vec<f32>> = OnceLock::new();
    static T128: OnceLock<Vec<f32>> = OnceLock::new();
    static T256: OnceLock<Vec<f32>> = OnceLock::new();
    static T512: OnceLock<Vec<f32>> = OnceLock::new();
    let (cell, l) = match len {
        8 => (&T8, 8usize),
        16 => (&T16, 16),
        32 => (&T32, 32),
        64 => (&T64, 64),
        128 => (&T128, 128),
        256 => (&T256, 256),
        512 => (&T512, 512),
        _ => panic!("unsupported FFT table size"),
    };
    cell.get_or_init(|| sr_tab_init(l)).as_slice()
}

// ---------------------------------------------------------------------------
// AVX2 macros (transcribed from libavutil/x86/tx_float.asm)
// ---------------------------------------------------------------------------

macro_rules! fft4 {
    ($e:expr, $o:expr, $t:expr) => {
        $t = vsub($e, $o);
        $e = vadd($e, $o);
        $o = shufps($e, $t, q(1, 0, 1, 0));
        $e = shufps($e, $t, q(2, 3, 3, 2));
        $t = vsub($o, $e);
        $o = vadd($o, $e);
        $e = shufps($o, $t, q(1, 0, 1, 0));
        $o = shufps($o, $t, q(2, 3, 3, 2));
        $o = shufps($o, $o, q(1, 3, 2, 0));
    };
}

macro_rules! fft8 {
    ($a:expr, $b:expr, $c:expr, $d:expr, $t1:expr, $t2:expr) => {
        $t1 = vadd($a, $c);
        $t2 = vadd($b, $d);
        $a = vsub($a, $c);
        $b = vsub($b, $d);
        $d = shufps($a, $a, q(2, 3, 2, 3));
        $c = shufps($t1, $t2, q(3, 0, 3, 2));
        $a = shufps($a, $a, q(1, 0, 1, 0));
        $t1 = shufps($t1, $t2, q(1, 2, 1, 0));
        $d = vxor($d, MASK_PMMPPMMP);
        $t2 = vadd($t1, $c);
        $b = vmul($b, D8_MULT_ODD);
        $t1 = vsub($t1, $c);
        $c = vadd($a, $d);
        $a = unpcklpd($t2, $t1);
        $d = shufps($b, $b, q(2, 3, 0, 1));
        $t2 = shufps($t2, $t1, q(2, 3, 3, 2));
        $b = addsubps($b, $d);
        $t1 = shufps($b, $b, q(0, 1, 2, 3));
        $t1 = addsubps($t1, $b);
        $b = vsub($a, $t2);
        $d = vsub($c, $t1);
        $a = vadd($a, $t2);
        $c = vadd($c, $t1);
    };
}

macro_rules! fft8_avx {
    ($a:expr, $b:expr, $t1:expr, $t2:expr) => {
        $t1 = vsub($a, $b);
        $a = vadd($a, $b);
        $b = vpermilps_idx($t1, S8_PERM_ODD1);
        $t2 = shufps($a, $a, q(3, 3, 2, 2));
        $t1 = movsldup($t1);
        $a = shufps($a, $a, q(1, 1, 0, 0));
        $t1 = addsubps($t1, $b);
        $a = addsubps($a, $t2);
        $t1 = vmul($t1, S8_MULT_ODD);
        $a = vpermilps_idx($a, S8_PERM_EVEN);
        $b = shufps($t1, $t1, q(2, 3, 3, 2));
        $t2 = vxor($a, MASK_MMMMPPPM);
        $t1 = vpermilps_idx($t1, S8_PERM_ODD2);
        $a = vperm2f128($a, $t2, 0x03);
        $b = addsubps($b, $t1);
        $a = vsub($a, $t2);
        $b = vperm2f128($b, $b, 0x11);
        $t1 = vperm2f128($t1, $t1, 0x00);
        $b = vxor($b, MASK_PPMPMMPM);
        $b = vadd($t1, $b);
    };
}

macro_rules! fft16 {
    ($e0:expr, $e1:expr, $o0:expr, $o1:expr, $t1:expr, $t2:expr, $t3:expr, $t4:expr) => {
        // Literal 1:1 mapping of FFT16 in libavutil/x86/tx_float.asm:
        // %5 is $t1, %6 is $t2.
        fft4!($o0, $o1, $t1);
        fft8_avx!($e0, $e1, $t3, $t4);
        $t2 = shufps($o1, $o1, q(2, 3, 0, 1));
        $t1 = shufps([0.0f32; 8], $o0, q(2, 3, 0, 1));
        $o1 = vmul($o1, S16_MULT_ODD1);
        $t1 = vxor($t1, MASK_MPPMMPMP);
        $t2 = vfmadd($t2, S16_MULT_ODD2, $o1);
        $t1 = vadd($o0, $t1);
        $t1 = vmul($t1, S16_MULT_EVEN);
        $o1 = vxor($t2, MASK_MPMPPMPM);
        $o0 = vxor($t1, MASK_MPMPPMPM);
        $o1 = vperm2f128($o1, $o1, 0x01);
        $o0 = vperm2f128($o0, $o0, 0x01);
        $t2 = vadd($t2, $o1);
        $t1 = vadd($t1, $o0);
        $t2 = vpermilps_idx($t2, S16_PERM);
        $t1 = vpermilps_idx($t1, S16_PERM);
        $o1 = vsub($e1, $t2);
        $o0 = vadd($e1, $t2);
        $e1 = vsub($e0, $t1);
        $e0 = vadd($e0, $t1);
    };
}

/// `SPLIT_RADIX_COMBINE` with `%1 = flag`.
macro_rules! split_radix_combine {
    ($flag:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr,
     $r6:expr, $r7:expr, $twr:expr, $twi:expr, $t0:expr, $t1:expr, $t2:expr,
     $t3:expr, $t4:expr, $t5:expr) => {{
        let flag: bool = $flag != 0;
        if flag {
            $t2 = vperm2f128($r4, $r5, 0x20);
            $t4 = vperm2f128($r7, $r6, 0x20);
            $t3 = vperm2f128($r4, $r5, 0x31);
            $t5 = vperm2f128($r7, $r6, 0x31);
        }
        $t0 = shufps($twr, $twr, q(2, 2, 0, 0));
        $t1 = shufps($twi, $twi, q(1, 1, 3, 3));
        $twr = movshdup($twr);
        $twi = shufps($twi, $twi, q(0, 0, 2, 2));
        if flag {
            $r4 = shufps($t2, $t2, q(2, 3, 0, 1));
            $r6 = shufps($t4, $t4, q(2, 3, 0, 1));
            $r5 = shufps($t3, $t3, q(2, 3, 0, 1));
            $r7 = shufps($t5, $t5, q(2, 3, 0, 1));
            $t2 = vmul($t2, $t1);
            $t4 = vmul($t4, $twi);
            $t3 = vmul($t3, $t1);
            $t5 = vmul($t5, $twi);
        } else {
            $t2 = vmul($r4, $t1);
            $t4 = vmul($r6, $twi);
            $t3 = vmul($r5, $t1);
            $t5 = vmul($r7, $twi);
            $r4 = shufps($r4, $r4, q(2, 3, 0, 1));
            $r6 = shufps($r6, $r6, q(2, 3, 0, 1));
            $r5 = shufps($r5, $r5, q(2, 3, 0, 1));
            $r7 = shufps($r7, $r7, q(2, 3, 0, 1));
        }
        $r4 = fmaddsub($r4, $t0, $t2);
        $r6 = fmaddsub($r6, $twr, $t4);
        $r5 = fmsubadd($r5, $t0, $t3);
        $r7 = fmsubadd($r7, $twr, $t5);
        $t0 = vadd($r4, $r5);
        $t2 = vadd($r6, $r7);
        $t1 = vsub($r4, $r5);
        $t3 = vsub($r6, $r7);
        $t0 = shufps($t0, $t0, q(2, 3, 0, 1));
        $t2 = shufps($t2, $t2, q(2, 3, 0, 1));
        $t1 = vxor($t1, MASK_PMPMPMPM);
        $t3 = vxor($t3, MASK_PMPMPMPM);
        $r4 = vsub($r0, $t0);
        $r6 = vsub($r2, $t2);
        $r5 = vsub($r1, $t1);
        $r7 = vsub($r3, $t3);
        $r0 = vadd($r0, $t0);
        $r2 = vadd($r2, $t2);
        $r1 = vadd($r1, $t1);
        $r3 = vadd($r3, $t3);
    }};
}

/// `SPLIT_RADIX_COMBINE_LITE`.
macro_rules! split_radix_combine_lite {
    ($flag:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr, $twr:expr, $twi:expr,
     $t0:expr, $t1:expr) => {{
        let flag: bool = $flag != 0;
        if flag {
            $t0 = shufps($twr, $twr, q(2, 2, 0, 0));
            $t1 = shufps($twi, $twi, q(1, 1, 3, 3));
        } else {
            $t0 = shufps($twr, $twr, q(3, 3, 1, 1));
            $t1 = shufps($twi, $twi, q(0, 0, 2, 2));
        }
        $t1 = vmul($t1, $r2);
        $r2 = shufps($r2, $r2, q(2, 3, 0, 1));
        $r2 = fmaddsub($r2, $t0, $t1);
        if flag {
            $t1 = shufps($twi, $twi, q(1, 1, 3, 3));
        } else {
            $t1 = shufps($twi, $twi, q(0, 0, 2, 2));
        }
        $t1 = vmul($t1, $r3);
        $r3 = shufps($r3, $r3, q(2, 3, 0, 1));
        $r3 = fmsubadd($r3, $t0, $t1);
        $t0 = vadd($r2, $r3);
        $t1 = vsub($r2, $r3);
        $t0 = shufps($t0, $t0, q(2, 3, 0, 1));
        $t1 = vxor($t1, MASK_PMPMPMPM);
        $r2 = vsub($r0, $t0);
        $r3 = vsub($r1, $t1);
        $r0 = vadd($r0, $t0);
        $r1 = vadd($r1, $t1);
    }};
}

/// `SPLIT_RADIX_COMBINE_HALF`.
macro_rules! split_radix_combine_half {
    ($flag:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr, $twr:expr, $twi:expr,
     $t0:expr, $t1:expr, $t2:expr) => {{
        let flag: bool = $flag != 0;
        if flag {
            $t0 = shufps($twr, $twr, q(2, 2, 0, 0));
            $t1 = shufps($twi, $twi, q(1, 1, 3, 3));
        } else {
            $t0 = shufps($twr, $twr, q(3, 3, 1, 1));
            $t1 = shufps($twi, $twi, q(0, 0, 2, 2));
        }
        $t2 = vmul($r2, $t1);
        $t1 = vmul($t1, $r3);
        $r2 = shufps($r2, $r2, q(2, 3, 0, 1));
        $r3 = shufps($r3, $r3, q(2, 3, 0, 1));
        $r2 = fmaddsub($r2, $t0, $t2);
        $r3 = fmsubadd($r3, $t0, $t1);
        $t0 = vadd($r2, $r3);
        $t1 = vsub($r2, $r3);
        $t0 = shufps($t0, $t0, q(2, 3, 0, 1));
        $t1 = vxor($t1, MASK_PMPMPMPM);
        $r2 = vsub($r0, $t0);
        $r3 = vsub($r1, $t1);
        $r0 = vadd($r0, $t0);
        $r1 = vadd($r1, $t1);
    }};
}

/// One `SPLIT_RADIX_LOAD_COMBINE_4` iteration.  Offsets are in vector units
/// (V = 8 floats).
macro_rules! load_combine_4 {
    ($out:expr, $base:expr, $m:expr, $len2:expr, $len4:expr, $len6:expr, $i:expr, $k:expr,
     $off_c:expr, $off_r:expr, $off_i:expr, $tab:expr, $itab_f:expr) => {{
        $m[8] = load_vf($tab, addoff($k * 8, $off_r));
        $m[9] = vperm2f128($m[9], load_vf($tab, addoff($itab_f - $k * 8, $off_i)), 0x23);
        $m[0] = load_v($out, addoff($base + $i + 0,  $off_c as isize));
        $m[2] = load_v($out, addoff($base + $i + 2 + 0,  $off_c as isize));
        $m[1] = load_v($out, addoff($base + $len2 + $i + 0,  $off_c as isize));
        $m[3] = load_v($out, addoff($base + $len2 + $i + 2 + 0,  $off_c as isize));
        $m[4] = load_v($out, addoff($base + $len4 + $i + 0,  $off_c as isize));
        $m[6] = load_v($out, addoff($base + $len4 + $i + 2 + 0,  $off_c as isize));
        $m[5] = load_v($out, addoff($base + $len6 + $i + 0,  $off_c as isize));
        $m[7] = load_v($out, addoff($base + $len6 + $i + 2 + 0,  $off_c as isize));
        split_radix_combine!(
            0, $m[0], $m[1], $m[2], $m[3], $m[4], $m[5], $m[6], $m[7], $m[8], $m[9],
            $m[10], $m[11], $m[12], $m[13], $m[14], $m[15]
        );
        store_v($out, addoff($base + $i + 0,  $off_c as isize), $m[0]);
        store_v($out, addoff($base + $i + 2 + 0,  $off_c as isize), $m[2]);
        store_v($out, addoff($base + $len2 + $i + 0,  $off_c as isize), $m[1]);
        store_v($out, addoff($base + $len2 + $i + 2 + 0,  $off_c as isize), $m[3]);
        store_v($out, addoff($base + $len4 + $i + 0,  $off_c as isize), $m[4]);
        store_v($out, addoff($base + $len4 + $i + 2 + 0,  $off_c as isize), $m[6]);
        store_v($out, addoff($base + $len6 + $i + 0,  $off_c as isize), $m[5]);
        store_v($out, addoff($base + $len6 + $i + 2 + 0,  $off_c as isize), $m[7]);
    }};
}

macro_rules! load_combine_full {
    ($out:expr, $base:expr, $m:expr, $len:expr, $off_c:expr, $off_r:expr, $off_i:expr) => {{
        let len2 = $len / 16;
        let len4 = 2 * len2;
        let len6 = 3 * len2;
        let tab = tab($len);
        let itab_f = $len / 4 - 7;
        load_combine_4!($out, $base, $m, len2, len4, len6, 0usize, 0usize, $off_c, $off_r, $off_i, tab, itab_f);
        load_combine_4!($out, $base, $m, len2, len4, len6, 1usize, 1usize, $off_c, $off_r, $off_i, tab, itab_f);
        load_combine_4!($out, $base, $m, len2, len4, len6, 4usize, 2usize, $off_c, $off_r, $off_i, tab, itab_f);
        load_combine_4!($out, $base, $m, len2, len4, len6, 5usize, 3usize, $off_c, $off_r, $off_i, tab, itab_f);
    }};
}

fn main_fft(out: &mut [f32], len: usize) {
    let mut m: [V; 16] = [[0.0; 8]; 16];
    pt32(out, 0, len, len, &mut m);
}

fn pt32(out: &mut [f32], base: usize, len: usize, tgt: usize, m: &mut [V; 16]) {
    {
        m[4] = load_v(out, base + 4);
        m[5] = load_v(out, base + 5);
        m[6] = load_v(out, base + 6);
        m[7] = load_v(out, base + 7);
        fft8!(m[4], m[5], m[6], m[7], m[8], m[9]);
        m[0] = load_v(out, base + 0);
        m[1] = load_v(out, base + 1);
        m[2] = load_v(out, base + 2);
        m[3] = load_v(out, base + 3);
        m[8] = load_vf(tab(32), 0);
        m[9] = vperm2f128(m[9], load_vf(tab(32), 1), 0x23);
        fft16!(m[0], m[1], m[2], m[3], m[10], m[11], m[12], m[13]);
        split_radix_combine!(
            1, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9],
            m[10], m[11], m[12], m[13], m[14], m[15]
        );
        store_v(out, base + 1, m[1]);
        store_v(out, base + 3, m[3]);
        store_v(out, base + 5, m[5]);
        store_v(out, base + 7, m[7]);
    }
    if len == 32 {
        store_v(out, base + 0, m[0]);
        store_v(out, base + 2, m[2]);
        store_v(out, base + 4, m[4]);
        store_v(out, base + 6, m[6]);
        return;
    }

    // .64pt
    let sw = m[4];
    m[4] = m[1];
    m[1] = sw;
    let sw = m[6];
    m[6] = m[3];
    m[3] = sw;
    let in1 = base + 8;
    {
        m[4] = load_v(out, in1 + 0);
        m[5] = load_v(out, in1 + 1);
        m[6] = load_v(out, in1 + 2);
        m[7] = load_v(out, in1 + 3);
        fft16!(m[4], m[5], m[6], m[7], m[12], m[13], m[10], m[11]);
        m[8] = load_v(out, in1 + 4);
        m[9] = load_v(out, in1 + 5);
        m[10] = load_v(out, in1 + 6);
        m[11] = load_v(out, in1 + 7);
        fft16!(m[8], m[9], m[10], m[11], m[14], m[15], m[12], m[13]);
        m[12] = load_vf(tab(64), 0);
        m[13] = vperm2f128(m[13], load_vf(tab(64), 9), 0x23);
    }
    if tgt == 64 {
        pt64_deint(out, base, m);
        return;
    }
    // SPLIT_RADIX_COMBINE_64
    split_radix_combine_lite!(1, m[0], m[1], m[4], m[8], m[12], m[13], m[14], m[15]);
    store_v(out, base + 0, m[0]);
    store_v(out, base + 4, m[1]);
    store_v(out, base + 8, m[4]);
    store_v(out, base + 12, m[8]);
    split_radix_combine_half!(0, m[2], m[3], m[6], m[10], m[12], m[13], m[14], m[15], m[0]);
    store_v(out, base + 2, m[2]);
    store_v(out, base + 6, m[3]);
    store_v(out, base + 10, m[6]);
    store_v(out, base + 14, m[10]);
    m[12] = load_vf(tab(64), 8);
    m[13] = vperm2f128(m[13], load_vf(tab(64), 1), 0x23);
    m[0] = load_v(out, base + 1);
    m[1] = load_v(out, base + 3);
    m[2] = load_v(out, base + 5);
    m[3] = load_v(out, base + 7);
    split_radix_combine!(
        0, m[0], m[2], m[1], m[3], m[5], m[9], m[7], m[11], m[12], m[13],
        m[14], m[15], m[10], m[6], m[8], m[4]
    );
    store_v(out, base + 1, m[0]);
    store_v(out, base + 3, m[1]);
    store_v(out, base + 5, m[2]);
    store_v(out, base + 7, m[3]);
    store_v(out, base + 9, m[5]);
    store_v(out, base + 11, m[7]);
    store_v(out, base + 13, m[9]);
    store_v(out, base + 15, m[11]);
    if len == 64 {
        return;
    }

    // .128pt
    pt32(out, base + 16, 32, tgt, m);
    pt32(out, base + 24, 32, tgt, m);
    if tgt == 128 {
        deinterleave(out, base, 128, m);
        return;
    }
    load_combine_full!(out, base, m, 128, 0usize, 0isize, 0isize);
    if len == 128 {
        return;
    }

    // .256pt
    pt32(out, base + 32, 64, tgt, m);
    pt32(out, base + 48, 64, tgt, m);
    if tgt == 256 {
        deinterleave(out, base, 256, m);
        return;
    }
    load_combine_full!(out, base, m, 256, 0usize, 0isize, 0isize);
    load_combine_full!(out, base, m, 256, 8usize, 32isize, -32isize);
    if len == 256 {
        return;
    }

    // .512pt
    pt32(out, base + 64, 128, tgt, m);
    pt32(out, base + 96, 128, tgt, m);
    if tgt == 512 {
        deinterleave(out, base, 512, m);
        return;
    }
}

/// `.64pt_deint` (top-level 64-point short-window transform).
fn pt64_deint(out: &mut [f32], base: usize, m: &mut [V; 16]) {
    split_radix_combine_lite!(1, m[0], m[1], m[4], m[8], m[12], m[13], m[14], m[15]);
    split_radix_combine_half!(0, m[2], m[3], m[6], m[10], m[12], m[13], m[14], m[15], m[12]);

    let mut tmp1 = unpcklpd(m[0], m[2]);
    let mut tmp2 = unpcklpd(m[1], m[3]);
    let mut tw_o = unpcklpd(m[4], m[6]);
    let mut tw_e = unpcklpd(m[8], m[10]);
    m[0] = unpckhpd(m[0], m[2]);
    m[1] = unpckhpd(m[1], m[3]);
    m[4] = unpckhpd(m[4], m[6]);
    m[8] = unpckhpd(m[8], m[10]);

    store_lo(out, base + 0, 0, tmp1);
    store_lo(out, base + 0, 16, m[0]);
    store_lo(out, base + 4, 0, tmp2);
    store_lo(out, base + 4, 16, m[1]);

    store_lo(out, base + 8, 0, tw_o);
    store_lo(out, base + 8, 16, m[4]);
    store_hi(out, base + 9, 0, tw_o);
    store_hi(out, base + 9, 16, m[4]);

    tmp1 = vperm2f128(tmp1, m[0], 0x31);
    tmp2 = vperm2f128(tmp2, m[1], 0x31);

    store_lo(out, base + 12, 0, tw_e);
    store_lo(out, base + 12, 16, m[8]);
    store_hi(out, base + 13, 0, tw_e);
    store_hi(out, base + 13, 16, m[8]);

    tw_e = load_vf(tab(64), 8);
    tw_o = vperm2f128(tw_o, load_vf(tab(64), 1), 0x23);

    m[0] = load_v(out, base + 1);
    m[1] = load_v(out, base + 3);
    m[2] = load_v(out, base + 5);
    m[3] = load_v(out, base + 7);
    store_v(out, base + 1, tmp1);
    store_v(out, base + 5, tmp2);

    split_radix_combine!(
        0, m[0], m[2], m[1], m[3], m[5], m[9], m[7], m[11], tw_e, tw_o,
        m[14], m[15], m[10], m[6], m[8], m[4]
    );

    tmp1 = unpcklpd(m[0], m[1]);
    tmp2 = unpcklpd(m[2], m[3]);
    tw_e = unpcklpd(m[5], m[7]);
    tw_o = unpcklpd(m[9], m[11]);
    m[0] = unpckhpd(m[0], m[1]);
    m[2] = unpckhpd(m[2], m[3]);
    m[5] = unpckhpd(m[5], m[7]);
    m[9] = unpckhpd(m[9], m[11]);

    store_lo(out, base + 2, 0, tmp1);
    store_lo(out, base + 2, 16, m[0]);
    store_hi(out, base + 3, 0, tmp1);
    store_hi(out, base + 3, 16, m[0]);

    store_lo(out, base + 6, 0, tmp2);
    store_lo(out, base + 6, 16, m[2]);
    store_hi(out, base + 7, 0, tmp2);
    store_hi(out, base + 7, 16, m[2]);

    store_lo(out, base + 10, 0, tw_e);
    store_lo(out, base + 10, 16, m[5]);
    store_hi(out, base + 11, 0, tw_e);
    store_hi(out, base + 11, 16, m[5]);

    store_lo(out, base + 14, 0, tw_o);
    store_lo(out, base + 14, 16, m[9]);
    store_hi(out, base + 15, 0, tw_o);
    store_hi(out, base + 15, 16, m[9]);
}

fn deinterleave(out: &mut [f32], base: usize, len: usize, m: &mut [V; 16]) {
    let mut tgt = len;
    let mut iter = 0usize;
    while tgt > 0 {
        let off = iter * 8;
        let rbase = iter * 32;
        deinterleave_full(out, base, len, off, rbase, m);
        iter += 1;
        tgt -= 128;
    }
}

fn deinterleave_full(
    out: &mut [f32],
    base: usize,
    len: usize,
    off: usize,
    rbase: usize,
    m: &mut [V; 16],
) {
    deinterleave_2(out, base, len, off, rbase, 0, 0, m);
    deinterleave_2(out, base, len, off, rbase, 4, 2, m);
}

fn deinterleave_2(
    out: &mut [f32],
    base: usize,
    len: usize,
    off: usize,
    rbase: usize,
    i0: usize,
    k0: usize,
    m: &mut [V; 16],
) {
    let t = tab(len);
    let len2 = len / 16;
    let len4 = 2 * len2;
    let len6 = 3 * len2;
    let itab_f = len / 4 - 7;

    m[8] = load_vf(t, rbase + (0 + k0) * 8);
    m[9] = vperm2f128(m[9], load_vf(t, addoff(itab_f - (0 + k0) * 8, -(rbase as isize))), 0x23);

    m[0] = load_v(out, base + i0 + 0 + off);
    m[2] = load_v(out, base + i0 + 2 + off);
    m[1] = load_v(out, base + len2 + i0 + 0 + off);
    m[3] = load_v(out, base + len2 + i0 + 2 + off);
    m[4] = load_v(out, base + len4 + i0 + 0 + off);
    m[6] = load_v(out, base + len4 + i0 + 2 + off);
    m[5] = load_v(out, base + len6 + i0 + 0 + off);
    m[7] = load_v(out, base + len6 + i0 + 2 + off);

    split_radix_combine!(
        0, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9],
        m[10], m[11], m[12], m[13], m[14], m[15]
    );

    let mut t10 = unpckhpd(m[0], m[2]);
    let mut t11 = unpckhpd(m[1], m[3]);
    let mut t12 = unpckhpd(m[4], m[6]);
    let mut t13 = unpckhpd(m[5], m[7]);
    m[0] = unpcklpd(m[0], m[2]);
    m[1] = unpcklpd(m[1], m[3]);
    m[4] = unpcklpd(m[4], m[6]);
    m[5] = unpcklpd(m[5], m[7]);

    store_lo(out, base + i0 + 0 + off, 0, m[0]);
    store_lo(out, base + i0 + 0 + off, 16, t10);
    store_lo(out, base + len2 + i0 + 0 + off, 0, m[1]);
    store_lo(out, base + len2 + i0 + 0 + off, 16, t11);
    store_lo(out, base + len4 + i0 + 0 + off, 0, m[4]);
    store_lo(out, base + len4 + i0 + 0 + off, 16, t12);
    store_lo(out, base + len6 + i0 + 0 + off, 0, m[5]);
    store_lo(out, base + len6 + i0 + 0 + off, 16, t13);

    t10 = vperm2f128(t10, m[0], 0x13);
    t11 = vperm2f128(t11, m[1], 0x13);
    t12 = vperm2f128(t12, m[4], 0x13);
    t13 = vperm2f128(t13, m[5], 0x13);

    m[8] = load_vf(t, rbase + (1 + k0) * 8);
    m[9] = vperm2f128(m[9], load_vf(t, addoff(itab_f - (1 + k0) * 8, -(rbase as isize))), 0x23);

    m[0] = load_v(out, base + i0 + 1 + off);
    m[2] = load_v(out, base + i0 + 3 + off);
    m[1] = load_v(out, base + len2 + i0 + 1 + off);
    m[3] = load_v(out, base + len2 + i0 + 3 + off);

    store_v(out, base + i0 + 1 + off, t10);
    store_v(out, base + len2 + i0 + 1 + off, t11);

    m[4] = load_v(out, base + len4 + i0 + 1 + off);
    m[6] = load_v(out, base + len4 + i0 + 3 + off);
    m[5] = load_v(out, base + len6 + i0 + 1 + off);
    m[7] = load_v(out, base + len6 + i0 + 3 + off);

    store_v(out, base + len4 + i0 + 1 + off, t12);
    store_v(out, base + len6 + i0 + 1 + off, t13);

    split_radix_combine!(
        0, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9],
        m[10], m[11], m[12], m[13], m[14], m[15]
    );

    let l8 = unpcklpd(m[0], m[2]);
    let l9 = unpcklpd(m[1], m[3]);
    let l10 = unpcklpd(m[4], m[6]);
    let l11 = unpcklpd(m[5], m[7]);
    m[0] = unpckhpd(m[0], m[2]);
    m[1] = unpckhpd(m[1], m[3]);
    m[4] = unpckhpd(m[4], m[6]);
    m[5] = unpckhpd(m[5], m[7]);

    store_lo(out, base + i0 + 2 + off, 0, l8);
    store_lo(out, base + i0 + 2 + off, 16, m[0]);
    store_hi(out, base + i0 + 3 + off, 0, l8);
    store_hi(out, base + i0 + 3 + off, 16, m[0]);

    store_lo(out, base + len2 + i0 + 2 + off, 0, l9);
    store_lo(out, base + len2 + i0 + 2 + off, 16, m[1]);
    store_hi(out, base + len2 + i0 + 3 + off, 0, l9);
    store_hi(out, base + len2 + i0 + 3 + off, 16, m[1]);

    store_lo(out, base + len4 + i0 + 2 + off, 0, l10);
    store_lo(out, base + len4 + i0 + 2 + off, 16, m[4]);
    store_hi(out, base + len4 + i0 + 3 + off, 0, l10);
    store_hi(out, base + len4 + i0 + 3 + off, 16, m[4]);

    store_lo(out, base + len6 + i0 + 2 + off, 0, l11);
    store_lo(out, base + len6 + i0 + 2 + off, 16, m[5]);
    store_hi(out, base + len6 + i0 + 3 + off, 0, l11);
    store_hi(out, base + len6 + i0 + 3 + off, 16, m[5]);
}

/// Bit-exact AVX2 split-radix FFT (in-place, pre-shuffled), as selected by
/// FFmpeg for the AAC encoder's MDCT sub-transform.
pub fn fft_sr_ns_avx2(out: &mut [f32], len: usize) {
    main_fft(out, len);
}

fn parity_revtab_generator(
    revtab: &mut [i32],
    n: i32,
    inv: i32,
    offset: i32,
    is_dual: i32,
    dual_high: i32,
    len: i32,
    basis: i32,
    dual_stride: i32,
    inv_lookup: bool,
) {
    let len = len >> 1;

    if len <= basis {
        let is_dual = (is_dual != 0 && dual_stride != 0) as i32;
        let dual_high = is_dual & dual_high;
        let stride = if is_dual != 0 { std::cmp::min(dual_stride, len) } else { 0 };

        let mut even_idx = offset + dual_high * (stride - 2 * len);
        let mut odd_idx = even_idx + len
            + if is_dual != 0 && dual_high == 0 { len } else { 0 }
            + dual_high * len;

        for i in 0..len {
            let k1 = (-sr_perm(offset + i * 2, n, inv)) & (n - 1);
            let k2 = (-sr_perm(offset + i * 2 + 1, n, inv)) & (n - 1);
            if inv_lookup {
                revtab[even_idx as usize] = k1;
                even_idx += 1;
                revtab[odd_idx as usize] = k2;
                odd_idx += 1;
            } else {
                revtab[k1 as usize] = even_idx;
                even_idx += 1;
                revtab[k2 as usize] = odd_idx;
                odd_idx += 1;
            }
            if stride != 0 && (i + 1) % stride == 0 {
                even_idx += stride;
                odd_idx += stride;
            }
        }
        return;
    }

    parity_revtab_generator(revtab, n, inv, offset, 0, 0, len, basis, dual_stride, inv_lookup);
    parity_revtab_generator(revtab, n, inv, offset + len, 1, 0, len >> 1, basis, dual_stride, inv_lookup);
    parity_revtab_generator(
        revtab,
        n,
        inv,
        offset + len + (len >> 1),
        1,
        1,
        len >> 1,
        basis,
        dual_stride,
        inv_lookup,
    );
}

fn sr_perm(i: i32, mut len: i32, inv: i32) -> i32 {
    len >>= 1;
    if len <= 1 {
        return i & 1;
    }
    if i & len == 0 {
        sr_perm(i, len, inv) * 2
    } else {
        len >>= 1;
        sr_perm(i, len, inv) * 4 + 1 - 2 * (((i & len) == 0) as i32 ^ inv)
    }
}

/// Map produced by `ff_tx_gen_split_radix_parity_revtab()` in SCATTER mode
/// (the map the AVX2 `fft_sr_ns` codelet installs for the MDCT sub-transform).
#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(x: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for (j, &(xr, xi)) in x.iter().enumerate() {
                    let ph = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                    let (s, c) = ph.sin_cos();
                    re += xr * c - xi * s;
                    im += xr * s + xi * c;
                }
                (re, im)
            })
            .collect()
    }

    #[test]
    fn avx2_matches_dft() {
        for len in [64usize, 512] {
            let map = parity_map(len, 8, 2);
            let x: Vec<(f64, f64)> = (0..len)
                .map(|i| {
                    let a = (i as f64 * 0.713).sin() * 1000.0;
                    let b = (i as f64 * 0.291).cos() * 1000.0;
                    (a, b)
                })
                .collect();
            let mut buf = vec![0f32; 2 * len];
            for i in 0..len {
                buf[2 * map[i] as usize] = x[i].0 as f32;
                buf[2 * map[i] as usize + 1] = x[i].1 as f32;
            }
            fft_sr_ns_avx2(&mut buf, len);
            let want = naive_dft(&x);
            let mut maxerr = 0.0f64;
            let mut worst = 0;
            for k in 0..len {
                let d = ((buf[2 * k] as f64 - want[k].0).powi(2)
                    + (buf[2 * k + 1] as f64 - want[k].1).powi(2))
                .sqrt();
                if d > maxerr {
                    maxerr = d;
                    worst = k;
                }
            }
            println!("len {len}: max dft err {maxerr} at {worst}");
            if len == 64 {
                for k in 0..8 {
                    println!(
                        "  k {k}: got ({}, {}) want ({}, {})",
                        buf[2 * k], buf[2 * k + 1], want[k].0, want[k].1
                    );
                }
            }
            assert!(maxerr < 1e-2 * len as f64, "len {len} err {maxerr}");
        }
    }
}

pub fn parity_map(n: usize, basis: i32, dual_stride: i32) -> Vec<i32> {
    let mut map = vec![0i32; n];
    parity_revtab_generator(
        &mut map,
        n as i32,
        0,
        0,
        0,
        0,
        n as i32,
        basis >> 1,
        dual_stride,
        false,
    );
    map
}



