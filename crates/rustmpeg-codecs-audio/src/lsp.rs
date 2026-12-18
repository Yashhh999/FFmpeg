//! LSP routines for ACELP-based codecs - port of libavcodec/lsp.c.
//!
//! All functions are pure (no allocation, no state). Fixed-point values keep
//! the upstream (I.F) conventions: (0.15) for LSP/LSF, (3.12) for LP
//! coefficients and (3.22) inside the polynomial evaluation.

pub const MAX_LP_HALF_ORDER: usize = 10;
pub const MAX_LP_ORDER: usize = 2 * MAX_LP_HALF_ORDER;

/// `MULL` from mathops.h.
#[inline]
fn mull(a: i32, b: i32, shift: u32) -> i64 {
    (i64::from(a) * i64::from(b)) >> shift
}

/// `ff_acelp_reorder_lsf`: sort and enforce a minimum distance.
pub fn ff_acelp_reorder_lsf(
    lsfq: &mut [i16],
    lsfq_min_distance: i32,
    mut lsfq_min: i32,
    lsfq_max: i32,
    lp_order: usize,
) {
    for i in 0..lp_order.saturating_sub(1) {
        let mut j = i as isize;
        while j >= 0 && lsfq[j as usize] > lsfq[j as usize + 1] {
            lsfq.swap(j as usize, j as usize + 1);
            j -= 1;
        }
    }

    for i in 0..lp_order {
        lsfq[i] = if (lsfq[i] as i32) > lsfq_min {
            lsfq[i]
        } else {
            lsfq_min as i16
        };
        lsfq_min = lsfq[i] as i32 + lsfq_min_distance;
    }
    lsfq[lp_order - 1] = if (lsfq[lp_order - 1] as i32) < lsfq_max {
        lsfq[lp_order - 1]
    } else {
        lsfq_max as i16
    };
}

/// `ff_set_min_dist_lsf`.
pub fn ff_set_min_dist_lsf(lsf: &mut [f32], min_spacing: f64, size: usize) {
    let mut prev = 0.0f32;
    for v in lsf.iter_mut().take(size) {
        let cur = f64::from(*v);
        let next = f64::from(prev) + min_spacing;
        let m = if cur > next { cur } else { next };
        *v = m as f32;
        prev = *v;
    }
}

/// `tab_cos`: (1 << 15) * cos(i * PI / 64).
const TAB_COS: [i16; 65] = [
    32767, 32738, 32617, 32421, 32145, 31793, 31364, 30860, 30280, 29629, 28905, 28113, 27252,
    26326, 25336, 24285, 23176, 22011, 20793, 19525, 18210, 16851, 15451, 14014, 12543, 11043,
    9515, 7965, 6395, 4810, 3214, 1609, 1, -1607, -3211, -4808, -6393, -7962, -9513, -11040,
    -12541, -14012, -15449, -16848, -18207, -19523, -20791, -22009, -23174, -24283, -25334, -26324,
    -27250, -28111, -28904, -29627, -30279, -30858, -31363, -31792, -32144, -32419, -32616, -32736,
    -32768,
];

/// `ff_cos`; `arg` must be <= 0x3fff.
fn ff_cos(arg: u16) -> i16 {
    let offset = arg & 0xFF;
    let ind = (arg >> 8) as usize;
    debug_assert!(arg <= 0x3FFF);
    (i32::from(TAB_COS[ind])
        + ((i32::from(offset) * (TAB_COS[ind + 1] as i32 - TAB_COS[ind] as i32)) >> 8)) as i16
}

/// `ff_acelp_lsf2lsp`.
///
/// Upstream allows `lsp` and `lsf` to alias; safe Rust cannot express that, so
/// callers pass distinct buffers (each iteration only reads `lsf[i]` before
/// writing `lsp[i]`, so a caller-side copy gives identical results).
pub fn ff_acelp_lsf2lsp(lsp: &mut [i16], lsf: &[i16], lp_order: usize) {
    for i in 0..lp_order {
        lsp[i] = ff_cos(((lsf[i] as i32 * 20861) >> 15) as u16);
    }
}

/// `ff_acelp_lsf2lspd`.
pub fn ff_acelp_lsf2lspd(lsp: &mut [f64], lsf: &[f32], lp_order: usize) {
    for i in 0..lp_order {
        lsp[i] = (2.0 * std::f64::consts::PI * f64::from(lsf[i])).cos();
    }
}

/// `lsp2poly` (fixed point, (3.22) output).
fn lsp2poly(f: &mut [i32], lsp: &[i16], lp_half_order: usize) {
    f[0] = 0x400000;
    f[1] = -i32::from(lsp[0]) * 256;

    for i in 2..=lp_half_order {
        f[i] = f[i - 2];
        for j in (2..=i).rev() {
            let m = mull(f[j - 1], i32::from(lsp[2 * i - 2]), 14);
            f[j] = (i64::from(f[j]) - (m - i64::from(f[j - 2]))) as i32;
        }
        f[1] -= i32::from(lsp[2 * i - 2]) * 256;
    }
}

/// `lsp2polyf` (floating point variant).
fn lsp2polyf(lsp: &[f64], f: &mut [f64], lp_half_order: usize) {
    f[0] = 1.0;
    f[1] = -2.0 * lsp[0];
    for i in 2..=lp_half_order {
        let val = -2.0 * lsp[2 * i - 2];
        f[i] = val * f[i - 1] + 2.0 * f[i - 2];
        for j in (2..i).rev() {
            f[j] += f[j - 1] * val + f[j - 2];
        }
        f[1] += val;
    }
}

/// `acelp_lsp2lpc` (fixed point). Upstream writes `lp[2*half_order]` (one past
/// the documented `2*half_order` coefficients); the write is guarded here so a
/// caller-provided slice can never be overrun.
fn acelp_lsp2lpc(lp: &mut [i16], lsp: &[i16], lp_half_order: usize) {
    let mut f1 = [0i32; MAX_LP_HALF_ORDER + 1];
    let mut f2 = [0i32; MAX_LP_HALF_ORDER + 1];

    lsp2poly(&mut f1, lsp, lp_half_order);
    lsp2poly(&mut f2, &lsp[1..], lp_half_order);

    lp[0] = 4096;
    for i in 1..lp_half_order + 1 {
        let mut ff1 = f1[i] + f1[i - 1];
        let ff2 = f2[i] - f2[i - 1];

        ff1 += 1 << 10;
        lp[i] = ((ff1 + ff2) >> 11) as i16;
        let idx = (lp_half_order << 1) + 1 - i;
        if idx < lp.len() {
            lp[idx] = ((ff1 - ff2) >> 11) as i16;
        }
    }
}

/// `ff_amrwb_lsp2lpc`.
pub fn ff_amrwb_lsp2lpc(lsp: &[f64], lp: &mut [f32], lp_order: usize) {
    let lp_half_order = lp_order >> 1;
    let mut pa = [0.0f64; MAX_LP_HALF_ORDER + 1];
    // qa[0] is the C `qa[-1]` (buf[0]); qa[i+1] is C `qa[i]`.
    let mut qa = [0.0f64; MAX_LP_HALF_ORDER + 2];

    lsp2polyf(lsp, &mut pa, lp_half_order);
    lsp2polyf(&lsp[1..], &mut qa[1..], lp_half_order - 1);

    let mut i = 1;
    let mut j = lp_order - 1;
    while i < lp_half_order {
        let paf = pa[i] * (1.0 + lsp[lp_order - 1]);
        let qaf = (qa[i + 1] - qa[i - 1]) * (1.0 - lsp[lp_order - 1]);
        lp[i - 1] = ((paf + qaf) * 0.5) as f32;
        lp[j - 1] = ((paf - qaf) * 0.5) as f32;
        i += 1;
        j -= 1;
    }

    lp[lp_half_order - 1] = ((1.0 + lsp[lp_order - 1]) * pa[lp_half_order] * 0.5) as f32;

    lp[lp_order - 1] = lsp[lp_order - 1] as f32;
}

/// `ff_acelp_lp_decode`.
pub fn ff_acelp_lp_decode(
    lp_1st: &mut [i16],
    lp_2nd: &mut [i16],
    lsp_2nd: &[i16],
    lsp_prev: &[i16],
    lp_order: usize,
) {
    let mut lsp_1st = [0i16; MAX_LP_ORDER];
    for i in 0..lp_order {
        lsp_1st[i] = (lsp_2nd[i] + lsp_prev[i]) >> 1;
    }
    acelp_lsp2lpc(lp_1st, &lsp_1st, lp_order >> 1);
    acelp_lsp2lpc(lp_2nd, lsp_2nd, lp_order >> 1);
}

/// `ff_acelp_lspd2lpc`.
pub fn ff_acelp_lspd2lpc(lsp: &[f64], lpc: &mut [f32], lp_half_order: usize) {
    let mut pa = [0.0f64; MAX_LP_HALF_ORDER + 1];
    let mut qa = [0.0f64; MAX_LP_HALF_ORDER + 1];

    debug_assert!(lp_half_order <= MAX_LP_HALF_ORDER);

    lsp2polyf(lsp, &mut pa, lp_half_order);
    lsp2polyf(&lsp[1..], &mut qa, lp_half_order);

    let mut half = lp_half_order;
    while half > 0 {
        half -= 1;
        let paf = pa[half + 1] + pa[half];
        let qaf = qa[half + 1] - qa[half];

        lpc[half] = (0.5 * (paf + qaf)) as f32;
        let idx = (lp_half_order << 1) - 1 - half;
        lpc[idx] = (0.5 * (paf - qaf)) as f32;
    }
}

/// `ff_sort_nearly_sorted_floats`.
pub fn ff_sort_nearly_sorted_floats(vals: &mut [f32], len: usize) {
    for i in 0..len.saturating_sub(1) {
        let mut j = i as isize;
        while j >= 0 && vals[j as usize] > vals[j as usize + 1] {
            vals.swap(j as usize, j as usize + 1);
            j -= 1;
        }
    }
}
