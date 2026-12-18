//! LPC utility code - port of libavcodec/lpc.c (+ lpc_functions.h).
//!
//! The file is compiled twice upstream (double and float); the double variant
//! (LPC_USE_DOUBLE) is the one used by every audio encoder in this crate, so
//! that is what is ported here. The Cholesky path needs the least-squares
//! model from libavutil/lls.c; that model is included below as private code.

pub const MIN_LPC_ORDER: usize = 1;
pub const MAX_LPC_ORDER: usize = 32;
const MAX_VARS: usize = 32;
const MAX_VARS_ALIGN: usize = (MAX_VARS + 1 + 3) & !3;

pub const ORDER_METHOD_EST: i32 = 0;
pub const ORDER_METHOD_2LEVEL: i32 = 1;
pub const ORDER_METHOD_4LEVEL: i32 = 2;
pub const ORDER_METHOD_8LEVEL: i32 = 3;
pub const ORDER_METHOD_SEARCH: i32 = 4;
pub const ORDER_METHOD_LOG: i32 = 5;

/// `enum FFLPCType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfLpcType {
    Default = -1,
    None = 0,
    Fixed = 1,
    Levinson = 2,
    Cholesky = 3,
}

impl FfLpcType {
    fn from_i32(v: i32) -> Self {
        match v {
            0 => FfLpcType::None,
            1 => FfLpcType::Fixed,
            2 => FfLpcType::Levinson,
            3 => FfLpcType::Cholesky,
            _ => FfLpcType::Default,
        }
    }
}

/// `LLSModel` (libavutil/lls.h) without the function pointers.
#[derive(Clone)]
struct LlsModel {
    covariance: [[f64; MAX_VARS_ALIGN]; MAX_VARS_ALIGN],
    coeff: [[f64; MAX_VARS]; MAX_VARS],
    variance: [f64; MAX_VARS],
    indep_count: usize,
}

impl Default for LlsModel {
    fn default() -> Self {
        Self {
            covariance: [[0.0; MAX_VARS_ALIGN]; MAX_VARS_ALIGN],
            coeff: [[0.0; MAX_VARS]; MAX_VARS],
            variance: [0.0; MAX_VARS],
            indep_count: 0,
        }
    }
}

impl LlsModel {
    /// `update_lls`.
    fn update_lls(&mut self, var: &[f64]) {
        for i in 0..=self.indep_count {
            for j in i..=self.indep_count {
                self.covariance[i][j] += var[i] * var[j];
            }
        }
    }

    /// `evaluate_lls` = `ff_scalarproduct_double_c(coeff[order], param, order+1)`.
    fn evaluate_lls(&self, param: &[f64], order: usize) -> f64 {
        let mut p: f64 = 0.0;
        for i in 0..=order {
            p += self.coeff[order][i] * param[i];
        }
        p
    }

    /// `avpriv_init_lls`.
    fn init(indep_count: usize) -> Self {
        Self {
            indep_count,
            ..Self::default()
        }
    }

    /// `avpriv_solve_lls`.
    fn solve(&mut self, threshold: f64, min_order: usize) {
        const W: usize = MAX_VARS_ALIGN;
        let count = self.indep_count;
        // The C code views the same covariance storage through offset
        // pointers (factor = &cov[1][0], covar = &cov[1][1]); the views alias,
        // so a single flat array with offset indexing is used here.
        let mut flat = [0.0f64; MAX_VARS_ALIGN * MAX_VARS_ALIGN];
        for (i, row) in self.covariance.iter().enumerate() {
            flat[i * W..(i + 1) * W].copy_from_slice(row);
        }
        let covar_y = self.covariance[0];
        let bf = W; // &covariance[1][0]
        let bc = W + 1; // &covariance[1][1]

        for i in 0..count {
            for j in i..count {
                let mut sum = flat[bc + i * W + j];
                for k in 0..i {
                    sum -= flat[bf + i * W + k] * flat[bf + j * W + k];
                }
                if i == j {
                    if sum < threshold {
                        sum = 1.0;
                    }
                    flat[bf + i * W + i] = sqrt(sum);
                } else {
                    flat[bf + j * W + i] = sum / flat[bf + i * W + i];
                }
            }
        }

        for i in 0..count {
            let mut sum = covar_y[i + 1];
            for k in 0..i {
                sum -= flat[bf + i * W + k] * self.coeff[0][k];
            }
            self.coeff[0][i] = sum / flat[bf + i * W + i];
        }

        for j in (min_order..count).rev() {
            for i in (0..=j).rev() {
                let mut sum = self.coeff[0][i];
                for k in i + 1..=j {
                    sum -= flat[bf + k * W + i] * self.coeff[j][k];
                }
                self.coeff[j][i] = sum / flat[bf + i * W + i];
            }
            self.variance[j] = covar_y[0];
            for i in 0..=j {
                let mut sum = self.coeff[j][i] * flat[bc + i * W + i] - 2.0 * covar_y[i + 1];
                for k in 0..i {
                    sum += 2.0 * self.coeff[j][k] * flat[bc + k * W + i];
                }
                self.variance[j] += self.coeff[j][i] * sum;
            }
        }
    }
}

fn sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// `LPCContext` (lpc.h) with the window buffer owned by the context.
#[derive(Clone)]
pub struct LpcContext {
    pub blocksize: usize,
    pub max_order: usize,
    pub lpc_type: FfLpcType,
    windowed_buffer: Vec<f64>,
    windowed_offset: usize,
    lls_models: [LlsModel; 2],
}

impl Default for LpcContext {
    fn default() -> Self {
        Self {
            blocksize: 0,
            max_order: 0,
            lpc_type: FfLpcType::Default,
            windowed_buffer: Vec::new(),
            windowed_offset: 0,
            lls_models: [LlsModel::default(), LlsModel::default()],
        }
    }
}

impl LpcContext {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `compute_ref_coefs` (Schur recursion).
fn compute_ref_coefs(
    autoc: &[f64],
    max_order: usize,
    ref_coefs: &mut [f64],
    mut error: Option<&mut [f64]>,
) {
    let mut gen0 = [0.0f64; MAX_LPC_ORDER];
    let mut gen1 = [0.0f64; MAX_LPC_ORDER];

    for i in 0..max_order {
        gen0[i] = autoc[i + 1];
        gen1[i] = autoc[i + 1];
    }

    let mut err = autoc[0];
    ref_coefs[0] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
    err += gen1[0] * ref_coefs[0];
    if let Some(e) = error.as_deref_mut() {
        e[0] = err;
    }
    for i in 1..max_order {
        for j in 0..max_order - i {
            gen1[j] = gen1[j + 1] + ref_coefs[i - 1] * gen0[j];
            gen0[j] = gen1[j + 1] * ref_coefs[i - 1] + gen0[j];
        }
        ref_coefs[i] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
        err += gen1[0] * ref_coefs[i];
        if let Some(e) = error.as_deref_mut() {
            e[i] = err;
        }
    }
}

/// `lpc_apply_welch_window_c`.
fn lpc_apply_welch_window(data: &[i32], len: usize, w_data: &mut [f64]) {
    if len == 1 {
        w_data[0] = 0.0;
        return;
    }

    let n2 = len >> 1;
    let c = 2.0 / (len as f64 - 1.0);

    if len & 1 != 0 {
        for i in 0..n2 {
            let mut w = c - i as f64 - 1.0;
            w = 1.0 - (w * w);
            w_data[i] = f64::from(data[i]) * w;
            w_data[len - 1 - i] = f64::from(data[len - 1 - i]) * w;
        }
        w_data[n2] = 0.0;
        return;
    }

    // w_data += n2; data += n2;
    for i in 0..n2 {
        let mut w = c - n2 as f64 + i as f64;
        w = 1.0 - (w * w);
        w_data[n2 - i - 1] = f64::from(data[n2 - i - 1]) * w;
        w_data[n2 + i] = f64::from(data[n2 + i]) * w;
    }
}

/// `lpc_compute_autocorr_c`. `data` is the windowed-sample view; indices before
/// it are the zeroed padding of the upstream buffer, hence 0.0.
fn lpc_compute_autocorr(data: &[f64], len: usize, lag: usize, autoc: &mut [f64]) {
    let at = |i: isize| -> f64 { if i < 0 { 0.0 } else { data[i as usize] } };

    let mut j = 0usize;
    while j < lag {
        let mut sum0 = 1.0f64;
        let mut sum1 = 1.0f64;
        for i in j..len {
            sum0 += at(i as isize) * at(i as isize - j as isize);
            sum1 += at(i as isize) * at(i as isize - j as isize - 1);
        }
        autoc[j] = sum0;
        autoc[j + 1] = sum1;
        j += 2;
    }

    if j == lag {
        let mut sum = 1.0f64;
        for i in (j - 1)..len {
            sum += at(i as isize) * at(i as isize - j as isize);
        }
        autoc[j] = sum;
    }
}

/// `compute_lpc_coefs` (lpc_functions.h) for the double, normalized case.
/// Returns -1 when `fail` triggers (never for the Levinson audio path).
#[allow(clippy::too_many_arguments)]
fn compute_lpc_coefs(
    autoc: &[f64],
    mut i: usize,
    max_order: usize,
    lpc: &mut [[f64; MAX_LPC_ORDER]; MAX_LPC_ORDER],
    _lpc_stride: usize,
    fail: bool,
    normalize: bool,
    err_ptr: Option<&mut f64>,
) -> i32 {
    let mut err = 0.0f64;
    let mut autoc_off = 0usize;

    debug_assert!(normalize || !fail);

    if normalize {
        if i == 0 {
            err = autoc[autoc_off];
            autoc_off += 1;
        } else if let Some(e) = err_ptr.as_deref() {
            err = *e;
        }
    }

    if fail && (autoc[max_order - 1] == 0.0 || err <= 0.0) {
        return -1;
    }

    while i < max_order {
        let mut r = -autoc[autoc_off + i];

        if normalize {
            for j in 0..i {
                r -= lpc[i - 1][j] * autoc[autoc_off + i - j - 1];
            }
            if err != 0.0 {
                r /= err;
            }
            err *= 1.0 - (r * r);
        }

        lpc[i][i] = r;

        for j in 0..(i + 1) >> 1 {
            let f = lpc[i - 1][j];
            let b = lpc[i - 1][i - 1 - j];
            lpc[i][j] = f + r * b;
            lpc[i][i - 1 - j] = b + r * f;
        }

        if fail && err < 0.0 {
            return -1;
        }

        i += 1;
    }

    if let Some(e) = err_ptr {
        *e = err;
    }

    0
}

/// `quantize_lpc_coefs`.
#[allow(clippy::too_many_arguments)]
fn quantize_lpc_coefs(
    lpc_in: &mut [f64],
    order: usize,
    precision: i32,
    lpc_out: &mut [i32],
    shift: &mut i32,
    min_shift: i32,
    max_shift: i32,
    zero_shift: i32,
) {
    let qmax: i32 = (1 << (precision - 1)) - 1;

    let mut cmax = 0.0f64;
    for v in lpc_in.iter().take(order) {
        cmax = cmax.max(v.abs());
    }

    if cmax * f64::from(1 << max_shift) < 1.0 {
        *shift = zero_shift;
        lpc_out[..order].fill(0);
        return;
    }

    let mut sh = max_shift;
    while cmax * f64::from(1 << sh) > f64::from(qmax) && sh > min_shift {
        sh -= 1;
    }

    if sh == 0 && cmax > f64::from(qmax) {
        let scale = f64::from(qmax) / cmax;
        for v in lpc_in.iter_mut().take(order) {
            *v *= scale;
        }
    }

    let mut error = 0.0f64;
    for i in 0..order {
        error -= lpc_in[i] * f64::from(1 << sh);
        // av_clip(lrintf(error), -qmax, qmax): lrintf takes the float value.
        let rounded = (error as f32).round_ties_even() as i64;
        let clipped = rounded.clamp(-i64::from(qmax), i64::from(qmax)) as i32;
        lpc_out[i] = clipped;
        error -= f64::from(clipped);
    }
    *shift = sh;
}

/// `estimate_best_order`.
fn estimate_best_order(ref_coefs: &[f64], min_order: usize, max_order: usize) -> usize {
    let mut est = min_order;
    for i in (min_order - 1..max_order).rev() {
        if ref_coefs[i] > 0.10 {
            est = i + 1;
            break;
        }
    }
    est
}

/// `ff_lpc_calc_ref_coefs`.
pub fn ff_lpc_calc_ref_coefs(
    s: &mut LpcContext,
    samples: &[i32],
    order: usize,
    ref_coefs: &mut [f64],
) -> i32 {
    let blocksize = s.blocksize;
    let mut autoc = [0.0f64; MAX_LPC_ORDER + 1];

    let off = s.windowed_offset;
    lpc_apply_welch_window(
        &samples[..blocksize.min(samples.len())],
        blocksize,
        &mut s.windowed_buffer[off..],
    );
    let windowed = s.windowed_buffer[off..].to_vec();
    lpc_compute_autocorr(&windowed, blocksize, order, &mut autoc);
    compute_ref_coefs(&autoc, order, ref_coefs, None);

    order as i32
}

/// `ff_lpc_calc_ref_coefs_f`; returns NaN when the average error is zero.
pub fn ff_lpc_calc_ref_coefs_f(
    s: &mut LpcContext,
    samples: &[f32],
    len: usize,
    order: usize,
    ref_coefs: &mut [f64],
    apply_window: bool,
) -> f64 {
    let mut autoc = [0.0f64; MAX_LPC_ORDER + 1];
    let mut error = [0.0f64; MAX_LPC_ORDER + 1];
    let a = 0.5f64;
    let b = 1.0 - a;

    let off = s.windowed_offset;
    for i in 0..=len / 2 {
        let weight = if apply_window {
            a - b * (2.0 * std::f64::consts::PI * i as f64 / (len as f64 - 1.0)).cos()
        } else {
            1.0
        };
        s.windowed_buffer[off + i] = weight * f64::from(samples[i]);
        s.windowed_buffer[off + len - 1 - i] = weight * f64::from(samples[len - 1 - i]);
    }

    let windowed = s.windowed_buffer[off..].to_vec();
    lpc_compute_autocorr(&windowed, len, order, &mut autoc);
    let signal = autoc[0];
    compute_ref_coefs(&autoc, order, ref_coefs, Some(&mut error));
    let mut avg_err = 0.0f64;
    for e in error.iter().take(order) {
        avg_err = (avg_err + e) / 2.0;
    }
    if avg_err != 0.0 {
        signal / avg_err
    } else {
        f64::NAN
    }
}

/// `ff_lpc_calc_coefs`.
#[allow(clippy::too_many_arguments)]
pub fn ff_lpc_calc_coefs(
    s: &mut LpcContext,
    samples: &[i32],
    blocksize: usize,
    min_order: usize,
    max_order: usize,
    precision: i32,
    coefs: &mut [[i32; MAX_LPC_ORDER]],
    shift: &mut [i32],
    lpc_type: FfLpcType,
    mut lpc_passes: i32,
    omethod: i32,
    min_shift: i32,
    max_shift: i32,
    zero_shift: i32,
) -> i32 {
    let mut autoc = [0.0f64; MAX_LPC_ORDER + 1];
    let mut ref_coefs = [0.0f64; MAX_LPC_ORDER];
    let mut lpc = [[0.0f64; MAX_LPC_ORDER]; MAX_LPC_ORDER];
    let mut pass = 0usize;

    assert!(max_order >= MIN_LPC_ORDER && max_order <= MAX_LPC_ORDER);
    assert!(lpc_type == FfLpcType::Cholesky || lpc_type == FfLpcType::Levinson);

    // reinit LPC context if parameters have changed
    if blocksize != s.blocksize || max_order != s.max_order || lpc_type != s.lpc_type {
        s.windowed_buffer.clear();
        s.blocksize = 0;
        s.max_order = 0;
        let _ = ff_lpc_init(s, blocksize, max_order, lpc_type);
    }

    if lpc_passes <= 0 {
        lpc_passes = 2;
    }

    if lpc_type == FfLpcType::Levinson || (lpc_type == FfLpcType::Cholesky && lpc_passes > 1) {
        let off = s.windowed_offset;
        lpc_apply_welch_window(
            &samples[..blocksize.min(samples.len())],
            blocksize,
            &mut s.windowed_buffer[off..],
        );
        let windowed = s.windowed_buffer[off..].to_vec();
        lpc_compute_autocorr(&windowed, blocksize, max_order, &mut autoc);

        compute_lpc_coefs(
            &autoc,
            0,
            max_order,
            &mut lpc,
            MAX_LPC_ORDER,
            false,
            true,
            None,
        );

        for i in 0..max_order {
            ref_coefs[i] = lpc[i][i].abs();
        }

        pass += 1;
    }

    if lpc_type == FfLpcType::Cholesky {
        let mut var = [0.0f64; MAX_VARS_ALIGN];
        let mut weight = 0.0f64;

        if lpc_passes > 1 {
            for j in 0..max_order {
                s.lls_models[0].coeff[max_order - 1][j] = -lpc[max_order - 1][j];
            }
        }

        while pass < lpc_passes as usize {
            let cur = pass & 1;
            s.lls_models[cur] = LlsModel::init(max_order);

            weight = 0.0;
            for i in max_order..blocksize {
                for j in 0..=max_order {
                    var[j] = f64::from(samples[i - j]);
                }

                if pass != 0 {
                    // evaluate_lls is a plain function pointer: its `m`
                    // argument is the *previous* model, not the one it is
                    // stored in.
                    let prev = (pass - 1) & 1;
                    let mut eval = s.lls_models[prev].evaluate_lls(&var[1..], max_order - 1);
                    eval = f64::from(512 >> pass) + (eval - var[0]).abs();
                    let inv = 1.0 / eval;
                    let rinv = sqrt(inv);
                    for v in var.iter_mut().take(max_order + 1) {
                        *v *= rinv;
                    }
                    weight += inv;
                } else {
                    weight += 1.0;
                }

                s.lls_models[cur].update_lls(&var);
            }
            s.lls_models[cur].solve(0.001, 0);
            pass += 1;
        }

        let last = (pass - 1) & 1;
        for i in 0..max_order {
            for j in 0..max_order {
                lpc[i][j] = -s.lls_models[last].coeff[i][j];
            }
            ref_coefs[i] = sqrt(s.lls_models[last].variance[i] / weight)
                * (blocksize - max_order) as f64
                / 4000.0;
        }
        for i in (1..max_order).rev() {
            ref_coefs[i] = ref_coefs[i - 1] - ref_coefs[i];
        }
    }

    let mut opt_order = max_order;

    if omethod == ORDER_METHOD_EST {
        opt_order = estimate_best_order(&ref_coefs, min_order, max_order);
        let i = opt_order - 1;
        quantize_lpc_coefs(
            &mut lpc[i][..],
            i + 1,
            precision,
            &mut coefs[i][..],
            &mut shift[i],
            min_shift,
            max_shift,
            zero_shift,
        );
    } else {
        for i in min_order - 1..max_order {
            quantize_lpc_coefs(
                &mut lpc[i][..],
                i + 1,
                precision,
                &mut coefs[i][..],
                &mut shift[i],
                min_shift,
                max_shift,
                zero_shift,
            );
        }
    }

    opt_order as i32
}

/// `ff_lpc_init`.
pub fn ff_lpc_init(
    s: &mut LpcContext,
    blocksize: usize,
    max_order: usize,
    lpc_type: FfLpcType,
) -> i32 {
    s.blocksize = blocksize;
    s.max_order = max_order;
    s.lpc_type = lpc_type;
    s.windowed_offset = (max_order + 3) & !3;
    s.windowed_buffer = vec![0.0; blocksize + 2 + s.windowed_offset];
    0
}

/// `ff_lpc_end`.
pub fn ff_lpc_end(s: &mut LpcContext) {
    s.windowed_buffer = Vec::new();
}

// Keep the enum constructible from raw integers at FFI-ish boundaries.
impl From<i32> for FfLpcType {
    fn from(v: i32) -> Self {
        Self::from_i32(v)
    }
}
