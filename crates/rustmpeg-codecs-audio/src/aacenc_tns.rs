//! AAC encoder TNS - literal port of `libavcodec/aacenc_tns.c` (release/9.1),
//! plus the Levinson/Schur helpers it uses from `lpc.c` / `lpc_functions.h`.

use crate::aacenc::*;
use crate::aacenc_psy::{ffmax, ffmin};
use crate::aacenc_tables as tab;

const TNS_Q_BITS: i32 = 4;
const TNS_Q_BITS_IS8: i32 = 4;
const TNS_PREDGAIN_GATE: f32 = 1.4;
const TNS_PG_C1_LONG: f32 = 1.4;
const TNS_PG_C1_SHORT: f32 = 3.2;
const TNS_PG_CLAMP: f32 = 6.0;
const TNS_WEIGHT_FLOOR: f32 = 0.01;

/// `LPCContext` (float path): the Welch/Hann windowed sample buffer.
pub struct LpcContext {
    pub blocksize: usize,
    pub max_order: usize,
    pub windowed_samples: Vec<f64>,
}

impl LpcContext {
    #[must_use]
    pub fn new(blocksize: usize, max_order: usize) -> Self {
        Self {
            blocksize,
            max_order,
            windowed_samples: vec![0.0; blocksize],
        }
    }
}

/// `lpc_compute_autocorr_c()`: note the C starts each accumulator at 1.0.
pub fn lpc_compute_autocorr_c(data: &[f64], len: usize, lag: usize, autoc: &mut [f64]) {
    let mut j = 0usize;
    while j < lag {
        let mut sum0 = 1.0f64;
        let mut sum1 = 1.0f64;
        for i in j..len {
            sum0 += data[i] * data[i - j];
            // C reads data[i-j-1], which at i == j reads data[-1] (out of
            // bounds / undefined). The reference SIMD path reads the same
            // neighbour slot; we use 0.0 there, the only well-defined choice.
            let prev = if i > j { data[i - j - 1] } else { 0.0 };
            sum1 += data[i] * prev;
        }
        autoc[j] = sum0;
        autoc[j + 1] = sum1;
        j += 2;
    }
    if j == lag {
        let mut sum = 1.0f64;
        for i in (j - 1)..len {
            // C again reads data[i-j] == data[-1] on the first iteration.
            let prev = if i >= j { data[i - j] } else { 0.0 };
            sum += data[i] * prev;
        }
        autoc[j] = sum;
    }
}

/// `compute_ref_coefs()`: Schur recursion producing reflection coefficients.
pub fn compute_ref_coefs(autoc: &[f64], max_order: usize, r#ref: &mut [f64], error: Option<&mut [f64]>) {
    let mut gen0 = [0f64; MAX_LPC_ORDER];
    let mut gen1 = [0f64; MAX_LPC_ORDER];
    let mut error = error;
    for i in 0..max_order {
        gen0[i] = autoc[i + 1];
        gen1[i] = autoc[i + 1];
    }
    let mut err = autoc[0];
    r#ref[0] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
    err += gen1[0] * r#ref[0];
    if let Some(e) = error.as_deref_mut() {
        e[0] = err;
    }
    for i in 1..max_order {
        for j in 0..max_order - i {
            gen1[j] = gen1[j + 1] + r#ref[i - 1] * gen0[j];
            gen0[j] = gen1[j + 1] * r#ref[i - 1] + gen0[j];
        }
        r#ref[i] = -gen1[0] / if err != 0.0 { err } else { 1.0 };
        err += gen1[0] * r#ref[i];
        if let Some(e) = error.as_deref_mut() {
            e[i] = err;
        }
    }
}

/// `ff_lpc_calc_ref_coefs_f()`.
pub fn lpc_calc_ref_coefs_f(
    s: &mut LpcContext,
    samples: &[f32],
    len: usize,
    order: usize,
    r#ref: &mut [f64; MAX_LPC_ORDER],
    apply_window: bool,
) -> f64 {
    let mut autoc = [0.0f64; MAX_LPC_ORDER + 1];
    let mut error = [0.0f64; MAX_LPC_ORDER + 1];
    let a = 0.5f64;
    let b = 1.0 - a;

    for i in 0..=len / 2 {
        let weight = if apply_window {
            a - b * ((2.0 * std::f64::consts::PI * i as f64) / (len as f64 - 1.0)).cos()
        } else {
            1.0
        };
        s.windowed_samples[i] = weight * samples[i] as f64;
        s.windowed_samples[len - 1 - i] = weight * samples[len - 1 - i] as f64;
    }

    lpc_compute_autocorr_c(&s.windowed_samples[..], len, order, &mut autoc);
    let signal = autoc[0];
    compute_ref_coefs(&autoc, order, r#ref, Some(&mut error));
    let mut avg_err = 0.0f64;
    for i in 0..order {
        avg_err = (avg_err + error[i]) / 2.0;
    }
    if avg_err != 0.0 { signal / avg_err } else { f64::NAN }
}

/// `compute_lpc_coefs()` with `normalize = 0`, `fail = 0`, `stride = 0`
/// (the TNS decoder direct-form synthesis filter).
pub fn compute_lpc_coefs(autoc: &[f32], max_order: usize, lpc: &mut [f32; TNS_MAX_ORDER]) {
    for i in 0..max_order {
        let r = -autoc[i];
        lpc[i] = r;
        for j in 0..(i + 1) >> 1 {
            let f = lpc[j];
            let b = lpc[i - 1 - j];
            lpc[j] = f + r * b;
            lpc[i - 1 - j] = b + r * f;
        }
    }
}

/// `compress_coeffs()`.
fn compress_coeffs(coef: &mut [i32], order: usize, c_bits: bool) -> i32 {
    let low_idx = if c_bits { 4 } else { 2 };
    let shift_val = if c_bits { 8 } else { 4 };
    let high_idx = if c_bits { 11 } else { 5 };
    for i in 0..order {
        if coef[i] >= low_idx && coef[i] <= high_idx {
            return 0;
        }
    }
    for i in 0..order {
        coef[i] -= if coef[i] > high_idx { shift_val } else { 0 };
    }
    1
}

/// `quantize_coefs()`.
fn quantize_coefs(coef: &[f64], idx: &mut [i32], lpc: &mut [f32], order: usize, c_bits: bool) {
    let quant_arr = tab::TNS_TMP2_MAP[c_bits as usize];
    for i in 0..order {
        idx[i] = crate::aacenc_coder::quant_array_idx(
            coef[i] as f32,
            quant_arr,
            if c_bits { 16 } else { 8 },
        ) as i32;
        lpc[i] = quant_arr[idx[i] as usize];
    }
}

impl AacEncoder {
    /// `ff_aac_encode_tns_info()`: write TNS data into the bitstream.
    pub(crate) fn encode_tns_info(&mut self, cpi: usize, ch: usize) {
        if self.cpe[cpi].ch[ch].tns.present == 0 {
            return;
        }
        let is8 = self.cpe[cpi].ch[ch].ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE;
        let c_bits = if is8 { TNS_Q_BITS_IS8 == 4 } else { TNS_Q_BITS == 4 };
        let num_windows = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        for i in 0..num_windows {
            let n_filt = self.cpe[cpi].ch[ch].tns.n_filt[i];
            self.pb.put_bits(2 - is8 as i32, n_filt as u64);
            if n_filt == 0 {
                continue;
            }
            self.pb.put_bits(1, c_bits as u64);
            for filt in 0..n_filt as usize {
                let length = self.cpe[cpi].ch[ch].tns.length[i][filt];
                let order = self.cpe[cpi].ch[ch].tns.order[i][filt];
                let direction = self.cpe[cpi].ch[ch].tns.direction[i][filt];
                self.pb.put_bits(6 - 2 * is8 as i32, length as u64);
                self.pb.put_bits(5 - 2 * is8 as i32, order as u64);
                if order == 0 {
                    continue;
                }
                self.pb.put_bits(1, direction as u64);
                let coef_compress = compress_coeffs(
                    &mut self.cpe[cpi].ch[ch].tns.coef_idx[i][filt],
                    order as usize,
                    c_bits,
                );
                self.pb.put_bits(1, coef_compress as u64);
                let coef_len = c_bits as i32 + 3 - coef_compress;
                for w in 0..order as usize {
                    self.pb.put_bits(
                        coef_len,
                        self.cpe[cpi].ch[ch].tns.coef_idx[i][filt][w] as u64,
                    );
                }
            }
        }
    }

    /// `ff_aac_apply_tns()`: run the TNS AR filter over the coded spectrum.
    pub(crate) fn apply_tns_filt(&mut self, cpi: usize, ch: usize) {
        let mmm = tns_max_nonpns(
            &self.cpe[cpi].ch[ch],
            std::cmp::min(
                self.cpe[cpi].ch[ch].ics.tns_max_bands,
                self.cpe[cpi].ch[ch].ics.max_sfb as i32,
            ),
        );
        let num_windows = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        let num_swb = self.cpe[cpi].ch[ch].ics.num_swb;
        let swb_offset = self.cpe[cpi].ch[ch].ics.swb_offset;
        let mut hist = [0f32; 1024];
        hist.copy_from_slice(&self.cpe[cpi].ch[ch].coeffs);

        for w in 0..num_windows {
            let mut bottom = num_swb;
            let n_filt = self.cpe[cpi].ch[ch].tns.n_filt[w];
            for filt in 0..n_filt as usize {
                let top = bottom;
                bottom = std::cmp::max(0, top - self.cpe[cpi].ch[ch].tns.length[w][filt]);
                let order = self.cpe[cpi].ch[ch].tns.order[w][filt] as usize;
                if order == 0 {
                    continue;
                }
                let mut lpc = [0f32; TNS_MAX_ORDER];
                compute_lpc_coefs(
                    &self.cpe[cpi].ch[ch].tns.coef[w][filt],
                    order,
                    &mut lpc,
                );

                let b0 = std::cmp::min(bottom, mmm);
                let e0 = std::cmp::min(top, mmm);
                let mut start = swb_offset[b0 as usize] as i32;
                let end = swb_offset[e0 as usize] as i32;
                let size = end - start;
                if size <= 0 {
                    continue;
                }
                let inc;
                if self.cpe[cpi].ch[ch].tns.direction[w][filt] != 0 {
                    inc = -1;
                    start = end - 1;
                } else {
                    inc = 1;
                }
                start += w as i32 * 128;
                let coeffs = &mut self.cpe[cpi].ch[ch].coeffs;
                let mut m = 0i32;
                let mut pos = start;
                while m < size {
                    for i in 1..=std::cmp::min(m, order as i32) {
                        coeffs[pos as usize] += lpc[i as usize - 1] * hist[(pos - i * inc) as usize];
                    }
                    m += 1;
                    pos += inc;
                }
                // the C keeps a single hist snapshot for all filters
            }
        }
    }

    /// `ff_aac_search_for_tns()`: LPC-based TNS filter selection.
    pub(crate) fn search_for_tns(&mut self, cpi: usize, ch: usize) {
        let is8 = self.cpe[cpi].ch[ch].ics.window_sequence[0] == EIGHT_SHORT_SEQUENCE;
        let mmm = tns_max_nonpns(
            &self.cpe[cpi].ch[ch],
            std::cmp::min(
                self.cpe[cpi].ch[ch].ics.tns_max_bands,
                self.cpe[cpi].ch[ch].ics.max_sfb as i32,
            ),
        );
        let c_bits = if is8 { TNS_Q_BITS_IS8 == 4 } else { TNS_Q_BITS == 4 };
        let sri = self.samplerate_index as usize;
        let sfb_start = av_clip(
            if is8 { TNS_MIN_SFB_SHORT[sri] } else { TNS_MIN_SFB_LONG[sri] } as i32,
            0,
            mmm,
        );
        let sfb_end = av_clip(self.cpe[cpi].ch[ch].ics.num_swb, 0, mmm);
        let order = if is8 { 7 } else { 12 };
        let slant = if self.cpe[cpi].ch[ch].ics.window_sequence[0] == LONG_STOP_SEQUENCE {
            1
        } else if self.cpe[cpi].ch[ch].ics.window_sequence[0] == LONG_START_SEQUENCE {
            0
        } else {
            2
        };
        let sfb_len = sfb_end - sfb_start;
        let coef_len = self.cpe[cpi].ch[ch].ics.swb_offset[sfb_end as usize] as i32
            - self.cpe[cpi].ch[ch].ics.swb_offset[sfb_start as usize] as i32;
        let n_filt = if is8 {
            1
        } else if order != TNS_MAX_ORDER as i32 {
            2
        } else {
            3
        };
        let ord_g = order / n_filt;

        let c1 = if is8 { TNS_PG_C1_SHORT } else { TNS_PG_C1_LONG };

        if coef_len <= 0 || sfb_len <= 0 {
            self.cpe[cpi].ch[ch].tns.present = 0;
            return;
        }
        if is8 {
            self.search_for_tns_short_pooled(cpi, ch);
            return;
        }

        let tlen = if is8 { 256 } else { 2048 };
        let mut mgain = [0f32; 8];
        let num_windows = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        for w in 0..num_windows {
            let mut any = false;
            let mut e_early = 0.0f32;
            let mut e_late = 0.0f32;
            {
                let tw = &self.cpe[cpi].ch[ch].ret_buf[w * tlen..w * tlen + tlen];
                for ti in 0..tlen / 2 {
                    e_early += tw[ti] * tw[ti];
                }
                for ti in tlen / 2..tlen {
                    e_late += tw[ti] * tw[ti];
                }
            }
            let tdir = e_early > e_late;

            let mut top_sfb = self.cpe[cpi].ch[ch].ics.num_swb as usize;
            for filt in 0..n_filt as usize {
                let len_sfb = if filt == n_filt as usize - 1 {
                    sfb_len as usize - filt * (sfb_len as usize / n_filt as usize)
                } else {
                    sfb_len as usize / n_filt as usize
                };
                let bot_sfb = std::cmp::max(0, top_sfb as i32 - len_sfb as i32) as usize;
                let g_lo = std::cmp::min(bot_sfb as i32, mmm) as usize;
                let g_hi = std::cmp::min(top_sfb as i32, mmm) as usize;
                let c_lo = self.cpe[cpi].ch[ch].ics.swb_offset[g_lo] as usize;
                let c_hi = self.cpe[cpi].ch[ch].ics.swb_offset[g_hi] as usize;
                let clen = c_hi - c_lo;
                let dir = if slant != 2 { slant } else { tdir as i32 };
                let mut coefs = [0f64; MAX_LPC_ORDER];
                let mut wspec = [0f32; 1024];
                let mut tmp = [0f32; 1024];
                let mut lpc_q = [0f32; TNS_MAX_ORDER];

                self.cpe[cpi].ch[ch].tns.length[w][filt] = len_sfb as i32;
                self.cpe[cpi].ch[ch].tns.order[w][filt] = 0;
                top_sfb = bot_sfb;

                if clen <= 2 * ord_g as usize {
                    continue;
                }
                let gain;
                {
                    let mut maxrms = 0.0f32;
                    for g in g_lo..g_hi {
                        let s0 = self.cpe[cpi].ch[ch].ics.swb_offset[g] as usize;
                        let s1 = self.cpe[cpi].ch[ch].ics.swb_offset[g + 1] as usize;
                        let rms = ffmax(
                            self.psy.ch[self.cur_channel as usize].psy_bands[w * 16 + g].threshold,
                            0.0,
                        ) / ffmax((s1 - s0) as f32, 1.0);
                        maxrms = ffmax(maxrms, rms.sqrt());
                    }
                    let floorrms = ffmax(maxrms * TNS_WEIGHT_FLOOR, 1e-9);
                    for g in g_lo..g_hi {
                        let s0 = self.cpe[cpi].ch[ch].ics.swb_offset[g] as usize;
                        let s1 = self.cpe[cpi].ch[ch].ics.swb_offset[g + 1] as usize;
                        let rms = (ffmax(
                            self.psy.ch[self.cur_channel as usize].psy_bands[w * 16 + g].threshold,
                            0.0,
                        ) / ffmax((s1 - s0) as f32, 1.0))
                            .sqrt();
                        let wgt = 1.0 / ffmax(rms, floorrms);
                        for k in s0..s1 {
                            wspec[k - c_lo] = self.cpe[cpi].ch[ch].coeffs[w * 128 + k] * wgt;
                        }
                    }
                    let mut refc = [0f64; MAX_LPC_ORDER];
                    gain = lpc_calc_ref_coefs_f(
                        &mut self.lpc,
                        &wspec,
                        clen,
                        ord_g as usize,
                        &mut refc,
                        !is8,
                    );
                    coefs[..MAX_LPC_ORDER].copy_from_slice(&refc);
                }
                if !gain.is_finite() || (gain as f32) < TNS_PREDGAIN_GATE || (gain as f32) > TNS_PG_CLAMP {
                    continue;
                }
                for i in 0..ord_g as usize {
                    coefs[i] = -coefs[i];
                }
                {
                    let (tns_coef_idx, tns_coef) = {
                        let tns = &mut self.cpe[cpi].ch[ch].tns;
                        (&mut tns.coef_idx[w][filt], &mut tns.coef[w][filt])
                    };
                    quantize_coefs(&coefs, tns_coef_idx, tns_coef, ord_g as usize, c_bits);
                    compute_lpc_coefs(tns_coef, ord_g as usize, &mut lpc_q);
                }

                let inc = if dir != 0 { -1 } else { 1 };
                let st = if dir != 0 { clen as i32 - 1 } else { 0 };
                for m in 0..clen {
                    let idx = st + m as i32 * inc;
                    let mut acc = wspec[idx as usize];
                    for i in 1..=std::cmp::min(m as i32, ord_g) {
                        acc += lpc_q[i as usize - 1] * wspec[(idx - i * inc) as usize];
                    }
                    tmp[idx as usize] = acc;
                }
                let mut orig_e = 0.0f32;
                let mut filt_e = 0.0f32;
                for m in 0..clen {
                    orig_e += wspec[m] * wspec[m];
                    filt_e += tmp[m] * tmp[m];
                }
                let filt_e = ffmax(filt_e, 1e-9);
                if orig_e < c1 * filt_e {
                    continue;
                }
                self.cpe[cpi].ch[ch].tns.order[w][filt] = ord_g;
                self.cpe[cpi].ch[ch].tns.direction[w][filt] = dir;
                mgain[w] = orig_e / filt_e;
                any = true;
            }
            self.cpe[cpi].ch[ch].tns.n_filt[w] = if any { n_filt } else { 0 };
            if any {
                // count++ handled below by recomputing
            }
        }

        // count filters that were kept
        let mut count = 0i32;
        for w in 0..num_windows {
            if self.cpe[cpi].ch[ch].tns.n_filt[w] != 0 {
                count += 1;
            }
        }
        self.cpe[cpi].ch[ch].tns.present = (count != 0) as i32;
    }

    /// `search_for_tns_short_pooled()`: one filter per scalefactor group.
    fn search_for_tns_short_pooled(&mut self, cpi: usize, ch: usize) {
        let mmm = tns_max_nonpns(
            &self.cpe[cpi].ch[ch],
            std::cmp::min(
                self.cpe[cpi].ch[ch].ics.tns_max_bands,
                if self.cpe[cpi].ch[ch].ics.max_sfb != 0 {
                    self.cpe[cpi].ch[ch].ics.max_sfb as i32
                } else {
                    self.cpe[cpi].ch[ch].ics.num_swb
                },
            ),
        );
        let sri = self.samplerate_index as usize;
        let sfb_start = av_clip(TNS_MIN_SFB_SHORT[sri] as i32, 0, mmm);
        let sfb_end = av_clip(self.cpe[cpi].ch[ch].ics.num_swb, 0, mmm);
        let c_bits = TNS_Q_BITS_IS8 == 4;
        let mut count = 0i32;

        self.cpe[cpi].ch[ch].tns = Tns::default();
        if sfb_end - sfb_start <= 0 {
            return;
        }
        let c_lo = self.cpe[cpi].ch[ch].ics.swb_offset[sfb_start as usize] as usize;
        let c_hi = self.cpe[cpi].ch[ch].ics.swb_offset[sfb_end as usize] as usize;
        let clen = c_hi - c_lo;
        let ord_g = 7usize;
        if clen <= 2 * ord_g {
            return;
        }

        let num_windows = self.cpe[cpi].ch[ch].ics.num_windows as usize;
        let mut wh = 0usize;
        while wh < num_windows {
            let gl = self.cpe[cpi].ch[ch].ics.group_len[wh] as usize;
            let mut coefs = [0f64; MAX_LPC_ORDER];
            let mut pooled = [0f32; 1024];
            let mut lpc_q = [0f32; TNS_MAX_ORDER];
            let mut ok = true;

            for w2 in 0..gl {
                let w = wh + w2;
                let mut maxrms = 0.0f32;
                for g in sfb_start as usize..sfb_end as usize {
                    let s0 = self.cpe[cpi].ch[ch].ics.swb_offset[g] as usize;
                    let s1 = self.cpe[cpi].ch[ch].ics.swb_offset[g + 1] as usize;
                    let rms = (ffmax(
                        self.psy.ch[self.cur_channel as usize].psy_bands[w * 16 + g].threshold,
                        0.0,
                    ) / ffmax((s1 - s0) as f32, 1.0))
                        .sqrt();
                    maxrms = ffmax(maxrms, rms);
                }
                let floorrms = ffmax(maxrms * TNS_WEIGHT_FLOOR, 1e-9);
                for g in sfb_start as usize..sfb_end as usize {
                    let s0 = self.cpe[cpi].ch[ch].ics.swb_offset[g] as usize;
                    let s1 = self.cpe[cpi].ch[ch].ics.swb_offset[g + 1] as usize;
                    let rms = (ffmax(
                        self.psy.ch[self.cur_channel as usize].psy_bands[w * 16 + g].threshold,
                        0.0,
                    ) / ffmax((s1 - s0) as f32, 1.0))
                        .sqrt();
                    let wgt = 1.0 / ffmax(rms, floorrms);
                    for k in s0..s1 {
                        pooled[w2 * clen + (k - c_lo)] =
                            self.cpe[cpi].ch[ch].coeffs[w * 128 + k] * wgt;
                    }
                }
            }

            let mut refc = [0f64; MAX_LPC_ORDER];
            let gain = lpc_calc_ref_coefs_f(
                &mut self.lpc,
                &pooled,
                clen * gl,
                ord_g,
                &mut refc,
                false,
            );
            coefs[..MAX_LPC_ORDER].copy_from_slice(&refc);
            if !gain.is_finite() || (gain as f32) < TNS_PREDGAIN_GATE || (gain as f32) > TNS_PG_CLAMP {
                wh += gl;
                continue;
            }
            for i in 0..ord_g {
                coefs[i] = -coefs[i];
            }

            {
                let (tns_coef_idx, tns_coef) = {
                    let tns = &mut self.cpe[cpi].ch[ch].tns;
                    (&mut tns.coef_idx[wh][0], &mut tns.coef[wh][0])
                };
                quantize_coefs(&coefs, tns_coef_idx, tns_coef, ord_g, c_bits);
                compute_lpc_coefs(tns_coef, ord_g, &mut lpc_q);
            }

            let mut gmin = f32::MAX;
            for w2 in 0..gl {
                let msrc = &pooled[w2 * clen..w2 * clen + clen];
                let mut orig_e = 0.0f32;
                let mut filt_e = 0.0f32;
                for m in 0..clen {
                    let mut acc = msrc[m];
                    for i in 1..=std::cmp::min(m, ord_g) {
                        acc += lpc_q[i - 1] * msrc[m - i];
                    }
                    orig_e += msrc[m] * msrc[m];
                    filt_e += acc * acc;
                }
                gmin = ffmin(gmin, orig_e / ffmax(filt_e, 1e-9));
            }
            {
                let in_run = self.nmr.as_ref().map(|n| n.prev_was_short).unwrap_or(false);
                let prev_on = self
                    .nmr
                    .as_ref()
                    .map(|n| n.tns8_prev[self.cur_channel as usize & 15])
                    .unwrap_or(0);
                let bar = TNS_PG_C1_SHORT
                    * if !in_run { 1.0 } else if prev_on != 0 { 0.5 } else { 1.8 };
                if gmin < bar {
                    ok = false;
                }
            }

            if ok {
                for w2 in 0..gl {
                    let w = wh + w2;
                    self.cpe[cpi].ch[ch].tns.n_filt[w] = 1;
                    self.cpe[cpi].ch[ch].tns.length[w][0] = sfb_end - sfb_start;
                    self.cpe[cpi].ch[ch].tns.order[w][0] = ord_g as i32;
                    self.cpe[cpi].ch[ch].tns.direction[w][0] = 0;
                    if w2 != 0 {
                        let ci = self.cpe[cpi].ch[ch].tns.coef_idx[wh][0];
                        let co = self.cpe[cpi].ch[ch].tns.coef[wh][0];
                        self.cpe[cpi].ch[ch].tns.coef_idx[w][0] = ci;
                        self.cpe[cpi].ch[ch].tns.coef[w][0] = co;
                    }
                    count += 1;
                }
            }
            wh += gl;
        }
        self.cpe[cpi].ch[ch].tns.present = (count != 0) as i32;
        if let Some(n) = self.nmr.as_mut() {
            n.tns8_prev[self.cur_channel as usize & 15] = (count != 0) as u8;
        }
    }
}

/// `tns_max_nonpns()`: cap the TNS band range at the first PNS band.
fn tns_max_nonpns(sce: &Sce, mut mmm: i32) -> i32 {
    let num_windows = sce.ics.num_windows as usize;
    let mut w = 0usize;
    while w < num_windows {
        for g in 0..mmm as usize {
            if sce.band_type[w * 16 + g] == NOISE_BT {
                mmm = g as i32;
                break;
            }
        }
        w += sce.ics.group_len[w] as usize;
    }
    mmm
}
