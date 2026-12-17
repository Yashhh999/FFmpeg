//! AAC Spectral Band Replication (SBR) decoder - literal port of FFmpeg
//! release/9.1 `libavcodec/aacsbr.c`, `aacsbr_template.c`, `sbrdsp.c` and the
//! SBR parts of `aacdec.c`, floating-point path.

use crate::aac::{SingleChannelElement, TxMdct, TYPE_CCE, TYPE_CPE, TYPE_SCE};
use crate::aac_tables::{
    SBR_HUFFMAN_NB_CODES, SBR_HUFFMAN_TAB, SBR_NOISE_TABLE, SBR_OFFSET, SBR_QMF_WINDOW_DS,
    SBR_QMF_WINDOW_US, SBR_VLC_OFFSETS,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::AVERROR_INVALIDDATA;
use std::collections::HashMap;

pub const ENVELOPE_ADJUSTMENT_OFFSET: usize = 2;
pub const NOISE_FLOOR_OFFSET: i32 = 6;
pub const SBR_SYNTHESIS_BUF_SIZE: usize = (1280 - 128) * 2;


/* ------------------------------------------------------------------ */
/* Huffman decoding (ff_vlc_init_tables_from_lengths)                  */
/* ------------------------------------------------------------------ */

pub struct LengthVlc {
    maxbits: u32,
    map: HashMap<(u32, u32), i32>,
}

impl LengthVlc {
    pub fn new(lens: &[u8], syms: &[i32]) -> Self {
        let mut map = HashMap::new();
        let mut code: u32 = 0;
        let mut maxbits = 0u32;
        for (i, &len) in lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let len = len as u32;
            map.insert((len, code >> (32 - len)), syms[i]);
            code = code.wrapping_add(1u32 << (32 - len));
            maxbits = maxbits.max(len);
        }
        Self { maxbits, map }
    }

    pub fn decode(&self, gb: &mut GetBitContext) -> i32 {
        let mut code: u32 = 0;
        for len in 1..=self.maxbits {
            code = (code << 1) | gb.get_bits(1);
            if let Some(&sym) = self.map.get(&(len, code)) {
                return sym;
            }
        }
        0
    }
}

pub struct SbrVlcs {
    pub tab: Vec<LengthVlc>,
}

static SBR_VLCS: std::sync::OnceLock<SbrVlcs> = std::sync::OnceLock::new();

pub fn sbr_vlcs() -> &'static SbrVlcs {
    SBR_VLCS.get_or_init(|| {
        let mut tabs = Vec::new();
        let mut off = 0usize;
        for i in 0..10 {
            let n = SBR_HUFFMAN_NB_CODES[i];
            let mut lens = Vec::with_capacity(n);
            let mut syms = Vec::with_capacity(n);
            for &(sym, len) in &SBR_HUFFMAN_TAB[off..off + n] {
                lens.push(len);
                syms.push(sym + SBR_VLC_OFFSETS[i]);
            }
            tabs.push(LengthVlc::new(&lens, &syms));
            off += n;
        }
        SbrVlcs { tab: tabs }
    })
}

const T_HUFFMAN_ENV_1_5DB: usize = 0;
const F_HUFFMAN_ENV_1_5DB: usize = 1;
const T_HUFFMAN_ENV_BAL_1_5DB: usize = 2;
const F_HUFFMAN_ENV_BAL_1_5DB: usize = 3;
const T_HUFFMAN_ENV_3_0DB: usize = 4;
const F_HUFFMAN_ENV_3_0DB: usize = 5;
const T_HUFFMAN_ENV_BAL_3_0DB: usize = 6;
const F_HUFFMAN_ENV_BAL_3_0DB: usize = 7;
const T_HUFFMAN_NOISE_3_0DB: usize = 8;
const T_HUFFMAN_NOISE_BAL_3_0DB: usize = 9;

/* ------------------------------------------------------------------ */
/* Structures                                                          */
/* ------------------------------------------------------------------ */

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpectrumParameters {
    pub bs_start_freq: u8,
    pub bs_stop_freq: u8,
    pub bs_xover_band: u8,
    pub bs_freq_scale: u8,
    pub bs_alter_scale: u8,
    pub bs_noise_bands: u8,
}

#[derive(Debug, Clone)]
pub struct SbrData {
    pub bs_frame_class: u32,
    pub bs_add_harmonic_flag: u32,
    pub bs_num_env: i32,
    pub bs_freq_res: [u8; 9],
    pub bs_num_noise: i32,
    pub bs_df_env: [u8; 9],
    pub bs_df_noise: [u8; 2],
    pub bs_invf_mode: [[u8; 5]; 2],
    pub bs_add_harmonic: [u8; 48],
    pub bs_amp_res: u32,
    pub synthesis_filterbank_samples: [f32; SBR_SYNTHESIS_BUF_SIZE],
    pub analysis_filterbank_samples: [f32; 1312],
    pub synthesis_filterbank_samples_offset: i32,
    pub e_a: [i32; 2],
    pub bw_array: [f32; 5],
    pub w: [[[[f32; 2]; 32]; 32]; 2],
    pub ypos: i32,
    pub y: [[[[f32; 2]; 64]; 38]; 2],
    pub g_temp: [[f32; 48]; 42],
    pub q_temp: [[f32; 48]; 42],
    pub s_indexmapped: [[u8; 48]; 9],
    pub env_facs_q: [[u8; 48]; 9],
    pub env_facs: [[f32; 48]; 9],
    pub noise_facs_q: [[u8; 5]; 3],
    pub noise_facs: [[f32; 5]; 3],
    pub t_env: [u8; 9],
    pub t_env_num_env_old: u8,
    pub t_q: [u8; 3],
    pub f_indexnoise: u32,
    pub f_indexsine: u32,
    pub temp_shape: [u8; 6],
    pub temp_shape_mode: [u8; 6],
}

impl SbrData {
    fn new() -> Self {
        Self {
            bs_frame_class: 0,
            bs_add_harmonic_flag: 0,
            bs_num_env: 0,
            bs_freq_res: [0; 9],
            bs_num_noise: 0,
            bs_df_env: [0; 9],
            bs_df_noise: [0; 2],
            bs_invf_mode: [[0; 5]; 2],
            bs_add_harmonic: [0; 48],
            bs_amp_res: 0,
            synthesis_filterbank_samples: [0.0; SBR_SYNTHESIS_BUF_SIZE],
            analysis_filterbank_samples: [0.0; 1312],
            synthesis_filterbank_samples_offset: SBR_SYNTHESIS_BUF_SIZE as i32 - (1280 - 128),
            e_a: [0, -1],
            bw_array: [0.0; 5],
            w: [[[[0.0; 2]; 32]; 32]; 2],
            ypos: 0,
            y: [[[[0.0; 2]; 64]; 38]; 2],
            g_temp: [[0.0; 48]; 42],
            q_temp: [[0.0; 48]; 42],
            s_indexmapped: [[0; 48]; 9],
            env_facs_q: [[0; 48]; 9],
            env_facs: [[0.0; 48]; 9],
            noise_facs_q: [[0; 5]; 3],
            noise_facs: [[0.0; 5]; 3],
            t_env: [0; 9],
            t_env_num_env_old: 0,
            t_q: [0; 3],
            f_indexnoise: 0,
            f_indexsine: 0,
            temp_shape: [0; 6],
            temp_shape_mode: [0; 6],
        }
    }
}

/// Per-element SBR context (`SpectralBandReplication`).
pub struct SbrState {
    pub sample_rate: i32,
    pub start: bool,
    pub ready_for_dequant: bool,
    pub id_aac: i32,
    pub usac: bool,
    pub inter_tes: bool,
    pub reset: bool,
    pub spectrum_params: SpectrumParameters,
    pub bs_amp_res_header: i32,
    pub bs_sbr_preprocessing: i32,
    pub bs_limiter_bands: u32,
    pub bs_limiter_gains: u32,
    pub bs_interpol_freq: u32,
    pub bs_smoothing_mode: u32,
    pub bs_coupling: u32,
    pub k: [i32; 5],
    pub kx: [i32; 2],
    pub m: [i32; 2],
    pub kx_and_m_pushed: bool,
    pub n_master: i32,
    pub data: [Box<SbrData>; 2],
    pub ps: crate::aacps::PsContext,
    pub n: [i32; 2],
    pub n_q: i32,
    pub n_lim: i32,
    pub f_master: [u16; 49],
    pub f_tablelow: [u16; 25],
    pub f_tablehigh: [u16; 49],
    pub f_tablenoise: [u16; 6],
    pub f_tablelim: [u16; 30],
    pub num_patches: i32,
    pub patch_num_subbands: [u8; 6],
    pub patch_start_subband: [u8; 6],
    pub x_low: [[[f32; 2]; 40]; 32],
    pub x_high: [[[f32; 2]; 40]; 64],
    /// [channel][real/imag][time][band]
    pub x: [[[[f32; 64]; 38]; 2]; 2],
    pub alpha0: [[f32; 2]; 64],
    pub alpha1: [[f32; 2]; 64],
    pub e_origmapped: [[f32; 48]; 8],
    pub q_mapped: [[f32; 48]; 8],
    pub s_mapped: [[u8; 48]; 8],
    pub e_curr: [[f32; 48]; 8],
    pub q_m: [[f32; 48]; 8],
    pub s_m: [[f32; 48]; 8],
    pub gain: [[f32; 48]; 8],
    pub mdct_ana: TxMdct,
    pub mdct: TxMdct,
}

impl std::fmt::Debug for SbrState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SbrState")
            .field("sample_rate", &self.sample_rate)
            .field("start", &self.start)
            .finish()
    }
}

impl SbrState {
    fn base(id_aac: i32) -> Self {
        Self {
            sample_rate: 0,
            start: false,
            ready_for_dequant: false,
            id_aac,
            usac: false,
            inter_tes: false,
            reset: false,
            spectrum_params: SpectrumParameters::default(),
            bs_amp_res_header: 0,
            bs_sbr_preprocessing: 0,
            bs_limiter_bands: 0,
            bs_limiter_gains: 0,
            bs_interpol_freq: 0,
            bs_smoothing_mode: 0,
            bs_coupling: 0,
            k: [0; 5],
            kx: [0; 2],
            m: [0; 2],
            kx_and_m_pushed: false,
            n_master: 0,
            data: [Box::new(SbrData::new()), Box::new(SbrData::new())],
            ps: crate::aacps::PsContext::new(),
            n: [0; 2],
            n_q: 0,
            n_lim: 0,
            f_master: [0; 49],
            f_tablelow: [0; 25],
            f_tablehigh: [0; 49],
            f_tablenoise: [0; 6],
            f_tablelim: [0; 30],
            num_patches: 0,
            patch_num_subbands: [0; 6],
            patch_start_subband: [0; 6],
            x_low: [[[0.0; 2]; 40]; 32],
            x_high: [[[0.0; 2]; 40]; 64],
            x: [[[[0.0; 64]; 38]; 2]; 2],
            alpha0: [[0.0; 2]; 64],
            alpha1: [[0.0; 2]; 64],
            e_origmapped: [[0.0; 48]; 8],
            q_mapped: [[0.0; 48]; 8],
            s_mapped: [[0; 48]; 8],
            e_curr: [[0.0; 48]; 8],
            q_m: [[0.0; 48]; 8],
            s_m: [[0.0; 48]; 8],
            gain: [[0.0; 48]; 8],
            mdct_ana: TxMdct::new(64, -2.0 * 32768.0),
            mdct: TxMdct::new(64, 1.0 / (64.0 * 32768.0)),
        }
    }

    pub fn new(id_aac: i32) -> Self {
        let mut s = Self::base(id_aac);
        s.kx[1] = 32;
        s.turnoff();
        s
    }

    /// `sbr_turnoff()`.
    pub fn turnoff(&mut self) {
        self.start = false;
        self.usac = false;
        self.ready_for_dequant = false;
        self.kx[1] = 32;
        self.m[1] = 0;
        self.data[0].e_a[1] = -1;
        self.data[1].e_a[1] = -1;
        self.spectrum_params = SpectrumParameters {
            bs_start_freq: 255,
            bs_stop_freq: 255,
            bs_xover_band: 255,
            bs_freq_scale: 255,
            bs_alter_scale: 255,
            bs_noise_bands: 255,
        };
    }

    /// `ff_aac_sbr_ctx_reset()`: discard all inter-frame state.
    pub fn reset(&mut self) {
        let id = self.id_aac;
        let mut s = Self::base(id);
        s.kx[1] = 32;
        s.turnoff();
        *self = s;
    }
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

/// `exp2fi()` - 2^x for integer x as correctly rounded float.
fn exp2fi(x: i32) -> f32 {
    if (-126..=128).contains(&x) {
        f32::from_bits(((x + 127) as u32) << 23)
    } else if x > 128 {
        f32::INFINITY
    } else if x > -150 {
        f32::from_bits(1u32 << ((x + 149) as u32))
    } else {
        0.0
    }
}

/* ------------------------------------------------------------------ */
/* DSP (sbrdsp.c float C)                                              */
/* ------------------------------------------------------------------ */

fn sum64x5(z: &mut [f32; 320]) {
    for k in 0..64 {
        let f = z[k] + z[k + 64] + z[k + 128] + z[k + 192] + z[k + 256];
        z[k] = f;
    }
}

fn sum_square(x: &[[f32; 2]]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let n = x.len();
    let mut i = 0;
    while i < n {
        sum0 += x[i][0] * x[i][0];
        sum1 += x[i][1] * x[i][1];
        sum0 += x[i + 1][0] * x[i + 1][0];
        sum1 += x[i + 1][1] * x[i + 1][1];
        i += 2;
    }
    sum0 + sum1
}

fn neg_odd_64(x: &mut [f32; 64]) {
    let mut i = 1;
    while i < 64 {
        x[i] = f32::from_bits(x[i].to_bits() ^ (1 << 31));
        x[i + 2] = f32::from_bits(x[i + 2].to_bits() ^ (1 << 31));
        i += 4;
    }
}

fn qmf_pre_shuffle(z: &mut [f32]) {
    z[64] = z[0];
    z[65] = z[1];
    let mut k = 1;
    while k < 31 {
        z[64 + 2 * k] = f32::from_bits(z[64 - k].to_bits() ^ (1 << 31));
        z[64 + 2 * k + 1] = z[k + 1];
        z[64 + 2 * k + 2] = f32::from_bits(z[63 - k].to_bits() ^ (1 << 31));
        z[64 + 2 * k + 3] = z[k + 2];
        k += 2;
    }
    z[64 + 2 * 31] = f32::from_bits(z[64 - 31].to_bits() ^ (1 << 31));
    z[64 + 2 * 31 + 1] = z[31 + 1];
}

fn qmf_post_shuffle(w: &mut [[f32; 2]; 32], z: &[f32]) {
    let mut k = 0;
    while k < 32 {
        w[k][0] = f32::from_bits(z[63 - k].to_bits() ^ (1 << 31));
        w[k][1] = z[k];
        w[k + 1][0] = f32::from_bits(z[62 - k].to_bits() ^ (1 << 31));
        w[k + 1][1] = z[k + 1];
        k += 2;
    }
}

fn qmf_deint_neg(v: &mut [f32], src: &[f32]) {
    for i in 0..32 {
        v[i] = src[63 - 2 * i];
        v[63 - i] = f32::from_bits(src[63 - 2 * i - 1].to_bits() ^ (1 << 31));
    }
}

fn qmf_deint_bfly(v: &mut [f32], src0: &[f32], src1: &[f32]) {
    for i in 0..64 {
        v[i] = src0[i] - src1[63 - i];
        v[127 - i] = src0[i] + src1[63 - i];
    }
}

fn autocorrelate(x: &[[f32; 2]; 40], phi: &mut [[[f32; 2]; 2]; 3]) {
    let mut real_sum2 = x[0][0] * x[2][0] + x[0][1] * x[2][1];
    let mut imag_sum2 = x[0][0] * x[2][1] - x[0][1] * x[2][0];
    let mut real_sum1 = 0.0f32;
    let mut imag_sum1 = 0.0f32;
    let mut real_sum0 = 0.0f32;
    for i in 1..38 {
        real_sum0 += x[i][0] * x[i][0] + x[i][1] * x[i][1];
        real_sum1 += x[i][0] * x[i + 1][0] + x[i][1] * x[i + 1][1];
        imag_sum1 += x[i][0] * x[i + 1][1] - x[i][1] * x[i + 1][0];
        real_sum2 += x[i][0] * x[i + 2][0] + x[i][1] * x[i + 2][1];
        imag_sum2 += x[i][0] * x[i + 2][1] - x[i][1] * x[i + 2][0];
    }
    phi[0][1][0] = real_sum2;
    phi[0][1][1] = imag_sum2;
    phi[2][1][0] = real_sum0 + x[0][0] * x[0][0] + x[0][1] * x[0][1];
    phi[1][0][0] = real_sum0 + x[38][0] * x[38][0] + x[38][1] * x[38][1];
    phi[1][1][0] = real_sum1 + x[0][0] * x[1][0] + x[0][1] * x[1][1];
    phi[1][1][1] = imag_sum1 + x[0][0] * x[1][1] - x[0][1] * x[1][0];
    phi[0][0][0] = real_sum1 + x[38][0] * x[39][0] + x[38][1] * x[39][1];
    phi[0][0][1] = imag_sum1 + x[38][0] * x[39][1] - x[38][1] * x[39][0];
}

/// `sbr_hf_gen_c()`; `x_high`/`x_low` are the un-offset arrays, and the C
/// pointer offset by ENVELOPE_ADJUSTMENT_OFFSET is folded into the indices.
fn hf_gen(
    x_high: &mut [[f32; 2]],
    x_low: &[[f32; 2]],
    alpha0: [f32; 2],
    alpha1: [f32; 2],
    bw: f32,
    start: usize,
    end: usize,
) {
    let alpha = [alpha1[0] * bw * bw, alpha1[1] * bw * bw, alpha0[0] * bw, alpha0[1] * bw];
    for i in start..end {
        let l0 = x_low[i];
        let l1 = x_low[i + 1];
        let l2 = x_low[i + 2];
        x_high[2 + i][0] = l0[0] * alpha[0] - l0[1] * alpha[1] + l1[0] * alpha[2] - l1[1] * alpha[3]
            + l2[0];
        x_high[2 + i][1] = l0[1] * alpha[0] + l0[0] * alpha[1] + l1[1] * alpha[2] + l1[0] * alpha[3]
            + l2[1];
    }
}

fn hf_g_filt(y: &mut [[f32; 2]], x_high: &[[[f32; 2]; 40]], g_filt: &[f32], m_max: usize, ixh: usize) {
    for m in 0..m_max {
        y[m][0] = x_high[m][ixh][0] * g_filt[m];
        y[m][1] = x_high[m][ixh][1] * g_filt[m];
    }
}

fn hf_apply_noise(
    y: &mut [[f32; 2]],
    s_m: &[f32],
    q_filt: &[f32],
    mut noise: u32,
    phi_sign0: f32,
    phi_sign1: f32,
    m_max: usize,
) {
    let mut phi_sign1 = phi_sign1;
    for m in 0..m_max {
        let mut y0 = y[m][0];
        let mut y1 = y[m][1];
        noise = (noise + 1) & 0x1ff;
        if s_m[m] != 0.0 {
            y0 += s_m[m] * phi_sign0;
            y1 += s_m[m] * phi_sign1;
        } else {
            y0 += q_filt[m] * SBR_NOISE_TABLE[noise as usize][0];
            y1 += q_filt[m] * SBR_NOISE_TABLE[noise as usize][1];
        }
        y[m][0] = y0;
        y[m][1] = y1;
        phi_sign1 = -phi_sign1;
    }
}

/* ------------------------------------------------------------------ */
/* Frequency table construction                                        */
/* ------------------------------------------------------------------ */

fn make_bands(bands: &mut [i16], start: i32, stop: i32, num_bands: usize) {
    let base = ((stop as f32) / start as f32).powf(1.0 / num_bands as f32);
    let mut prod = start as f32;
    let mut previous = start;
    for b in bands.iter_mut().take(num_bands - 1) {
        prod *= base;
        let present = prod.round_ties_even() as i32;
        *b = (present - previous) as i16;
        previous = present;
    }
    bands[num_bands - 1] = (stop - previous) as i16;
}

fn in_table_int16(table: &[i16], needle: i16) -> bool {
    table.iter().any(|&v| v == needle)
}

/// Limiter Frequency Band Table (14496-3 sp04 p198)
fn sbr_make_f_tablelim(sbr: &mut SbrState) {
    if sbr.bs_limiter_bands > 0 {
        const BANDS_WARPED: [f32; 3] = [
            1.32715174233856803909,
            1.18509277094158210129,
            1.11987160404675912501,
        ];
        let lim_bands_per_octave_warped = BANDS_WARPED[sbr.bs_limiter_bands as usize - 1];
        let mut patch_borders = [0i16; 7];
        patch_borders[0] = sbr.kx[1] as i16;
        for k in 1..=sbr.num_patches as usize {
            patch_borders[k] = patch_borders[k - 1] + sbr.patch_num_subbands[k - 1] as i16;
        }
        let n0 = sbr.n[0] as usize;
        sbr.f_tablelim[..=n0].copy_from_slice(&sbr.f_tablelow[..=n0]);
        if sbr.num_patches > 1 {
            for k in 0..sbr.num_patches as usize - 1 {
                sbr.f_tablelim[n0 + 1 + k] = patch_borders[k + 1] as u16;
            }
        }
        let total = sbr.num_patches as usize + sbr.n[0] as usize;
        sbr.f_tablelim[..total].sort_unstable();
        sbr.n_lim = sbr.n[0] + sbr.num_patches - 1;
        let mut in_i = 1usize;
        let mut out_i = 0usize;
        while out_i < sbr.n_lim as usize {
            let inv = sbr.f_tablelim[in_i];
            let outv = sbr.f_tablelim[out_i];
            if inv as f32 >= outv as f32 * lim_bands_per_octave_warped {
                out_i += 1;
                sbr.f_tablelim[out_i] = inv;
                in_i += 1;
            } else if inv == outv || !in_table_int16(&patch_borders[..=sbr.num_patches as usize], inv as i16) {
                in_i += 1;
                sbr.n_lim -= 1;
            } else if !in_table_int16(&patch_borders[..=sbr.num_patches as usize], outv as i16) {
                sbr.f_tablelim[out_i] = inv;
                in_i += 1;
                sbr.n_lim -= 1;
            } else {
                out_i += 1;
                sbr.f_tablelim[out_i] = inv;
                in_i += 1;
            }
        }
    } else {
        sbr.f_tablelim[0] = sbr.f_tablelow[0];
        sbr.f_tablelim[1] = sbr.f_tablelow[sbr.n[0] as usize];
        sbr.n_lim = 1;
    }
}

fn read_sbr_header(sbr: &mut SbrState, gb: &mut GetBitContext, is_usac: bool) -> u32 {
    let cnt = gb.bits_left();
    let old_bs_limiter_bands = sbr.bs_limiter_bands;
    let old_spectrum_params = sbr.spectrum_params;

    sbr.start = true;
    sbr.ready_for_dequant = false;
    sbr.usac = is_usac;

    if !is_usac {
        sbr.bs_amp_res_header = gb.get_bits1() as i32;
    }
    sbr.spectrum_params.bs_start_freq = gb.get_bits(4) as u8;
    sbr.spectrum_params.bs_stop_freq = gb.get_bits(4) as u8;
    if !is_usac {
        sbr.spectrum_params.bs_xover_band = gb.get_bits(3) as u8;
        gb.skip_bits(2);
    }
    let header_extra_1 = gb.get_bits1();
    let header_extra_2 = gb.get_bits1();
    if header_extra_1 != 0 {
        sbr.spectrum_params.bs_freq_scale = gb.get_bits(2) as u8;
        sbr.spectrum_params.bs_alter_scale = gb.get_bits1() as u8;
        sbr.spectrum_params.bs_noise_bands = gb.get_bits(2) as u8;
    } else {
        sbr.spectrum_params.bs_freq_scale = 2;
        sbr.spectrum_params.bs_alter_scale = 1;
        sbr.spectrum_params.bs_noise_bands = 2;
    }
    if old_spectrum_params != sbr.spectrum_params {
        sbr.reset = true;
    }
    if header_extra_2 != 0 {
        sbr.bs_limiter_bands = gb.get_bits(2);
        sbr.bs_limiter_gains = gb.get_bits(2);
        sbr.bs_interpol_freq = gb.get_bits1();
        sbr.bs_smoothing_mode = gb.get_bits1();
    } else {
        sbr.bs_limiter_bands = 2;
        sbr.bs_limiter_gains = 2;
        sbr.bs_interpol_freq = 1;
        sbr.bs_smoothing_mode = 1;
    }
    if sbr.bs_limiter_bands != old_bs_limiter_bands && !sbr.reset {
        sbr_make_f_tablelim(sbr);
    }
    (cnt - gb.bits_left()) as u32
}

fn check_n_master(n_master: i32, bs_xover_band: i32) -> Result<(), i32> {
    if n_master <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    if bs_xover_band >= n_master {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

/// Master Frequency Band Table (14496-3 sp04 p194)
fn sbr_make_f_master(sbr: &mut SbrState) -> Result<(), i32> {
    let spectrum = sbr.spectrum_params;
    let sbr_offset_ptr: &[i8; 16] = match sbr.sample_rate {
        16000 => &SBR_OFFSET[0],
        22050 => &SBR_OFFSET[1],
        24000 => &SBR_OFFSET[2],
        32000 => &SBR_OFFSET[3],
        44100 | 48000 | 64000 => &SBR_OFFSET[4],
        88200 | 96000 | 128000 | 176400 | 192000 => &SBR_OFFSET[5],
        _ => return Err(AVERROR_INVALIDDATA),
    };
    let temp: u32 = if sbr.sample_rate < 32000 {
        3000
    } else if sbr.sample_rate < 64000 {
        4000
    } else {
        5000
    };
    let start_min = ((temp << 7) + (sbr.sample_rate as u32 >> 1)) / sbr.sample_rate as u32;
    let stop_min = ((temp << 8) + (sbr.sample_rate as u32 >> 1)) / sbr.sample_rate as u32;
    sbr.k[0] = start_min as i32 + sbr_offset_ptr[spectrum.bs_start_freq as usize] as i32;

    if spectrum.bs_stop_freq < 14 {
        sbr.k[2] = stop_min as i32;
        let mut stop_dk = [0i16; 13];
        make_bands(&mut stop_dk, stop_min as i32, 64, 13);
        stop_dk.sort_unstable();
        for k in 0..spectrum.bs_stop_freq as usize {
            sbr.k[2] += stop_dk[k] as i32;
        }
    } else if spectrum.bs_stop_freq == 14 {
        sbr.k[2] = 2 * sbr.k[0];
    } else if spectrum.bs_stop_freq == 15 {
        sbr.k[2] = 3 * sbr.k[0];
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    sbr.k[2] = sbr.k[2].min(64);

    let max_qmf_subbands = if sbr.sample_rate <= 32000 {
        48
    } else if sbr.sample_rate == 44100 {
        35
    } else {
        32
    };
    if sbr.k[2] - sbr.k[0] > max_qmf_subbands {
        return Err(AVERROR_INVALIDDATA);
    }

    if spectrum.bs_freq_scale == 0 {
        let dk = spectrum.bs_alter_scale as i32 + 1;
        sbr.n_master = ((sbr.k[2] - sbr.k[0] + (dk & 2)) >> dk) << 1;
        check_n_master(sbr.n_master, spectrum.bs_xover_band as i32)?;
        for k in 1..=sbr.n_master as usize {
            sbr.f_master[k] = dk as u16;
        }
        let k2diff = sbr.k[2] - sbr.k[0] - sbr.n_master * dk;
        if k2diff < 0 {
            sbr.f_master[1] -= 1;
            sbr.f_master[2] -= (k2diff < -1) as u16;
        } else if k2diff != 0 {
            sbr.f_master[sbr.n_master as usize] += 1;
        }
        sbr.f_master[0] = sbr.k[0] as u16;
        for k in 1..=sbr.n_master as usize {
            sbr.f_master[k] += sbr.f_master[k - 1];
        }
    } else {
        let half_bands = 7 - spectrum.bs_freq_scale as i32;
        let two_regions = 49 * sbr.k[2] > 110 * sbr.k[0];
        sbr.k[1] = if two_regions { 2 * sbr.k[0] } else { sbr.k[2] };
        let num_bands_0 = ((half_bands as f32 * (sbr.k[1] as f32 / sbr.k[0] as f32).log2())
            .round_ties_even() as i32)
            * 2;
        if num_bands_0 <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut vk0 = [0i16; 49];
        vk0[0] = 0;
        make_bands(&mut vk0[1..], sbr.k[0], sbr.k[1], num_bands_0 as usize);
        vk0[1..1 + num_bands_0 as usize].sort_unstable();
        let vdk0_max = vk0[num_bands_0 as usize];
        vk0[0] = sbr.k[0] as i16;
        for k in 1..=num_bands_0 as usize {
            if vk0[k] <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            vk0[k] += vk0[k - 1];
        }
        if two_regions {
            let invwarp = if spectrum.bs_alter_scale != 0 {
                0.76923076923076923077f32
            } else {
                1.0f32
            };
            let num_bands_1 = ((half_bands as f32
                * invwarp
                * (sbr.k[2] as f32 / sbr.k[1] as f32).log2())
            .round_ties_even() as i32)
                * 2;
            let mut vk1 = [0i16; 49];
            make_bands(&mut vk1[1..], sbr.k[1], sbr.k[2], num_bands_1 as usize);
            let vdk1_min = *vk1[1..1 + num_bands_1 as usize].iter().min().unwrap();
            if vdk1_min < vdk0_max {
                vk1[1..1 + num_bands_1 as usize].sort_unstable();
                let change = (vdk0_max - vk1[1]).min((vk1[num_bands_1 as usize] - vk1[1]) >> 1);
                vk1[1] += change;
                vk1[num_bands_1 as usize] -= change;
            }
            vk1[1..1 + num_bands_1 as usize].sort_unstable();
            vk1[0] = sbr.k[1] as i16;
            for k in 1..=num_bands_1 as usize {
                if vk1[k] <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                vk1[k] += vk1[k - 1];
            }
            sbr.n_master = num_bands_0 + num_bands_1;
            check_n_master(sbr.n_master, spectrum.bs_xover_band as i32)?;
            let v0: Vec<u16> = vk0[..num_bands_0 as usize + 1].iter().map(|&v| v as u16).collect();
            sbr.f_master[..num_bands_0 as usize + 1].copy_from_slice(&v0);
            let v1: Vec<u16> = vk1[1..1 + num_bands_1 as usize].iter().map(|&v| v as u16).collect();
            sbr.f_master[num_bands_0 as usize + 1..num_bands_0 as usize + 1 + num_bands_1 as usize]
                .copy_from_slice(&v1);
        } else {
            sbr.n_master = num_bands_0;
            check_n_master(sbr.n_master, spectrum.bs_xover_band as i32)?;
            let v0: Vec<u16> = vk0[..num_bands_0 as usize + 1].iter().map(|&v| v as u16).collect();
            sbr.f_master[..num_bands_0 as usize + 1].copy_from_slice(&v0);
        }
    }
    Ok(())
}

/// High Frequency Generation - Patch Construction (14496-3 sp04 p216 fig. 4.46)
fn sbr_hf_calc_npatches(sbr: &mut SbrState) -> Result<(), i32> {
    let mut sb = 0i32;
    let mut last_k = -1i32;
    let mut last_msb = -1i32;
    let mut msb = sbr.k[0];
    let mut usb = sbr.kx[1];
    let goal_sb = ((1000 << 11) + (sbr.sample_rate >> 1)) / sbr.sample_rate;
    sbr.num_patches = 0;
    let mut k: i32;
    if goal_sb < sbr.kx[1] + sbr.m[1] {
        let mut ku = 0usize;
        while sbr.f_master[ku] < goal_sb as u16 {
            ku += 1;
        }
        k = ku as i32;
    } else {
        k = sbr.n_master;
    }
    loop {
        let mut odd = 0i32;
        if k == last_k && msb == last_msb {
            return Err(AVERROR_INVALIDDATA);
        }
        last_k = k;
        last_msb = msb;
        let mut i = k;
        while i == k || sb > (sbr.k[0] - 1 + msb - odd) {
            sb = sbr.f_master[i as usize] as i32;
            odd = (sb + sbr.k[0]) & 1;
            i -= 1;
        }
        if sbr.num_patches > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        let np = sbr.num_patches as usize;
        sbr.patch_num_subbands[np] = (sb - usb).max(0) as u8;
        sbr.patch_start_subband[np] = (sbr.k[0] - odd - sbr.patch_num_subbands[np] as i32) as u8;
        if sbr.patch_num_subbands[np] > 0 {
            usb = sb;
            msb = sb;
            sbr.num_patches += 1;
        } else {
            msb = sbr.kx[1];
        }
        if sbr.f_master[k as usize] as i32 - sb < 3 {
            k = sbr.n_master;
        }
        if sb == sbr.kx[1] + sbr.m[1] {
            break;
        }
    }
    if sbr.num_patches > 1 && sbr.patch_num_subbands[sbr.num_patches as usize - 1] < 3 {
        sbr.num_patches -= 1;
    }
    Ok(())
}

/// Derived Frequency Band Tables (14496-3 sp04 p197)
fn sbr_make_f_derived(sbr: &mut SbrState) -> Result<(), i32> {
    sbr.n[1] = sbr.n_master - sbr.spectrum_params.bs_xover_band as i32;
    sbr.n[0] = (sbr.n[1] + 1) >> 1;
    let xover = sbr.spectrum_params.bs_xover_band as usize;
    for k in 0..=sbr.n[1] as usize {
        sbr.f_tablehigh[k] = sbr.f_master[xover + k];
    }
    sbr.m[1] = sbr.f_tablehigh[sbr.n[1] as usize] as i32 - sbr.f_tablehigh[0] as i32;
    sbr.kx[1] = sbr.f_tablehigh[0] as i32;
    if sbr.kx[1] + sbr.m[1] > 64 {
        return Err(AVERROR_INVALIDDATA);
    }
    if sbr.kx[1] > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    sbr.f_tablelow[0] = sbr.f_tablehigh[0];
    let temp = sbr.n[1] & 1;
    for k in 1..=sbr.n[0] as usize {
        sbr.f_tablelow[k] = sbr.f_tablehigh[(2 * k) as usize - temp as usize];
    }
    sbr.n_q = (sbr.spectrum_params.bs_noise_bands as f32
        * (sbr.k[2] as f32 / sbr.kx[1] as f32).log2())
    .round_ties_even() as i32;
    sbr.n_q = sbr.n_q.max(1);
    if sbr.n_q > 5 {
        sbr.n_q = 1;
        return Err(AVERROR_INVALIDDATA);
    }
    sbr.f_tablenoise[0] = sbr.f_tablelow[0];
    let mut temp = 0usize;
    for k in 1..=sbr.n_q as usize {
        temp += (sbr.n[0] as usize - temp) / (sbr.n_q as usize + 1 - k);
        sbr.f_tablenoise[k] = sbr.f_tablelow[temp];
    }
    sbr_hf_calc_npatches(sbr)?;
    sbr_make_f_tablelim(sbr);
    sbr.data[0].f_indexnoise = 0;
    sbr.data[1].f_indexnoise = 0;
    Ok(())
}

fn sbr_reset(sbr: &mut SbrState) {
    let r = sbr_make_f_master(sbr).and_then(|_| sbr_make_f_derived(sbr));
    if r.is_err() {
        sbr.turnoff();
    }
}

/* ------------------------------------------------------------------ */
/* Grid / envelope / noise parsing                                     */
/* ------------------------------------------------------------------ */

static CEIL_LOG2: [i8; 6] = [0, 1, 2, 2, 3, 3];

fn get_bits1_vector(gb: &mut GetBitContext, vec: &mut [u8], elements: usize) {
    for v in vec.iter_mut().take(elements) {
        *v = gb.get_bits1() as u8;
    }
}

fn read_sbr_grid(
    sbr: &mut SbrState,
    gb: &mut GetBitContext,
    ch: usize,
    num_time_slots: i32,
) -> Result<(), i32> {
    let mut bs_pointer = 0i32;
    let mut abs_bord_trail = num_time_slots;
    let num_rel_lead;
    let num_rel_trail;
    let bs_num_env_old = sbr.data[ch].bs_num_env;
    let bs_frame_class;
    let bs_num_env;

    sbr.data[ch].bs_freq_res[0] = sbr.data[ch].bs_freq_res[sbr.data[ch].bs_num_env as usize];
    sbr.data[ch].bs_amp_res = sbr.bs_amp_res_header as u32;
    sbr.data[ch].t_env_num_env_old = sbr.data[ch].t_env[bs_num_env_old as usize];

    bs_frame_class = gb.get_bits(2) as u32;
    match bs_frame_class {
        0 => {
            // FIXFIX
            bs_num_env = 1 << gb.get_bits(2);
            if bs_num_env > if sbr.usac { 8 } else { 5 } {
                return Err(AVERROR_INVALIDDATA);
            }
            sbr.data[ch].bs_num_env = bs_num_env;
            num_rel_lead = sbr.data[ch].bs_num_env - 1;
            if sbr.data[ch].bs_num_env == 1 {
                sbr.data[ch].bs_amp_res = 0;
            }
            sbr.data[ch].t_env[0] = 0;
            sbr.data[ch].t_env[sbr.data[ch].bs_num_env as usize] = abs_bord_trail as u8;
            abs_bord_trail = (abs_bord_trail + (sbr.data[ch].bs_num_env >> 1)) / sbr.data[ch].bs_num_env;
            for i in 0..num_rel_lead {
                sbr.data[ch].t_env[i as usize + 1] = sbr.data[ch].t_env[i as usize] + abs_bord_trail as u8;
            }
            sbr.data[ch].bs_freq_res[1] = gb.get_bits1() as u8;
            for i in 1..sbr.data[ch].bs_num_env as usize {
                sbr.data[ch].bs_freq_res[i + 1] = sbr.data[ch].bs_freq_res[1];
            }
        }
        1 => {
            // FIXVAR
            abs_bord_trail += gb.get_bits(2) as i32;
            num_rel_trail = gb.get_bits(2) as i32;
            sbr.data[ch].bs_num_env = num_rel_trail + 1;
            sbr.data[ch].t_env[0] = 0;
            sbr.data[ch].t_env[sbr.data[ch].bs_num_env as usize] = abs_bord_trail as u8;
            for i in (1..=num_rel_trail as usize).rev() {
                sbr.data[ch].t_env[i] = sbr.data[ch].t_env[i + 1] - (2 * gb.get_bits(2) as u8 + 2);
            }
            bs_pointer = gb.get_bits(CEIL_LOG2[sbr.data[ch].bs_num_env as usize] as i32) as i32;
            for i in 0..sbr.data[ch].bs_num_env as usize {
                sbr.data[ch].bs_freq_res[sbr.data[ch].bs_num_env as usize - i] = gb.get_bits1() as u8;
            }
        }
        2 => {
            // VARFIX
            sbr.data[ch].t_env[0] = gb.get_bits(2) as u8;
            num_rel_lead = gb.get_bits(2) as i32;
            sbr.data[ch].bs_num_env = num_rel_lead + 1;
            sbr.data[ch].t_env[sbr.data[ch].bs_num_env as usize] = abs_bord_trail as u8;
            for i in 0..num_rel_lead as usize {
                sbr.data[ch].t_env[i + 1] = sbr.data[ch].t_env[i] + (2 * gb.get_bits(2) as u8 + 2);
            }
            bs_pointer = gb.get_bits(CEIL_LOG2[sbr.data[ch].bs_num_env as usize] as i32) as i32;
            let nenv = sbr.data[ch].bs_num_env as usize;
            let mut tmp = [0u8; 9];
            get_bits1_vector(gb, &mut tmp[..nenv], nenv);
            for i in 0..nenv {
                sbr.data[ch].bs_freq_res[i + 1] = tmp[i];
            }
        }
        _ => {
            // VARVAR
            sbr.data[ch].t_env[0] = gb.get_bits(2) as u8;
            abs_bord_trail += gb.get_bits(2) as i32;
            num_rel_lead = gb.get_bits(2) as i32;
            num_rel_trail = gb.get_bits(2) as i32;
            bs_num_env = num_rel_lead + num_rel_trail + 1;
            if bs_num_env > 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            if bs_num_env < 1 || num_rel_trail < 0 || num_rel_trail >= bs_num_env {
                return Err(AVERROR_INVALIDDATA);
            }
            sbr.data[ch].bs_num_env = bs_num_env;
            sbr.data[ch].t_env[sbr.data[ch].bs_num_env as usize] = abs_bord_trail as u8;
            for i in 0..num_rel_lead as usize {
                sbr.data[ch].t_env[i + 1] = sbr.data[ch].t_env[i] + (2 * gb.get_bits(2) as u8 + 2);
            }
            for i in (bs_num_env as usize - num_rel_trail as usize..=bs_num_env as usize - 1).rev() {
                sbr.data[ch].t_env[i] = sbr.data[ch].t_env[i + 1] - (2 * gb.get_bits(2) as u8 + 2);
            }
            bs_pointer = gb.get_bits(CEIL_LOG2[sbr.data[ch].bs_num_env as usize] as i32) as i32;
            let nenv = sbr.data[ch].bs_num_env as usize;
            let mut tmp = [0u8; 9];
            get_bits1_vector(gb, &mut tmp[..nenv], nenv);
            for i in 0..nenv {
                sbr.data[ch].bs_freq_res[i + 1] = tmp[i];
            }
        }
    }
    sbr.data[ch].bs_frame_class = bs_frame_class;

    if bs_pointer > sbr.data[ch].bs_num_env + 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 1..=sbr.data[ch].bs_num_env as usize {
        if sbr.data[ch].t_env[i - 1] >= sbr.data[ch].t_env[i] {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    sbr.data[ch].bs_num_noise = (sbr.data[ch].bs_num_env > 1) as i32 + 1;
    sbr.data[ch].t_q[0] = sbr.data[ch].t_env[0];
    sbr.data[ch].t_q[sbr.data[ch].bs_num_noise as usize] =
        sbr.data[ch].t_env[sbr.data[ch].bs_num_env as usize];
    if sbr.data[ch].bs_num_noise > 1 {
        let idx;
        if sbr.data[ch].bs_frame_class == 0 {
            idx = sbr.data[ch].bs_num_env >> 1;
        } else if sbr.data[ch].bs_frame_class & 1 != 0 {
            idx = sbr.data[ch].bs_num_env - (bs_pointer - 1).max(1);
        } else if bs_pointer == 0 {
            idx = 1;
        } else if bs_pointer == 1 {
            idx = sbr.data[ch].bs_num_env - 1;
        } else {
            idx = bs_pointer - 1;
        }
        sbr.data[ch].t_q[1] = sbr.data[ch].t_env[idx as usize];
    }
    sbr.data[ch].e_a[0] = -((sbr.data[ch].e_a[1] != bs_num_env_old) as i32);
    sbr.data[ch].e_a[1] = -1;
    if sbr.data[ch].bs_frame_class & 1 != 0 && bs_pointer != 0 {
        sbr.data[ch].e_a[1] = sbr.data[ch].bs_num_env + 1 - bs_pointer;
    } else if sbr.data[ch].bs_frame_class == 2 && bs_pointer > 1 {
        sbr.data[ch].e_a[1] = bs_pointer - 1;
    }
    Ok(())
}

fn copy_sbr_grid(dst: &mut SbrData, src: &SbrData) {
    dst.bs_freq_res[0] = dst.bs_freq_res[dst.bs_num_env as usize];
    dst.t_env_num_env_old = dst.t_env[dst.bs_num_env as usize];
    dst.e_a[0] = -((dst.e_a[1] != dst.bs_num_env) as i32);
    dst.bs_freq_res[1..].copy_from_slice(&src.bs_freq_res[1..]);
    dst.t_env = src.t_env;
    dst.t_q = src.t_q;
    dst.bs_num_env = src.bs_num_env;
    dst.bs_amp_res = src.bs_amp_res;
    dst.bs_num_noise = src.bs_num_noise;
    dst.bs_frame_class = src.bs_frame_class;
    dst.e_a[1] = src.e_a[1];
}

fn read_sbr_dtdf(sbr: &mut SbrState, gb: &mut GetBitContext, ch: usize) {
    if sbr.usac {
        let nenv = sbr.data[ch].bs_num_env as usize;
        let nnoise = sbr.data[ch].bs_num_noise as usize;
        sbr.data[ch].bs_df_env[0] = 0;
        get_bits1_vector(gb, &mut sbr.data[ch].bs_df_env[1..], nenv - 1);
        sbr.data[ch].bs_df_noise[0] = 0;
        get_bits1_vector(gb, &mut sbr.data[ch].bs_df_noise[1..], nnoise - 1);
    } else {
        let nenv = sbr.data[ch].bs_num_env as usize;
        let nnoise = sbr.data[ch].bs_num_noise as usize;
        let mut tmp = [0u8; 9];
        get_bits1_vector(gb, &mut tmp[..nenv], nenv);
        sbr.data[ch].bs_df_env[..nenv].copy_from_slice(&tmp[..nenv]);
        let mut tmpn = [0u8; 2];
        get_bits1_vector(gb, &mut tmpn[..nnoise], nnoise);
        sbr.data[ch].bs_df_noise[..nnoise].copy_from_slice(&tmpn[..nnoise]);
    }
}

fn read_sbr_invf(sbr: &mut SbrState, gb: &mut GetBitContext, ch: usize) {
    sbr.data[ch].bs_invf_mode[1] = sbr.data[ch].bs_invf_mode[0];
    let nq = sbr.n_q as usize;
    for i in 0..nq {
        sbr.data[ch].bs_invf_mode[0][i] = gb.get_bits(2) as u8;
    }
}

fn read_sbr_envelope(sbr: &mut SbrState, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
    let vlcs = sbr_vlcs();
    let delta = (ch == 1 && sbr.bs_coupling == 1) as i32 + 1;
    let odd = sbr.n[1] & 1;
    let (bits, t_huff, f_huff) = if sbr.bs_coupling != 0 && ch == 1 {
        if sbr.data[ch].bs_amp_res != 0 {
            (5, T_HUFFMAN_ENV_BAL_3_0DB, F_HUFFMAN_ENV_BAL_3_0DB)
        } else {
            (6, T_HUFFMAN_ENV_BAL_1_5DB, F_HUFFMAN_ENV_BAL_1_5DB)
        }
    } else if sbr.data[ch].bs_amp_res != 0 {
        (6, T_HUFFMAN_ENV_3_0DB, F_HUFFMAN_ENV_3_0DB)
    } else {
        (7, T_HUFFMAN_ENV_1_5DB, F_HUFFMAN_ENV_1_5DB)
    };
    for i in 0..sbr.data[ch].bs_num_env as usize {
        if sbr.data[ch].bs_df_env[i] != 0 {
            if sbr.data[ch].bs_freq_res[i + 1] == sbr.data[ch].bs_freq_res[i] {
                for j in 0..sbr.n[sbr.data[ch].bs_freq_res[i + 1] as usize] as usize {
                    let v = sbr.data[ch].env_facs_q[i][j] as i32 + delta * vlcs.tab[t_huff].decode(gb);
                    sbr.data[ch].env_facs_q[i + 1][j] = v as u8;
                    if sbr.data[ch].env_facs_q[i + 1][j] > 127 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            } else if sbr.data[ch].bs_freq_res[i + 1] != 0 {
                for j in 0..sbr.n[sbr.data[ch].bs_freq_res[i + 1] as usize] as usize {
                    let k = ((j as i32 + odd) >> 1) as usize;
                    let v = sbr.data[ch].env_facs_q[i][k] as i32 + delta * vlcs.tab[t_huff].decode(gb);
                    sbr.data[ch].env_facs_q[i + 1][j] = v as u8;
                    if sbr.data[ch].env_facs_q[i + 1][j] > 127 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            } else {
                for j in 0..sbr.n[sbr.data[ch].bs_freq_res[i + 1] as usize] as usize {
                    let k = if j != 0 { 2 * j - odd as usize } else { 0 };
                    let v = sbr.data[ch].env_facs_q[i][k] as i32 + delta * vlcs.tab[t_huff].decode(gb);
                    sbr.data[ch].env_facs_q[i + 1][j] = v as u8;
                    if sbr.data[ch].env_facs_q[i + 1][j] > 127 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        } else {
            sbr.data[ch].env_facs_q[i + 1][0] = (delta * gb.get_bits(bits) as i32) as u8;
            for j in 1..sbr.n[sbr.data[ch].bs_freq_res[i + 1] as usize] as usize {
                let v = sbr.data[ch].env_facs_q[i + 1][j - 1] as i32
                    + delta * vlcs.tab[f_huff].decode(gb);
                sbr.data[ch].env_facs_q[i + 1][j] = v as u8;
                if sbr.data[ch].env_facs_q[i + 1][j] > 127 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
    }
    let nenv = sbr.data[ch].bs_num_env as usize;
    sbr.data[ch].env_facs_q[0] = sbr.data[ch].env_facs_q[nenv];
    Ok(())
}

fn read_sbr_noise(sbr: &mut SbrState, gb: &mut GetBitContext, ch: usize) -> Result<(), i32> {
    let vlcs = sbr_vlcs();
    let delta = (ch == 1 && sbr.bs_coupling == 1) as i32 + 1;
    let (t_huff, f_huff) = if sbr.bs_coupling != 0 && ch == 1 {
        (T_HUFFMAN_NOISE_BAL_3_0DB, F_HUFFMAN_ENV_BAL_3_0DB)
    } else {
        (T_HUFFMAN_NOISE_3_0DB, F_HUFFMAN_ENV_3_0DB)
    };
    for i in 0..sbr.data[ch].bs_num_noise as usize {
        if sbr.data[ch].bs_df_noise[i] != 0 {
            for j in 0..sbr.n_q as usize {
                let v = sbr.data[ch].noise_facs_q[i][j] as i32 + delta * vlcs.tab[t_huff].decode(gb);
                sbr.data[ch].noise_facs_q[i + 1][j] = v as u8;
                if sbr.data[ch].noise_facs_q[i + 1][j] > 30 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        } else {
            sbr.data[ch].noise_facs_q[i + 1][0] = (delta * gb.get_bits(5) as i32) as u8;
            for j in 1..sbr.n_q as usize {
                let v = sbr.data[ch].noise_facs_q[i + 1][j - 1] as i32
                    + delta * vlcs.tab[f_huff].decode(gb);
                sbr.data[ch].noise_facs_q[i + 1][j] = v as u8;
                if sbr.data[ch].noise_facs_q[i + 1][j] > 30 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
    }
    let nn = sbr.data[ch].bs_num_noise as usize;
    sbr.data[ch].noise_facs_q[0] = sbr.data[ch].noise_facs_q[nn];
    Ok(())
}

fn read_sbr_extension(
    sbr: &mut SbrState,
    gb: &mut GetBitContext,
    bs_extension_id: u32,
    num_bits_left: &mut i32,
    ps_allowed: bool,
    ps_found: &mut bool,
) {
    match bs_extension_id {
        2 => {
            // EXTENSION_ID_PS
            if !ps_allowed {
                gb.skip_bits_long(*num_bits_left);
                *num_bits_left = 0;
            } else {
                let used = crate::aacps::ps_read_data(gb, &mut sbr.ps, *num_bits_left);
                *num_bits_left -= used;
                *ps_found = true;
            }
        }
        _ => {
            gb.skip_bits_long(*num_bits_left);
            *num_bits_left = 0;
        }
    }
}

fn read_sbr_single_channel_element(
    sbr: &mut SbrState,
    gb: &mut GetBitContext,
    num_time_slots: i32,
) -> Result<(), i32> {
    if gb.get_bits1() != 0 {
        gb.skip_bits(4);
    }
    read_sbr_grid(sbr, gb, 0, num_time_slots)?;
    read_sbr_dtdf(sbr, gb, 0);
    read_sbr_invf(sbr, gb, 0);
    read_sbr_envelope(sbr, gb, 0)?;
    read_sbr_noise(sbr, gb, 0)?;
    sbr.data[0].bs_add_harmonic_flag = gb.get_bits1();
    if sbr.data[0].bs_add_harmonic_flag != 0 {
        let n1 = sbr.n[1] as usize;
        let mut tmp = [0u8; 48];
        get_bits1_vector(gb, &mut tmp[..n1], n1);
        sbr.data[0].bs_add_harmonic[..n1].copy_from_slice(&tmp[..n1]);
    }
    Ok(())
}

fn read_sbr_channel_pair_element(
    sbr: &mut SbrState,
    gb: &mut GetBitContext,
    num_time_slots: i32,
) -> Result<(), i32> {
    if gb.get_bits1() != 0 {
        gb.skip_bits(8);
    }
    sbr.bs_coupling = gb.get_bits1();
    if sbr.bs_coupling != 0 {
        read_sbr_grid(sbr, gb, 0, num_time_slots)?;
        let src = sbr.data[0].clone();
        copy_sbr_grid(&mut sbr.data[1], &src);
        read_sbr_dtdf(sbr, gb, 0);
        read_sbr_dtdf(sbr, gb, 1);
        read_sbr_invf(sbr, gb, 0);
        sbr.data[1].bs_invf_mode[1] = sbr.data[1].bs_invf_mode[0];
        sbr.data[1].bs_invf_mode[0] = sbr.data[0].bs_invf_mode[0];
        read_sbr_envelope(sbr, gb, 0)?;
        read_sbr_noise(sbr, gb, 0)?;
        read_sbr_envelope(sbr, gb, 1)?;
        read_sbr_noise(sbr, gb, 1)?;
    } else {
        read_sbr_grid(sbr, gb, 0, num_time_slots)?;
        read_sbr_grid(sbr, gb, 1, num_time_slots)?;
        read_sbr_dtdf(sbr, gb, 0);
        read_sbr_dtdf(sbr, gb, 1);
        read_sbr_invf(sbr, gb, 0);
        read_sbr_invf(sbr, gb, 1);
        read_sbr_envelope(sbr, gb, 0)?;
        read_sbr_envelope(sbr, gb, 1)?;
        read_sbr_noise(sbr, gb, 0)?;
        read_sbr_noise(sbr, gb, 1)?;
    }
    for ch in 0..2 {
        sbr.data[ch].bs_add_harmonic_flag = gb.get_bits1();
        if sbr.data[ch].bs_add_harmonic_flag != 0 {
            let n1 = sbr.n[1] as usize;
            let mut tmp = [0u8; 48];
            get_bits1_vector(gb, &mut tmp[..n1], n1);
            sbr.data[ch].bs_add_harmonic[..n1].copy_from_slice(&tmp[..n1]);
        }
    }
    Ok(())
}

fn read_sbr_data(
    sbr: &mut SbrState,
    gb: &mut GetBitContext,
    id_aac: i32,
    num_time_slots: i32,
    ps_allowed: bool,
    ps_found: &mut bool,
) -> u32 {
    let cnt = gb.bits_left();
    sbr.id_aac = id_aac;
    sbr.ready_for_dequant = true;
    if id_aac == TYPE_SCE as i32 || id_aac == TYPE_CCE as i32 {
        if read_sbr_single_channel_element(sbr, gb, num_time_slots).is_err() {
            sbr.turnoff();
            return (cnt - gb.bits_left()) as u32;
        }
    } else if id_aac == TYPE_CPE as i32 {
        if read_sbr_channel_pair_element(sbr, gb, num_time_slots).is_err() {
            sbr.turnoff();
            return (cnt - gb.bits_left()) as u32;
        }
    } else {
        sbr.turnoff();
        return (cnt - gb.bits_left()) as u32;
    }
    if gb.get_bits1() != 0 {
        let mut num_bits_left = gb.get_bits(4) as i32;
        if num_bits_left == 15 {
            num_bits_left += gb.get_bits(8) as i32;
        }
        num_bits_left <<= 3;
        while num_bits_left > 7 {
            num_bits_left -= 2;
            let id = gb.get_bits(2);
            read_sbr_extension(sbr, gb, id, &mut num_bits_left, ps_allowed, ps_found);
        }
        if num_bits_left > 0 {
            gb.skip_bits(num_bits_left);
        }
    }
    (cnt - gb.bits_left()) as u32
}

/// `ff_sbr_decode_extension()`.
#[allow(clippy::too_many_arguments)]
pub fn sbr_decode_extension(
    sbr: &mut SbrState,
    gb_host: &mut GetBitContext,
    crc: bool,
    cnt: i32,
    id_aac: i32,
    fl960: bool,
    ps_allowed: i32,
    ps_found: &mut bool,
) -> Result<i32, i32> {
    let mut num_sbr_bits: u32 = 0;
    let num_time_slots = if fl960 { 15 } else { 16 };
    let mut gbc = gb_host.clone_ctx();
    let gb = &mut gbc;
    gb_host.skip_bits_long(cnt * 8 - 4);

    sbr.reset = false;
    if crc {
        gb.skip_bits(10);
        num_sbr_bits += 10;
    }
    sbr.kx[0] = sbr.kx[1];
    sbr.m[0] = sbr.m[1];
    sbr.kx_and_m_pushed = true;

    num_sbr_bits += 1;
    if gb.get_bits1() != 0 {
        num_sbr_bits += read_sbr_header(sbr, gb, false);
    }
    if sbr.reset {
        sbr_reset(sbr);
    }
    if sbr.start {
        num_sbr_bits += read_sbr_data(sbr, gb, id_aac, num_time_slots, ps_allowed != 0, ps_found);
    }
    let num_align_bits = ((cnt << 3) - 4 - num_sbr_bits as i32) & 7;
    let bytes_read = (num_sbr_bits as i32 + num_align_bits + 4) >> 3;
    if bytes_read > cnt {
        sbr.turnoff();
    }
    Ok(cnt)
}

/* ------------------------------------------------------------------ */
/* Dequantization                                                      */
/* ------------------------------------------------------------------ */

fn sbr_dequant(sbr: &mut SbrState, id_aac: i32) {
    const EXP2_TAB: [f32; 2] = [1.0, std::f32::consts::SQRT_2];
    if id_aac == TYPE_CPE as i32 && sbr.bs_coupling != 0 {
        let pan_offset = if sbr.data[0].bs_amp_res != 0 { 12 } else { 24 };
        for e in 1..=sbr.data[0].bs_num_env as usize {
            for k in 0..sbr.n[sbr.data[0].bs_freq_res[e] as usize] as usize {
                let (mut temp1, temp2);
                if sbr.data[0].bs_amp_res != 0 {
                    temp1 = exp2fi(sbr.data[0].env_facs_q[e][k] as i32 + 7);
                    temp2 = exp2fi(pan_offset - sbr.data[1].env_facs_q[e][k] as i32);
                } else {
                    temp1 = exp2fi((sbr.data[0].env_facs_q[e][k] as i32 >> 1) + 7)
                        * EXP2_TAB[(sbr.data[0].env_facs_q[e][k] & 1) as usize];
                    let v = pan_offset - sbr.data[1].env_facs_q[e][k] as i32;
                    temp2 = exp2fi(v >> 1) * EXP2_TAB[(v & 1) as usize];
                }
                if temp1 > 1E20 {
                    temp1 = 1.0;
                }
                let fac = temp1 / (1.0 + temp2);
                sbr.data[0].env_facs[e][k] = fac;
                sbr.data[1].env_facs[e][k] = fac * temp2;
            }
        }
        for e in 1..=sbr.data[0].bs_num_noise as usize {
            for k in 0..sbr.n_q as usize {
                let temp1 = exp2fi(NOISE_FLOOR_OFFSET - sbr.data[0].noise_facs_q[e][k] as i32 + 1);
                let temp2 = exp2fi(12 - sbr.data[1].noise_facs_q[e][k] as i32);
                let fac = temp1 / (1.0 + temp2);
                sbr.data[0].noise_facs[e][k] = fac;
                sbr.data[1].noise_facs[e][k] = fac * temp2;
            }
        }
    } else {
        let nch = if id_aac == TYPE_CPE as i32 { 2 } else { 1 };
        for ch in 0..nch {
            for e in 1..=sbr.data[ch].bs_num_env as usize {
                for k in 0..sbr.n[sbr.data[ch].bs_freq_res[e] as usize] as usize {
                    if sbr.data[ch].bs_amp_res != 0 {
                        sbr.data[ch].env_facs[e][k] = exp2fi(sbr.data[ch].env_facs_q[e][k] as i32 + 6);
                    } else {
                        sbr.data[ch].env_facs[e][k] = exp2fi((sbr.data[ch].env_facs_q[e][k] as i32 >> 1) + 6)
                            * EXP2_TAB[(sbr.data[ch].env_facs_q[e][k] & 1) as usize];
                    }
                    if sbr.data[ch].env_facs[e][k] > 1E20 {
                        sbr.data[ch].env_facs[e][k] = 1.0;
                    }
                }
            }
            for e in 1..=sbr.data[ch].bs_num_noise as usize {
                for k in 0..sbr.n_q as usize {
                    sbr.data[ch].noise_facs[e][k] = exp2fi(
                        NOISE_FLOOR_OFFSET - sbr.data[ch].noise_facs_q[e][k] as i32,
                    );
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* HF generation / adjustment                                          */
/* ------------------------------------------------------------------ */

fn sbr_hf_inverse_filter(
    x_low: &[[[f32; 2]; 40]; 32],
    k0: i32,
    alpha0: &mut [[f32; 2]; 64],
    alpha1: &mut [[f32; 2]; 64],
) {
    for k in 0..k0 as usize {
        let mut phi = [[[0f32; 2]; 2]; 3];
        autocorrelate(&x_low[k], &mut phi);
        let dk = phi[2][1][0] * phi[1][0][0]
            - (phi[1][1][0] * phi[1][1][0] + phi[1][1][1] * phi[1][1][1]) / 1.000001f32;
        if dk == 0.0 {
            alpha1[k][0] = 0.0;
            alpha1[k][1] = 0.0;
        } else {
            let temp_real = phi[0][0][0] * phi[1][1][0]
                - phi[0][0][1] * phi[1][1][1]
                - phi[0][1][0] * phi[1][0][0];
            let temp_im = phi[0][0][0] * phi[1][1][1]
                + phi[0][0][1] * phi[1][1][0]
                - phi[0][1][1] * phi[1][0][0];
            alpha1[k][0] = temp_real / dk;
            alpha1[k][1] = temp_im / dk;
        }
        if phi[1][0][0] == 0.0 {
            alpha0[k][0] = 0.0;
            alpha0[k][1] = 0.0;
        } else {
            let temp_real = phi[0][0][0] + alpha1[k][0] * phi[1][1][0] + alpha1[k][1] * phi[1][1][1];
            let temp_im = phi[0][0][1] + alpha1[k][1] * phi[1][1][0] - alpha1[k][0] * phi[1][1][1];
            alpha0[k][0] = -temp_real / phi[1][0][0];
            alpha0[k][1] = -temp_im / phi[1][0][0];
        }
        if alpha1[k][0] * alpha1[k][0] + alpha1[k][1] * alpha1[k][1] >= 16.0
            || alpha0[k][0] * alpha0[k][0] + alpha0[k][1] * alpha0[k][1] >= 16.0
        {
            alpha1[k] = [0.0; 2];
            alpha0[k] = [0.0; 2];
        }
    }
}

fn sbr_chirp(sbr: &mut SbrState, ch: usize) {
    const BW_TAB: [f32; 4] = [0.0, 0.75, 0.9, 0.98];
    for i in 0..sbr.n_q as usize {
        let mut new_bw;
        if sbr.data[ch].bs_invf_mode[0][i] as i32 + sbr.data[ch].bs_invf_mode[1][i] as i32 == 1 {
            new_bw = 0.6f32;
        } else {
            new_bw = BW_TAB[sbr.data[ch].bs_invf_mode[0][i] as usize];
        }
        if new_bw < sbr.data[ch].bw_array[i] {
            new_bw = 0.75f32 * new_bw + 0.25f32 * sbr.data[ch].bw_array[i];
        } else {
            new_bw = 0.90625f32 * new_bw + 0.09375f32 * sbr.data[ch].bw_array[i];
        }
        sbr.data[ch].bw_array[i] = if new_bw < 0.015625f32 { 0.0 } else { new_bw };
    }
}

fn sbr_gain_calc(sbr: &mut SbrState, ch: usize, e_a: [i32; 2]) {
    const LIMGAIN: [f32; 4] = [0.70795, 1.0, 1.41254, 10000000000.0];
    let kx = sbr.kx[1];
    for e in 0..sbr.data[ch].bs_num_env as usize {
        let delta = !(e as i32 == e_a[1] || e as i32 == e_a[0]);
        for kk in 0..sbr.n_lim as usize {
            let lo = (sbr.f_tablelim[kk] as i32 - kx) as usize;
            let hi = (sbr.f_tablelim[kk + 1] as i32 - kx) as usize;
            let mut sum = [0.0f32, 0.0f32];
            for m in lo..hi {
                let temp = sbr.e_origmapped[e][m] / (1.0 + sbr.q_mapped[e][m]);
                sbr.q_m[e][m] = (temp * sbr.q_mapped[e][m]).sqrt();
                sbr.s_m[e][m] = (temp * sbr.data[ch].s_indexmapped[e + 1][m] as f32).sqrt();
                if sbr.s_mapped[e][m] == 0 {
                    sbr.gain[e][m] = (sbr.e_origmapped[e][m]
                        / ((1.0 + sbr.e_curr[e][m]) * (1.0 + sbr.q_mapped[e][m] * delta as i32 as f32)))
                        .sqrt();
                } else {
                    sbr.gain[e][m] = (sbr.e_origmapped[e][m] * sbr.q_mapped[e][m]
                        / ((1.0 + sbr.e_curr[e][m]) * (1.0 + sbr.q_mapped[e][m])))
                        .sqrt();
                }
                sbr.gain[e][m] += f32::MIN_POSITIVE;
            }
            for m in lo..hi {
                sum[0] += sbr.e_origmapped[e][m];
                sum[1] += sbr.e_curr[e][m];
            }
            let mut gain_max = LIMGAIN[sbr.bs_limiter_gains as usize]
                * ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt();
            gain_max = gain_max.min(100000.0);
            for m in lo..hi {
                let q_m_max = sbr.q_m[e][m] * gain_max / sbr.gain[e][m];
                sbr.q_m[e][m] = sbr.q_m[e][m].min(q_m_max);
                sbr.gain[e][m] = sbr.gain[e][m].min(gain_max);
            }
            sum[0] = 0.0;
            sum[1] = 0.0;
            for m in lo..hi {
                sum[0] += sbr.e_origmapped[e][m];
                sum[1] += sbr.e_curr[e][m] * sbr.gain[e][m] * sbr.gain[e][m]
                    + sbr.s_m[e][m] * sbr.s_m[e][m]
                    + if delta && sbr.s_m[e][m] == 0.0 { sbr.q_m[e][m] * sbr.q_m[e][m] } else { 0.0 };
            }
            let mut gain_boost = ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt();
            gain_boost = gain_boost.min(1.584893192);
            for m in lo..hi {
                sbr.gain[e][m] *= gain_boost;
                sbr.q_m[e][m] *= gain_boost;
                sbr.s_m[e][m] *= gain_boost;
            }
        }
    }
}

fn sbr_hf_assemble(
    sbr: &mut SbrState,
    ch: usize,
    y1: &mut [[[f32; 2]; 64]; 38],
    x_high: &[[[f32; 2]; 40]; 64],
    e_a: [i32; 2],
) {
    const H_SMOOTH: [f32; 5] = [
        0.33333333333333,
        0.30150283239582,
        0.21816949906249,
        0.11516383427084,
        0.03183050093751,
    ];
    let h_sl = 4 * (sbr.bs_smoothing_mode == 0) as usize;
    let kx = sbr.kx[1] as usize;
    let m_max = sbr.m[1] as usize;
    let mut indexnoise = sbr.data[ch].f_indexnoise;
    let mut indexsine = sbr.data[ch].f_indexsine;

    let t_env0 = sbr.data[ch].t_env[0] as usize;
    if sbr.reset {
        for i in 0..h_sl {
            for j in 0..m_max {
                sbr.data[ch].g_temp[i + 2 * t_env0][j] = sbr.gain[0][j];
                sbr.data[ch].q_temp[i + 2 * t_env0][j] = sbr.q_m[0][j];
            }
        }
    } else if h_sl != 0 {
        let old = sbr.data[ch].t_env_num_env_old as usize;
        for i in 0..4 {
            sbr.data[ch].g_temp[i + 2 * t_env0] = sbr.data[ch].g_temp[i + 2 * old];
            sbr.data[ch].q_temp[i + 2 * t_env0] = sbr.data[ch].q_temp[i + 2 * old];
        }
    }
    for e in 0..sbr.data[ch].bs_num_env as usize {
        for i in 2 * sbr.data[ch].t_env[e] as usize..2 * sbr.data[ch].t_env[e + 1] as usize {
            for j in 0..m_max {
                sbr.data[ch].g_temp[h_sl + i][j] = sbr.gain[e][j];
                sbr.data[ch].q_temp[h_sl + i][j] = sbr.q_m[e][j];
            }
        }
    }
    for e in 0..sbr.data[ch].bs_num_env as usize {
        for i in 2 * sbr.data[ch].t_env[e] as usize..2 * sbr.data[ch].t_env[e + 1] as usize {
            let mut g_filt_tab = [0f32; 48];
            let mut q_filt_tab = [0f32; 48];
            let smoothing = h_sl != 0 && e as i32 != e_a[0] && e as i32 != e_a[1];
            if smoothing {
                let idx1 = i + h_sl;
                for m in 0..m_max {
                    let mut gf = 0f32;
                    let mut qf = 0f32;
                    for j in 0..=h_sl {
                        gf += sbr.data[ch].g_temp[idx1 - j][m] * H_SMOOTH[j];
                        qf += sbr.data[ch].q_temp[idx1 - j][m] * H_SMOOTH[j];
                    }
                    g_filt_tab[m] = gf;
                    q_filt_tab[m] = qf;
                }
            }
            if smoothing {
                hf_g_filt(&mut y1[i][kx..], &x_high[kx..], &g_filt_tab, m_max, i + ENVELOPE_ADJUSTMENT_OFFSET);
            } else {
                let g = sbr.data[ch].g_temp[i + h_sl];
                hf_g_filt(&mut y1[i][kx..], &x_high[kx..], &g, m_max, i + ENVELOPE_ADJUSTMENT_OFFSET);
            }
            let q_filt: [f32; 48] = if smoothing { q_filt_tab } else { sbr.data[ch].q_temp[i] };
            if e as i32 != e_a[0] && e as i32 != e_a[1] {
                let phi1 = 1.0 - 2.0 * (kx as i32 & 1) as f32;
                let (p0, p1) = match indexsine & 3 {
                    0 => (1.0f32, 0.0f32),
                    1 => (0.0f32, phi1),
                    2 => (-1.0f32, 0.0f32),
                    _ => (0.0f32, -phi1),
                };
                hf_apply_noise(&mut y1[i][kx..], &sbr.s_m[e], &q_filt, indexnoise, p0, p1, m_max);
            } else {
                let idx = (indexsine & 1) as usize;
                let a = 1 - ((indexsine + (kx as u32 & 1)) & 2) as i32;
                let b = (a ^ (-(idx as i32))) + idx as i32;
                let sm = sbr.s_m[e];
                let mut m = 0usize;
                while m + 1 < m_max {
                    y1[i][kx + m][idx] += sm[m] * a as f32;
                    y1[i][kx + m + 1][idx] += sm[m + 1] * b as f32;
                    m += 2;
                }
                if m_max & 1 != 0 {
                    y1[i][kx + m][idx] += sm[m] * a as f32;
                }
            }
            indexnoise = (indexnoise + m_max as u32) & 0x1ff;
            indexsine = (indexsine + 1) & 3;
        }
    }
    sbr.data[ch].f_indexnoise = indexnoise;
    sbr.data[ch].f_indexsine = indexsine;
}

fn sbr_mapping(sbr: &mut SbrState, ch: usize, e_a: [i32; 2]) -> Result<(), i32> {
    // memset(ch_data->s_indexmapped[1], 0, 7*sizeof(ch_data->s_indexmapped[1]))
    for row in sbr.data[ch].s_indexmapped[1..8].iter_mut() {
        *row = [0; 48];
    }
    let kx1 = sbr.kx[1] as usize;
    for e in 0..sbr.data[ch].bs_num_env as usize {
        let ilim = sbr.n[sbr.data[ch].bs_freq_res[e + 1] as usize] as usize;
        let table_is_high = sbr.data[ch].bs_freq_res[e + 1] != 0;
        let table: [u16; 49] = if table_is_high {
            sbr.f_tablehigh
        } else {
            let mut t = [0u16; 49];
            t[..25].copy_from_slice(&sbr.f_tablelow);
            t
        };
        if sbr.kx[1] as u16 != table[0] {
            sbr.turnoff();
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..ilim {
            for m in table[i] as usize..table[i + 1] as usize {
                sbr.e_origmapped[e][m - kx1] = sbr.data[ch].env_facs[e + 1][i];
            }
        }
        let k = ((sbr.data[ch].bs_num_noise > 1) && (sbr.data[ch].t_env[e] >= sbr.data[ch].t_q[1])) as usize;
        for i in 0..sbr.n_q as usize {
            for m in sbr.f_tablenoise[i] as usize..sbr.f_tablenoise[i + 1] as usize {
                sbr.q_mapped[e][m - kx1] = sbr.data[ch].noise_facs[k + 1][i];
            }
        }
        for i in 0..sbr.n[1] as usize {
            if sbr.data[ch].bs_add_harmonic_flag != 0 {
                let m_midpoint =
                    ((sbr.f_tablehigh[i] as usize + sbr.f_tablehigh[i + 1] as usize) >> 1) as usize;
                sbr.data[ch].s_indexmapped[e + 1][m_midpoint - kx1] = sbr.data[ch].bs_add_harmonic[i]
                    * ((e as i32 >= e_a[1] || sbr.data[ch].s_indexmapped[0][m_midpoint - kx1] == 1) as u8);
            }
        }
        for i in 0..ilim {
            let mut additional_sinusoid_present = false;
            for m in table[i] as usize..table[i + 1] as usize {
                if sbr.data[ch].s_indexmapped[e + 1][m - kx1] != 0 {
                    additional_sinusoid_present = true;
                    break;
                }
            }
            let lo = table[i] as usize - kx1;
            let hi = table[i + 1] as usize - kx1;
            for v in sbr.s_mapped[e][lo..hi].iter_mut() {
                *v = additional_sinusoid_present as u8;
            }
        }
    }
    sbr.data[ch].s_indexmapped[0] = sbr.data[ch].s_indexmapped[sbr.data[ch].bs_num_env as usize];
    Ok(())
}

fn sbr_env_estimate(sbr: &mut SbrState, ch: usize, x_high: &[[[f32; 2]; 40]; 64]) {
    let kx1 = sbr.kx[1] as usize;
    if sbr.bs_interpol_freq != 0 {
        for e in 0..sbr.data[ch].bs_num_env as usize {
            let recip_env_size =
                0.5f32 / (sbr.data[ch].t_env[e + 1] as i32 - sbr.data[ch].t_env[e] as i32) as f32;
            let ilb = sbr.data[ch].t_env[e] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
            let iub = sbr.data[ch].t_env[e + 1] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
            if ilb >= 40 {
                return;
            }
            for m in 0..sbr.m[1] as usize {
                let sum = sum_square(&x_high[m + kx1][ilb..iub]);
                sbr.e_curr[e][m] = sum * recip_env_size;
            }
        }
    } else {
        for e in 0..sbr.data[ch].bs_num_env as usize {
            let env_size = 2 * (sbr.data[ch].t_env[e + 1] as i32 - sbr.data[ch].t_env[e] as i32) as usize;
            let ilb = sbr.data[ch].t_env[e] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
            let iub = sbr.data[ch].t_env[e + 1] as usize * 2 + ENVELOPE_ADJUSTMENT_OFFSET;
            let table_is_high = sbr.data[ch].bs_freq_res[e + 1] != 0;
            let table: [u16; 49] = if table_is_high {
                sbr.f_tablehigh
            } else {
                let mut t = [0u16; 49];
                t[..25].copy_from_slice(&sbr.f_tablelow);
                t
            };
            if ilb >= 40 {
                return;
            }
            for p in 0..sbr.n[sbr.data[ch].bs_freq_res[e + 1] as usize] as usize {
                let mut sum = 0.0f32;
                let den = env_size * (table[p + 1] as usize - table[p] as usize);
                for k in table[p] as usize..table[p + 1] as usize {
                    sum += sum_square(&x_high[k][ilb..iub]);
                }
                sum /= den as f32;
                for k in table[p] as usize..table[p + 1] as usize {
                    sbr.e_curr[e][k - kx1] = sum;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* QMF filterbanks                                                     */
/* ------------------------------------------------------------------ */

fn sbr_qmf_analysis(
    mdct_ana: &TxMdct,
    x: &mut [f32; 1312],
    z: &mut [f32; 320],
    w: &mut [[[[f32; 2]; 32]; 32]; 2],
    buf_idx: usize,
    inp: &[f32],
    num_time_slots: i32,
) {
    let nb = num_time_slots as usize * 64;
    x.copy_within(nb..nb + (320 - 32), 0);
    x[288..288 + nb].copy_from_slice(&inp[..nb]);
    let mut xoff = 0usize;
    for i in 0..(num_time_slots * 2) as usize {
        for k in 0..320 {
            z[k] = SBR_QMF_WINDOW_DS[k] * x[xoff + 319 - k];
        }
        sum64x5(z);
        qmf_pre_shuffle(z);
        let shuffled: Vec<f32> = z[64..128].to_vec();
        let mut out = [0f32; 64];
        mdct_ana.imdct(&mut out, &shuffled);
        z[..64].copy_from_slice(&out);
        qmf_post_shuffle(&mut w[buf_idx][i], &z[..64]);
        xoff += 32;
    }
}

#[allow(clippy::too_many_arguments)]
fn sbr_qmf_synthesis(
    mdct: &TxMdct,
    out: &mut [f32],
    x: &[[[f32; 64]; 38]; 2],
    mdct_buf: &mut [[f32; 64]; 2],
    v0: &mut [f32; SBR_SYNTHESIS_BUF_SIZE],
    v_off: &mut i32,
    num_time_slots: i32,
    div: bool,
) {
    let window: &[f32; 640] = &SBR_QMF_WINDOW_US;
    let window_ds: &[f32; 320] = &SBR_QMF_WINDOW_DS;
    let step: i32 = if div { 64 } else { 128 };
    let mut out_off = 0usize;
    for i in 0..(num_time_slots * 2) as usize {
        if *v_off < step {
            let saved_samples = (1280 - 128) >> (div as usize);
            let src: Vec<f32> = v0[..saved_samples].to_vec();
            v0[SBR_SYNTHESIS_BUF_SIZE - saved_samples..].copy_from_slice(&src);
            *v_off = (SBR_SYNTHESIS_BUF_SIZE - saved_samples - step as usize) as i32;
        } else {
            *v_off -= step;
        }
        let voff = *v_off as usize;
        let v = &mut v0[voff..];
        if div {
            let mut xin = [0f32; 64];
            for n in 0..32 {
                xin[n] = -x[0][i][n];
                xin[32 + n] = x[1][i][31 - n];
            }
            mdct.imdct(&mut mdct_buf[0], &xin);
            qmf_deint_neg(v, &mdct_buf[0]);
        } else {
            let mut x1 = [0f32; 64];
            x1.copy_from_slice(&x[1][i]);
            neg_odd_64(&mut x1);
            let x0: Vec<f32> = x[0][i].to_vec();
            mdct.imdct(&mut mdct_buf[0], &x0);
            mdct.imdct(&mut mdct_buf[1], &x1);
            qmf_deint_bfly(v, &mdct_buf[1], &mdct_buf[0]);
        }
        let win: &[f32] = if div { window_ds } else { window };
        let chunk = if div { 32 } else { 64 };
        for k in 0..chunk {
            out[out_off + k] = v[k] * win[k];
        }
        let offsets = [192usize, 256, 448, 512, 704, 768, 960, 1024, 1216];
        let mut windex = chunk;
        for o in offsets {
            let vs = o >> (div as usize);
            for k in 0..chunk {
                out[out_off + k] = v[vs + k] * win[windex + k] + out[out_off + k];
            }
            windex += chunk;
        }
        out_off += chunk;
    }
}

fn sbr_lf_gen(
    sbr: &mut SbrState,
    x_low: &mut [[[f32; 2]; 40]; 32],
    w: &[[[[f32; 2]; 32]; 32]; 2],
    buf_idx: usize,
    num_time_slots: i32,
) {
    let t_hf_gen = 8usize;
    let i_f = num_time_slots as usize * 2;
    for x in x_low.iter_mut() {
        *x = [[0.0; 2]; 40];
    }
    for k in 0..sbr.kx[1] as usize {
        for i in t_hf_gen..i_f + t_hf_gen {
            x_low[k][i][0] = w[buf_idx][i - t_hf_gen][k][0];
            x_low[k][i][1] = w[buf_idx][i - t_hf_gen][k][1];
        }
    }
    let buf_idx2 = 1 - buf_idx;
    for k in 0..sbr.kx[0] as usize {
        for i in 0..t_hf_gen {
            x_low[k][i][0] = w[buf_idx2][i + i_f - t_hf_gen][k][0];
            x_low[k][i][1] = w[buf_idx2][i + i_f - t_hf_gen][k][1];
        }
    }
}

fn sbr_hf_gen(
    sbr: &mut SbrState,
    x_high: &mut [[[f32; 2]; 40]; 64],
    x_low: &[[[f32; 2]; 40]; 32],
    alpha0: &[[f32; 2]; 64],
    alpha1: &[[f32; 2]; 64],
    bw_array: &[f32; 5],
    t_env: &[u8; 9],
    bs_num_env: i32,
) -> Result<(), i32> {
    let mut g = 0i32;
    let mut k = sbr.kx[1] as usize;
    for j in 0..sbr.num_patches as usize {
        for xx in 0..sbr.patch_num_subbands[j] as usize {
            let p = sbr.patch_start_subband[j] as usize + xx;
            while g <= sbr.n_q && k >= sbr.f_tablenoise[g as usize] as usize {
                g += 1;
            }
            g -= 1;
            if g < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            hf_gen(
                &mut x_high[k],
                &x_low[p],
                alpha0[p],
                alpha1[p],
                bw_array[g as usize],
                2 * t_env[0] as usize,
                2 * t_env[bs_num_env as usize] as usize,
            );
            k += 1;
        }
    }
    if k < (sbr.m[1] + sbr.kx[1]) as usize {
        for i in k..64 {
            x_high[i] = [[0.0; 2]; 40];
        }
    }
    Ok(())
}

fn sbr_x_gen(
    sbr: &mut SbrState,
    x: &mut [[[f32; 64]; 38]; 2],
    y0: &[[[f32; 2]; 64]; 38],
    y1: &[[[f32; 2]; 64]; 38],
    x_low: &[[[f32; 2]; 40]; 32],
    ch: usize,
    num_time_slots: i32,
) {
    let i_f = num_time_slots as usize * 2;
    let i_temp = (2 * sbr.data[ch].t_env_num_env_old as usize)
        .saturating_sub(i_f)
        .max(0);
    *x = [[[0.0; 64]; 38]; 2];
    let mut k = 0usize;
    while k < sbr.kx[0] as usize {
        for i in 0..i_temp {
            x[0][i][k] = x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][0];
            x[1][i][k] = x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][1];
        }
        k += 1;
    }
    while k < (sbr.kx[0] + sbr.m[0]) as usize {
        for i in 0..i_temp {
            x[0][i][k] = y0[i + i_f][k][0];
            x[1][i][k] = y0[i + i_f][k][1];
        }
        k += 1;
    }
    k = 0;
    while k < sbr.kx[1] as usize {
        for i in i_temp..38 {
            x[0][i][k] = x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][0];
            x[1][i][k] = x_low[k][i + ENVELOPE_ADJUSTMENT_OFFSET][1];
        }
        k += 1;
    }
    while k < (sbr.kx[1] + sbr.m[1]) as usize {
        for i in i_temp..i_f {
            x[0][i][k] = y1[i][k][0];
            x[1][i][k] = y1[i][k][1];
        }
        k += 1;
    }
}

/* ------------------------------------------------------------------ */
/* Repeat (drain)                                                      */
/* ------------------------------------------------------------------ */

pub fn sbr_repeat(sbr: &mut SbrState, id_aac: i32, num_time_slots: i32) {
    if !sbr.start || sbr.id_aac != id_aac {
        return;
    }
    sbr.reset = false;
    let nch = (id_aac == TYPE_CPE as i32) as usize + 1;
    for ch in 0..nch {
        let old = sbr.data[ch].bs_num_env;
        sbr.data[ch].bs_invf_mode[1] = sbr.data[ch].bs_invf_mode[0];
        sbr.data[ch].bs_freq_res[0] = sbr.data[ch].bs_freq_res[old as usize];
        sbr.data[ch].bs_freq_res[1] = sbr.data[ch].bs_freq_res[old as usize];
        sbr.data[ch].t_env_num_env_old = sbr.data[ch].t_env[old as usize];
        if old > 1 {
            let src = sbr.data[ch].env_facs_q[old as usize];
            sbr.data[ch].env_facs_q[1] = src;
        }
        if sbr.data[ch].bs_num_noise > 1 {
            let src = sbr.data[ch].noise_facs_q[sbr.data[ch].bs_num_noise as usize];
            sbr.data[ch].noise_facs_q[1] = src;
        }
        sbr.data[ch].bs_num_env = 1;
        sbr.data[ch].bs_num_noise = 1;
        sbr.data[ch].bs_frame_class = 0;
        let t = (sbr.data[ch].t_env_num_env_old as i32 - num_time_slots).max(0) as u8;
        sbr.data[ch].t_env[0] = t;
        sbr.data[ch].t_q[0] = t;
        sbr.data[ch].t_env[1] = num_time_slots as u8;
        sbr.data[ch].t_q[1] = num_time_slots as u8;
        sbr.data[ch].e_a[0] = -((sbr.data[ch].e_a[1] != old) as i32);
        sbr.data[ch].e_a[1] = -1;
    }
    sbr.ready_for_dequant = true;
    crate::aacps::ps_repeat(&mut sbr.ps, num_time_slots);
}

/* ------------------------------------------------------------------ */
/* Apply                                                               */
/* ------------------------------------------------------------------ */

#[allow(clippy::too_many_arguments)]
pub fn sbr_apply(
    sbr: &mut SbrState,
    id_aac: i32,
    fl960: bool,
    downsampled: bool,
    ps: bool,
    ch: &mut [SingleChannelElement; 2],
) {
    let num_time_slots = if fl960 { 15 } else { 16 };
    let nch_in = if id_aac == TYPE_CPE as i32 { 2 } else { 1 };


    if id_aac != sbr.id_aac {
        sbr.turnoff();
    }
    if sbr.start && !sbr.ready_for_dequant {
        sbr.turnoff();
    }
    if !sbr.kx_and_m_pushed {
        sbr.kx[0] = sbr.kx[1];
        sbr.m[0] = sbr.m[1];
    } else {
        sbr.kx_and_m_pushed = false;
    }
    if sbr.start {
        sbr_dequant(sbr, id_aac);
        sbr.ready_for_dequant = false;
    }
    let mut nch = nch_in;
    for c in 0..nch_in as usize {
        let inp: Vec<f32> = ch[c].output[..1024].to_vec();
        let mut xbuf = sbr.data[c].analysis_filterbank_samples;
        let mut z = [0f32; 320];
        let mut w = sbr.data[c].w;
        sbr_qmf_analysis(
            &sbr.mdct_ana,
            &mut xbuf,
            &mut z,
            &mut w,
            sbr.data[c].ypos as usize,
            &inp,
            num_time_slots,
        );
        sbr.data[c].analysis_filterbank_samples = xbuf;
        sbr.data[c].w = w;
        let mut x_low = [[[0f32; 2]; 40]; 32];
        let wcopy = sbr.data[c].w;
        sbr_lf_gen(sbr, &mut x_low, &wcopy, sbr.data[c].ypos as usize, num_time_slots);
        sbr.data[c].ypos ^= 1;
        if sbr.start {
            let mut alpha0 = [[0f32; 2]; 64];
            let mut alpha1 = [[0f32; 2]; 64];
            sbr_hf_inverse_filter(&x_low, sbr.k[0], &mut alpha0, &mut alpha1);
            sbr.alpha0 = alpha0;
            sbr.alpha1 = alpha1;
            sbr_chirp(sbr, c);
            let bw = sbr.data[c].bw_array;
            let t_env = sbr.data[c].t_env;
            let nenv = sbr.data[c].bs_num_env;
            let alpha0 = sbr.alpha0;
            let alpha1 = sbr.alpha1;
            let mut x_high = sbr.x_high;
            let r = sbr_hf_gen(sbr, &mut x_high, &x_low, &alpha0, &alpha1, &bw, &t_env, nenv);
            sbr.x_high = x_high;
            if r.is_ok() {
                let e_a = sbr.data[c].e_a;
                if sbr_mapping(sbr, c, e_a).is_ok() {
                    let xh = sbr.x_high;
                    sbr_env_estimate(sbr, c, &xh);
                    sbr_gain_calc(sbr, c, e_a);
                    let ypos = sbr.data[c].ypos as usize;
                    let mut y1 = sbr.data[c].y[ypos];
                    let xhc = sbr.x_high;
                    sbr_hf_assemble(sbr, c, &mut y1, &xhc, e_a);
                    sbr.data[c].y[ypos] = y1;
                }
            }
        }
        let ypos = sbr.data[c].ypos as usize;
        let y0 = sbr.data[c].y[1 - ypos];
        let y1 = sbr.data[c].y[ypos];
        let mut xsyn = [[[0f32; 64]; 38]; 2];
        sbr_x_gen(sbr, &mut xsyn, &y0, &y1, &x_low, c, num_time_slots);
        sbr.x[c] = xsyn;
    }
    if ps {
        if sbr.ps.common.start {
            let mut x0 = sbr.x[0];
            let mut x1 = sbr.x[1];
            crate::aacps::ps_apply(&mut sbr.ps, &mut x0, &mut x1, (sbr.kx[1] + sbr.m[1]) as usize);
            sbr.x[0] = x0;
            sbr.x[1] = x1;
        } else {
            sbr.x[1] = sbr.x[0];
        }
        nch = 2;
    }
    let mut mdct_buf = [[0f32; 64]; 2];
    for c in 0..nch as usize {
        let mut out = [0f32; 2048];
        let mut v0 = sbr.data[c].synthesis_filterbank_samples;
        let mut voff = sbr.data[c].synthesis_filterbank_samples_offset;
        sbr_qmf_synthesis(
            &sbr.mdct,
            &mut out,
            &sbr.x[c],
            &mut mdct_buf,
            &mut v0,
            &mut voff,
            num_time_slots,
            downsampled,
        );
        sbr.data[c].synthesis_filterbank_samples = v0;
        sbr.data[c].synthesis_filterbank_samples_offset = voff;
        let count = if downsampled { 1024 } else { 2048 };
        ch[c].output[..count].copy_from_slice(&out[..count]);
    }
}
