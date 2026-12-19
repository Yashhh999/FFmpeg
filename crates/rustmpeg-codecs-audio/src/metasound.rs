//! MetaSound decoder - literal port of `libavcodec/metasound.c` on top of the
//! shared TwinVQ core (`libavcodec/twinvq.c`) with the mode tables from
//! `libavcodec/metasound_data.h`.
//!
//! Float-exactness notes:
//! * the inverse MDCT is `tx::Imdct` (the literal `ff_tx_mdct_inv` C codelet),
//!   initialised with the same float-rounded scale as C;
//! * `twinvq_mulawinv` keeps the C type promotions (the `exp`/`log` calls are
//!   the double versions, the surrounding multiply is float);
//! * `2 * cos(lsp)` and the PPC `log2`/`powf` calls follow the C prototypes
//!   (`cos`/`log2` double, `powf` float) with explicit casts.
//!
//! Output is `AV_SAMPLE_FMT_FLTP` (one plane per channel), exactly like the C
//! decoder.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

use crate::metasound_tables as MT;
use crate::sinewin::ff_sine_windows;
use crate::tx::Imdct;
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_METASOUND;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const FT_SHORT: usize = 0;
const FT_MEDIUM: usize = 1;
const FT_LONG: usize = 2;
const FT_PPC: usize = 3;

const CHANNELS_MAX: usize = 2;
const SUBBLOCKS_MAX: usize = 16;
const PPC_SHAPE_CB_SIZE: usize = 64;
const PPC_SHAPE_LEN_MAX: usize = 60;
const LSP_COEFS_MAX: usize = 20;
const LSP_SPLIT_MAX: usize = 4;
const MAX_FRAMES_PER_PACKET: usize = 2;

const AMP_MAX: f32 = 13000.0;
const SUB_AMP_MAX: f32 = 4500.0;
const MULAW_MU: f32 = 100.0;
const GAIN_BITS: usize = 8;
const SUB_GAIN_BITS: usize = 5;
const WINDOW_TYPE_BITS: usize = 4;
const PGAIN_MU: f32 = 200.0;

/// `ff_twinvq_wtype_to_ftype_table`.
const WTYPE_TO_FTYPE: [usize; 9] = [
    FT_LONG, FT_LONG, FT_SHORT, FT_LONG, FT_MEDIUM, FT_LONG, FT_LONG, FT_MEDIUM, FT_MEDIUM,
];
/// `wtype_to_wsize` (twinvq.c).
const WTYPE_TO_WSIZE: [usize; 9] = [0, 0, 2, 2, 2, 1, 0, 1, 1];

/// `TwinVQFrameMode`.
#[derive(Clone, Copy)]
pub struct FrameMode {
    pub sub: usize,
    pub bark_tab: &'static [u16],
    pub bark_env_size: usize,
    pub bark_cb: &'static [i16],
    pub bark_n_coef: usize,
    pub bark_n_bit: usize,
    pub cb0: &'static [i16],
    pub cb1: &'static [i16],
    pub cb_len_read: usize,
}

/// `TwinVQModeTab`.
#[derive(Clone, Copy)]
pub struct ModeTab {
    pub fmode: [FrameMode; 3],
    pub size: usize,
    pub n_lsp: usize,
    pub lsp_cb: &'static [f32],
    pub lsp_bit0: usize,
    pub lsp_bit1: usize,
    pub lsp_bit2: usize,
    pub lsp_split: usize,
    pub ppc_shape_cb: &'static [i16],
    pub ppc_period_bit: usize,
    pub ppc_shape_bit: usize,
    pub ppc_shape_len: usize,
    pub pgain_bit: usize,
    pub peak_per2wid: usize,
}

/// Bitstream layout derived by `init_bitstream_params`.
#[derive(Clone)]
struct BitstreamParams {
    n_div: [usize; 4],
    permut: [Vec<i16>; 4],
    length: [[u8; 2]; 4],
    length_change: [u8; 4],
    /// `bits_main_spec[0/1][ftype][second_part]`.
    bits_main_spec: [[[u8; 2]; 4]; 2],
    bits_main_spec_change: [usize; 4],
}

/// `TwinVQFrameData`.
#[derive(Clone)]
struct FrameData {
    window_type: usize,
    ftype: usize,
    main_coeffs: Vec<u8>,
    ppc_coeffs: Vec<u8>,
    gain_bits: [u8; CHANNELS_MAX],
    sub_gain_bits: [u8; CHANNELS_MAX * SUBBLOCKS_MAX],
    bark1: [[[u8; 4]; SUBBLOCKS_MAX]; CHANNELS_MAX],
    bark_use_hist: [[u8; SUBBLOCKS_MAX]; CHANNELS_MAX],
    lpc_idx1: [u8; CHANNELS_MAX],
    lpc_idx2: [[u8; LSP_SPLIT_MAX]; CHANNELS_MAX],
    lpc_hist_idx: [u8; CHANNELS_MAX],
    p_coef: [i32; CHANNELS_MAX],
    g_coef: [i32; CHANNELS_MAX],
}

impl FrameData {
    fn new() -> Self {
        Self {
            window_type: 0,
            ftype: 0,
            main_coeffs: Vec::new(),
            ppc_coeffs: Vec::new(),
            gain_bits: [0; CHANNELS_MAX],
            sub_gain_bits: [0; CHANNELS_MAX * SUBBLOCKS_MAX],
            bark1: [[[0; 4]; SUBBLOCKS_MAX]; CHANNELS_MAX],
            bark_use_hist: [[0; SUBBLOCKS_MAX]; CHANNELS_MAX],
            lpc_idx1: [0; CHANNELS_MAX],
            lpc_idx2: [[0; LSP_SPLIT_MAX]; CHANNELS_MAX],
            lpc_hist_idx: [0; CHANNELS_MAX],
            p_coef: [0; CHANNELS_MAX],
            g_coef: [0; CHANNELS_MAX],
        }
    }
}

// ---------------------------------------------------------------------------
// shared helpers (libavutil and twinvq.h)
// ---------------------------------------------------------------------------

/// `av_clipf`.
#[inline]
fn av_clipf(a: f32, amin: f32, amax: f32) -> f32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `FFSIGN`.
#[inline]
fn ffsign(a: f32) -> f32 {
    if a > 0.0 {
        1.0
    } else if a < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `twinvq_mulawinv` - note the double `exp`/`log` in the C expression.
#[inline]
fn mulawinv(y: f32, clip: f32, mu: f32) -> f32 {
    let y = av_clipf(y / clip, -1.0, 1.0);
    let a = clip * ffsign(y);
    let one_plus_mu = 1.0f32 + mu; // C: int + float -> float, then promoted
    let x = (f64::from(one_plus_mu).ln() * f64::from(y.abs())).exp() - 1.0;
    ((f64::from(a) * x) / f64::from(mu)) as f32
}

/// `av_log2` for a positive value.
#[inline]
fn av_log2(v: u32) -> u32 {
    31 - v.max(1).leading_zeros()
}

/// `ROUNDED_DIV`.
#[inline]
fn rounded_div(a: i32, b: i32) -> i32 {
    let half = b >> 1;
    if a >= 0 { (a + half) / b } else { (a - half) / b }
}

// ---------------------------------------------------------------------------
// twinvq.c - LPC envelope evaluation
// ---------------------------------------------------------------------------

fn eval_lpc_spectrum(lsp: &[f32], cos_val: f32, order: usize) -> f32 {
    let mut p = 0.5f32;
    let mut q = 0.5f32;
    let two_cos_w = 2.0f32 * cos_val;
    let mut j = 0;
    while j + 1 < order {
        q *= lsp[j] - two_cos_w;
        p *= lsp[j + 1] - two_cos_w;
        q *= lsp[j + 2] - two_cos_w;
        p *= lsp[j + 3] - two_cos_w;
        j += 4;
    }
    p *= p * (2.0f32 - two_cos_w);
    q *= q * (2.0f32 + two_cos_w);
    0.5 / (p + q)
}

fn eval_lpcenv(cos_vals: &[f32], lpc: &mut [f32], cos_tab: &[f32], size_s: usize, n_lsp: usize) {
    for i in 0..size_s / 2 {
        let cos_i = cos_tab[i];
        lpc[i] = eval_lpc_spectrum(cos_vals, cos_i, n_lsp);
        lpc[size_s - i - 1] = eval_lpc_spectrum(cos_vals, -cos_i, n_lsp);
    }
}

fn interpolate(out: &mut [f32], v1: f32, v2: f32, size: usize) {
    let step = (v1 - v2) / (size as f32 + 1.0);
    let mut v2 = v2;
    for o in out.iter_mut().take(size) {
        v2 += step;
        *o = v2;
    }
}

#[inline]
fn get_cos(idx: usize, part: bool, cos_tab: &[f32], size: usize) -> f32 {
    if part {
        -cos_tab[size - idx - 1]
    } else {
        cos_tab[idx]
    }
}

fn eval_lpcenv_or_interp(
    ftype: usize,
    out: &mut [f32],
    input: &[f32],
    size: usize,
    step: usize,
    part: bool,
    cos_tab: &[f32],
    n_lsp: usize,
) {
    // Fill the 's'
    let mut i = 0;
    while i < size {
        out[i] = eval_lpc_spectrum(input, get_cos(i, part, cos_tab, size), n_lsp);
        i += step;
    }

    // Fill the 'iiiibiiii'
    let mut i = step;
    while i + 2 * step <= size {
        if out[i + step] + out[i - step] > 1.95 * out[i] || out[i + step] >= out[i - step] {
            let (v1, v2) = (out[i], out[i - step]);
            interpolate(&mut out[i - step + 1..], v1, v2, step - 1);
        } else {
            out[i - step / 2] =
                eval_lpc_spectrum(input, get_cos(i - step / 2, part, cos_tab, size), n_lsp);
            let (v1, v2) = (out[i - step / 2], out[i - step]);
            interpolate(&mut out[i - step + 1..], v1, v2, step / 2 - 1);
            let (v1, v2) = (out[i], out[i - step / 2]);
            interpolate(&mut out[i - step / 2 + 1..], v1, v2, step / 2 - 1);
        }
        i += step;
    }

    let (v1, v2) = (out[size - step], out[size - 2 * step]);
    interpolate(&mut out[size - 2 * step + 1..], v1, v2, step - 1);
}

fn eval_lpcenv_2parts(
    ftype: usize,
    buf: &[f32],
    lpc: &mut [f32],
    size: usize,
    step: usize,
    cos_tab: &[f32],
    n_lsp: usize,
) {
    {
        let (head, tail) = lpc.split_at_mut(size / 2);
        eval_lpcenv_or_interp(ftype, head, buf, size / 2, step, false, cos_tab, n_lsp);
        eval_lpcenv_or_interp(ftype, tail, buf, size / 2, 2 * step, true, cos_tab, n_lsp);
    }
    let (v1, v2) = (lpc[size / 2], lpc[size / 2 - step]);
    interpolate(&mut lpc[size / 2 - step + 1..], v1, v2, step);
    let v = lpc[size - 2 * step];
    for x in lpc[size - 2 * step + 1..size].iter_mut().take(2 * step - 1) {
        *x = v;
    }
}

// ---------------------------------------------------------------------------
// twinvq.c - dequantisation / gains / LSP
// ---------------------------------------------------------------------------

fn dequant(
    params: &BitstreamParams,
    cb_bits: &[u8],
    out: &mut [f32],
    ftype: usize,
    cb0: &[i16],
    cb1: &[i16],
    cb_len: usize,
) {
    let mut pos = 0usize;
    let mut bp = 0usize;
    for i in 0..params.n_div[ftype] {
        let second = usize::from(i >= params.bits_main_spec_change[ftype]);
        let length = params.length[ftype]
            [usize::from(i >= usize::from(params.length_change[ftype]))] as usize;

        let mut bits = params.bits_main_spec[0][ftype][second];
        let mut tmp0 = cb_bits[bp] as i32;
        bp += 1;
        let mut sign0 = 1i32;
        if bits == 7 {
            if tmp0 & 0x40 != 0 {
                sign0 = -1;
            }
            tmp0 &= 0x3F;
        }

        bits = params.bits_main_spec[1][ftype][second];
        let mut tmp1 = cb_bits[bp] as i32;
        bp += 1;
        let mut sign1 = 1i32;
        if bits == 7 {
            if tmp1 & 0x40 != 0 {
                sign1 = -1;
            }
            tmp1 &= 0x3F;
        }

        let tab0 = &cb0[tmp0 as usize * cb_len..];
        let tab1 = &cb1[tmp1 as usize * cb_len..];

        for j in 0..length {
            let idx = params.permut[ftype][pos + j] as usize;
            if let Some(o) = out.get_mut(idx) {
                *o = (sign0 * i32::from(tab0[j]) + sign1 * i32::from(tab1[j])) as f32;
            }
        }
        pos += length;
    }
}

fn dec_gain(
    ftype: usize,
    bits: &FrameData,
    mtab: &ModeTab,
    channels: usize,
    out: &mut [f32],
) {
    let sub = mtab.fmode[ftype].sub;
    let step = AMP_MAX / ((1 << GAIN_BITS) - 1) as f32;
    let sub_step = SUB_AMP_MAX / ((1 << SUB_GAIN_BITS) - 1) as f32;

    if ftype == FT_LONG {
        for i in 0..channels {
            out[i] = (1.0 / (1 << 13) as f32)
                * mulawinv(step * 0.5 + step * f32::from(bits.gain_bits[i]), AMP_MAX, MULAW_MU);
        }
    } else {
        for i in 0..channels {
            let val = (1.0 / (1 << 23) as f32)
                * mulawinv(step * 0.5 + step * f32::from(bits.gain_bits[i]), AMP_MAX, MULAW_MU);
            for j in 0..sub {
                out[i * sub + j] = val
                    * mulawinv(
                        sub_step * 0.5 + sub_step * f32::from(bits.sub_gain_bits[i * sub + j]),
                        SUB_AMP_MAX,
                        MULAW_MU,
                    );
            }
        }
    }
}

fn rearrange_lsp(order: usize, lsp: &mut [f32], min_dist: f32) {
    let min_dist2 = min_dist * 0.5;
    for i in 1..order {
        if lsp[i] - lsp[i - 1] < min_dist {
            let avg = (lsp[i] + lsp[i - 1]) * 0.5;
            lsp[i - 1] = avg - min_dist2;
            lsp[i] = avg + min_dist2;
        }
    }
}

fn decode_lsp(
    lpc_idx1: usize,
    lpc_idx2: &[u8],
    lpc_hist_idx: usize,
    lsp: &mut [f32],
    hist: &mut [f32],
    mtab: &ModeTab,
) {
    let cb = mtab.lsp_cb;
    let cb2 = &cb[(1 << mtab.lsp_bit1) * mtab.n_lsp..];
    let cb3 = &cb2[(1 << mtab.lsp_bit2) * mtab.n_lsp..];

    let funny_rounding: [i32; 4] = [
        -2,
        if mtab.lsp_split == 4 { -2 } else { 1 },
        if mtab.lsp_split == 4 { -2 } else { 1 },
        0,
    ];

    let mut j = 0usize;
    for i in 0..mtab.lsp_split {
        let chunk_end =
            (((i + 1) * mtab.n_lsp) as i32 + funny_rounding[i]).max(0) as usize / mtab.lsp_split;
        while j < chunk_end {
            lsp[j] = cb[lpc_idx1 * mtab.n_lsp + j] + cb2[lpc_idx2[i] as usize * mtab.n_lsp + j];
            j += 1;
        }
    }

    rearrange_lsp(mtab.n_lsp, lsp, 0.0001);

    for i in 0..mtab.n_lsp {
        let tmp1 = 1.0 - cb3[lpc_hist_idx * mtab.n_lsp + i];
        let tmp2 = hist[i] * cb3[lpc_hist_idx * mtab.n_lsp + i];
        hist[i] = lsp[i];
        lsp[i] = lsp[i] * tmp1 + tmp2;
    }

    rearrange_lsp(mtab.n_lsp, lsp, 0.0001);
    rearrange_lsp(mtab.n_lsp, lsp, 0.000095);
    crate::lsp::ff_sort_nearly_sorted_floats(lsp, mtab.n_lsp);
}

fn dec_lpc_spectrum_inv(
    lsp: &mut [f32],
    ftype: usize,
    lpc: &mut [f32],
    mtab: &ModeTab,
    cos_tabs: &[Vec<f32>; 3],
) {
    let size = mtab.size / mtab.fmode[ftype].sub;
    for v in lsp.iter_mut().take(mtab.n_lsp) {
        // C: lsp[i] = 2 * cos(lsp[i]) - double cosine, float result.
        *v = (2.0 * f64::from(*v).cos()) as f32;
    }
    match ftype {
        FT_LONG => eval_lpcenv_2parts(ftype, lsp, lpc, size, 8, &cos_tabs[ftype], mtab.n_lsp),
        FT_MEDIUM => eval_lpcenv_2parts(ftype, lsp, lpc, size, 2, &cos_tabs[ftype], mtab.n_lsp),
        _ => eval_lpcenv(lsp, lpc, &cos_tabs[ftype], size, mtab.n_lsp),
    }
}

// ---------------------------------------------------------------------------
// twinvq.c - IMDCT and windowing
// ---------------------------------------------------------------------------

/// `vector_fmul_window` (float_dsp, C version).
fn vector_fmul_window(dst: &mut [f32], src0: &[f32], src1: &[f32], win: &[f32], len: usize) {
    let mut j = len as isize - 1;
    for i in (-(len as isize))..0 {
        let s0 = src0[(len as isize + i) as usize];
        let s1 = src1[j as usize];
        let wi = win[(len as isize + i) as usize];
        let wj = win[len + j as usize];
        dst[(len as isize + i) as usize] = s0 * wj - s1 * wi;
        // C writes through `dst` after `dst += len`.
        dst[len + j as usize] = s0 * wi + s1 * wj;
        j -= 1;
    }
}

fn imdct_and_window(
    st: &mut MetaSoundState,
    ftype: usize,
    wtype: usize,
    ch: usize,
    in_spec: &[f32],
    prev_base: usize,
) {
    let mtab = st.mtab;
    let size = mtab.size;
    let bsize = size / mtab.fmode[ftype].sub;
    let types_sizes = [
        size / mtab.fmode[FT_LONG].sub,
        size / mtab.fmode[FT_MEDIUM].sub,
        size / (mtab.fmode[FT_SHORT].sub * 2),
    ];
    let mut wsize = types_sizes[WTYPE_TO_WSIZE[wtype]];
    let first_wsize = wsize;

    let prev_ch = 2 * ch * size;
    let curr_ch = 2 * ch * size;
    let mut out_pos = 0usize;

    for j in 0..mtab.fmode[ftype].sub {
        let mut sub_wtype = if ftype == FT_MEDIUM { 8 } else { wtype };
        if j == 0 && wtype == 4 {
            sub_wtype = 4;
        } else if j == mtab.fmode[ftype].sub - 1 && wtype == 7 {
            sub_wtype = 7;
        }
        wsize = types_sizes[WTYPE_TO_WSIZE[sub_wtype]];

        // tx_fn(tx, buf1 + bsize*j, in + bsize*j, ...)
        let mut blk = vec![0f32; bsize];
        st.mdcts[ftype].imdct(&mut blk, &in_spec[bsize * j..bsize * (j + 1)]);
        st.tmp_buf[bsize * j..bsize * (j + 1)].copy_from_slice(&blk);

        // vector_fmul_window(out2, prev_buf + (bsize-wsize)/2,
        //                    buf1 + bsize*j, win, wsize/2)
        let win = ff_sine_windows(av_log2(wsize as u32) as usize);
        let len = wsize / 2;
        let src0: Vec<f32> = if j == 0 {
            // C: prev_buf = prev + (size - bsize)/2, then
            //    vector_fmul_window reads prev_buf + (bsize - wsize)/2.
            let base = prev_base + prev_ch + (size - bsize) / 2 + (bsize - wsize) / 2;
            st.prev_frame[base..base + len].to_vec()
        } else {
            let base = bsize * (j - 1) + bsize / 2 + (bsize - wsize) / 2;
            st.tmp_buf[base..base + len].to_vec()
        };
        let src1: Vec<f32> = st.tmp_buf[bsize * j..bsize * (j + 1)].to_vec();
        {
            let dst = &mut st.curr_frame[curr_ch + out_pos..];
            vector_fmul_window(dst, &src0, &src1, win, len);
        }
        out_pos += wsize;

        // memcpy(out2, buf1 + bsize*j + wsize/2, bsize - wsize/2)
        let ncpy = bsize - wsize / 2;
        let from = bsize * j + wsize / 2;
        let tmp: Vec<f32> = st.tmp_buf[from..from + ncpy].to_vec();
        st.curr_frame[curr_ch + out_pos..curr_ch + out_pos + ncpy].copy_from_slice(&tmp);
        // NOTE: the memcpy target is not advanced; only the skip counts.
        out_pos += if ftype == FT_MEDIUM {
            (bsize - wsize) / 2
        } else {
            bsize - wsize
        };
    }

    st.last_block_pos[ch] = (size + first_wsize) / 2;
}

fn imdct_output(
    st: &mut MetaSoundState,
    ftype: usize,
    wtype: usize,
    out: Option<&mut [Vec<f32>]>,
    offset: usize,
) {
    let mtab = st.mtab;
    let prev_base = st.last_block_pos[0];
    let channels = st.channels;

    for i in 0..channels {
        let spec = st.spectrum[i * mtab.size..(i + 1) * mtab.size].to_vec();
        imdct_and_window(st, ftype, wtype, i, &spec, prev_base);
    }

    let Some(out) = out else { return };
    let size2 = st.last_block_pos[0];
    let size1 = mtab.size - size2;
    for i in 0..channels {
        let o = &mut out[i];
        o[offset..offset + size1]
            .copy_from_slice(&st.prev_frame[prev_base + 2 * i * mtab.size..prev_base + 2 * i * mtab.size + size1]);
        o[offset + size1..offset + size1 + size2]
            .copy_from_slice(&st.curr_frame[2 * i * mtab.size..2 * i * mtab.size + size2]);
    }

    if channels == 2 {
        let (p0, p1) = out.split_at_mut(1);
        let v1 = &mut p0[0][offset..offset + mtab.size];
        let v2 = &mut p1[0][offset..offset + mtab.size];
        for k in 0..mtab.size {
            let t = v1[k] - v2[k];
            v1[k] += v2[k];
            v2[k] = t;
        }
    }
}

fn read_and_decode_spectrum(st: &mut MetaSoundState, cur_frame: usize, ftype: usize) {
    let mtab = st.mtab;
    let channels = st.channels;
    let sub = mtab.fmode[ftype].sub;
    let block_size = mtab.size / sub;

    let mut out = vec![0f32; mtab.size * channels];

    let bits = st.bits[cur_frame].clone();

    dequant(
        &st.params,
        &bits.main_coeffs,
        &mut out,
        ftype,
        mtab.fmode[ftype].cb0,
        mtab.fmode[ftype].cb1,
        mtab.fmode[ftype].cb_len_read,
    );


    let mut gain = vec![0f32; channels * SUBBLOCKS_MAX];
    dec_gain(ftype, &bits, &mtab, channels, &mut gain);


    let mut ppc_shape = vec![0f32; PPC_SHAPE_LEN_MAX * CHANNELS_MAX * 4];
    if ftype == FT_LONG {
        let n_div_p = st.params.n_div[FT_PPC];
        let cb_len_p = (n_div_p + mtab.ppc_shape_len * channels - 1) / n_div_p;
        let cb1 = &mtab.ppc_shape_cb[cb_len_p * PPC_SHAPE_CB_SIZE..];
        dequant(
            &st.params,
            &bits.ppc_coeffs,
            &mut ppc_shape,
            FT_PPC,
            mtab.ppc_shape_cb,
            cb1,
            cb_len_p,
        );
    }

    for i in 0..channels {
        let chunk_off = mtab.size * i;
        for j in 0..sub {
            let mut bark = vec![0f32; block_size];
            dec_bark_env(
                &mut st.bark_hist,
                channels,
                ftype,
                i,
                &bits.bark1[i][j],
                bits.bark_use_hist[i][j],
                &mut bark,
                gain[sub * i + j],
                &mtab,
            );
            for k in 0..block_size {
                out[chunk_off + block_size * j + k] *= bark[k];
            }
        }

        if ftype == FT_LONG {
            let mut speech = out[chunk_off..chunk_off + mtab.size].to_vec();
            let shape_off = i * mtab.ppc_shape_len;
            decode_ppc(
                bits.p_coef[i],
                bits.g_coef[i],
                &ppc_shape[shape_off..shape_off + mtab.ppc_shape_len],
                &mut speech,
                &mtab,
                st.sample_rate,
                st.bit_rate,
                channels,
            );
            out[chunk_off..chunk_off + mtab.size].copy_from_slice(&speech);
        }

        let mut lsp = [0f32; LSP_COEFS_MAX];
        decode_lsp(
            bits.lpc_idx1[i] as usize,
            &bits.lpc_idx2[i],
            bits.lpc_hist_idx[i] as usize,
            &mut lsp[..mtab.n_lsp],
            &mut st.lsp_hist[i][..mtab.n_lsp],
            &mtab,
        );
        if i == 0 {
        }
        let mut lpcbuf = vec![0f32; block_size];
        dec_lpc_spectrum_inv(&mut lsp[..mtab.n_lsp], ftype, &mut lpcbuf, &mtab, &st.cos_tabs);
        if i == 0 {
        }

        for j in 0..sub {
            for k in 0..block_size {
                out[chunk_off + block_size * j + k] *= lpcbuf[k];
            }
        }
    }

    st.spectrum = out;
}

// ---------------------------------------------------------------------------
// twinvq.c - bitstream parameter construction
// ---------------------------------------------------------------------------

fn permutate_in_line(
    tab: &mut [i16],
    num_vect: usize,
    num_blocks: usize,
    block_size: usize,
    line_len: [u8; 2],
    length_div: usize,
    ftype: usize,
) {
    for i in 0..line_len[0] as usize {
        let shift = if num_blocks == 1
            || (ftype == FT_LONG && num_vect % num_blocks != 0)
            || (ftype != FT_LONG && num_vect & 1 != 0)
            || i == line_len[1] as usize
        {
            0
        } else if ftype == FT_LONG {
            i
        } else {
            i * i
        };

        let mut j = 0;
        while j < num_vect && j + num_vect * i < block_size * num_blocks {
            tab[i * num_vect + j] = (i * num_vect + (j + shift) % num_vect) as i16;
            j += 1;
        }
    }
    let _ = length_div;
}

fn transpose_perm(out: &mut [i16], input: &[i16], num_vect: usize, line_len: [u8; 2], length_div: usize) {
    let mut cont = 0usize;
    for i in 0..num_vect {
        for j in 0..line_len[usize::from(i >= length_div)] as usize {
            out[cont] = input[j * num_vect + i];
            cont += 1;
        }
    }
}

fn linear_perm(out: &mut [i16], input: &[i16], n_blocks: usize, size: usize) {
    let block_size = size / n_blocks;
    for i in 0..size {
        out[i] = (block_size * (input[i] as usize % n_blocks) + input[i] as usize / n_blocks)
            as i16;
    }
}

fn construct_perm_table(params: &mut BitstreamParams, mtab: &ModeTab, channels: usize, ftype: usize) {
    let (size, block_size) = if ftype == FT_PPC {
        (channels, mtab.ppc_shape_len)
    } else {
        (channels * mtab.fmode[ftype].sub, mtab.size / mtab.fmode[ftype].sub)
    };
    let mut tmp_perm = vec![0i16; 4096];
    permutate_in_line(
        &mut tmp_perm,
        params.n_div[ftype],
        size,
        block_size,
        params.length[ftype],
        params.length_change[ftype] as usize,
        ftype,
    );
    let mut perm = vec![0i16; 4096];
    transpose_perm(
        &mut perm,
        &tmp_perm,
        params.n_div[ftype],
        params.length[ftype],
        params.length_change[ftype] as usize,
    );
    linear_perm(&mut params.permut[ftype], &perm, size, size * block_size);
}

fn init_bitstream_params(
    mtab: &ModeTab,
    channels: usize,
    bit_rate: i32,
    sample_rate: i32,
    is_6kbps: bool,
) -> BitstreamParams {
    let mut params = BitstreamParams {
        n_div: [0; 4],
        permut: [vec![0; 4096], vec![0; 4096], vec![0; 4096], vec![0; 4096]],
        length: [[0; 2]; 4],
        length_change: [0; 4],
        bits_main_spec: [[[0; 2]; 4]; 2],
        bits_main_spec_change: [0; 4],
    };

    let total_fr_bits = bit_rate * mtab.size as i32 / sample_rate;

    let lsp_bits_per_block = channels
        * (mtab.lsp_bit0 + mtab.lsp_bit1 + mtab.lsp_split * mtab.lsp_bit2);

    let ppc_bits = channels * (mtab.pgain_bit + mtab.ppc_shape_bit + mtab.ppc_period_bit);

    let mut bsize_no_main_cb = [0i32; 3];
    let mut bse_bits = [0i32; 3];
    for i in 0..3 {
        // +1 for history usage switch
        bse_bits[i] = (channels
            * (mtab.fmode[i].bark_n_coef * mtab.fmode[i].bark_n_bit + 1))
            as i32;
    }

    bsize_no_main_cb[2] = bse_bits[2]
        + lsp_bits_per_block as i32
        + ppc_bits as i32
        + WINDOW_TYPE_BITS as i32
        + channels as i32 * GAIN_BITS as i32;

    for i in 0..2 {
        bsize_no_main_cb[i] = (lsp_bits_per_block
            + channels * GAIN_BITS
            + WINDOW_TYPE_BITS
            + mtab.fmode[i].sub * (bse_bits[i] as usize + channels * SUB_GAIN_BITS))
            as i32;
    }

    if !is_6kbps {
        bsize_no_main_cb[1] += 2;
        bsize_no_main_cb[2] += 2;
    }

    for i in 0..4 {
        let (bit_size, vect_size) = if i == 3 {
            (channels * mtab.ppc_shape_bit, channels * mtab.ppc_shape_len)
        } else {
            (
                (total_fr_bits - bsize_no_main_cb[i]) as usize,
                channels * mtab.size,
            )
        };

        params.n_div[i] = (bit_size + 13) / 14;

        let mut rounded_up = (bit_size + params.n_div[i] - 1) / params.n_div[i];
        let mut rounded_down = bit_size / params.n_div[i];
        let mut num_rounded_down = rounded_up * params.n_div[i] - bit_size;
        let mut num_rounded_up = params.n_div[i] - num_rounded_down;
        params.bits_main_spec[0][i][0] = ((rounded_up + 1) / 2) as u8;
        params.bits_main_spec[1][i][0] = (rounded_up / 2) as u8;
        params.bits_main_spec[0][i][1] = ((rounded_down + 1) / 2) as u8;
        params.bits_main_spec[1][i][1] = (rounded_down / 2) as u8;
        params.bits_main_spec_change[i] = num_rounded_up;

        rounded_up = (vect_size + params.n_div[i] - 1) / params.n_div[i];
        rounded_down = vect_size / params.n_div[i];
        num_rounded_down = rounded_up * params.n_div[i] - vect_size;
        num_rounded_up = params.n_div[i] - num_rounded_down;
        params.length[i][0] = rounded_up as u8;
        params.length[i][1] = rounded_down as u8;
        params.length_change[i] = num_rounded_up as u8;
    }

    for ftype in [FT_SHORT, FT_MEDIUM, FT_LONG, FT_PPC] {
        construct_perm_table(&mut params, mtab, channels, ftype);
    }

    params
}

// ---------------------------------------------------------------------------
// metasound.c
// ---------------------------------------------------------------------------

fn add_peak(period: f32, width: i32, shape: &[f32], ppc_gain: f32, speech: &mut [f32], len: usize) {
    let mut s_idx = 0usize;
    let shape_end = len;

    // First peak centered around zero
    for i in 0..width / 2 {
        if i >= 0 && (i as usize) < speech.len() && s_idx < shape.len() {
            speech[i as usize] += ppc_gain * shape[s_idx];
        }
        s_idx += 1;
    }

    let mut i = 1i32;
    while i < rounded_div(len as i32, width) {
        let center = (i as f32 * period + 0.5) as i32;
        let mut j = -(width / 2);
        while j < (width + 1) / 2 {
            let pos = j + center;
            if pos >= 0 && (pos as usize) < speech.len() && s_idx < shape.len() {
                speech[pos as usize] += ppc_gain * shape[s_idx];
            }
            s_idx += 1;
            j += 1;
        }
        i += 1;
    }

    let center = (i as f32 * period + 0.5) as i32;
    let mut j = -(width / 2);
    while j < (width + 1) / 2 && s_idx < shape_end {
        let pos = j + center;
        if pos >= 0 && (pos as usize) < speech.len() && s_idx < shape.len() {
            speech[pos as usize] += ppc_gain * shape[s_idx];
        }
        s_idx += 1;
        j += 1;
    }
}

fn decode_ppc(
    period_coef: i32,
    g_coef: i32,
    shape: &[f32],
    speech: &mut [f32],
    mtab: &ModeTab,
    sample_rate: i32,
    bit_rate: i32,
    channels: usize,
) {
    let isampf = sample_rate / 1000;
    let ibps = bit_rate / (1000 * channels as i32);

    let ratio = mtab.size as f32 / isampf as f32;

    let (min_period, max_period) = if channels == 1 {
        // C: min_period = log2(ratio * 0.2);            (double -> float)
        //    max_period = min_period + log2(6);         (float + double -> double -> float)
        let min_period = (f64::from(ratio) * 0.2).log2() as f32;
        let max_period = (f64::from(min_period) + 6.0f64.log2()) as f32;
        (min_period, max_period)
    } else {
        // C: (int)(ratio * 0.2 * 400 + 0.5) / 400.0   (double division -> float)
        let min_period =
            (((f64::from(ratio) * 0.2 * 400.0) + 0.5) as i32 as f64 / 400.0) as f32;
        let max_period =
            (((f64::from(ratio) * 0.2 * 400.0 * 6.0) + 0.5) as i32 as f64 / 400.0) as f32;
        (min_period, max_period)
    };
    let period_range = max_period - min_period;
    let mut period = min_period
        + period_coef as f32 * period_range / ((1 << mtab.ppc_period_bit) - 1) as f32;
    if channels == 1 {
        period = 2.0f32.powf(period);
    } else {
        // C: period = (int)(period * 400 + 0.5) / 400.0;  (double division)
        period = ((((period * 400.0 + 0.5) as i32) as f64) / 400.0) as f32;
    }

    let some_mult = match isampf {
        8 => 2.0f32,
        11 | 16 => 3.0,
        22 => {
            if ibps == 32 {
                2.0
            } else {
                4.0
            }
        }
        44 => 8.0,
        _ => 4.0,
    };

    let mut width = (some_mult / (mtab.size as f32 / period) * mtab.ppc_shape_len as f32) as i32;
    if isampf == 22 && ibps == 32 {
        // C: (int)((2.0 / period + 1) * width + 0.5) - double math.
        width = ((2.0f64 / f64::from(period) + 1.0) * f64::from(width) + 0.5) as i32;
    }

    let pgain_base = if channels == 2 { 25000.0f32 } else { 20000.0 };
    let pgain_step = pgain_base / ((1 << mtab.pgain_bit) - 1) as f32;
    let ppc_gain = 1.0 / 8192.0
        * mulawinv(pgain_step * g_coef as f32 + pgain_step / 2.0, pgain_base, PGAIN_MU);

    add_peak(period, width, shape, ppc_gain, speech, mtab.ppc_shape_len);
}

fn dec_bark_env(
    bark_hist: &mut [[[f32; 40]; 2]; 3],
    channels: usize,
    ftype: usize,
    ch: usize,
    input: &[u8; 4],
    use_hist: u8,
    out: &mut [f32],
    gain: f32,
    mtab: &ModeTab,
) {
    let fm = &mtab.fmode[ftype];
    let hist = &mut bark_hist[ftype][ch];
    let mut val = [0.4f32, 0.35, 0.28][ftype];
    let bark_n_coef = fm.bark_n_coef;
    let fw_cb_len = fm.bark_env_size / bark_n_coef;
    let mut idx = 0usize;
    let mut o = 0usize;

    if channels == 1 {
        val = 0.5;
    }
    for i in 0..fw_cb_len {
        for j in 0..bark_n_coef {
            let tmp2 = fm.bark_cb[fw_cb_len * input[j] as usize + i] as f32 * (1.0 / 2048.0);
            let mut st = if channels == 1 {
                if use_hist != 0 {
                    tmp2 + val * hist[idx] + 1.0
                } else {
                    tmp2 + 1.0
                }
            } else if use_hist != 0 {
                (1.0 - val) * tmp2 + val * hist[idx] + 1.0
            } else {
                tmp2 + 1.0
            };
            hist[idx] = tmp2;
            if st < 0.1 {
                st = 0.1;
            }
            let n = fm.bark_tab[idx] as usize;
            for _ in 0..n {
                if o < out.len() {
                    out[o] = st * gain;
                }
                o += 1;
            }
            idx += 1;
        }
    }
}

fn read_cb_data(gb: &mut GetBitContext, params: &BitstreamParams, dst: &mut Vec<u8>, ftype: usize) {
    dst.clear();
    for i in 0..params.n_div[ftype] {
        let second = usize::from(i >= params.bits_main_spec_change[ftype]);
        // metasound.c is compiled with BITSTREAM_READER_LE.
        dst.push(gb.get_bits_le(params.bits_main_spec[0][ftype][second] as i32) as u8);
        dst.push(gb.get_bits_le(params.bits_main_spec[1][ftype][second] as i32) as u8);
    }
}

fn metasound_read_bitstream(
    gb: &mut GetBitContext,
    params: &BitstreamParams,
    mtab: &ModeTab,
    channels: usize,
    is_6kbps: bool,
    frames_per_packet: usize,
    bits_all: &mut [FrameData; MAX_FRAMES_PER_PACKET],
) -> Result<(), i32> {
    for cur in 0..frames_per_packet {
        let bits = &mut bits_all[cur];
        bits.window_type = gb.get_bits_le(WINDOW_TYPE_BITS as i32) as usize;
        if bits.window_type > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        bits.ftype = WTYPE_TO_FTYPE[bits.window_type];
        let sub = mtab.fmode[bits.ftype].sub;

        if bits.ftype != FT_SHORT && !is_6kbps {
            gb.get_bits_le(2);
        }

        read_cb_data(gb, params, &mut bits.main_coeffs, bits.ftype);

        for i in 0..channels {
            for j in 0..sub {
                for k in 0..mtab.fmode[bits.ftype].bark_n_coef {
                    bits.bark1[i][j][k] =
                        gb.get_bits_le(mtab.fmode[bits.ftype].bark_n_bit as i32) as u8;
                }
            }
        }
        for i in 0..channels {
            for j in 0..sub {
                bits.bark_use_hist[i][j] = gb.get_bits_le(1) as u8;
            }
        }

        if bits.ftype == FT_LONG {
            for i in 0..channels {
                bits.gain_bits[i] = gb.get_bits_le(GAIN_BITS as i32) as u8;
            }
        } else {
            for i in 0..channels {
                bits.gain_bits[i] = gb.get_bits_le(GAIN_BITS as i32) as u8;
                for j in 0..sub {
                    bits.sub_gain_bits[i * sub + j] = gb.get_bits_le(SUB_GAIN_BITS as i32) as u8;
                }
            }
        }

        for i in 0..channels {
            bits.lpc_hist_idx[i] = gb.get_bits_le(mtab.lsp_bit0 as i32) as u8;
            bits.lpc_idx1[i] = gb.get_bits_le(mtab.lsp_bit1 as i32) as u8;
            for j in 0..mtab.lsp_split {
                bits.lpc_idx2[i][j] = gb.get_bits_le(mtab.lsp_bit2 as i32) as u8;
            }
        }

        if bits.ftype == FT_LONG {
            read_cb_data(gb, params, &mut bits.ppc_coeffs, FT_PPC);
            for i in 0..channels {
                bits.p_coef[i] = gb.get_bits_le(mtab.ppc_period_bit as i32) as i32;
                bits.g_coef[i] = gb.get_bits_le(mtab.pgain_bit as i32) as i32;
            }
        }

        // subframes are aligned to nibbles
        let cnt = gb.get_bits_count();
        if cnt & 3 != 0 {
            gb.skip_bits(4 - (cnt & 3));
        }
    }
    Ok(())
}

/// `codec_props[]`: (tag, bit_rate kbps, channels, sample_rate).
fn codec_props(tag: u32) -> Option<(i32, usize, i32)> {
    const PROPS: [(u32, i32, usize, i32); 16] = [
        (tag_of(b"VX03"), 6, 1, 8000),
        (tag_of(b"VX04"), 12, 2, 8000),
        (tag_of(b"VOXi"), 8, 1, 8000),
        (tag_of(b"VOXj"), 10, 1, 11025),
        (tag_of(b"VOXk"), 16, 1, 16000),
        (tag_of(b"VOXL"), 24, 1, 22050),
        (tag_of(b"VOXq"), 32, 1, 44100),
        (tag_of(b"VOXr"), 40, 1, 44100),
        (tag_of(b"VOXs"), 48, 1, 44100),
        (tag_of(b"VOXt"), 16, 2, 8000),
        (tag_of(b"VOXu"), 20, 2, 11025),
        (tag_of(b"VOXv"), 32, 2, 16000),
        (tag_of(b"VOXw"), 48, 2, 22050),
        (tag_of(b"VOXx"), 64, 2, 44100),
        (tag_of(b"VOXy"), 80, 2, 44100),
        (tag_of(b"VOXz"), 96, 2, 44100),
    ];
    PROPS
        .iter()
        .find(|p| p.0 == tag)
        .map(|p| (p.1 * 1000, p.2, p.3))
}

/// `MKTAG` - little-endian packing of four characters.
const fn tag_of(s: &[u8; 4]) -> u32 {
    s[0] as u32 | (s[1] as u32) << 8 | (s[2] as u32) << 16 | (s[3] as u32) << 24
}

fn mode_tab(channels: usize, isampf: i32, ibps: i32) -> Result<ModeTab, i32> {
    Ok(match (channels, isampf, ibps) {
        (1, 8, 6) => MT::mode_08_06(),
        (2, 8, 6) => MT::mode_08_06s(),
        (1, 8, 8) => MT::mode_08_08(),
        (2, 8, 8) => MT::mode_08_08s(),
        (1, 11, 10) => MT::mode_11_10(),
        (2, 11, 10) => MT::mode_11_10s(),
        (1, 16, 16) => MT::mode_16_16(),
        (2, 16, 16) => MT::mode_16_16s(),
        (1, 22, 24) => MT::mode_22_24(),
        (2, 22, 24) => MT::mode_22_24s(),
        (_, 44, 32) => MT::mode_44_32(),
        (_, 44, 40) => MT::mode_44_40(),
        (_, 44, 48) => MT::mode_44_48(),
        _ => return Err(-38), // AVERROR(ENOSYS)
    })
}

// ---------------------------------------------------------------------------
// decoder state
// ---------------------------------------------------------------------------

struct MetaSoundState {
    mtab: ModeTab,
    params: BitstreamParams,
    channels: usize,
    sample_rate: i32,
    bit_rate: i32,
    block_align: usize,
    frames_per_packet: usize,
    is_6kbps: bool,
    discarded_packets: usize,
    lsp_hist: [[f32; LSP_COEFS_MAX]; CHANNELS_MAX],
    bark_hist: [[[f32; 40]; CHANNELS_MAX]; 3],
    cos_tabs: [Vec<f32>; 3],
    mdcts: [Imdct; 3],
    tmp_buf: Vec<f32>,
    spectrum: Vec<f32>,
    curr_frame: Vec<f32>,
    prev_frame: Vec<f32>,
    last_block_pos: [usize; CHANNELS_MAX],
    bits: [FrameData; MAX_FRAMES_PER_PACKET],
}

fn init_mdct_win(mtab: &ModeTab, channels: usize) -> ([Vec<f32>; 3], [Imdct; 3]) {
    let norm = if channels == 1 { 2.0f64 } else { 1.0 };
    let mdcts: [Imdct; 3] = std::array::from_fn(|i| {
        let bsize = mtab.size / mtab.fmode[i].sub;
        // C: const float scale = -sqrt(norm / bsize) / (1 << 15);
        let scale = (-(norm / bsize as f64).sqrt() / 32768.0) as f32;
        Imdct::new(bsize, f64::from(scale))
    });

    let mut cos_tabs: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
    for i in 0..3 {
        let m = 4 * mtab.size / mtab.fmode[i].sub;
        let freq = 2.0 * std::f64::consts::PI / m as f64;
        let mut tab = vec![0f32; m / 4];
        for j in 0..=m / 8 {
            tab[j] = ((2 * j + 1) as f64 * freq).cos() as f32;
        }
        for j in 1..m / 8 {
            tab[m / 4 - j] = tab[j];
        }
        cos_tabs[i] = tab;
    }
    (cos_tabs, mdcts)
}

/// MetaSound decoder.
pub struct MetaSoundDecoder {
    state: Option<MetaSoundState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for MetaSoundDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MetaSoundDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }

    /// One `ff_twinvq_decode_frame` call: decode up to `frames_per_packet`
    /// frames from the front of `data`, returning the number of bytes the C
    /// decoder reports as consumed.
    fn decode_call(&mut self, data: &[u8]) -> Result<usize, i32> {
        let st = self.state.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        if data.len() < st.block_align {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut gb = GetBitContext::init_get_bits(data);
        let fpp = st.frames_per_packet;
        metasound_read_bitstream(
            &mut gb,
            &st.params,
            &st.mtab,
            st.channels,
            st.is_6kbps,
            fpp,
            &mut st.bits,
        )?;
        let produce = st.discarded_packets >= 2;
        let size = st.mtab.size;
        let channels = st.channels;
        let mut planes: Vec<Vec<f32>> = vec![vec![0f32; size * fpp]; channels];

        for cur in 0..fpp {
            let ftype = st.bits[cur].ftype;
            let wtype = st.bits[cur].window_type;
            read_and_decode_spectrum(st, cur, ftype);
            if produce {
                imdct_output(st, ftype, wtype, Some(&mut planes), cur * size);
            } else {
                imdct_output(st, ftype, wtype, None, cur * size);
            }
            std::mem::swap(&mut st.curr_frame, &mut st.prev_frame);
        }

        if !produce {
            st.discarded_packets += 1;
            // C returns the whole buffer size for the first two packets.
            return Ok(data.len());
        }

        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = (size * fpp) as i32;
        frame.sample_rate = st.sample_rate;
        frame.channels = channels as i32;
        for (i, p) in planes.iter().enumerate() {
            let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = bytes.len() as i32;
        }
        self.queue.push_back(frame);

        // VQF can deliver packets one byte greater than block align.
        let ba = st.block_align;
        Ok(if data.len() == ba + 1 { data.len() } else { ba })
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        // decode.c re-feeds the remainder of a packet while the decoder
        // reports partial consumption.
        let mut pos = 0usize;
        while pos < data.len() {
            let consumed = self.decode_call(&data[pos..])?;
            if consumed == 0 {
                break;
            }
            pos += consumed;
        }
        Ok(())
    }
}

impl Decoder for MetaSoundDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag = u32::from_le_bytes([ed[12], ed[13], ed[14], ed[15]]);
        let (bit_rate, channels, sample_rate) = codec_props(tag).ok_or(AVERROR_INVALIDDATA)?;
        let isampf = sample_rate / 1000;
        let ibps = bit_rate / (1000 * channels as i32);
        let is_6kbps = ibps == 6;

        let mtab = mode_tab(channels, isampf, ibps)?;

        let frame_size = (bit_rate * mtab.size as i32 / sample_rate) as usize;
        let mut block_align = par.block_align.max(0) as usize;
        if block_align == 0 {
            block_align = (frame_size + 7) >> 3;
        }
        let frames_per_packet = block_align * 8 / frame_size;
        if frames_per_packet == 0 || frames_per_packet > MAX_FRAMES_PER_PACKET {
            return Err(AVERROR_INVALIDDATA);
        }

        let params = init_bitstream_params(&mtab, channels, bit_rate, sample_rate, is_6kbps);
        let (cos_tabs, mdcts) = init_mdct_win(&mtab, channels);

        let table_size = 2 * mtab.size * channels;
        self.state = Some(MetaSoundState {
            mtab,
            params,
            channels,
            sample_rate,
            bit_rate,
            block_align,
            frames_per_packet,
            is_6kbps,
            discarded_packets: 0,
            lsp_hist: [[0.0; LSP_COEFS_MAX]; CHANNELS_MAX],
            // C: twinvq_memset_float(bark_hist[0][0], 0.1, FF_ARRAY_ELEMS(bark_hist))
            // - FF_ARRAY_ELEMS() is the first dimension (3), not 3*2*40.
            bark_hist: {
                let mut h = [[[0f32; 40]; CHANNELS_MAX]; 3];
                h[0][0][0] = 0.1;
                h[0][0][1] = 0.1;
                h[0][0][2] = 0.1;
                h
            },
            cos_tabs,
            mdcts,
            tmp_buf: vec![0f32; mtab.size],
            spectrum: vec![0f32; mtab.size * channels],
            curr_frame: vec![0f32; table_size],
            prev_frame: vec![0f32; table_size],
            last_block_pos: [0; CHANNELS_MAX],
            bits: std::array::from_fn(|_| FrameData::new()),
        });
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.state.is_none() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let data = pkt.data().to_vec();
                self.decode_packet(&data)
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        if let Some(st) = self.state.as_mut() {
            st.discarded_packets = 0;
            st.lsp_hist = [[0.0; LSP_COEFS_MAX]; CHANNELS_MAX];
            st.bark_hist = [[[0f32; 40]; CHANNELS_MAX]; 3];
            st.bark_hist[0][0][0] = 0.1;
            st.bark_hist[0][0][1] = 0.1;
            st.bark_hist[0][0][2] = 0.1;
            st.last_block_pos = [0; CHANNELS_MAX];
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_METASOUND
    }

    fn name(&self) -> &'static str {
        "metasound"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoder() -> MetaSoundDecoder {
        let mut d = MetaSoundDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_METASOUND);
        par.extradata =
            b"VOX.\x08\x00\x00\x00\x00\x00\x00\x00VOXk".to_vec();
        par.sample_rate = 16000;
        par.ch_layout.nb_channels = 1;
        d.open(&par).unwrap();
        d
    }

    #[test]
    fn rejects_missing_extradata() {
        let mut d = MetaSoundDecoder::new();
        let par = AVCodecParameters::new(1, AV_CODEC_ID_METASOUND);
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn rejects_unknown_tag() {
        let mut d = MetaSoundDecoder::new();
        let mut par = AVCodecParameters::new(1, AV_CODEC_ID_METASOUND);
        par.extradata = b"VOX.\x08\x00\x00\x00\x00\x00\x00\x00XXXX".to_vec();
        assert_eq!(d.open(&par).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn truncated_packets_never_panic() {
        let mut d = decoder();
        for n in [0usize, 1, 2, 7, 16, 64, 127, 128, 129, 400] {
            let pkt = AVPacket::new(&vec![0xA5u8; n]);
            let _ = d.send_packet(Some(&pkt));
            while d.receive_frame().is_ok() {}
        }
        let _ = d.send_packet(None);
        while d.receive_frame().is_ok() {}
    }

    #[test]
    fn garbage_packets_never_panic() {
        let mut d = decoder();
        let mut seed = 0x1234_5678u32;
        for _ in 0..40 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (seed as usize % 400) + 1;
            let bytes: Vec<u8> = (0..n)
                .map(|i| (seed >> (i % 24)) as u8 ^ (i as u8).wrapping_mul(37))
                .collect();
            let pkt = AVPacket::new(&bytes);
            let _ = d.send_packet(Some(&pkt));
            while d.receive_frame().is_ok() {}
        }
    }
}



