//! TwinVQ decoder (VQF `twinvqdec.c` + shared `twinvq.c`), clean-room port.
//!
//! The IMDCT is evaluated directly in f64 (see `imdct_direct`): libavcodec's
//! av_tx MDCT factorisation rounds differently, so output matches the oracle
//! to float precision rather than bit-exactly (same status as Nellymoser).

use crate::twinvq_tables as T;
use crate::twinvq_tables::{TAB7_FLAT, TAB8_FLAT, TAB9_FLAT, TAB10_FLAT, TAB11_FLAT, TAB12_FLAT};
use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TWINVQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ----- mode tables (twinvqdec.c) -----

#[derive(Clone, Copy)]
struct FrameMode {
    sub: usize,
    bark_tab: &'static [u16],
    bark_env_size: usize,
    bark_cb: &'static [i16],
    bark_n_coef: usize,
    bark_n_bit: usize,
    cb0: &'static [i16],
    cb1: &'static [i16],
    cb_len_read: usize,
}

#[derive(Clone, Copy)]
struct ModeTab {
    fmode: [FrameMode; 3], // [SHORT, MEDIUM, LONG]
    size: usize,
    n_lsp: usize,
    lsp_cb: &'static [f32],
    lsp_bit0: usize,
    lsp_bit1: usize,
    lsp_bit2: usize,
    lsp_split: usize,
    ppc_shape_cb: &'static [i16],
    ppc_period_bit: usize,
    ppc_shape_bit: usize,
    ppc_shape_len: usize,
    pgain_bit: usize,
    peak_per2wid: usize,
}

const FT_SHORT: usize = 0;
const FT_MEDIUM: usize = 1;
const FT_LONG: usize = 2;
const FT_PPC: usize = 3;

const WTYPE_TO_FTYPE: [usize; 9] = [
    FT_LONG, FT_LONG, FT_SHORT, FT_LONG, FT_MEDIUM, FT_LONG, FT_LONG, FT_MEDIUM, FT_MEDIUM,
];
const WTYPE_TO_WSIZE: [usize; 9] = [0, 0, 2, 2, 2, 1, 0, 1, 1];

fn mode_08_08() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S08_64, bark_env_size: 10, bark_cb: T::TAB_FCB08S, bark_n_coef: 1, bark_n_bit: 5, cb0: T::TAB_CB0808S0, cb1: T::TAB_CB0808S1, cb_len_read: 18 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M08_256, bark_env_size: 20, bark_cb: T::TAB_FCB08M, bark_n_coef: 2, bark_n_bit: 5, cb0: T::TAB_CB0808M0, cb1: T::TAB_CB0808M1, cb_len_read: 16 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L08_512, bark_env_size: 30, bark_cb: T::TAB_FCB08L, bark_n_coef: 3, bark_n_bit: 6, cb0: T::TAB_CB0808L0, cb1: T::TAB_CB0808L1, cb_len_read: 17 },
        ],
        size: 512, n_lsp: 12, lsp_cb: T::FF_METASOUND_LSP8,
        lsp_bit0: 1, lsp_bit1: 5, lsp_bit2: 3, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE08, ppc_period_bit: 8, ppc_shape_bit: 28,
        ppc_shape_len: 20, pgain_bit: 6, peak_per2wid: 40,
    }
}

fn mode_11_08() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S11_64, bark_env_size: 10, bark_cb: T::TAB_FCB11S, bark_n_coef: 1, bark_n_bit: 5, cb0: T::TAB_CB1108S0, cb1: T::TAB_CB1108S1, cb_len_read: 29 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M11_256, bark_env_size: 20, bark_cb: T::TAB_FCB11M, bark_n_coef: 2, bark_n_bit: 5, cb0: T::TAB_CB1108M0, cb1: T::TAB_CB1108M1, cb_len_read: 24 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L11_512, bark_env_size: 30, bark_cb: T::TAB_FCB11L, bark_n_coef: 3, bark_n_bit: 6, cb0: T::TAB_CB1108L0, cb1: T::TAB_CB1108L1, cb_len_read: 27 },
        ],
        size: 512, n_lsp: 16, lsp_cb: T::FF_METASOUND_LSP11,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE11, ppc_period_bit: 9, ppc_shape_bit: 36,
        ppc_shape_len: 30, pgain_bit: 7, peak_per2wid: 90,
    }
}

fn mode_11_10() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S11_64, bark_env_size: 10, bark_cb: T::TAB_FCB11S, bark_n_coef: 1, bark_n_bit: 5, cb0: T::TAB_CB1110S0, cb1: T::TAB_CB1110S1, cb_len_read: 21 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M11_256, bark_env_size: 20, bark_cb: T::TAB_FCB11M, bark_n_coef: 2, bark_n_bit: 5, cb0: T::TAB_CB1110M0, cb1: T::TAB_CB1110M1, cb_len_read: 18 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L11_512, bark_env_size: 30, bark_cb: T::TAB_FCB11L, bark_n_coef: 3, bark_n_bit: 6, cb0: T::TAB_CB1110L0, cb1: T::TAB_CB1110L1, cb_len_read: 20 },
        ],
        size: 512, n_lsp: 16, lsp_cb: T::FF_METASOUND_LSP11,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE11, ppc_period_bit: 9, ppc_shape_bit: 36,
        ppc_shape_len: 30, pgain_bit: 7, peak_per2wid: 90,
    }
}

fn mode_16_16() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S16_128, bark_env_size: 10, bark_cb: T::TAB_FCB16S, bark_n_coef: 1, bark_n_bit: 5, cb0: T::TAB_CB1616S0, cb1: T::TAB_CB1616S1, cb_len_read: 16 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M16_512, bark_env_size: 20, bark_cb: T::TAB_FCB16M, bark_n_coef: 2, bark_n_bit: 5, cb0: T::TAB_CB1616M0, cb1: T::TAB_CB1616M1, cb_len_read: 15 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L16_1024, bark_env_size: 30, bark_cb: T::TAB_FCB16L, bark_n_coef: 3, bark_n_bit: 6, cb0: T::TAB_CB1616L0, cb1: T::TAB_CB1616L1, cb_len_read: 16 },
        ],
        size: 1024, n_lsp: 16, lsp_cb: T::FF_METASOUND_LSP16,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE16, ppc_period_bit: 9, ppc_shape_bit: 56,
        ppc_shape_len: 60, pgain_bit: 7, peak_per2wid: 180,
    }
}

fn mode_22_20() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S22_128, bark_env_size: 10, bark_cb: T::TAB_FCB22S_1, bark_n_coef: 1, bark_n_bit: 6, cb0: T::TAB_CB2220S0, cb1: T::TAB_CB2220S1, cb_len_read: 18 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M22_512, bark_env_size: 20, bark_cb: T::TAB_FCB22M_1, bark_n_coef: 2, bark_n_bit: 6, cb0: T::TAB_CB2220M0, cb1: T::TAB_CB2220M1, cb_len_read: 17 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L22_1024, bark_env_size: 32, bark_cb: T::TAB_FCB22L_1, bark_n_coef: 4, bark_n_bit: 6, cb0: T::TAB_CB2220L0, cb1: T::TAB_CB2220L1, cb_len_read: 18 },
        ],
        size: 1024, n_lsp: 16, lsp_cb: T::FF_METASOUND_LSP22,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE22_1, ppc_period_bit: 9, ppc_shape_bit: 56,
        ppc_shape_len: 36, pgain_bit: 7, peak_per2wid: 144,
    }
}

fn mode_22_24() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 8, bark_tab: T::BARK_TAB_S22_128, bark_env_size: 10, bark_cb: T::TAB_FCB22S_1, bark_n_coef: 1, bark_n_bit: 6, cb0: T::TAB_CB2224S0, cb1: T::TAB_CB2224S1, cb_len_read: 15 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M22_512, bark_env_size: 20, bark_cb: T::TAB_FCB22M_1, bark_n_coef: 2, bark_n_bit: 6, cb0: T::TAB_CB2224M0, cb1: T::TAB_CB2224M1, cb_len_read: 14 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L22_1024, bark_env_size: 32, bark_cb: T::TAB_FCB22L_1, bark_n_coef: 4, bark_n_bit: 6, cb0: T::TAB_CB2224L0, cb1: T::TAB_CB2224L1, cb_len_read: 15 },
        ],
        size: 1024, n_lsp: 16, lsp_cb: T::FF_METASOUND_LSP22,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 3,
        ppc_shape_cb: T::TAB_SHAPE22_1, ppc_period_bit: 9, ppc_shape_bit: 56,
        ppc_shape_len: 36, pgain_bit: 7, peak_per2wid: 144,
    }
}

fn mode_22_32() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 4, bark_tab: T::BARK_TAB_S22_128, bark_env_size: 10, bark_cb: T::TAB_FCB22S_2, bark_n_coef: 1, bark_n_bit: 6, cb0: T::TAB_CB2232S0, cb1: T::TAB_CB2232S1, cb_len_read: 11 },
            FrameMode { sub: 2, bark_tab: T::BARK_TAB_M22_256, bark_env_size: 20, bark_cb: T::TAB_FCB22M_2, bark_n_coef: 2, bark_n_bit: 6, cb0: T::TAB_CB2232M0, cb1: T::TAB_CB2232M1, cb_len_read: 11 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L22_512, bark_env_size: 32, bark_cb: T::TAB_FCB22L_2, bark_n_coef: 4, bark_n_bit: 6, cb0: T::TAB_CB2232L0, cb1: T::TAB_CB2232L1, cb_len_read: 12 },
        ],
        size: 512, n_lsp: 16, lsp_cb: T::TAB_LSP22_2,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 4,
        ppc_shape_cb: T::TAB_SHAPE22_2, ppc_period_bit: 9, ppc_shape_bit: 56,
        ppc_shape_len: 36, pgain_bit: 7, peak_per2wid: 72,
    }
}

fn mode_44_40() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 16, bark_tab: T::BARK_TAB_S44_128, bark_env_size: 10, bark_cb: T::TAB_FCB44S, bark_n_coef: 1, bark_n_bit: 6, cb0: T::TAB_CB4440S0, cb1: T::TAB_CB4440S1, cb_len_read: 18 },
            FrameMode { sub: 4, bark_tab: T::BARK_TAB_M44_512, bark_env_size: 20, bark_cb: T::TAB_FCB44M, bark_n_coef: 2, bark_n_bit: 6, cb0: T::TAB_CB4440M0, cb1: T::TAB_CB4440M1, cb_len_read: 17 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L44_2048, bark_env_size: 40, bark_cb: T::TAB_FCB44L, bark_n_coef: 4, bark_n_bit: 6, cb0: T::TAB_CB4440L0, cb1: T::TAB_CB4440L1, cb_len_read: 17 },
        ],
        size: 2048, n_lsp: 20, lsp_cb: T::FF_METASOUND_LSP44,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 4,
        ppc_shape_cb: T::TAB_SHAPE44, ppc_period_bit: 9, ppc_shape_bit: 84,
        ppc_shape_len: 54, pgain_bit: 7, peak_per2wid: 432,
    }
}

fn mode_44_48() -> ModeTab {
    ModeTab {
        fmode: [
            FrameMode { sub: 16, bark_tab: T::BARK_TAB_S44_128, bark_env_size: 10, bark_cb: T::TAB_FCB44S, bark_n_coef: 1, bark_n_bit: 6, cb0: T::TAB_CB4448S0, cb1: T::TAB_CB4448S1, cb_len_read: 15 },
            FrameMode { sub: 4, bark_tab: T::BARK_TAB_M44_512, bark_env_size: 20, bark_cb: T::TAB_FCB44M, bark_n_coef: 2, bark_n_bit: 6, cb0: T::TAB_CB4448M0, cb1: T::TAB_CB4448M1, cb_len_read: 14 },
            FrameMode { sub: 1, bark_tab: T::BARK_TAB_L44_2048, bark_env_size: 40, bark_cb: T::TAB_FCB44L, bark_n_coef: 4, bark_n_bit: 6, cb0: T::TAB_CB4448L0, cb1: T::TAB_CB4448L1, cb_len_read: 14 },
        ],
        size: 2048, n_lsp: 20, lsp_cb: T::FF_METASOUND_LSP44,
        lsp_bit0: 1, lsp_bit1: 6, lsp_bit2: 4, lsp_split: 4,
        ppc_shape_cb: T::TAB_SHAPE44, ppc_period_bit: 9, ppc_shape_bit: 84,
        ppc_shape_len: 54, pgain_bit: 7, peak_per2wid: 432,
    }
}

// ----- broken-op rounding tables (twinvq_data.h `tabs[]`) -----

const BROKEN_TABS: [(usize, &[u8]); 13] = [
    (0, &[]),
    (5, TAB8_FLAT), (5, TAB8_FLAT), (15, TAB12_FLAT),
    (5, TAB8_FLAT), (25, TAB10_FLAT), (15, TAB12_FLAT),
    (35, TAB7_FLAT), (5, TAB8_FLAT), (45, TAB9_FLAT),
    (25, TAB10_FLAT), (55, TAB11_FLAT), (15, TAB12_FLAT),
];

fn very_broken_op(a: i32, b: i32) -> i32 {
    let x = a * b + 200;
    if x % 400 != 0 || b % 5 != 0 {
        return x / 400;
    }
    let x = x / 400;
    let (size, rtab) = BROKEN_TABS[(b / 5) as usize];
    if size == 0 {
        return x;
    }
    let xm1 = x - 1;
    let idx = size * av_log2(2 * xm1 / size as i32) as usize + (xm1 % size as i32) as usize;
    x - rtab[idx] as i32
}

fn av_log2(v: i32) -> i32 {
    if v <= 0 { 0 } else { 31 - v.leading_zeros() as i32 }
}

fn rounded_div(a: i32, b: i32) -> i32 {
    (a + b / 2) / b
}

// ----- bitstream params + perm tables (twinvq.c init_bitstream_params) -----

struct BitstreamParams {
    permut: [Vec<i16>; 4],
    length: [[usize; 2]; 4],
    length_change: [usize; 4],
    bits_main_spec: [[[usize; 2]; 4]; 2],
    bits_main_spec_change: [usize; 4],
    n_div: [usize; 4],
}

fn permutate_in_line(num_vect: usize, num_blocks: usize, block_size: usize,
                     line_len: [usize; 2], length_div: usize, ftype: usize) -> Vec<i16> {
    let mut tab = vec![0i16; block_size * num_blocks];
    for i in 0..line_len[0] {
        let shift: usize = if num_blocks == 1
            || (ftype == FT_LONG && num_vect % num_blocks != 0)
            || (ftype != FT_LONG && num_vect & 1 == 1)
            || i == line_len[1] {
            0
        } else if ftype == FT_LONG {
            i
        } else {
            i * i
        };
        let mut j = 0usize;
        while j < num_vect && j + num_vect * i < block_size * num_blocks {
            tab[i * num_vect + j] = (num_vect * i + (j + shift) % num_vect) as i16;
            j += 1;
        }
    }
    tab
}

fn transpose_perm(inp: &[i16], num_vect: usize, line_len: [usize; 2], length_div: usize) -> Vec<i16> {
    let mut out = Vec::new();
    for i in 0..num_vect {
        let ll = line_len[if i >= length_div { 1 } else { 0 }];
        for j in 0..ll {
            out.push(inp[j * num_vect + i]);
        }
    }
    out
}

fn linear_perm(inp: &[i16], n_blocks: usize, size: usize) -> Vec<i16> {
    let block_size = size / n_blocks;
    let mut out = vec![0i16; size];
    for i in 0..size {
        out[i] = (block_size * (inp[i] as usize % n_blocks) + inp[i] as usize / n_blocks) as i16;
    }
    out
}

fn construct_perm_table(params: &mut BitstreamParams, mtab: &ModeTab, channels: usize, ftype: usize) {
    let (size, block_size) = if ftype == FT_PPC {
        (channels, mtab.ppc_shape_len)
    } else {
        (channels * mtab.fmode[ftype].sub, mtab.size / mtab.fmode[ftype].sub)
    };
    let tmp = permutate_in_line(params.n_div[ftype], size, block_size,
                                params.length[ftype], params.length_change[ftype], ftype);
    let transposed = transpose_perm(&tmp, params.n_div[ftype],
                                    params.length[ftype], params.length_change[ftype]);
    params.permut[ftype] = linear_perm(&transposed, size, size * block_size);
}

fn init_bitstream_params(mtab: &ModeTab, channels: usize, bit_rate: i32, sample_rate: i32) -> BitstreamParams {
    let total_fr_bits = bit_rate as usize * mtab.size / sample_rate as usize;
    let lsp_bits_per_block = channels * (mtab.lsp_bit0 + mtab.lsp_bit1 + mtab.lsp_split * mtab.lsp_bit2);
    let ppc_bits = channels * (mtab.pgain_bit + mtab.ppc_shape_bit + mtab.ppc_period_bit);

    let bse_bits: [usize; 3] = std::array::from_fn(|i| {
        channels * (mtab.fmode[i].bark_n_coef * mtab.fmode[i].bark_n_bit + 1)
    });
    let mut bsize_no_main_cb = [0usize; 3];
    bsize_no_main_cb[2] = bse_bits[2] + lsp_bits_per_block + ppc_bits + 4 + channels * 8;
    for i in 0..2usize {
        bsize_no_main_cb[i] = lsp_bits_per_block + channels * 8 + 4
            + mtab.fmode[i].sub * (bse_bits[i] + channels * 5);
    }

    let mut p = BitstreamParams {
        permut: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        length: [[0; 2]; 4],
        length_change: [0; 4],
        bits_main_spec: [[[0; 2]; 4]; 2],
        bits_main_spec_change: [0; 4],
        n_div: [0; 4],
    };

    for i in 0..4usize {
        let (bit_size, vect_size) = if i == 3 {
            (channels * mtab.ppc_shape_bit, channels * mtab.ppc_shape_len)
        } else {
            (total_fr_bits - bsize_no_main_cb[i], channels * mtab.size)
        };
        p.n_div[i] = (bit_size + 13) / 14;

        let rounded_up = (bit_size + p.n_div[i] - 1) / p.n_div[i];
        let rounded_down = bit_size / p.n_div[i];
        let num_rounded_down = rounded_up * p.n_div[i] - bit_size;
        let num_rounded_up = p.n_div[i] - num_rounded_down;
        p.bits_main_spec[0][i][0] = (rounded_up + 1) / 2;
        p.bits_main_spec[1][i][0] = rounded_up / 2;
        p.bits_main_spec[0][i][1] = (rounded_down + 1) / 2;
        p.bits_main_spec[1][i][1] = rounded_down / 2;
        p.bits_main_spec_change[i] = num_rounded_up;

        let rounded_up = (vect_size + p.n_div[i] - 1) / p.n_div[i];
        let rounded_down = vect_size / p.n_div[i];
        let num_rounded_down = rounded_up * p.n_div[i] - vect_size;
        let num_rounded_up = p.n_div[i] - num_rounded_down;
        p.length[i][0] = rounded_up;
        p.length[i][1] = rounded_down;
        p.length_change[i] = num_rounded_up;
    }

    for ft in 0..4usize {
        construct_perm_table(&mut p, mtab, channels, ft);
    }
    p
}

// ----- frame data + bitstream read (twinvqdec.c) -----

#[derive(Clone)]
struct FrameData {
    window_type: usize,
    ftype: usize,
    main_coeffs: Vec<u8>,
    ppc_coeffs: Vec<u8>,
    gain_bits: [u8; 2],
    sub_gain_bits: [u8; 32],
    bark1: [[[u8; 4]; 16]; 2],
    bark_use_hist: [[u8; 16]; 2],
    lpc_idx1: [u8; 2],
    lpc_idx2: [[u8; 4]; 2],
    lpc_hist_idx: [u8; 2],
    p_coef: [i32; 2],
    g_coef: [i32; 2],
}

impl FrameData {
    fn new() -> Self {
        FrameData {
            window_type: 0, ftype: 0,
            main_coeffs: Vec::new(), ppc_coeffs: Vec::new(),
            gain_bits: [0; 2], sub_gain_bits: [0; 32],
            bark1: [[[0; 4]; 16]; 2], bark_use_hist: [[0; 16]; 2],
            lpc_idx1: [0; 2], lpc_idx2: [[0; 4]; 2], lpc_hist_idx: [0; 2],
            p_coef: [0; 2], g_coef: [0; 2],
        }
    }
}

fn mulawinv_correct(y: f32, clip: f32, mu: f32) -> f32 {
    // C: clip * FFSIGN(y) * (exp(log(1+mu)*fabs(y)) - 1) / mu
    let y = (y / clip).clamp(-1.0, 1.0);
    let sign = if y > 0.0 { 1.0f32 } else if y < 0.0 { -1.0 } else { 0.0 };
    clip * sign * (((1.0 + mu).ln() * y.abs()).exp() - 1.0) / mu
}

fn read_cb_data(gb: &mut GetBitContext, params: &BitstreamParams, dst: &mut Vec<u8>, ftype: usize) {
    dst.clear();
    for i in 0..params.n_div[ftype] {
        let second = if i >= params.bits_main_spec_change[ftype] { 1 } else { 0 };
        dst.push(gb.get_bits(params.bits_main_spec[0][ftype][second] as i32) as u8);
        dst.push(gb.get_bits(params.bits_main_spec[1][ftype][second] as i32) as u8);
    }
}

fn read_bitstream(gb: &mut GetBitContext, params: &BitstreamParams, mtab: &ModeTab,
                  channels: usize, bits: &mut FrameData) -> Result<(), i32> {
    let skip = gb.get_bits(8) as i32;
    gb.skip_bits(skip);
    bits.window_type = gb.get_bits(4) as usize;
    if bits.window_type > 8 {
        return Err(AVERROR_INVALIDDATA);
    }
    bits.ftype = WTYPE_TO_FTYPE[bits.window_type];
    let sub = mtab.fmode[bits.ftype].sub;

    read_cb_data(gb, params, &mut bits.main_coeffs, bits.ftype);

    for i in 0..channels {
        for j in 0..sub {
            for k in 0..mtab.fmode[bits.ftype].bark_n_coef {
                bits.bark1[i][j][k] = gb.get_bits(mtab.fmode[bits.ftype].bark_n_bit as i32) as u8;
            }
        }
    }
    for i in 0..channels {
        for j in 0..sub {
            bits.bark_use_hist[i][j] = gb.get_bits1() as u8;
        }
    }

    if bits.ftype == FT_LONG {
        for i in 0..channels {
            bits.gain_bits[i] = gb.get_bits(8) as usize as u8;
        }
    } else {
        for i in 0..channels {
            bits.gain_bits[i] = gb.get_bits(8) as usize as u8;
            for j in 0..sub {
                bits.sub_gain_bits[i * sub + j] = gb.get_bits(5) as u8;
            }
        }
    }

    for i in 0..channels {
        bits.lpc_hist_idx[i] = gb.get_bits(mtab.lsp_bit0 as i32) as u8;
        bits.lpc_idx1[i] = gb.get_bits(mtab.lsp_bit1 as i32) as u8;
        for j in 0..mtab.lsp_split {
            bits.lpc_idx2[i][j] = gb.get_bits(mtab.lsp_bit2 as i32) as u8;
        }
    }

    if bits.ftype == FT_LONG {
        read_cb_data(gb, params, &mut bits.ppc_coeffs, FT_PPC);
        for i in 0..channels {
            bits.p_coef[i] = gb.get_bits(mtab.ppc_period_bit as i32) as i32;
            bits.g_coef[i] = gb.get_bits(mtab.pgain_bit as i32) as i32;
        }
    }
    Ok(())
}

// ----- bark envelope (twinvqdec.c dec_bark_env) -----

fn dec_bark_env(bark_hist: &mut [[[f32; 40]; 2]; 3], ftype: usize, ch: usize,
                inp: &[u8; 4], use_hist: bool, out: &mut [f32], gain: f32, mtab: &ModeTab) {
    let fm = &mtab.fmode[ftype];
    let hist = &mut bark_hist[ftype][ch];
    let val = [0.4f32, 0.35, 0.28][ftype];
    let fw_cb_len = fm.bark_env_size / fm.bark_n_coef;
    let mut idx = 0usize;
    let mut o = 0usize;
    for i in 0..fw_cb_len {
        for j in 0..fm.bark_n_coef {
            let tmp2 = fm.bark_cb[fw_cb_len * inp[j] as usize + i] as f32 * (1.0 / 4096.0);
            let mut st = if use_hist { (1.0 - val) * tmp2 + val * hist[idx] + 1.0 } else { tmp2 + 1.0 };
            hist[idx] = tmp2;
            if st < -1.0 {
                st = 1.0;
            }
            let v = st * gain;
            for _ in 0..fm.bark_tab[idx] as usize {
                out[o] = v;
                o += 1;
            }
            idx += 1;
        }
    }
}

// ----- PPC (twinvqdec.c) -----

fn add_peak(period: i32, width: i32, shape: &[f32], ppc_gain: f32, speech: &mut [f32], len: usize) {
    let width = width.max(0) as usize;
    let shape_end = len;
    // first peak centered at zero
    let mut consumed = 0usize;
    for _ in 0..width / 2 {
        if consumed < speech.len() && consumed < shape.len() {
            speech[consumed] += ppc_gain * shape[consumed];
        }
        consumed += 1;
    }
    let mut i = 1i32;
    while i < rounded_div(len as i32, width as i32) {
        let center = very_broken_op(period, i);
        for j in -(width as i32 / 2)..=((width as i32 + 1) / 2 - 1) {
            let pos = (j + center) as usize;
            if consumed < len && consumed < shape.len() && pos < speech.len() {
                speech[pos] += ppc_gain * shape[consumed];
            }
            consumed += 1;
        }
        i += 1;
    }
    let center = very_broken_op(period, i);
    for j in -(width as i32 / 2)..=((width as i32 + 1) / 2 - 1) {
        if consumed >= shape_end {
            break;
        }
        let pos = (j + center) as usize;
        if pos < speech.len() {
            speech[pos] += ppc_gain * shape[consumed];
        }
        consumed += 1;
    }
}

fn decode_ppc(period_coef: i32, g_coef: i32, shape: &[f32], speech: &mut [f32],
              mtab: &ModeTab, sample_rate: i32, bit_rate: i32, channels: usize) {
    let isampf = sample_rate / 1000;
    let ibps = bit_rate / (1000 * channels as i32);
    let min_period = rounded_div(40 * 2 * mtab.size as i32, isampf);
    let max_period = rounded_div(40 * 2 * mtab.size as i32 * 6, isampf);
    let period_range = max_period - min_period;
    let pgain_step = 25000.0f32 / ((1 << mtab.pgain_bit) - 1) as f32;
    let ppc_gain = (1.0 / 8192.0)
        * mulawinv_correct(pgain_step * g_coef as f32 + pgain_step / 2.0, 25000.0, 200.0);
    let period = min_period
        + rounded_div(period_coef * period_range, (1 << mtab.ppc_period_bit) - 1);
    let width = if isampf == 22 && ibps == 32 {
        rounded_div((period + 800) * mtab.peak_per2wid as i32, 400 * mtab.size as i32)
    } else {
        period * mtab.peak_per2wid as i32 / (400 * mtab.size as i32)
    };
    add_peak(period, width, shape, ppc_gain, speech, mtab.ppc_shape_len);
}

// ----- gains (twinvq.c dec_gain) -----

fn dec_gain(ftype: usize, bits: &FrameData, mtab: &ModeTab, channels: usize, out: &mut [f32]) {
    let sub = mtab.fmode[ftype].sub;
    let step = 13000.0f32 / ((1 << 8) - 1) as f32;
    let sub_step = 4500.0f32 / ((1 << 5) - 1) as f32;
    if ftype == FT_LONG {
        for i in 0..channels {
            out[i] = (1.0 / 8192.0)
                * mulawinv_correct(step * 0.5 + step * bits.gain_bits[i] as f32, 13000.0, 100.0);
        }
    } else {
        for i in 0..channels {
            let val = (1.0 / 8388608.0)
                * mulawinv_correct(step * 0.5 + step * bits.gain_bits[i] as f32, 13000.0, 100.0);
            for j in 0..sub {
                let sg = bits.sub_gain_bits[i * sub + j] as f32;
                out[i * sub + j] = val
                    * mulawinv_correct(sub_step * 0.5 + sub_step * sg, 4500.0, 100.0);
            }
        }
    }
}

// ----- LSP (twinvq.c decode_lsp + eval) -----

fn rearrange_lsp(lsp: &mut [f32], min_dist: f32) {
    let min_dist2 = min_dist * 0.5;
    for i in 1..lsp.len() {
        if lsp[i] - lsp[i - 1] < min_dist {
            let avg = (lsp[i] + lsp[i - 1]) * 0.5;
            lsp[i - 1] = avg - min_dist2;
            lsp[i] = avg + min_dist2;
        }
    }
}

fn sort_nearly_sorted_floats(a: &mut [f32]) {
    // ff_sort_nearly_sorted_floats (libavutil/lsp.c): insertion sort.
    for i in 1..a.len() {
        let mut j = i;
        while j > 0 && a[j - 1] > a[j] {
            a.swap(j - 1, j);
            j -= 1;
        }
    }
}

fn decode_lsp(lpc_idx1: usize, lpc_idx2: &[u8; 4], lpc_hist_idx: usize,
              lsp: &mut [f32], hist: &mut [f32], mtab: &ModeTab) {
    let cb = mtab.lsp_cb;
    let cb2_off = (1 << mtab.lsp_bit1) * mtab.n_lsp;
    let cb3_off = cb2_off + (1 << mtab.lsp_bit2) * mtab.n_lsp;
    let funny_rounding: [i32; 4] = [
        -2,
        if mtab.lsp_split == 4 { -2 } else { 1 },
        if mtab.lsp_split == 4 { -2 } else { 1 },
        0,
    ];
    let mut j = 0usize;
    for i in 0..mtab.lsp_split {
        let chunk_end = (((i + 1) * mtab.n_lsp) as i32 + funny_rounding[i]) / mtab.lsp_split as i32;
        while (j as i32) < chunk_end && j < mtab.n_lsp {
            let a = cb[lpc_idx1 * mtab.n_lsp + j];
            let b = cb[cb2_off + lpc_idx2[i] as usize * mtab.n_lsp + j];
            lsp[j] = a + b;
            j += 1;
        }
    }
    rearrange_lsp(lsp, 0.0001);
    for i in 0..mtab.n_lsp {
        let cbv = cb[cb3_off + lpc_hist_idx * mtab.n_lsp + i];
        let tmp1 = 1.0 - cbv;
        let tmp2 = hist[i] * cbv;
        hist[i] = lsp[i];
        lsp[i] = lsp[i] * tmp1 + tmp2;
    }
    rearrange_lsp(lsp, 0.0001);
    rearrange_lsp(lsp, 0.000095);
    sort_nearly_sorted_floats(lsp);
}

fn eval_lpc_spectrum(lsp: &[f32], cos_val: f32) -> f32 {
    let order = lsp.len();
    let mut p = 0.5f32;
    let mut q = 0.5f32;
    let two_cos_w = 2.0 * cos_val;
    let mut j = 0usize;
    while j + 1 < order {
        q *= lsp[j] - two_cos_w;
        p *= lsp[j + 1] - two_cos_w;
        q *= lsp[j + 2] - two_cos_w;
        p *= lsp[j + 3] - two_cos_w;
        j += 4;
    }
    p *= p * (2.0 - two_cos_w);
    q *= q * (2.0 + two_cos_w);
    0.5 / (p + q)
}

fn interpolate(out: &mut [f32], v1: f32, v2: f32, size: usize) {
    let step = (v1 - v2) / (size as f32 + 1.0);
    let mut v = v2;
    for i in 0..size {
        v += step;
        out[i] = v;
    }
}

fn get_cos(idx: usize, part: bool, cos_tab: &[f32], size: usize) -> f32 {
    if part { -cos_tab[size - idx - 1] } else { cos_tab[idx] }
}

fn eval_lpcenv_or_interp(cos_tab: &[f32], ftype: usize, out: &mut [f32], inp: &[f32],
                         size: usize, step: usize, part: bool, n_lsp: usize) {
    let _ = ftype;
    for i in (0..size).step_by(step) {
        out[i] = eval_lpc_spectrum(inp, get_cos(i, part, cos_tab, size));
    }
    let mut i = step;
    while i <= size.saturating_sub(2 * step) {
        let (next_v, cur_v, prev_v) = (out[i + step], out[i], out[i - step]);
        if next_v + prev_v > 1.95 * cur_v || next_v >= prev_v {
            interpolate(&mut out[i - step + 1..], cur_v, prev_v, step - 1);
        } else {
            out[i - step / 2] = eval_lpc_spectrum(inp, get_cos(i - step / 2, part, cos_tab, size));
            let mid = out[i - step / 2];
            interpolate(&mut out[i - step + 1..], mid, prev_v, step / 2 - 1);
            interpolate(&mut out[i - step / 2 + 1..], cur_v, mid, step / 2 - 1);
        }
        i += step;
    }
    let a = out[size - step];
    let b = out[size - 2 * step];
    interpolate(&mut out[size - 2 * step + 1..], a, b, step - 1);
    let _ = n_lsp;
}

fn eval_lpcenv_2parts(cos_tab: &[f32], ftype: usize, buf: &[f32], lpc: &mut [f32],
                      size: usize, step: usize, n_lsp: usize) {
    let half = size / 2;
    eval_lpcenv_or_interp(cos_tab, ftype, &mut lpc[..half], buf, half, step, false, n_lsp);
    eval_lpcenv_or_interp(cos_tab, ftype, &mut lpc[half..size], buf, half, 2 * step, true, n_lsp);
    let a = lpc[half];
    let b = lpc[half - step];
    interpolate(&mut lpc[half - step + 1..], a, b, step);
    let v = lpc[size - 2 * step];
    for x in lpc[size - 2 * step + 1..size].iter_mut() {
        *x = v;
    }
}

fn eval_lpcenv(cos_tab: &[f32], buf: &[f32], lpc: &mut [f32], size_s: usize, n_lsp: usize) {
    let _ = n_lsp;
    for i in 0..size_s / 2 {
        let cos_i = cos_tab[i];
        lpc[i] = eval_lpc_spectrum(buf, cos_i);
        lpc[size_s - i - 1] = eval_lpc_spectrum(buf, -cos_i);
    }
}

fn dec_lpc_spectrum_inv(cos_tabs: &[Vec<f32>], lsp: &mut [f32], ftype: usize,
                        lpc: &mut [f32], mtab: &ModeTab) {
    let size = mtab.size / mtab.fmode[ftype].sub;
    for v in lsp.iter_mut().take(mtab.n_lsp) {
        *v = 2.0 * v.cos();
    }
    let buf = &lsp[..mtab.n_lsp];
    match ftype {
        FT_LONG => eval_lpcenv_2parts(&cos_tabs[FT_LONG], ftype, buf, lpc, size, 8, mtab.n_lsp),
        FT_MEDIUM => eval_lpcenv_2parts(&cos_tabs[FT_MEDIUM], ftype, buf, lpc, size, 2, mtab.n_lsp),
        _ => eval_lpcenv(&cos_tabs[FT_SHORT], buf, lpc, size, mtab.n_lsp),
    }
}

// ----- dequant (twinvq.c) -----

fn dequant(params: &BitstreamParams, cb_bits: &[u8], out: &mut [f32], ftype: usize,
           cb0: &[i16], cb1: &[i16], cb_len: usize) {
    let mut pos = 0usize;
    let mut bi = 0usize;
    for i in 0..params.n_div[ftype] {
        let second = if i >= params.bits_main_spec_change[ftype] { 1 } else { 0 };
        let length = params.length[ftype][if i >= params.length_change[ftype] { 1 } else { 0 }];

        let mut sign0 = 1i32;
        let mut tmp0 = cb_bits[bi] as i32;
        bi += 1;
        if params.bits_main_spec[0][ftype][second] == 7 {
            if tmp0 & 0x40 != 0 {
                sign0 = -1;
            }
            tmp0 &= 0x3F;
        }
        let mut sign1 = 1i32;
        let mut tmp1 = cb_bits[bi] as i32;
        bi += 1;
        if params.bits_main_spec[1][ftype][second] == 7 {
            if tmp1 & 0x40 != 0 {
                sign1 = -1;
            }
            tmp1 &= 0x3F;
        }
        let tab0 = &cb0[tmp0 as usize * cb_len..(tmp0 as usize + 1) * cb_len];
        let tab1 = &cb1[tmp1 as usize * cb_len..(tmp1 as usize + 1) * cb_len];
        let perm = &params.permut[ftype];
        for j in 0..length {
            let p = perm[pos + j] as usize;
            out[p] = (sign0 * tab0[j] as i32 + sign1 * tab1[j] as i32) as f32;
        }
        pos += length;
    }
}

// ----- spectrum decode (twinvq.c read_and_decode_spectrum) -----

fn sine_window(n: usize) -> Vec<f32> {
    // ff_sine_windows[log2(n)]: w[i] = sin((i+0.5)*pi/(2n)), i in 0..n
    (0..n).map(|i| (((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)).collect()
}

fn imdct_direct(inp: &[f32], out: &mut [f32], scale: f64) {
    // av_tx half-length inverse MDCT (tx_template.c ff_tx_mdct_naive_inv):
    // out[0..N/2)   =  scale * sum_j x[j] cos(pi(2j+1)(2N-2i-1)/(4N))
    // out[N/2..N)   = -scale * sum_j x[j] cos(pi(2j+1)(3N+2i+1)/(4N))  (i = idx-N/2)
    // i.e. [reverse(y[0..N/2]), -y[N..3N/2)] of the full IMDCT y. Evaluated in f64.
    let n = inp.len() as f64;
    let half = inp.len() / 2;
    let phase = std::f64::consts::PI / (4.0 * n);
    for i in 0..half {
        let i_d = phase * (2.0 * n - 2.0 * i as f64 - 1.0);
        let i_u = phase * (3.0 * n + 2.0 * i as f64 + 1.0);
        let mut sd = 0.0f64;
        let mut su = 0.0f64;
        for (j, &x) in inp.iter().enumerate() {
            if x != 0.0 {
                let a = (2.0 * j as f64 + 1.0);
                sd += x as f64 * (a * i_d).cos();
                su += x as f64 * (a * i_u).cos();
            }
        }
        out[i] = (sd * scale) as f32;
        out[half + i] = (-su * scale) as f32;
    }
}

fn imdct_and_window(ctx: &mut TwinVqState, ftype: usize, wtype: usize,
                     ch: usize, in_spec: &[f32], prev_base: usize) {
    // Faithful port of twinvq.c imdct_and_window. `prev_base` is
    // last_block_pos[0] captured by imdct_output before the channel loop.
    let mtab = ctx.mtab;
    let size = mtab.size;
    let bsize = size / mtab.fmode[ftype].sub;
    let types_sizes = [
        size / mtab.fmode[FT_LONG].sub,
        size / mtab.fmode[FT_MEDIUM].sub,
        size / (mtab.fmode[FT_SHORT].sub * 2),
    ];
    let mut wsize = types_sizes[WTYPE_TO_WSIZE[wtype]];
    let first_wsize = wsize;

    let norm = if ctx.channels == 1 { 2.0f64 } else { 1.0 };
    let scale = -(norm / bsize as f64).sqrt() / 32768.0;

    // buf1 = ctx.tmp_buf (size entries); tx writes 2*bsize per sub-block.
    let mut prev_off: i64 = (size - bsize) as i64 / 2;
    let mut out_pos: i64 = 0;
    let plen = ctx.prev_frame.len();
    let clen = ctx.curr_frame.len();
    let prev_ch = 2 * ch * size;
    let curr_ch = 2 * ch * size;

    for j in 0..mtab.fmode[ftype].sub {
        let mut sub_wtype = if ftype == FT_MEDIUM { 8 } else { wtype };
        if j == 0 && wtype == 4 {
            sub_wtype = 4;
        } else if j == mtab.fmode[ftype].sub - 1 && wtype == 7 {
            sub_wtype = 7;
        }
        wsize = types_sizes[WTYPE_TO_WSIZE[sub_wtype]];

        // tx_fn into tmp_buf[bsize*j .. bsize*j + bsize] (half-length IMDCT)
        let mut blk = vec![0f32; bsize];
        imdct_direct(&in_spec[bsize * j..bsize * (j + 1)], &mut blk, scale);
        ctx.tmp_buf[bsize * j..bsize * (j + 1)].copy_from_slice(&blk);

        // vector_fmul_window(out2, prev_buf + (bsize-wsize)/2, buf1+bsize*j, win, wsize/2)
        let win = ctx.sine_windows[av_log2(wsize as i32) as usize].clone();
        let len = wsize / 2;
        let src1_off = bsize * j;
        let dst_off = (curr_ch as i64 + out_pos) as usize;
        // src0: previous IMDCT tail. j==0: prev_frame segment; j>0: tmp_buf
        // at bsize*(j-1) + bsize/2 (C: prev_buf = buf1 + bsize*(j-1) + bsize/2).
        let src0: Vec<f32> = if j == 0 {
            let base = prev_base + prev_ch + (size - bsize) / 2 + (bsize - wsize) / 2;
            ctx.prev_frame[base..base + len].to_vec()
        } else {
            let base = bsize * (j - 1) + bsize / 2 + (bsize - wsize) / 2;
            ctx.tmp_buf[base..base + len].to_vec()
        };
        // C loop (dst/srcs already advanced by len):
        //   for i in -len..0, j = len-1-i... : dst[i] = s0*wj - s1*wi ; dst[j] = s0*wi + s1*wj
        for k in 0..len {
            let s0 = src0[k];
            let s1 = ctx.tmp_buf[src1_off + (len - 1 - k)];
            let wi = win[k];
            let wj = win[wsize - 1 - k];
            ctx.curr_frame[dst_off + k] = s0 * wj - s1 * wi;
            ctx.curr_frame[dst_off + (wsize - 1 - k)] = s0 * wi + s1 * wj;
        }
        out_pos += wsize as i64;

        // memcpy(out2, buf1 + bsize*j + wsize/2, bsize - wsize/2)
        let ncpy = bsize - wsize / 2;
        let from = src1_off + wsize / 2;
        let to = (curr_ch as i64 + out_pos) as usize;
        let tmp: Vec<f32> = ctx.tmp_buf[from..from + ncpy].to_vec();
        ctx.curr_frame[to..to + ncpy].copy_from_slice(&tmp);
        // NOTE: memcpy does not advance out2 in C; only the skip advance counts.
        out_pos += if ftype == FT_MEDIUM { ((bsize - wsize) / 2) as i64 } else { (bsize - wsize) as i64 };
        prev_off = (bsize * j + bsize / 2) as i64;
        let _ = (plen, clen);
    }
    ctx.last_block_pos[ch] = (size + first_wsize) / 2;
}

// ----- decoder state -----

const CHANNELS_MAX: usize = 2;
const SUBBLOCKS_MAX: usize = 16;

struct TwinVqState {
    mtab: ModeTab,
    params: BitstreamParams,
    channels: usize,
    sample_rate: i32,
    bit_rate: i32,
    block_align: usize,
    frame_size_bits: usize,
    frames_per_packet: usize,
    discarded_packets: usize,
    lsp_hist: [[f32; 20]; 2],
    bark_hist: [[[f32; 40]; 2]; 3],
    cos_tabs: [Vec<f32>; 3],
    sine_windows: Vec<Vec<f32>>,
    tmp_buf: Vec<f32>,
    spectrum: Vec<f32>,
    curr_frame: Vec<f32>,
    prev_frame: Vec<f32>,
    last_block_pos: [usize; 2],
    bits: [FrameData; 2],
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl TwinVqState {
    fn read_and_decode_spectrum(&mut self, ftype: usize) {
        let mtab = self.mtab;
        let size = mtab.size;
        let channels = self.channels;
        let sub = mtab.fmode[ftype].sub;
        let block_size = size / sub;

        let mut out = vec![0f32; size * channels];
        let bits = self.bits[0].clone();
        dequant(&self.params, &bits.main_coeffs, &mut out, ftype,
                mtab.fmode[ftype].cb0, mtab.fmode[ftype].cb1, mtab.fmode[ftype].cb_len_read);

        let mut gain = vec![0f32; channels * SUBBLOCKS_MAX];
        dec_gain(ftype, &bits, &mtab, channels, &mut gain);

        let mut ppc_shape = vec![0f32; 60 * channels * 4];
        if ftype == FT_LONG {
            let cb_len_p = (self.params.n_div[FT_PPC] + mtab.ppc_shape_len * channels - 1)
                / self.params.n_div[FT_PPC];
            let cb1_off = cb_len_p * 64;
            let cb1 = &mtab.ppc_shape_cb[cb1_off..];
            dequant(&self.params, &bits.ppc_coeffs, &mut ppc_shape, FT_PPC,
                    mtab.ppc_shape_cb, cb1, cb_len_p);
        }

        for i in 0..channels {
            let chunk_off = size * i;
            for j in 0..sub {
                let mut bark = vec![0f32; block_size];
                dec_bark_env(&mut self.bark_hist, ftype, i, &bits.bark1[i][j],
                             bits.bark_use_hist[i][j] != 0, &mut bark, gain[sub * i + j], &mtab);
                for k in 0..block_size {
                    out[chunk_off + block_size * j + k] *= bark[k];
                }
            }

            if ftype == FT_LONG {
                let mut speech = out[chunk_off..chunk_off + size].to_vec();
                let shape_off = i * mtab.ppc_shape_len;
                decode_ppc(bits.p_coef[i], bits.g_coef[i],
                           &ppc_shape[shape_off..shape_off + mtab.ppc_shape_len],
                           &mut speech, &mtab, self.sample_rate, self.bit_rate, channels);
                out[chunk_off..chunk_off + size].copy_from_slice(&speech);
            }

            let mut lsp = [0f32; 20];
            decode_lsp(bits.lpc_idx1[i] as usize, &bits.lpc_idx2[i], bits.lpc_hist_idx[i] as usize,
                       &mut lsp[..mtab.n_lsp], &mut self.lsp_hist[i][..mtab.n_lsp], &mtab);

            let mut lpcbuf = vec![0f32; block_size];
            dec_lpc_spectrum_inv(&self.cos_tabs, &mut lsp, ftype, &mut lpcbuf, &mtab);

            for j in 0..sub {
                for k in 0..block_size {
                    out[chunk_off + block_size * j + k] *= lpcbuf[k];
                }
            }
        }
        self.spectrum = out;
    }
}

pub struct TwinVqDecoder {
    state: Option<TwinVqState>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for TwinVqDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TwinVqDecoder {
    pub fn new() -> Self {
        TwinVqDecoder { state: None, queue: VecDeque::new(), flushed: false }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let st = self.state.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mtab = st.mtab;
        if data.len() < st.block_align {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut gb = GetBitContext::init_get_bits(data);
        let mut bits0 = FrameData::new();
        read_bitstream(&mut gb, &st.params, &mtab, st.channels, &mut bits0)?;
        st.bits[0] = bits0;

        let ftype = st.bits[0].ftype;
        let wtype = st.bits[0].window_type;
        st.read_and_decode_spectrum(ftype);

        // imdct_output
        let size = mtab.size;
        let channels = st.channels;
        let table_size = 2 * size * channels;
        if st.curr_frame.len() != table_size {
            st.curr_frame = vec![0f32; table_size];
            st.prev_frame = vec![0f32; table_size];
        }
        let spectrum = st.spectrum.clone();
        let prev_base = st.last_block_pos[0];
        for i in 0..channels {
            imdct_and_window(st, ftype, wtype, i,
                             &spectrum[i * size..(i + 1) * size], prev_base);
        }

        let produce = st.discarded_packets >= 2;
        if produce {
            let size2 = st.last_block_pos[0];
            let size1 = size - size2;
            let mut planes: Vec<Vec<f32>> = vec![Vec::new(); channels];
            for i in 0..channels {
                let mut v = Vec::with_capacity(size);
                v.extend_from_slice(&st.prev_frame[st.last_block_pos[0] + 2 * i * size
                    ..st.last_block_pos[0] + 2 * i * size + size1]);
                v.extend_from_slice(&st.curr_frame[2 * i * size..2 * i * size + size2]);
                if channels == 2 {
                    // butterflies applied after both channels assembled
                }
                planes[i] = v;
            }
            if channels == 2 {
                for k in 0..size {
                    let t = planes[0][k] - planes[1][k];
                    planes[0][k] += planes[1][k];
                    planes[1][k] = t;
                }
            }
            let mut frame = AVFrame::new();
            frame.format = rustmpeg_util::av_get_sample_fmt("fltp");
            frame.nb_samples = size as i32;
            frame.sample_rate = st.sample_rate;
            frame.channels = channels as i32;
            for (i, p) in planes.iter().enumerate() {
                let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
                frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[i] = bytes.len() as i32;
            }
            self.queue.push_back(frame);
        } else {
            st.discarded_packets += 1;
        }

        std::mem::swap(&mut st.curr_frame, &mut st.prev_frame);
        Ok(())
    }
}

impl Decoder for TwinVqDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rb32 = |b: &[u8]| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i32;
        let channels = rb32(&ed[0..4]) + 1;
        let bit_rate = rb32(&ed[4..8]) * 1000;
        let isampf = rb32(&ed[8..12]);
        if !(8..=44).contains(&isampf) {
            return Err(AVERROR_INVALIDDATA);
        }
        let sample_rate = match isampf {
            44 => 44100,
            22 => 22050,
            11 => 11025,
            _ => isampf * 1000,
        };
        if channels <= 0 || channels > CHANNELS_MAX as i32 {
            return Err(-1);
        }
        let channels = channels as usize;
        let ibps = bit_rate / (1000 * channels as i32);
        if !(8..=48).contains(&ibps) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mtab = match (isampf << 8) + ibps {
            2056 => mode_08_08(),
            2824 => mode_11_08(),
            2826 => mode_11_10(),
            4112 => mode_16_16(),
            5652 => mode_22_20(),
            5656 => mode_22_24(),
            5664 => mode_22_32(),
            11304 => mode_44_40(),
            11312 => mode_44_48(),
            _ => return Err(-1),
        };
        let frame_size_bits = bit_rate as usize * mtab.size / sample_rate as usize + 8;
        let mut block_align = par.block_align as usize;
        if block_align == 0 {
            block_align = (frame_size_bits + 7) >> 3;
        }
        if block_align * 8 / frame_size_bits > 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frames_per_packet = block_align * 8 / frame_size_bits;
        if frames_per_packet == 0 || frames_per_packet > 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        let params = init_bitstream_params(&mtab, channels, bit_rate, sample_rate);

        // cos tabs (init_mdct_win)
        let mut cos_tabs: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..3usize {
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

        // sine windows for size_m, size_s/2, size
        let size_s = mtab.size / mtab.fmode[FT_SHORT].sub;
        let size_m = mtab.size / mtab.fmode[FT_MEDIUM].sub;
        let max_log2 = av_log2(mtab.size as i32) as usize;
        let mut sine_windows: Vec<Vec<f32>> = vec![Vec::new(); max_log2 + 1];
        for &n in &[size_m, size_s / 2, mtab.size] {
            let l = av_log2(n as i32) as usize;
            if sine_windows[l].is_empty() {
                sine_windows[l] = sine_window(n);
            }
        }

        let mut bark_hist = [[[0.1f32; 40]; 2]; 3];
        for a in bark_hist.iter_mut() {
            for b in a.iter_mut() {
                b.fill(0.1);
            }
        }
        let _ = &mut bark_hist;

        let table_size = 2 * mtab.size * channels;
        self.state = Some(TwinVqState {
            mtab,
            params,
            channels,
            sample_rate,
            bit_rate,
            block_align,
            frame_size_bits,
            frames_per_packet,
            discarded_packets: 0,
            lsp_hist: [[0.0; 20]; 2],
            bark_hist,
            cos_tabs,
            sine_windows,
            tmp_buf: vec![0f32; mtab.size],
            spectrum: vec![0f32; mtab.size * channels],
            curr_frame: vec![0f32; table_size],
            prev_frame: vec![0f32; table_size],
            last_block_pos: [0; 2],
            bits: [FrameData::new(), FrameData::new()],
            queue: VecDeque::new(),
            flushed: false,
            opened: true,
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
                let data = pkt.data();
                let data = data.to_vec();
                self.decode_packet(&data)?;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        // also drain nested queue
        if let Some(st) = self.state.as_mut() {
            if let Some(f) = st.queue.pop_front() {
                return Ok(f);
            }
        }
        if self.flushed {
            Err(rustmpeg_util::AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TWINVQ
    }

    fn name(&self) -> &'static str {
        "twinvq"
    }
}
