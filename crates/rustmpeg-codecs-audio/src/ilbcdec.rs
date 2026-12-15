//! iLBC decoder - port of ilbcdec.c (release/9.1 fetched sources;
//! 20ms mode verified against oracle). Integer fixed-point throughout;
//! the enhancer is not used (s->enhancer == 0 in FFmpeg).

use crate::ilbc_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ILBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

type I16 = i16;

const LPC_N_20MS: usize = 1;
const LPC_N_30MS: usize = 2;
const LPC_N_MAX: usize = 2;
const LSF_NSPLIT: usize = 3;
const NASUB_MAX: usize = 4;
const LPC_FILTERORDER: usize = 10;
const NSUB_MAX: usize = 6;
const SUBL: usize = 40;

const ST_MEM_L_TBL: usize = 85;
const MEM_LF_TBL: usize = 147;
const STATE_SHORT_LEN_20MS: usize = 57;
const STATE_SHORT_LEN_30MS: usize = 58;

const BLOCKL_MAX: usize = 240;
const CB_MEML: usize = 147;
const CB_NSTAGES: usize = 3;
const CB_HALFFILTERLEN: usize = 4;
const CB_FILTERLEN: usize = 8;

const ENH_NBLOCKS_TOT: usize = 8;
const ENH_BLOCKL: usize = 80;
const ENH_BUFL: usize = ENH_NBLOCKS_TOT * ENH_BLOCKL;
const ENH_BUFL_FILTEROVERHEAD: usize = 3;
const NSUB_20MS: usize = 4;
const NSUB_30MS: usize = 6;
const NASUB_20MS: usize = 2;
const NASUB_30MS: usize = 4;
const STATE_LEN: usize = 80;

fn mul16(a: i32, b: i32) -> i32 {
    ((a as i16) as i32) * ((b as i16) as i32)
}

fn mul16_rsft(a: i32, b: i32, c: i32) -> i32 {
    mul16(a, b) >> c
}

fn shift_w32(x: i32, c: i32) -> i32 {
    if c >= 0 {
        x.wrapping_shl(c as u32)
    } else {
        x.wrapping_shr((-c) as u32)
    }
}

fn norm_w32(a: i32) -> i32 {
    if a == 0 {
        0
    } else if a < 0 {
        (!a).leading_zeros() as i32
    } else {
        a.leading_zeros() as i32
    }
}

fn clip(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

fn gain_table(stage: usize, index: i32) -> i32 {
    let idx = index as usize;
    // ilbc_gain[] = { gain5, gain4, gain3 } (ilbcdata.h order)
    match stage {
        0 => GAIN5[idx.min(32)] as i32,
        1 => GAIN4[idx.min(16)] as i32,
        _ => GAIN3[idx.min(8)] as i32,
    }
}

#[derive(Clone)]
struct IlbcFrame {
    lsf: [i16; LSF_NSPLIT * LPC_N_MAX],
    cb_index: [i16; CB_NSTAGES * (NASUB_MAX + 1)],
    gain_index: [i16; CB_NSTAGES * (NASUB_MAX + 1)],
    ifm: i16,
    state_first: i16,
    idx: [i16; STATE_SHORT_LEN_30MS],
    start: i16,
}

impl Default for IlbcFrame {
    fn default() -> Self {
        Self {
            lsf: [0; LSF_NSPLIT * LPC_N_MAX],
            cb_index: [0; CB_NSTAGES * (NASUB_MAX + 1)],
            gain_index: [0; CB_NSTAGES * (NASUB_MAX + 1)],
            ifm: 0,
            state_first: 0,
            idx: [0; STATE_SHORT_LEN_30MS],
            start: 0,
        }
    }
}

struct IlbcState {
    mode: i32,
    frame: IlbcFrame,
    prev_enh_pl: bool,
    cons_pli_count: i32,
    last_lag: i16,
    state_short_len: usize,
    lpc_n: usize,
    nasub: usize,
    nsub: usize,
    block_samples: usize,
    lsfdeq: [i16; LPC_FILTERORDER * LPC_N_MAX],
    lsfold: [i16; LPC_FILTERORDER],
    synt_mem: [i16; LPC_FILTERORDER],
    lsfdeqold: [i16; LPC_FILTERORDER],
    weightdenum: [i16; (LPC_FILTERORDER + 1) * NSUB_MAX],
    syntdenum: [i16; NSUB_MAX * (LPC_FILTERORDER + 1)],
    old_syntdenum: [i16; NSUB_MAX * (LPC_FILTERORDER + 1)],
    enh_buf: [i16; ENH_BUFL + ENH_BUFL_FILTEROVERHEAD],
    prev_residual: [i16; NSUB_MAX * SUBL],
    decresidual: [i16; BLOCKL_MAX],
    plc_residual: [i16; BLOCKL_MAX + LPC_FILTERORDER],
    seed: i16,
    prev_pli: i16,
    prev_scale: i16,
    prev_lag: i16,
    per_square: i16,
    prev_lpc: [i16; LPC_FILTERORDER + 1],
    plc_lpc: [i16; LPC_FILTERORDER + 1],
    hpimemx: [i16; 2],
    hpimemy: [i16; 4],
}

impl IlbcState {
    fn new() -> Self {
        Self {
            mode: 20,
            frame: IlbcFrame::default(),
            prev_enh_pl: false,
            cons_pli_count: 0,
            last_lag: 0,
            state_short_len: STATE_SHORT_LEN_20MS,
            lpc_n: LPC_N_20MS,
            nasub: NASUB_20MS,
            nsub: NSUB_20MS,
            block_samples: 160,
            lsfdeq: [0; LPC_FILTERORDER * LPC_N_MAX],
            lsfold: [0; LPC_FILTERORDER],
            synt_mem: [0; LPC_FILTERORDER],
            lsfdeqold: [0; LPC_FILTERORDER],
            weightdenum: [0; (LPC_FILTERORDER + 1) * NSUB_MAX],
            syntdenum: [0; NSUB_MAX * (LPC_FILTERORDER + 1)],
            old_syntdenum: [0; NSUB_MAX * (LPC_FILTERORDER + 1)],
            enh_buf: [0; ENH_BUFL + ENH_BUFL_FILTEROVERHEAD],
            prev_residual: [0; NSUB_MAX * SUBL],
            decresidual: [0; BLOCKL_MAX],
            plc_residual: [0; BLOCKL_MAX + LPC_FILTERORDER],
            seed: 0,
            prev_pli: 0,
            prev_scale: 0,
            prev_lag: 0,
            per_square: 0,
            prev_lpc: [0; LPC_FILTERORDER + 1],
            plc_lpc: [0; LPC_FILTERORDER + 1],
            hpimemx: [0; 2],
            hpimemy: [0; 4],
        }
    }

    fn configure_mode(&mut self, mode: i32) {
        self.mode = mode;
        if mode == 30 {
            self.block_samples = 240;
            self.nsub = NSUB_30MS;
            self.nasub = NASUB_30MS;
            self.lpc_n = LPC_N_30MS;
            self.state_short_len = STATE_SHORT_LEN_30MS;
        } else {
            self.block_samples = 160;
            self.nsub = NSUB_20MS;
            self.nasub = NASUB_20MS;
            self.lpc_n = LPC_N_20MS;
            self.state_short_len = STATE_SHORT_LEN_20MS;
        }
    }
}

/// unpack_frame: returns the PLC flag (1 = lost/bad).
fn unpack_frame(s: &mut IlbcState, buf: &[u8]) -> i32 {
    let mut gb = GetBitContext::init_get_bits(buf);
    let f = &mut s.frame;
    *f = IlbcFrame::default();
    f.lsf[0] = gb.get_bits(6) as i16;
    f.lsf[1] = gb.get_bits(7) as i16;
    f.lsf[2] = gb.get_bits(7) as i16;

    if s.mode == 20 {
        f.start = gb.get_bits(2) as i16;
        f.state_first = gb.get_bits1() as i16;
        f.ifm = gb.get_bits(6) as i16;
        f.cb_index[0] = (gb.get_bits(6) as i16) << 1;
        f.gain_index[0] = (gb.get_bits(2) as i16) << 3;
        f.gain_index[1] = gb.get_bits1() as i16;
        f.gain_index[1] <<= 3;
        f.cb_index[3] = (gb.get_bits(7) as i16) << 1;
        f.gain_index[3] = gb.get_bits1() as i16;
        f.gain_index[3] <<= 4;
        f.gain_index[4] = gb.get_bits1() as i16;
        f.gain_index[4] <<= 3;
        f.gain_index[6] = gb.get_bits1() as i16;
        f.gain_index[6] <<= 4;
    } else {
        f.lsf[3] = gb.get_bits(6) as i16;
        f.lsf[4] = gb.get_bits(7) as i16;
        f.lsf[5] = gb.get_bits(7) as i16;
        f.start = gb.get_bits(3) as i16;
        f.state_first = gb.get_bits1() as i16;
        f.ifm = gb.get_bits(6) as i16;
        f.cb_index[0] = (gb.get_bits(4) as i16) << 3;
        f.gain_index[0] = gb.get_bits1() as i16;
        f.gain_index[0] <<= 4;
        f.gain_index[1] = gb.get_bits1() as i16;
        f.gain_index[1] <<= 3;
        f.cb_index[3] = (gb.get_bits(6) as i16) << 2;
        f.gain_index[3] = gb.get_bits1() as i16;
        f.gain_index[3] <<= 4;
        f.gain_index[4] = gb.get_bits1() as i16;
        f.gain_index[4] <<= 3;
    }

    let mut j = 0usize;
    while j < 48 {
        f.idx[j] = (gb.get_bits1() as i16) << 2;
        j += 1;
    }
    if s.mode == 20 {
        while j < 57 {
            f.idx[j] = (gb.get_bits1() as i16) << 2;
            j += 1;
        }
        f.gain_index[1] |= (gb.get_bits1() as i16) << 2;
        f.gain_index[3] |= (gb.get_bits(2) as i16) << 2;
        f.gain_index[4] |= (gb.get_bits1() as i16) << 2;
        f.gain_index[6] |= (gb.get_bits1() as i16) << 3;
        f.gain_index[7] = (gb.get_bits(2) as i16) << 2;
    } else {
        while j < 58 {
            f.idx[j] = (gb.get_bits1() as i16) << 2;
            j += 1;
        }
        f.cb_index[0] |= (gb.get_bits(2) as i16) << 1;
        f.gain_index[0] |= (gb.get_bits1() as i16) << 3;
        f.gain_index[1] |= (gb.get_bits1() as i16) << 2;
        f.cb_index[3] |= gb.get_bits1() as i16;
        f.cb_index[6] = (gb.get_bits1() as i16) << 7;
        f.cb_index[6] |= (gb.get_bits(6) as i16) << 1;
        f.cb_index[9] = (gb.get_bits(7) as i16) << 1;
        f.cb_index[12] = (gb.get_bits(3) as i16) << 5;
        f.cb_index[12] |= (gb.get_bits(4) as i16) << 1;
        f.gain_index[3] |= (gb.get_bits(2) as i16) << 2;
        f.gain_index[4] |= (gb.get_bits(2) as i16) << 1;
        f.gain_index[6] = (gb.get_bits(2) as i16) << 3;
        f.gain_index[7] = (gb.get_bits(2) as i16) << 2;
        f.gain_index[9] = (gb.get_bits1() as i16) << 4;
        f.gain_index[10] = (gb.get_bits1() as i16) << 3;
        f.gain_index[12] = (gb.get_bits1() as i16) << 4;
        f.gain_index[13] = (gb.get_bits1() as i16) << 3;
    }

    for k in 0..56 {
        f.idx[k] |= gb.get_bits(2) as i16;
    }

    if s.mode == 20 {
        f.idx[56] |= gb.get_bits(2) as i16;
        f.cb_index[0] |= gb.get_bits1() as i16;
        f.cb_index[1] = gb.get_bits(7) as i16;
        f.cb_index[2] = (gb.get_bits(6) as i16) << 1;
        f.cb_index[2] |= gb.get_bits1() as i16;
        f.gain_index[0] |= gb.get_bits(3) as i16;
        f.gain_index[1] |= gb.get_bits(2) as i16;
        f.gain_index[2] = gb.get_bits(3) as i16;
        f.cb_index[3] |= gb.get_bits1() as i16;
        f.cb_index[4] = (gb.get_bits(6) as i16) << 1;
        f.cb_index[4] |= gb.get_bits1() as i16;
        f.cb_index[5] = gb.get_bits(7) as i16;
        f.cb_index[6] = gb.get_bits(8) as i16;
        f.cb_index[7] = gb.get_bits(8) as i16;
        f.cb_index[8] = gb.get_bits(8) as i16;
        f.gain_index[3] |= gb.get_bits(2) as i16;
        f.gain_index[4] |= gb.get_bits(2) as i16;
        f.gain_index[5] = gb.get_bits(3) as i16;
        f.gain_index[6] |= gb.get_bits(3) as i16;
        f.gain_index[7] |= gb.get_bits(2) as i16;
        f.gain_index[8] = gb.get_bits(3) as i16;
    } else {
        f.idx[56] |= gb.get_bits(2) as i16;
        f.idx[57] |= gb.get_bits(2) as i16;
        f.cb_index[0] |= gb.get_bits1() as i16;
        f.cb_index[1] = gb.get_bits(7) as i16;
        f.cb_index[2] = (gb.get_bits(4) as i16) << 3;
        f.cb_index[2] |= gb.get_bits(3) as i16;
        f.gain_index[0] |= gb.get_bits(3) as i16;
        f.gain_index[1] |= gb.get_bits(2) as i16;
        f.gain_index[2] = gb.get_bits(3) as i16;
        f.cb_index[3] |= gb.get_bits1() as i16;
        f.cb_index[4] = (gb.get_bits(4) as i16) << 3;
        f.cb_index[4] |= gb.get_bits(3) as i16;
        f.cb_index[5] = gb.get_bits(7) as i16;
        f.cb_index[6] |= gb.get_bits1() as i16;
        f.cb_index[7] = (gb.get_bits(5) as i16) << 3;
        f.cb_index[7] |= gb.get_bits(3) as i16;
        f.cb_index[8] = gb.get_bits(8) as i16;
        f.cb_index[9] |= gb.get_bits1() as i16;
        f.cb_index[10] = (gb.get_bits(4) as i16) << 4;
        f.cb_index[10] |= gb.get_bits(4) as i16;
        f.cb_index[11] = gb.get_bits(8) as i16;
        f.cb_index[12] |= gb.get_bits1() as i16;
        f.cb_index[13] = (gb.get_bits(3) as i16) << 5;
        f.cb_index[13] |= gb.get_bits(5) as i16;
        f.cb_index[14] = gb.get_bits(8) as i16;
        f.gain_index[3] |= gb.get_bits(2) as i16;
        f.gain_index[4] |= gb.get_bits1() as i16;
        f.gain_index[5] = gb.get_bits(3) as i16;
        f.gain_index[6] |= gb.get_bits(3) as i16;
        f.gain_index[7] |= gb.get_bits(2) as i16;
        f.gain_index[8] = gb.get_bits(3) as i16;
        f.gain_index[9] |= gb.get_bits(4) as i16;
        f.gain_index[10] |= (gb.get_bits1() as i16) << 2;
        f.gain_index[10] |= gb.get_bits(2) as i16;
        f.gain_index[11] = gb.get_bits(3) as i16;
        f.gain_index[12] |= gb.get_bits(4) as i16;
        f.gain_index[13] |= gb.get_bits(3) as i16;
        f.gain_index[14] = gb.get_bits(3) as i16;
    }
    gb.get_bits1() as i32
}

fn index_conv(index: &mut [i16]) {
    for k in 4..6 {
        if index[k] >= 44 && index[k] < 108 {
            index[k] += 64;
        } else if index[k] >= 108 && index[k] < 128 {
            index[k] += 128;
        }
    }
}

fn lsf_dequantization(lsfdeq: &mut [i16], index: &[i16], lpc_n: usize) {
    let mut pos = 0usize;
    let mut cb_pos = 0usize;
    for i in 0..LSF_NSPLIT {
        let dim = LSF_DIM_CODEBOOK[i] as usize;
        for j in 0..dim {
            lsfdeq[pos + j] =
                LSF_CODEBOOK[cb_pos + index[i] as usize * dim + j];
        }
        pos += dim;
        cb_pos += LSF_SIZE_CODEBOOK[i] as usize * dim;
    }
    if lpc_n > 1 {
        let mut pos = 0usize;
        let mut cb_pos = 0usize;
        for i in 0..LSF_NSPLIT {
            let dim = LSF_DIM_CODEBOOK[i] as usize;
            for j in 0..dim {
                lsfdeq[LPC_FILTERORDER + pos + j] =
                    LSF_CODEBOOK[cb_pos + index[LSF_NSPLIT + i] as usize * dim + j];
            }
            pos += dim;
            cb_pos += LSF_SIZE_CODEBOOK[i] as usize * dim;
        }
    }
}

fn lsf_check_stability(lsf: &mut [i16], dim: usize, nb_vectors: usize) {
    for _n in 0..2 {
        for m in 0..nb_vectors {
            for k in 0..dim - 1 {
                let i = m * dim + k;
                if (lsf[i + 1] as i32 - lsf[i] as i32) < 319 {
                    if lsf[i + 1] < lsf[i] {
                        lsf[i + 1] = lsf[i] + 160;
                        lsf[i] = lsf[i + 1] - 160;
                    } else {
                        lsf[i] -= 160;
                        lsf[i + 1] += 160;
                    }
                }
                lsf[i] = lsf[i].clamp(82, 25723);
            }
        }
    }
}

fn lsf_interpolate(out: &mut [i16], in1: &[i16], in2: &[i16], coef: i32, size: usize) {
    let invcoef = 16384 - coef;
    for i in 0..size {
        out[i] = ((coef * in1[i] as i32 + invcoef * in2[i] as i32 + 8192) >> 14) as i16;
    }
}

fn lsf2lsp(lsf: &[i16], lsp: &mut [i16], order: usize) {
    for i in 0..order {
        let freq = ((lsf[i] as i32 * 20861) >> 15) as i32;
        let k = (freq >> 8).min(63) as usize;
        let diff = (freq & 0xFF) as i32;
        let tmp = COS_DERIVATIVE_TBL[k] as i32 * diff;
        lsp[i] = (COS_TBL[k] as i32 + (tmp >> 12)) as i16;
    }
}

fn get_lsp_poly(lsp: &[i16], f: &mut [i32; 6]) {
    f[0] = 16777216;
    f[1] = lsp[0] as i32 * -1024;
    let mut k = 2usize;
    let mut l = 2usize;
    for i in 2usize..=5 {
        f[l] = f[l - 2];
        let mut j = i;
        while j > 1 {
            let high = ((f[l - 1] >> 16) as i16) as i32;
            let low = (((f[l - 1].wrapping_sub(high * (1 << 16))) >> 1) as i16) as i32;
            let tmp = (high * lsp[k] as i32) * 4 + (((low * lsp[k] as i32) >> 15) * 4);
            f[l] = f[l].wrapping_add(f[l - 2]).wrapping_sub(tmp);
            j -= 1;
            l -= 1;
        }
        f[l] = f[l].wrapping_sub(lsp[k] as i32 * (1 << 10));
        l += i;
        k += 2;
    }
}

fn lsf2poly(a: &mut [i16], lsf: &[i16]) {
    let mut lsp = [0i16; 10];
    lsf2lsp(lsf, &mut lsp, LPC_FILTERORDER);
    let mut f0 = [0i32; 6];
    let mut f1 = [0i32; 6];
    get_lsp_poly(&lsp[0..], &mut f0);
    get_lsp_poly(&lsp[1..], &mut f1);
    for i in (1..=5).rev() {
        f0[i] = f0[i].wrapping_add(f0[i - 1] as u32 as i32);
        f1[i] = f1[i].wrapping_sub(f1[i - 1] as u32 as i32);
    }
    a[0] = 4096;
    for i in (1..=5).rev() {
        let tmp = f0[6 - i].wrapping_add(f1[6 - i] as u32 as i32).wrapping_add(4096);
        a[6 - i] = ((tmp as u32) >> 13) as i16;
        let tmp = f0[6 - i].wrapping_sub(f1[6 - i] as u32 as i32).wrapping_add(4096);
        a[5 + i] = ((tmp as u32) >> 13) as i16;
    }
}

fn lsp_interpolate2polydec(a: &mut [i16], lsf1: &[i16], lsf2: &[i16], coef: i32, length: usize) {
    let mut lsftmp = [0i16; LPC_FILTERORDER];
    lsf_interpolate(&mut lsftmp, lsf1, lsf2, coef, length);
    lsf2poly(a, &lsftmp);
}

fn bw_expand(out: &mut [i16], inp: &[i16], coef: &[i16], length: usize) {
    out[0] = inp[0];
    for i in 1..length {
        out[i] = ((coef[i] as i32 * inp[i] as i32 + 16384) >> 15) as i16;
    }
}

fn lsp_interpolate(s: &mut IlbcState) {
    let mut lp = [0i16; LPC_FILTERORDER + 1];
    let lp_length = LPC_FILTERORDER + 1;
    if s.mode == 30 {
        let old = s.lsfdeqold;
        let cur1: [i16; 10] = s.lsfdeq[..10].try_into().unwrap();
        let cur2: [i16; 10] = s.lsfdeq[10..20].try_into().unwrap();
        lsp_interpolate2polydec(&mut lp, &old, &cur1, LSF_WEIGHT_30MS[0] as i32, LPC_FILTERORDER);
        s.syntdenum[..lp_length].copy_from_slice(&lp[..lp_length]);
        bw_expand(&mut s.weightdenum[..lp_length], &lp[..lp_length], &K_LPC_CHIRP_SYNT_DENUM, lp_length);
        let mut pos = lp_length;
        for i in 1..6 {
            lsp_interpolate2polydec(&mut lp, &cur1, &cur2, LSF_WEIGHT_30MS[i] as i32, LPC_FILTERORDER);
            s.syntdenum[pos..pos + lp_length].copy_from_slice(&lp[..lp_length]);
            bw_expand(&mut s.weightdenum[pos..pos + lp_length], &lp[..lp_length], &K_LPC_CHIRP_SYNT_DENUM, lp_length);
            pos += lp_length;
        }
        s.lsfdeqold.copy_from_slice(&s.lsfdeq[10..20]);
    } else {
        let mut pos = 0usize;
        for i in 0..s.nsub {
            let old = s.lsfdeqold;
            let cur: [i16; 10] = s.lsfdeq[..10].try_into().unwrap();
            lsp_interpolate2polydec(&mut lp, &old, &cur, LSF_WEIGHT_20MS[i] as i32, LPC_FILTERORDER);
            s.syntdenum[pos..pos + lp_length].copy_from_slice(&lp[..lp_length]);
            bw_expand(&mut s.weightdenum[pos..pos + lp_length], &lp[..lp_length], &K_LPC_CHIRP_SYNT_DENUM, lp_length);
            pos += lp_length;
        }
        s.lsfdeqold.copy_from_slice(&s.lsfdeq[..10]);
    }
}

/// filter_mafq12 with in_ptr offset into a backing buffer of i16.
/// Layout: we model windows as slices with an offset so negative indices
/// can be handled by the caller (mem has CB_HALFFILTERLEN headroom).
fn filter_mafq12(in_ptr: &[i16], out_ptr: &mut [i16], b: &[i16], length: usize) {
    for i in 0..length {
        let mut o: i32 = 0;
        for j in 0..b.len() {
            let v = if j <= i { in_ptr[i - j] } else { 0 };
            o = o.wrapping_add(b[j] as i32 * v as i32);
        }
        o = o.clamp(-134217728, 134215679);
        out_ptr[i] = ((o + 2048) >> 12) as i16;
    }
}

/// filter_mafq12 where the input window starts `off` before the first output
/// position (C reads in_ptr[i-j] with in_ptr already offset into mem).
fn filter_mafq12_off(in_ptr: &[i16], in_off: usize, out_ptr: &mut [i16], b: &[i16], length: usize) {
    for i in 0..length {
        let mut o: i32 = 0;
        for j in 0..b.len() {
            let idx = in_off + i;
            let v = if j <= idx { in_ptr[idx - j] } else { 0 };
            o = o.wrapping_add(b[j] as i32 * v as i32);
        }
        o = o.clamp(-134217728, 134215679);
        out_ptr[i] = ((o + 2048) >> 12) as i16;
    }
}

fn filter_arfq12(data: &mut [i16], coef: &[i16], data_length: usize) {
    // data_out aliases data_in (same buffer); coefficients[0] is the input gain.
    for i in 0..data_length {
        let mut sum: i32 = 0;
        for j in (1..coef.len()).rev() {
            let v = if j <= i { data[i - j] } else { 0 };
            sum = sum.wrapping_add(coef[j] as i32 * v as i32);
        }
        let mut output = (coef[0] as i32 * data[i] as i32).wrapping_sub(sum);
        output = output.clamp(-134217728, 134215679);
        data[i] = ((output + 2048) >> 12) as i16;
    }
}

fn state_construct(s: &IlbcState, ifm: i16, idx: &[i16], synt_denum: &[i16], out_fix: &mut [i16], len: usize) {
    let mut numerator = [0i16; LPC_FILTERORDER + 1];
    for k in 0..LPC_FILTERORDER + 1 {
        numerator[k] = synt_denum[LPC_FILTERORDER - k];
    }
    let max_val = FRG_QUANT_MOD[ifm as usize] as i32;

    // sampleVal buffer with LPC_FILTERORDER headroom, length 2*len data
    let mut sample_val = [0i16; 2 * STATE_SHORT_LEN_30MS + LPC_FILTERORDER];
    let off = LPC_FILTERORDER;
    if ifm < 37 {
        for k in 0..len {
            let v = (mul16(max_val, ILBC_STATE[idx[len - 1 - k] as usize] as i32) + 2097152) >> 22;
            sample_val[off + k] = v as i16;
        }
    } else if ifm < 59 {
        for k in 0..len {
            let v = (mul16(max_val, ILBC_STATE[idx[len - 1 - k] as usize] as i32) + 262144) >> 19;
            sample_val[off + k] = v as i16;
        }
    } else {
        for k in 0..len {
            let v = (mul16(max_val, ILBC_STATE[idx[len - 1 - k] as usize] as i32) + 65536) >> 17;
            sample_val[off + k] = v as i16;
        }
    }
    // rest zero already
    // MA filter: sampleVal -> sampleMa. C's sampleVal points 10 into the vec,
    // history reads the zeroed headroom before it; our guard yields 0 there.
    let mut sample_ma = [0i16; 2 * STATE_SHORT_LEN_30MS + LPC_FILTERORDER];
    filter_mafq12(&sample_val[off..off + len + LPC_FILTERORDER], &mut sample_ma[off..off + len + LPC_FILTERORDER], &numerator, len + LPC_FILTERORDER);
    // AR filter: sampleMa -> sampleAr. C uses separate input (sampleMaVec)
    // and output (sampleValVec) buffers; sampleAr headroom is zero. Model
    // with clones: input = MA output then zeros; output starts zeroed.
    let mut sample = [0i16; 2 * STATE_SHORT_LEN_30MS + LPC_FILTERORDER];
    let data_in: Vec<i16> = sample_ma[off..off + 2 * len].to_vec();
    // history for i<10 reads sampleAr headroom zeros (guard in filter).
    // C: filter_arfq12(sampleMa, sampleAr, syntdenum, 11, 2*len)
    // data_out[i-j] reads already-written output for j>0 within this call
    // Reproduce by running on `sample` slice starting at off with length 2*len,
    // but sampleMa beyond len+ORDER is zero (memset pattern) - sampleMaVec is
    // zero-initialized so positions >= off+len+ORDER read as 0. Our sample_ma
    // buffer is zero elsewhere, good.
    {
        // separate in/out: run AR reading data_in, writing sample[off..]
        let out_slice = &mut sample[off..off + 2 * len];
        for i in 0..2 * len {
            let mut sum: i32 = 0;
            for j in (1..synt_denum.len()).rev() {
                let v = if j <= i { out_slice[i - j] } else { 0 };
                sum = sum.wrapping_add(synt_denum[j] as i32 * v as i32);
            }
            let mut output = (synt_denum[0] as i32 * data_in[i] as i32).wrapping_sub(sum);
            output = output.clamp(-134217728, 134215679);
            out_slice[i] = ((output + 2048) >> 12) as i16;
        }
    }
    let _ = s;
    for k in 0..len {
        out_fix[k] = sample[off + (len - 1 - k)].wrapping_add(sample[off + (2 * len - 1 - k)]);
    }
}

fn gain_dequantization(index: i32, max_in: i32, stage: usize) -> i32 {
    let scale = 1638.max(max_in.abs());
    ((scale * gain_table(stage, index)) + 8192) >> 14
}

fn create_augmented_vector(index: i32, buffer: &mut [i16], buf_off: usize, cbvec: &mut [i16]) {
    // buffer points at mem+lMem in C; we pass (mem, off) where off = lMem.
    let ilen = 4.min(index.max(0)) as usize;
    let ilow = (index as usize) - ilen;
    let idx = index as usize;
    // memcpy(cbVec, buffer - index, index*2)
    for k in 0..idx {
        cbvec[k] = buffer[buf_off + k - idx];
    }
    // vector_multiplication(&cbVec[ilow], buffer-index-ilen, alpha, ilen, 15)
    for i in 0..ilen {
        cbvec[ilow + i] = mul16_rsft(buffer[buf_off + i - idx - ilen] as i32, ALPHA[i] as i32, 15) as i16;
    }
    // vector_rmultiplication(tmp, buffer-ilen, &alpha[ilen-1], ilen, 15): tmp[i] = in[i] * win[-i]
    let mut cb_tmp = [0i16; 4];
    for i in 0..ilen {
        // int16_t *win = &alpha[interpolation_length - 1]; win[-i] = alpha[ilen-1-i]
        cb_tmp[i] = mul16_rsft(buffer[buf_off + i - ilen] as i32, ALPHA[ilen - 1 - i] as i32, 15) as i16;
    }
    // add_vector_and_shift(&cbVec[ilow], &cbVec[ilow], cbVecTmp, ilen, 0)
    for i in 0..ilen {
        cbvec[ilow + i] = ((cbvec[ilow + i] as i32 + cb_tmp[i] as i32) >> 0) as i16;
    }
    // memcpy(cbVec + index, buffer - index, min(SUBL-index, index))
    let n = (SUBL - idx).min(idx);
    for k in 0..n {
        cbvec[idx + k] = buffer[buf_off + k - idx];
    }
}

fn get_codebook(cbvec: &mut [i16], mem: &mut [i16], mem_off: usize, index: i32, l_mem: i32, cbveclen: i32) {
    // mem_off = index of mem[0] in the backing buffer (CB_HALFFILTERLEN headroom
    // sits before it); C accesses mem[-4..lMem+4).
    let lm = l_mem as usize;
    let cl = cbveclen as usize;
    let mut base_size = lm as i32 - cbveclen + 1;
    if cbveclen as usize == SUBL {
        base_size += cbveclen / 2;
    }
    if index < lm as i32 - cbveclen + 1 {
        let k = (index + cbveclen) as usize;
        let src = mem_off + lm - k;
        for i in 0..cl {
            cbvec[i] = mem[src + i];
        }
    } else if index < base_size {
        for v in cbvec.iter_mut().take(cl) { *v = 0; }
        let k = mul16(2, index - (lm as i32 - cbveclen + 1)) + cbveclen;
        let lag = k / 2;
        create_augmented_vector(lag, mem, mem_off + lm, cbvec);
    } else {
        let mut tempbuff2 = [0i16; SUBL + 5];
        if index - base_size < lm as i32 - cbveclen + 1 {
            let mem_ind_test = lm as i32 - (index - base_size + cbveclen);
            // zero mem[-4..0] and mem[lMem..lMem+4]
            for i in 0..CB_HALFFILTERLEN {
                mem[mem_off - CB_HALFFILTERLEN + i] = 0;
                mem[mem_off + lm + i] = 0;
            }
            let start = (mem_off as i32 + mem_ind_test + 4) as usize;
            let base = start - 4;
            let srcv: Vec<i16> = mem[base - 3..start + cl + CB_FILTERLEN].to_vec();
            let mut outv = [0i16; SUBL];
            filter_mafq12_off(&srcv, 7, &mut outv, &K_CB_FILTERS_REV, cl);
            cbvec[..cl].copy_from_slice(&outv[..cl]);
        } else {
            for v in cbvec.iter_mut().take(cl) { *v = 0; }
            let mem_ind_test = lm as i32 - cbveclen - CB_FILTERLEN as i32;
            for i in 0..CB_HALFFILTERLEN {
                mem[mem_off + lm + i] = 0;
            }
            let start = (mem_off as i32 + mem_ind_test + 7) as usize;
            let base = start - 7;
            let src: Vec<i16> = mem[base..start + cl + 5 + CB_FILTERLEN].to_vec();
            filter_mafq12_off(&src, 7, &mut tempbuff2, &K_CB_FILTERS_REV, cl + 5);
            let lag = (cbveclen << 1) - 20 + index - base_size - lm as i32 - 1;
            create_augmented_vector(lag, &mut tempbuff2, SUBL + 5, cbvec);
        }
    }
}

fn construct_vector(decvector: &mut [i16], index: &[i16], gain_index: &[i16], mem: &mut [i16], mem_off: usize, l_mem: i32, veclen: i32) {
    let g0 = gain_dequantization(gain_index[0] as i32, 16384, 0);
    let g1 = gain_dequantization(gain_index[1] as i32, g0, 1);
    let g2 = gain_dequantization(gain_index[2] as i32, g1, 2);
    let mut cb0 = [0i16; SUBL];
    let mut cb1 = [0i16; SUBL];
    let mut cb2 = [0i16; SUBL];
    get_codebook(&mut cb0, mem, mem_off, index[0] as i32, l_mem, veclen);
    get_codebook(&mut cb1, mem, mem_off, index[1] as i32, l_mem, veclen);
    get_codebook(&mut cb2, mem, mem_off, index[2] as i32, l_mem, veclen);
    let gains = [g0, g1, g2];
    for j in 0..veclen as usize {
        let mut a32 = mul16(gains[0], cb0[j] as i32) as u32;
        a32 = a32.wrapping_add(mul16(gains[1], cb1[j] as i32) as u32);
        a32 = a32.wrapping_add(mul16(gains[2], cb2[j] as i32) as u32);
        decvector[j] = (((a32 as i32) + 8192) >> 14) as i16;
    }
}

fn reverse_memcpy(dest: &mut [i16], dest_end_idx: usize, source: &[i16], src_start: usize, length: usize) {
    // C: destPtr starts at given end pointer and decrements
    for j in 0..length {
        dest[dest_end_idx - j] = source[src_start + j];
    }
}

fn decode_residual(s: &mut IlbcState) {
    // Work on a copy-friendly mem buffer with headroom both sides.
    // memVec = s->prevResidual (CB_MEML=147 entries); mem = &memVec[4].
    let diff = STATE_LEN - s.state_short_len;
    let start_pos = if s.frame.state_first == 1 {
        (((s.frame.start as i32) - 1) * SUBL as i32) as usize
    } else {
        (((s.frame.start as i32) - 1) * SUBL as i32 + diff as i32) as usize
    };
    let syntd = s.syntdenum.to_vec();
    let ifm = s.frame.ifm;
    let idxv = s.frame.idx.to_vec();
    let ssl = s.state_short_len;
    let syn_off = (((s.frame.start as i32) - 1) as usize) * (LPC_FILTERORDER + 1);
    {
        let mut tmp_out: Vec<i16> = vec![0; ssl];
        state_construct(s, ifm, &idxv, &syntd[syn_off..syn_off + LPC_FILTERORDER + 1], &mut tmp_out, ssl);
        s.decresidual[start_pos..start_pos + ssl].copy_from_slice(&tmp_out);
    }

    // mem buffer: backing = prevResidual with 4 headroom each side => size CB_MEML+8
    let mut mem: Vec<i16> = vec![0; CB_MEML + 8 + 16];
    let moff = CB_HALFFILTERLEN; // mem[0] at backing[4]
    let mut reverse_dec = s.enh_buf; // copy of enh_buf storage used as scratch

    if s.frame.state_first != 0 {
        for i in 0..(CB_MEML - ssl) { mem[moff + i] = 0; }
        mem[moff + CB_MEML - ssl..moff + CB_MEML].copy_from_slice(&s.decresidual[start_pos..start_pos + ssl]);
        let cbi = s.frame.cb_index.to_vec();
        let gi = s.frame.gain_index.to_vec();
        let mut out: Vec<i16> = vec![0; diff];
        construct_vector(&mut out, &cbi, &gi, &mut mem, moff + CB_MEML - ST_MEM_L_TBL, ST_MEM_L_TBL as i32, diff as i32);
        s.decresidual[start_pos + ssl..start_pos + ssl + diff].copy_from_slice(&out[..diff]);
    } else {
        // reverse_memcpy(mem + CB_MEML - 1, decresidual + start_pos, ssl)
        for j in 0..ssl {
            mem[moff + CB_MEML - 1 - j] = s.decresidual[start_pos + j];
        }
        for i in 0..(CB_MEML - ssl) { mem[moff + i] = 0; }
        let cbi = s.frame.cb_index.to_vec();
        let gi = s.frame.gain_index.to_vec();
        let mut out: Vec<i16> = vec![0; diff];
        construct_vector(&mut out, &cbi, &gi, &mut mem, moff + CB_MEML - ST_MEM_L_TBL, ST_MEM_L_TBL as i32, diff as i32);
        reverse_dec[..diff].copy_from_slice(&out);
        // reverse_memcpy(&decresidual[start_pos - 1], reverseDecresidual, diff)
        for j in 0..diff {
            s.decresidual[start_pos - 1 - j] = reverse_dec[j];
        }
    }

    let mut subcount = 1usize;
    let nfor = s.nsub as i32 - s.frame.start as i32 - 1;
    if nfor > 0 {
        for i in 0..(CB_MEML - STATE_LEN) { mem[moff + i] = 0; }
        let src = (((s.frame.start as i32) - 1) * SUBL as i32) as usize;
        mem[moff + CB_MEML - STATE_LEN..moff + CB_MEML].copy_from_slice(&s.decresidual[src..src + STATE_LEN]);
        for subframe in 0..nfor as usize {
            let dst = ((s.frame.start + 1) as usize + subframe) * SUBL;
            let cbi: Vec<i16> = s.frame.cb_index[subcount * CB_NSTAGES..subcount * CB_NSTAGES + 3].to_vec();
            let gi: Vec<i16> = s.frame.gain_index[subcount * CB_NSTAGES..subcount * CB_NSTAGES + 3].to_vec();
            let mut out: Vec<i16> = vec![0; SUBL];
            construct_vector(&mut out, &cbi, &gi, &mut mem, moff, MEM_LF_TBL as i32, SUBL as i32);
            s.decresidual[dst..dst + SUBL].copy_from_slice(&out);
            // memmove(mem, mem+SUBL, CB_MEML-SUBL); memcpy(mem+CB_MEML-SUBL, ...)
            mem.copy_within(moff + SUBL..moff + CB_MEML, moff);
            mem[moff + CB_MEML - SUBL..moff + CB_MEML].copy_from_slice(&out);
            subcount += 1;
        }
    }

    let nback = s.frame.start as i32 - 1;
    if nback > 0 {
        let mut meml_gotten = SUBL * (s.nsub + 1 - s.frame.start as usize);
        if meml_gotten > CB_MEML { meml_gotten = CB_MEML; }
        let src = (((s.frame.start as i32) - 1) * SUBL as i32) as usize;
        for j in 0..meml_gotten {
            mem[moff + CB_MEML - 1 - j] = s.decresidual[src + j];
        }
        for i in 0..(CB_MEML - meml_gotten) { mem[moff + i] = 0; }
        for subframe in 0..nback as usize {
            let cbi: Vec<i16> = s.frame.cb_index[subcount * CB_NSTAGES..subcount * CB_NSTAGES + 3].to_vec();
            let gi: Vec<i16> = s.frame.gain_index[subcount * CB_NSTAGES..subcount * CB_NSTAGES + 3].to_vec();
            let mut out: Vec<i16> = vec![0; SUBL];
            construct_vector(&mut out, &cbi, &gi, &mut mem, moff, MEM_LF_TBL as i32, SUBL as i32);
            reverse_dec[subframe * SUBL..subframe * SUBL + SUBL].copy_from_slice(&out);
            mem.copy_within(moff + SUBL..moff + CB_MEML, moff);
            mem[moff + CB_MEML - SUBL..moff + CB_MEML].copy_from_slice(&out);
            subcount += 1;
        }
        // reverse_memcpy(decresidual + SUBL*Nback - 1, reverseDecresidual, SUBL*Nback)
        let total = SUBL * nback as usize;
        for j in 0..total {
            s.decresidual[SUBL * nback as usize - 1 - j] = reverse_dec[j];
        }
    }
    s.enh_buf = reverse_dec;
}

fn max_abs_value_w16(vector: &[i16]) -> i32 {
    let mut maximum = 0i32;
    for &v in vector {
        let a = (v as i32).abs();
        if a > maximum { maximum = a; }
    }
    maximum.min(i16::MAX as i32)
}

fn get_size_in_bits(mut n: u32) -> i32 {
    let mut bits = 0i32;
    if n & 0xFFFF0000 != 0 { bits = 16; }
    if n >> bits & 0xFF00 != 0 { bits += 8; }
    if n >> bits & 0xF0 != 0 { bits += 4; }
    if n >> bits & 0x0C != 0 { bits += 2; }
    if n >> bits & 0x02 != 0 { bits += 1; }
    if n >> bits & 0x01 != 0 { bits += 1; }
    let _ = &mut n;
    bits
}

fn scale_dot_product(v1: &[i16], v2: &[i16], scaling: i32) -> i32 {
    let mut sum: i64 = 0;
    for i in 0..v1.len().min(v2.len()) {
        sum += ((v1[i] as i32 * v2[i] as i32) >> scaling) as i64;
    }
    sum.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

fn correlation(buffer: &[i16], blen: usize, lag: i32, srange: usize, scale: i32) -> (i32, i32) {
    let base = blen - srange;
    let p1: Vec<i16> = buffer[base..base + srange].to_vec();
    let p2: Vec<i16> = buffer[base - lag as usize..base - lag as usize + srange].to_vec();
    let mut corr = scale_dot_product(&p1, &p2, scale);
    let mut ener = scale_dot_product(&p2, &p2, scale);
    if ener == 0 {
        corr = 0;
        ener = 1;
    }
    (corr, ener)
}

// do_plc with PLI==0 only in the no-loss path; full PLC port follows.
fn do_plc(s: &mut IlbcState, pli: i16, decresidual: &[i16], lpc: &[i16]) {
    if pli == 1 {
        do_plc_loss(s, decresidual);
    } else {
        s.plc_residual[..s.block_samples].copy_from_slice(&decresidual[..s.block_samples]);
        s.plc_lpc.copy_from_slice(&lpc[..LPC_FILTERORDER + 1]);
        s.cons_pli_count = 0;
    }
    s.prev_pli = pli;
    let pl = s.plc_lpc;
    s.prev_lpc.copy_from_slice(&pl);
    let bs = s.block_samples;
    let pr: Vec<i16> = s.plc_residual[..bs].to_vec();
    s.prev_residual[..bs].copy_from_slice(&pr);
}

fn do_plc_loss(s: &mut IlbcState, _decresidual: &[i16]) {
    s.cons_pli_count += 1;
    let bs = s.block_samples;
    let (lag0, max_per_square) = if s.prev_pli != 1 {
        let prev: Vec<i16> = s.prev_residual[..bs].to_vec();
        let maxv = max_abs_value_w16(&prev);
        let mut scale3 = (get_size_in_bits(maxv as u32) << 1) - 25;
        if scale3 < 0 { scale3 = 0; }
        s.prev_scale = scale3 as i16;
        let inlag = s.last_lag as i32;
        let corr_len = 60.min(bs as i32 - (inlag + 3)).max(0) as usize;
        let mut lag = inlag - 3;
        let (mut cross, mut ener) = correlation(&prev, bs, lag, corr_len, scale3);
        let shift_max0 = get_size_in_bits(cross.unsigned_abs()) - 15;
        let mut shift_max = shift_max0;
        let mut cross_square_max = mul16_rsft(shift_w32(cross, -shift_max), shift_w32(cross, -shift_max), 15) as i16;
        let mut ener_comp = ener;
        for j in (inlag - 2)..=(inlag + 3) {
            let (cross_comp, ener_c) = correlation(&prev, bs, j, corr_len, scale3);
            ener_comp = ener_c;
            let shift1 = get_size_in_bits(cross_comp.unsigned_abs()) - 15;
            let cross_square = mul16_rsft(shift_w32(cross_comp, -shift1), shift_w32(cross_comp, -shift1), 15) as i16;
            let shift2 = get_size_in_bits(ener.unsigned_abs()) - 15;
            let measure = mul16(shift_w32(ener, -shift2), cross_square as i32);
            let shift3 = get_size_in_bits(ener_c.unsigned_abs()) - 15;
            let max_measure = mul16(shift_w32(ener_c, -shift3), cross_square_max as i32);
            let (tmp1, tmp2) = if ((shift_max << 1) + shift3) > ((shift1 << 1) + shift2) {
                (((shift_max << 1) + shift3 - (shift1 << 1) - shift2).min(31), 0)
            } else {
                (0, ((shift1 << 1) + shift2 - (shift_max << 1) - shift3).min(31))
            };
            if (measure >> tmp1) > (max_measure >> tmp2) {
                lag = j;
                cross_square_max = cross_square;
                cross = cross_comp;
                shift_max = shift1;
                ener = ener_c;
            }
        }
        let tail: Vec<i16> = prev[bs - corr_len..bs].to_vec();
        let tmp2w = scale_dot_product(&tail, &tail, scale3);
        let mps = if tmp2w > 0 && ener_comp > 0 {
            let scale1 = norm_w32(tmp2w) - 16;
            let tmp1v = shift_w32(tmp2w, scale1);
            let scale2 = norm_w32(ener) - 16;
            let tmp2v = shift_w32(ener, scale2);
            let denom = mul16_rsft(tmp1v, tmp2v, 16) as i16;
            let totscale = scale1 + scale2 - 1;
            let t1 = shift_w32(cross, totscale >> 1);
            let t2 = shift_w32(cross, totscale - (totscale >> 1));
            let nom = mul16(t1, t2);
            if denom != 0 { nom / denom as i32 } else { 0x7FFFFFFF }
        } else { 0 };
        (lag as i16, mps as i16)
    } else {
        (s.prev_lag, s.per_square)
    };

    let mut use_gain: i32 = 32767;
    if s.cons_pli_count * bs as i32 > 320 {
        use_gain = 29491;
    }
    let pitchfact: i32 = if max_per_square as i32 > 7868 {
        32767
    } else if max_per_square as i32 > 839 {
        let mut ind = 5usize;
        while (max_per_square as i32) < K_PLC_PER_SQR[ind] as i32 && ind > 0 {
            ind -= 1;
        }
        let t = K_PLC_PITCH_FACT[ind] as i32
            + mul16_rsft(K_PLC_PF_SLOPE[ind] as i32, max_per_square as i32 - K_PLC_PER_SQR[ind] as i32, 11);
        t.min(32767)
    } else {
        0
    };

    let mut use_lag = lag0 as i32;
    if lag0 < 80 {
        use_lag = 2 * lag0 as i32;
    }

    let mut randvec = [0i16; BLOCKL_MAX];
    let mut energy: i32 = 0;
    let prev: Vec<i16> = s.prev_residual[..bs].to_vec();
    let mut plc: Vec<i16> = vec![0; BLOCKL_MAX + LPC_FILTERORDER];
    for i in 0..bs {
        s.seed = (mul16(s.seed as i32, 31821) + 13849) as i16;
        let randlag = 53 + (s.seed as i32 & 63);
        let pick = i as i32 - randlag;
        randvec[i] = if pick < 0 { prev[bs as i32 as usize + pick as usize] } else { prev[pick as usize] };
        let pick2 = i as i32 - use_lag;
        plc[i] = if pick2 < 0 { prev[bs as i32 as usize + pick2 as usize] } else { plc[pick2 as usize] };
        let tot_gain = if i < 80 {
            use_gain
        } else if i < 160 {
            mul16_rsft(31130, use_gain, 15)
        } else {
            mul16_rsft(29491, use_gain, 15)
        };
        let mixed = ((pitchfact * plc[i] as i32 + (32767 - pitchfact) * randvec[i] as i32 + 16384) >> 15) as i16;
        plc[i] = mul16_rsft(tot_gain, mixed as i32, 15) as i16;
        energy += mul16_rsft(plc[i] as i32, plc[i] as i32, s.prev_scale as i32 + 1);
    }
    if energy < shift_w32(bs as i32 * 900, -(s.prev_scale as i32) - 1) {
        for i in 0..bs {
            plc[i] = randvec[i];
        }
    }
    s.plc_residual[..bs].copy_from_slice(&plc[..bs]);
    let pl = s.prev_lpc;
    s.plc_lpc.copy_from_slice(&pl);
    s.prev_lag = lag0;
    s.per_square = max_per_square;
}

fn xcorr_coeff(target: &[i16], regressor_back: &[i16], subl: usize, search_len: usize, offset: i32) -> i16 {
    // step == -1 only. regressor_back = &regressor[-(search_len)] relative to
    // target's regressor base; we pass slices: regressor window starts at
    // regressor_back[0..] such that pos=0 is regressor[0] in C (end of buffer).
    // C: rp_beg=&regressor[-1], rp_end=&regressor[subl-1], max over
    // &regressor[-searchLen] length subl+searchLen-1.
    let maxv = max_abs_value_w16(&regressor_back[..subl + search_len - 1]);
    let shifts = if maxv > 5000 { 2 } else { 0 };

    let base_off = search_len; // index of regressor[0] within regressor_back
    let mut cross_corr_sg_mod_max: i32 = 0;
    let mut enery_mod_max: i32 = i16::MAX as i32;
    let mut totscale_max: i32 = -500;
    let mut maxlag: i32 = 0;

    let mut energy = scale_dot_product(&regressor_back[base_off..base_off + subl], &regressor_back[base_off..base_off + subl], shifts);
    let mut pos: i32 = 0;
    for k in 0..search_len {
        let rp_off = (base_off as i32 + pos) as usize;
        let rp = &regressor_back[rp_off..rp_off + subl];
        let cross_corr = scale_dot_product(target, rp, shifts);
        if energy > 0 && cross_corr > 0 {
            let cross_corr_scale = norm_w32(cross_corr) - 16;
            let cross_corr_mod = shift_w32(cross_corr, cross_corr_scale) as i16 as i32;
            let energy_scale = norm_w32(energy) - 16;
            let energy_mod = shift_w32(energy, energy_scale) as i16 as i32;
            let cross_corr_sg_mod = mul16_rsft(cross_corr_mod, cross_corr_mod, 16);
            let totscale = energy_scale - cross_corr_scale * 2;
            let mut scalediff = totscale - totscale_max;
            scalediff = scalediff.min(31).max(-31);
            let (new_crit, max_crit) = if scalediff < 0 {
                ((cross_corr_sg_mod * enery_mod_max) >> (-scalediff),
                 (cross_corr_sg_mod_max * energy_mod))
            } else {
                ((cross_corr_sg_mod * enery_mod_max),
                 (cross_corr_sg_mod_max * energy_mod) >> scalediff)
            };
            if new_crit > max_crit {
                cross_corr_sg_mod_max = cross_corr_sg_mod;
                enery_mod_max = energy_mod;
                totscale_max = totscale;
                maxlag = k as i32;
            }
        }
        pos += -1;
        // energy += step * ((rp_end^2 - rp_beg^2) >> shifts); C updates after use with
        // rp_beg/rp_end pointing at position before step increment.
        let rp_beg_off = (base_off as i32 + pos) as usize; // after pos-=1? C: rp_beg+=step AFTER energy update
        // In C the energy update uses rp_beg/rp_end from the *current* iteration
        // (before the += step at loop end). We replicate by computing here with the
        // pre-decrement positions: rp_beg = regressor[pos-1] after pos decrement in C
        // asymmetry... to match C exactly we recompute from k:
        let _ = rp_beg_off;
        let cur_pos = -(k as i32);
        let rb = (base_off as i32 + cur_pos - 1) as usize;
        let re = (base_off as i32 + cur_pos + subl as i32 - 1) as usize;
        energy = energy.wrapping_add(-((regressor_back[re] as i32 * regressor_back[re] as i32)
            .wrapping_sub(regressor_back[rb] as i32 * regressor_back[rb] as i32) >> shifts));
    }
    (maxlag + offset) as i16
}

fn hp_output(s: &mut IlbcState, signal: &mut [i16]) {
    let ba = &HP_OUT_COEFFS;
    let mut y = s.hpimemy;
    let mut x = s.hpimemx;
    for i in 0..signal.len() {
        let mut tmp = mul16(y[1] as i32, ba[3] as i32);
        tmp += mul16(y[3] as i32, ba[4] as i32);
        tmp >>= 15;
        tmp += mul16(y[0] as i32, ba[3] as i32);
        tmp += mul16(y[2] as i32, ba[4] as i32);
        tmp *= 2;
        tmp += mul16(signal[i] as i32, ba[0] as i32);
        tmp += mul16(x[0] as i32, ba[1] as i32);
        tmp += mul16(x[1] as i32, ba[2] as i32);
        x[1] = x[0];
        x[0] = signal[i];
        signal[i] = (clip(tmp + 1024, -(1 << 26), (1 << 26) - 1) >> 11) as i16;
        y[2] = y[0];
        y[3] = y[1];
        let t2 = if tmp > 268435455 {
            i32::MAX
        } else if tmp < -268435456 {
            i32::MIN
        } else {
            tmp * 8
        };
        y[0] = (t2 >> 16) as i16;
        y[1] = ((t2 - ((y[0] as i32) * (1 << 16))) >> 1) as i16;
    }
    s.hpimemy = y;
    s.hpimemx = x;
}

pub struct IlbcDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    bit_rate: i32,
    block_align: i32,
    state: IlbcState,
}

impl Default for IlbcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IlbcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            bit_rate: 0,
            block_align: 0,
            state: IlbcState::new(),
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let s = &mut self.state;
        let mut mode = s.mode;
        let pli = unpack_frame(s, data);
        if pli != 0 {
            mode = 0;
        }
        if s.frame.start < 1 || s.frame.start > 5 {
            mode = 0;
        }
        if mode != 0 {
            let mut cbi = s.frame.cb_index;
            index_conv(&mut cbi);
            s.frame.cb_index = cbi;
            lsf_dequantization(&mut s.lsfdeq, &s.frame.lsf.clone(), s.lpc_n);
            lsf_check_stability(&mut s.lsfdeq, LPC_FILTERORDER, s.lpc_n);
            lsp_interpolate(s);
            decode_residual(s);
            let nsub = s.nsub;
            let last_lag = s.last_lag;
            let syntd: Vec<i16> = s.syntdenum.to_vec();
            let lpc_off = (LPC_FILTERORDER + 1) * (nsub - 1);
            let decres = s.decresidual;
            do_plc(s, 0, &decres, &syntd[lpc_off..lpc_off + LPC_FILTERORDER + 1]);
            let _ = last_lag;
            let pr: Vec<i16> = s.plc_residual[..s.block_samples].to_vec();
            s.decresidual[..s.block_samples].copy_from_slice(&pr);
        }
        // lag search (enhancer off path)
        if s.mode == 20 {
            let bs = s.block_samples;
            let target: Vec<i16> = s.decresidual[bs - 60..bs].to_vec();
            let reg: Vec<i16> = s.decresidual[bs - 80 - 80..bs].to_vec();
            // regressor base = &decresidual[bs-80]; window for step -1 search
            // passes &regressor[-searchLen] = decresidual[bs-80-80..]
            s.last_lag = xcorr_coeff(&target, &reg, 60, 80, 20);
        } else {
            let bs = s.block_samples;
            let target: Vec<i16> = s.decresidual[bs - ENH_BLOCKL..bs].to_vec();
            let reg: Vec<i16> = s.decresidual[bs - ENH_BLOCKL - 20 - 100..bs].to_vec();
            s.last_lag = xcorr_coeff(&target, &reg, ENH_BLOCKL, 100, 20);
        }
        // plc_data = &plc_residual[10]; copy decresidual, place syntMem before it
        let bs = s.block_samples;
        s.plc_residual[LPC_FILTERORDER..LPC_FILTERORDER + bs]
            .copy_from_slice(&s.decresidual[..bs]);
        let sm = s.synt_mem;
        s.plc_residual[..LPC_FILTERORDER].copy_from_slice(&sm);
        for i in 0..s.nsub {
            let coef_off = i * (LPC_FILTERORDER + 1);
            let coef: Vec<i16> = s.syntdenum[coef_off..coef_off + LPC_FILTERORDER + 1].to_vec();
            let start = LPC_FILTERORDER + i * SUBL;
            // AR filter in place on plc_data+i*SUBL: history (i-j) reaches
            // back into plc_residual. Run on a prefix copy with the filter
            // starting at the subframe, history = preceding samples.
            let mut window: Vec<i16> = s.plc_residual[..start + SUBL].to_vec();
            let ws = start - LPC_FILTERORDER;
            for n in 0..SUBL {
                let idx = ws + LPC_FILTERORDER + n;
                let mut sum: i32 = 0;
                for j in (1..coef.len()).rev() {
                    sum = sum.wrapping_add(coef[j] as i32 * window[idx - j] as i32);
                }
                let mut output = (coef[0] as i32 * window[idx] as i32).wrapping_sub(sum);
                output = output.clamp(-134217728, 134215679);
                window[idx] = ((output + 2048) >> 12) as i16;
            }
            s.plc_residual[start..start + SUBL]
                .copy_from_slice(&window[start..start + SUBL]);
        }
        s.synt_mem.copy_from_slice(&s.plc_residual[LPC_FILTERORDER + bs - LPC_FILTERORDER..LPC_FILTERORDER + bs]);

        let mut samples: Vec<i16> = s.plc_residual[LPC_FILTERORDER..LPC_FILTERORDER + bs].to_vec();
        hp_output(s, &mut samples);
        let os = s.syntdenum;
        s.old_syntdenum.copy_from_slice(&os);
        s.prev_enh_pl = mode == 0;

        let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut frame = AVFrame::new();
        frame.format = rustmpeg_util::av_get_sample_fmt("s16");
        frame.channels = 1;
        frame.sample_rate = 8000;
        frame.nb_samples = bs as i32;
        frame.width = bs as i32;
        frame.height = bs as i32;
        frame.linesize[0] = bytes.len() as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&bytes));
        Ok(frame)
    }
}

impl Decoder for IlbcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.bit_rate = par.bit_rate as i32;
        self.block_align = par.block_align as i32;
        if self.block_align == 38 {
            self.state.configure_mode(20);
        } else if self.block_align == 50 {
            self.state.configure_mode(30);
        } else if par.bit_rate > 0 {
            self.state.configure_mode(if par.bit_rate <= 14000 { 30 } else { 20 });
        } else {
            // raw .ilbc packets have no par hints: infer from first packet size
            self.state.configure_mode(20);
        }
        self.opened = true;
        Ok(())
    }
    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.bit_rate == 0 && self.block_align == 0 {
                    // first packet determines mode by size (38B=20ms, 50B=30ms)
                    if pkt.data().len() == 50 {
                        self.state.configure_mode(30);
                    } else {
                        self.state.configure_mode(20);
                    }
                    self.bit_rate = 1; // only infer once
                }
                let f = self.decode(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed { Err(AVERROR_EOF) } else { Err(AVERROR_EAGAIN) }
            }
        }
    }
    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.state = IlbcState::new();
        if self.block_align == 50 || (self.bit_rate == 1 && self.state.mode == 30) {
            self.state.configure_mode(30);
        }
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ILBC
    }
    fn name(&self) -> &'static str {
        "ilbc"
    }
}
