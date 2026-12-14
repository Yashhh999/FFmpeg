//! Bink video decoder - port of libavcodec/bink.c + binkdsp.c
//! (release/9.1), versions b (bundle-direct) and >b (per-row bundles).

use crate::bink_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BINKVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

fn log2_u32(v: u32) -> i32 { 31i32 - v.leading_zeros() as i32 }

fn bink_trees() -> &'static [VlcTable; 16] {
    static T: OnceLock<[VlcTable; 16]> = OnceLock::new();
    T.get_or_init(|| {
        let mut out: Vec<VlcTable> = Vec::new();
        for i in 0..16 {
            let lens = &BINK_TREE_LENS[i * 16..i * 16 + 16];
            let maxbits = lens[15] as i32;
            let syms: Vec<i32> = BINK_TREE_BITS[i * 16..i * 16 + 16].iter().map(|&v| v as i32).collect();
            // codes assigned incrementally in order (ff_vlc_init_from_lengths)
            let mut codes: Vec<u32> = Vec::with_capacity(16);
            let mut code: u64 = 0;
            for &len in lens {
                let l = len as u32;
                if l == 0 {
                    codes.push(0);
                    continue;
                }
                codes.push((code >> (32 - l)) as u32);
                code += 1u64 << (32 - l);
            }
            out.push(VlcTable::init_sparse_le(maxbits, lens, &codes, Some(&syms)).unwrap());
        }
        out.try_into().unwrap()
    })
}

#[derive(Clone, Copy, Debug)]
struct Tree {
    vlc_num: usize,
    syms: [u8; 16],
}

impl Default for Tree {
    fn default() -> Self {
        Self { vlc_num: 0, syms: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] }
    }
}

fn get_huff(gb: &mut GetBitContext, tree: &Tree) -> i32 {
    let v = bink_trees()[tree.vlc_num].get_vlc2_le(gb);
    if v < 0 {
        return 0;
    }
    tree.syms[v as usize] as i32
}

#[derive(Clone, Debug)]
struct Bundle {
    len: i32,
    tree: Tree,
    data: Vec<u8>,
    cur_dec: usize,
    cur_ptr: usize,
    exhausted: bool,
}

impl Bundle {
    fn new(n: usize) -> Self {
        Self { len: 0, tree: Tree::default(), data: vec![0u8; n], cur_dec: 0, cur_ptr: 0, exhausted: false }
    }
    fn dec_end(&self) -> usize { self.data.len() }
}

const SRC_BLOCK_TYPES: usize = 0;
const SRC_SUB_BLOCK_TYPES: usize = 1;
const SRC_COLORS: usize = 2;
const SRC_PATTERN: usize = 3;
const SRC_X_OFF: usize = 4;
const SRC_Y_OFF: usize = 5;
const SRC_INTRA_DC: usize = 6;
const SRC_INTER_DC: usize = 7;
const SRC_RUN: usize = 8;
const NB_SRC: usize = 9;

const BINKB_SRC_BLOCK_TYPES: usize = 0;
const BINKB_SRC_COLORS: usize = 1;
const BINKB_SRC_PATTERN: usize = 2;
const BINKB_SRC_X_OFF: usize = 3;
const BINKB_SRC_Y_OFF: usize = 4;
const BINKB_SRC_INTRA_DC: usize = 5;
const BINKB_SRC_INTER_DC: usize = 6;
const BINKB_SRC_INTRA_Q: usize = 7;
const BINKB_SRC_INTER_Q: usize = 8;
const BINKB_SRC_INTER_COEFS: usize = 9;
const BINKB_NB_SRC: usize = 10;
const BINKB_BUNDLE_SIZES: [i32; 10] = [4, 8, 8, 5, 5, 11, 11, 4, 4, 7];
const BINKB_BUNDLE_SIGNED: [bool; 10] = [false, false, false, true, true, false, true, false, false, false];

fn merge(gb: &mut GetBitContext, dst: &mut [u8], src: &[u8], size: usize) {
    let mut s1 = 0usize;
    let mut s2 = size;
    let mut d = 0usize;
    let (mut a, mut b) = (size, size);
    while a > 0 && b > 0 {
        if gb.get_bits1() == 0 {
            dst[d] = src[s1];
            s1 += 1;
            a -= 1;
        } else {
            dst[d] = src[s2];
            s2 += 1;
            b -= 1;
        }
        d += 1;
    }
    while a > 0 {
        dst[d] = src[s1];
        s1 += 1;
        d += 1;
        a -= 1;
    }
    while b > 0 {
        dst[d] = src[s2];
        s2 += 1;
        d += 1;
        b -= 1;
    }
}

fn read_tree(gb: &mut GetBitContext, tree: &mut Tree) -> Result<(), i32> {
    if gb.bits_left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    tree.vlc_num = gb.get_bits(4) as usize;
    if tree.vlc_num == 0 {
        for i in 0..16 {
            tree.syms[i] = i as u8;
        }
        return Ok(());
    }
    if gb.get_bits1() != 0 {
        let mut len = gb.get_bits(3) as i32;
        let mut tmp1 = [0u8; 16];
        for i in 0..=len as usize {
            if i >= 16 { break; }
            tree.syms[i] = gb.get_bits(4) as u8;
            tmp1[tree.syms[i] as usize] = 1;
        }
        let mut i = 0usize;
        while i < 16 && len < 15 {
            if tmp1[i] == 0 {
                len += 1;
                tree.syms[len as usize] = i as u8;
            }
            i += 1;
        }
    } else {
        let len = gb.get_bits(2) as usize;
        let mut inp: Vec<u8> = (0..16).collect();
        let mut outv = vec![0u8; 16];
        for i in 0..=len {
            let size = 1usize << i;
            let mut t = 0usize;
            while t < 16 {
                let chunk = &inp[t..t + 2 * size];
                let mut dst = vec![0u8; 2 * size];
                merge(gb, &mut dst, chunk, size);
                outv[t..t + 2 * size].copy_from_slice(&dst);
                t += size << 1;
            }
            std::mem::swap(&mut inp, &mut outv);
        }
        tree.syms.copy_from_slice(&inp[..16]);
    }
    Ok(())
}

struct BinkState {
    bundles: Vec<Bundle>,
    col_high: [Tree; 16],
    col_lastval: usize,
    version: u8,
}

impl BinkState {
    fn get_value(&mut self, bundle: usize) -> i32 {
        let b = &mut self.bundles[bundle];
        if bundle < SRC_X_OFF || bundle == SRC_RUN {
            let v = b.data[b.cur_ptr] as i32;
            b.cur_ptr += 1;
            v
        } else if bundle == SRC_X_OFF || bundle == SRC_Y_OFF {
            let v = b.data[b.cur_ptr] as i8 as i32;
            b.cur_ptr += 1;
            v
        } else {
            let o = b.cur_ptr;
            let v = i16::from_le_bytes([b.data[o], b.data[o + 1]]) as i32;
            b.cur_ptr += 2;
            v
        }
    }
}

fn check_read_val(gb: &mut GetBitContext, b: &mut Bundle) -> Result<i32, i32> {
    if b.exhausted || b.cur_dec > b.cur_ptr {
        return Ok(-1);
    }
    let t = gb.get_bits(b.len);
    if t == 0 {
        b.exhausted = true;
        return Ok(-1);
    }
    Ok(t as i32)
}

fn read_runs(gb: &mut GetBitContext, b: &mut Bundle) -> Result<(), i32> {
    let t = check_read_val(gb, b)?;
    if t < 0 { return Ok(()); }
    let dec_end = b.cur_dec + t as usize;
    if dec_end > b.data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits1() != 0 {
        let v = gb.get_bits(4) as u8;
        for i in b.cur_dec..dec_end {
            b.data[i] = v;
        }
        b.cur_dec = dec_end;
    } else {
        while b.cur_dec < dec_end {
            let v = get_huff(gb, &b.tree.clone()) as u8;
            b.data[b.cur_dec] = v;
            b.cur_dec += 1;
        }
    }
    Ok(())
}

fn read_motion_values(gb: &mut GetBitContext, b: &mut Bundle) -> Result<(), i32> {
    let t = check_read_val(gb, b)?;
    if t < 0 { return Ok(()); }
    let dec_end = b.cur_dec + t as usize;
    if dec_end > b.data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits1() != 0 {
        let mut v = gb.get_bits(4) as i32;
        if v != 0 {
            let sign = -(gb.get_bits1() as i32);
            v = (v ^ sign) - sign;
        }
        for i in b.cur_dec..dec_end {
            b.data[i] = v as u8;
        }
        b.cur_dec = dec_end;
    } else {
        while b.cur_dec < dec_end {
            let mut v = get_huff(gb, &b.tree.clone());
            if v != 0 {
                let sign = -(gb.get_bits1() as i32);
                v = (v ^ sign) - sign;
            }
            b.data[b.cur_dec] = v as u8;
            b.cur_dec += 1;
        }
    }
    Ok(())
}

const BINK_RLELENS: [i32; 4] = [4, 8, 12, 32];

fn read_block_types(gb: &mut GetBitContext, b: &mut Bundle, version: u8) -> Result<(), i32> {
    let mut t = check_read_val(gb, b)?;
    if t < 0 { return Ok(()); }
    let mut last: i32 = 0;
    if version == b'k' {
        t ^= 0xBB;
        if t == 0 {
            b.exhausted = true;
            return Ok(());
        }
    }
    let dec_end = b.cur_dec + t as usize;
    if dec_end > b.data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.get_bits1() != 0 {
        let v = gb.get_bits(4) as u8;
        for i in b.cur_dec..dec_end {
            b.data[i] = v;
        }
        b.cur_dec = dec_end;
    } else {
        while b.cur_dec < dec_end {
            let v = get_huff(gb, &b.tree.clone());
            if v < 12 {
                last = v;
                b.data[b.cur_dec] = v as u8;
                b.cur_dec += 1;
            } else {
                let run = BINK_RLELENS[(v - 12) as usize] as usize;
                if dec_end - b.cur_dec < run {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in b.cur_dec..b.cur_dec + run {
                    b.data[i] = last as u8;
                }
                b.cur_dec += run;
            }
        }
    }
    Ok(())
}

fn read_patterns(gb: &mut GetBitContext, b: &mut Bundle) -> Result<(), i32> {
    let t = check_read_val(gb, b)?;
    if t < 0 { return Ok(()); }
    let dec_end = b.cur_dec + t as usize;
    if dec_end > b.data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    while b.cur_dec < dec_end {
        if gb.bits_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let lo = get_huff(gb, &b.tree.clone());
        let hi = get_huff(gb, &b.tree.clone());
        b.data[b.cur_dec] = (lo | (hi << 4)) as u8;
        b.cur_dec += 1;
    }
    Ok(())
}

fn read_colors(gb: &mut GetBitContext, b: &mut Bundle, st: &mut BinkState) -> Result<(), i32> {
    let t = check_read_val(gb, b)?;
    if t < 0 { return Ok(()); }
    let dec_end = b.cur_dec + t as usize;
    if dec_end > b.data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    if gb.bits_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let version = st.version;
    if gb.get_bits1() != 0 {
        let tree = st.col_high[st.col_lastval].clone();
        st.col_lastval = get_huff(gb, &tree) as usize;
        let mut v = (st.col_lastval as i32) << 4 | get_huff(gb, &b.tree.clone());
        if version < b'i' {
            let sign = ((v as i8) >> 7) as i32;
            v = ((v & 0x7F) ^ sign) - sign + 0x80;
        }
        for i in b.cur_dec..dec_end {
            b.data[i] = v as u8;
        }
        b.cur_dec = dec_end;
    } else {
        while b.cur_dec < dec_end {
            if gb.bits_left() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let tree = st.col_high[st.col_lastval].clone();
            st.col_lastval = get_huff(gb, &tree) as usize;
            let mut v = (st.col_lastval as i32) << 4 | get_huff(gb, &b.tree.clone());
            if version < b'i' {
                let sign = ((v as i8) >> 7) as i32;
                v = ((v & 0x7F) ^ sign) - sign + 0x80;
            }
            b.data[b.cur_dec] = v as u8;
            b.cur_dec += 1;
        }
    }
    Ok(())
}

fn read_dcs(gb: &mut GetBitContext, b: &mut Bundle, start_bits: i32, has_sign: i32) -> Result<(), i32> {
    let len0 = check_read_val(gb, b)?;
    if len0 < 0 { return Ok(()); }
    if gb.bits_left() < start_bits - has_sign {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut v = gb.get_bits(start_bits - has_sign) as i32;
    if v != 0 && has_sign != 0 {
        let sign = -(gb.get_bits1() as i32);
        v = (v ^ sign) - sign;
    }
    // DC bundle data is i16 LE in bundle buffer
    let mut dst: Vec<i16> = Vec::new();
    dst.push(v as i16);
    let mut len = len0 - 1;
    let mut i = 0;
    while i < len {
        let len2 = (len - i).min(8);
        let bsize = gb.get_bits(4) as i32;
        if bsize != 0 {
            for _ in 0..len2 {
                let mut v2 = gb.get_bits(bsize) as i32;
                if v2 != 0 {
                    let sign = -(gb.get_bits1() as i32);
                    v2 = (v2 ^ sign) - sign;
                }
                v += v2;
                if !(-32768..=32767).contains(&v) {
                    return Err(AVERROR_INVALIDDATA);
                }
                dst.push(v as i16);
            }
        } else {
            for _ in 0..len2 {
                dst.push(v as i16);
            }
        }
        i += len2;
    }
    for (k, &dv) in dst.iter().enumerate() {
        let o = b.cur_dec + k * 2;
        if o + 1 >= b.data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        b.data[o..o + 2].copy_from_slice(&dv.to_le_bytes());
    }
    b.cur_dec += dst.len() * 2;
    let _ = &mut len;
    Ok(())
}

fn read_dct_coeffs(
    gb: &mut GetBitContext,
    block: &mut [i32; 64],
    coef_count_out: &mut i32,
    coef_idx: &mut [i32; 64],
    q: i32,
) -> Result<i32, i32> {
    if gb.bits_left() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut coef_list = [0i32; 128];
    let mut mode_list = [0i32; 128];
    let mut list_start = 64i32;
    let mut list_end = 64i32;
    coef_list[list_end as usize] = 4; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 24; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 44; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 1; mode_list[list_end as usize] = 3; list_end += 1;
    coef_list[list_end as usize] = 2; mode_list[list_end as usize] = 3; list_end += 1;
    coef_list[list_end as usize] = 3; mode_list[list_end as usize] = 3; list_end += 1;
    let mut coef_count = 0i32;
    let mut bits = gb.get_bits(4) as i32 - 1;
    while bits >= 0 {
        let mut list_pos = list_start;
        while list_pos < list_end {
            if (mode_list[list_pos as usize] | coef_list[list_pos as usize]) == 0 || gb.get_bits1() == 0 {
                list_pos += 1;
                continue;
            }
            let mut ccoef = coef_list[list_pos as usize];
            let mode = mode_list[list_pos as usize];
            match mode {
                0 => {
                    coef_list[list_pos as usize] = ccoef + 4;
                    mode_list[list_pos as usize] = 1;
                    // fallthrough to 2 with updated coef_list but mode var stays 0 in C? C: mode variable retains 0; case 2 checks `if (mode == 2)`. Since mode==0, skip reset. Then loop 4.
                    for _ in 0..4 {
                        if gb.get_bits1() != 0 {
                            list_start -= 1;
                            coef_list[list_start as usize] = ccoef;
                            mode_list[list_start as usize] = 3;
                        } else {
                            let t = if bits == 0 {
                                1 - ((gb.get_bits1() as i32) << 1)
                            } else {
                                let mut t = (gb.get_bits(bits) as i32) | (1 << bits);
                                let sign = -(gb.get_bits1() as i32);
                                t = (t ^ sign) - sign;
                                t
                            };
                            block[BINK_SCAN[ccoef as usize] as usize] = t;
                            coef_idx[coef_count as usize] = ccoef;
                            coef_count += 1;
                        }
                        ccoef += 1;
                    }
                }
                2 => {
                    coef_list[list_pos as usize] = 0;
                    mode_list[list_pos as usize] = 0;
                    list_pos += 1;
                    for _ in 0..4 {
                        if gb.get_bits1() != 0 {
                            list_start -= 1;
                            coef_list[list_start as usize] = ccoef;
                            mode_list[list_start as usize] = 3;
                        } else {
                            let t = if bits == 0 {
                                1 - ((gb.get_bits1() as i32) << 1)
                            } else {
                                let mut t = (gb.get_bits(bits) as i32) | (1 << bits);
                                let sign = -(gb.get_bits1() as i32);
                                t = (t ^ sign) - sign;
                                t
                            };
                            block[BINK_SCAN[ccoef as usize] as usize] = t;
                            coef_idx[coef_count as usize] = ccoef;
                            coef_count += 1;
                        }
                        ccoef += 1;
                    }
                }
                1 => {
                    mode_list[list_pos as usize] = 2;
                    for _ in 0..3 {
                        ccoef += 4;
                        coef_list[list_end as usize] = ccoef;
                        mode_list[list_end as usize] = 2;
                        list_end += 1;
                    }
                    list_pos += 1;
                }
                3 => {
                    let t = if bits == 0 {
                        1 - ((gb.get_bits1() as i32) << 1)
                    } else {
                        let mut t = (gb.get_bits(bits) as i32) | (1 << bits);
                        let sign = -(gb.get_bits1() as i32);
                        t = (t ^ sign) - sign;
                        t
                    };
                    block[BINK_SCAN[ccoef as usize] as usize] = t;
                    coef_idx[coef_count as usize] = ccoef;
                    coef_count += 1;
                    coef_list[list_pos as usize] = 0;
                    mode_list[list_pos as usize] = 0;
                    list_pos += 1;
                }
                _ => {
                    list_pos += 1;
                }
            }
            if mode >= 2 && mode != 1 {
                // modes 2/3 already advanced list_pos inside; mode 0 keeps same pos? C: case 0 falls through, list_pos NOT incremented except... after case 2 handling of mode0? In C switch, case 0 sets mode fallthrough: after processing, list_pos unchanged (loop re-reads same entry now mode=1 -> case1 expands). Our mode0 branch must NOT advance; mode2 branch advanced.
            }
            if mode == 0 {
                // loop will reprocess same list_pos (now mode 1)
            }
        }
        bits -= 1;
    }
    let quant_idx = if q == -1 {
        gb.get_bits(4) as i32
    } else {
        if q > 15 {
            return Err(AVERROR_INVALIDDATA);
        }
        q
    };
    *coef_count_out = coef_count;
    Ok(quant_idx)
}

fn unquantize(block: &mut [i32; 64], quant: &[i32; 64], coef_count: i32, coef_idx: &[i32; 64]) {
    block[0] = ((block[0] as i64 * quant[0] as i64) >> 11) as i32;
    for i in 0..coef_count as usize {
        let idx = coef_idx[i] as usize;
        let s = BINK_SCAN[idx] as usize;
        block[s] = ((block[s] as i64 * quant[idx] as i64) >> 11) as i32;
    }
}

fn read_residue(gb: &mut GetBitContext, block: &mut [i16; 64], mut masks_count: i32) -> Result<(), i32> {
    let mut coef_list = [0i32; 128];
    let mut mode_list = [0i32; 128];
    let mut list_start = 64i32;
    let mut list_end = 64i32;
    coef_list[list_end as usize] = 4; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 24; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 44; mode_list[list_end as usize] = 0; list_end += 1;
    coef_list[list_end as usize] = 0; mode_list[list_end as usize] = 2; list_end += 1;
    let mut nz_coeff = [0i32; 64];
    let mut nz_count = 0usize;
    let mut mask: i32 = 1 << gb.get_bits(3);
    while mask != 0 {
        for i in 0..nz_count {
            if gb.get_bits1() == 0 {
                continue;
            }
            let idx = nz_coeff[i] as usize;
            if block[idx] < 0 {
                block[idx] = block[idx].wrapping_sub(mask as i16);
            } else {
                block[idx] = block[idx].wrapping_add(mask as i16);
            }
            masks_count -= 1;
            if masks_count < 0 {
                return Ok(());
            }
        }
        let mut list_pos = list_start;
        while list_pos < list_end {
            if (coef_list[list_pos as usize] | mode_list[list_pos as usize]) == 0 || gb.get_bits1() == 0 {
                list_pos += 1;
                continue;
            }
            let mut ccoef = coef_list[list_pos as usize];
            let mode = mode_list[list_pos as usize];
            match mode {
                0 => {
                    coef_list[list_pos as usize] = ccoef + 4;
                    mode_list[list_pos as usize] = 1;
                    for _ in 0..4 {
                        if gb.get_bits1() != 0 {
                            list_start -= 1;
                            coef_list[list_start as usize] = ccoef;
                            mode_list[list_start as usize] = 3;
                        } else {
                            nz_coeff[nz_count] = BINK_SCAN[ccoef as usize] as i32;
                            nz_count += 1;
                            let sign = -(gb.get_bits1() as i32);
                            block[BINK_SCAN[ccoef as usize] as usize] = ((mask ^ sign) - sign) as i16;
                            masks_count -= 1;
                            if masks_count < 0 {
                                return Ok(());
                            }
                        }
                        ccoef += 1;
                    }
                }
                2 => {
                    coef_list[list_pos as usize] = 0;
                    mode_list[list_pos as usize] = 0;
                    list_pos += 1;
                    for _ in 0..4 {
                        if gb.get_bits1() != 0 {
                            list_start -= 1;
                            coef_list[list_start as usize] = ccoef;
                            mode_list[list_start as usize] = 3;
                        } else {
                            nz_coeff[nz_count] = BINK_SCAN[ccoef as usize] as i32;
                            nz_count += 1;
                            let sign = -(gb.get_bits1() as i32);
                            block[BINK_SCAN[ccoef as usize] as usize] = ((mask ^ sign) - sign) as i16;
                            masks_count -= 1;
                            if masks_count < 0 {
                                return Ok(());
                            }
                        }
                        ccoef += 1;
                    }
                }
                1 => {
                    mode_list[list_pos as usize] = 2;
                    for _ in 0..3 {
                        ccoef += 4;
                        coef_list[list_end as usize] = ccoef;
                        mode_list[list_end as usize] = 2;
                        list_end += 1;
                    }
                    list_pos += 1;
                }
                3 => {
                    nz_coeff[nz_count] = BINK_SCAN[ccoef as usize] as i32;
                    nz_count += 1;
                    let sign = -(gb.get_bits1() as i32);
                    block[BINK_SCAN[ccoef as usize] as usize] = ((mask ^ sign) - sign) as i16;
                    coef_list[list_pos as usize] = 0;
                    mode_list[list_pos as usize] = 0;
                    list_pos += 1;
                    masks_count -= 1;
                    if masks_count < 0 {
                        return Ok(());
                    }
                }
                _ => {
                    list_pos += 1;
                }
            }
        }
        mask >>= 1;
    }
    Ok(())
}

fn idct_transform(dst: &mut [i32], src: &[i32], munge_row: bool) {
    const A1: i32 = 2896;
    const A2: i32 = 2217;
    const A3: i32 = 3784;
    const A4: i32 = -5352;
    fn mul(x: i32, y: i32) -> i32 { (((x as u32).wrapping_mul(y as u32)) as i32) >> 11 }
    let a0 = src[0] + src[4];
    let a1 = src[0] - src[4];
    let a2 = src[2] + src[6];
    let a3 = mul(A1, src[2] - src[6]);
    let a4 = src[5] + src[3];
    let a5 = src[5] - src[3];
    let a6 = src[1] + src[7];
    let a7 = src[1] - src[7];
    let b0 = a4 + a6;
    let b1 = mul(A3, a5 + a7);
    let b2 = mul(A4, a5) - b0 + b1;
    let b3 = mul(A1, a6 - a4) - b2;
    let b4 = mul(A2, a7) + b3 - b1;
    let m = |x: i32| if munge_row { (x + 0x7F) >> 8 } else { x };
    dst[0] = m(a0 + a2 + b0);
    dst[1] = m(a1 + a3 - a2 + b2);
    dst[2] = m(a1 - a3 + a2 + b3);
    dst[3] = m(a0 - a2 - b4);
    dst[4] = m(a0 - a2 + b4);
    dst[5] = m(a1 - a3 + a2 - b3);
    dst[6] = m(a1 + a3 - a2 - b2);
    dst[7] = m(a0 + a2 - b0);
}

fn idct_col(dest: &mut [i32], src: &[i32]) {
    if (src[8] | src[16] | src[24] | src[32] | src[40] | src[48] | src[56]) == 0 {
        for i in 0..8 {
            dest[i * 8] = src[0];
        }
    } else {
        let mut col = [0i32; 8];
        let mut ssrc = [0i32; 8];
        for i in 0..8 {
            ssrc[i] = src[i * 8];
        }
        idct_transform(&mut col, &ssrc, false);
        for i in 0..8 {
            dest[i * 8] = col[i];
        }
    }
}

fn bink_idct(block: &mut [i32; 64]) {
    let mut tmp = [0i32; 64];
    for i in 0..8 {
        let mut colsrc = [0i32; 8];
        for r in 0..8 {
            colsrc[r] = block[r * 8 + i];
        }
        let mut col = [0i32; 8];
        if (colsrc[1] | colsrc[2] | colsrc[3] | colsrc[4] | colsrc[5] | colsrc[6] | colsrc[7]) == 0 {
            col = [colsrc[0]; 8];
        } else {
            idct_transform(&mut col, &colsrc, false);
        }
        for r in 0..8 {
            tmp[r * 8 + i] = col[r];
        }
    }
    for r in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&tmp[r * 8..r * 8 + 8]);
        let mut out = [0i32; 8];
        idct_transform(&mut out, &row, true);
        block[r * 8..r * 8 + 8].copy_from_slice(&out);
    }
}

fn idct_put(dst: &mut [u8], stride: usize, block: &[i32; 64]) {
    let mut blk = *block;
    let mut temp = [0i32; 64];
    for i in 0..8 {
        let mut colsrc = [0i32; 8];
        for r in 0..8 {
            colsrc[r] = blk[r * 8 + i];
        }
        let mut col = [0i32; 8];
        if (colsrc[1] | colsrc[2] | colsrc[3] | colsrc[4] | colsrc[5] | colsrc[6] | colsrc[7]) == 0 {
            col = [colsrc[0]; 8];
        } else {
            idct_transform(&mut col, &colsrc, false);
        }
        for r in 0..8 {
            temp[r * 8 + i] = col[r];
        }
    }
    for r in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&temp[r * 8..r * 8 + 8]);
        let mut out = [0i32; 8];
        idct_transform(&mut out, &row, true);
        for c in 0..8 {
            dst[r * stride + c] = out[c].clamp(0, 255) as u8;
        }
    }
}

fn idct_add(dst: &mut [u8], stride: usize, block: &[i32; 64]) {
    let mut blk = *block;
    bink_idct(&mut blk);
    for i in 0..64 {
        let r = i / 8;
        let c = i % 8;
        dst[r * stride + c] = dst[r * stride + c].wrapping_add(blk[i] as u8);
    }
}

fn scale_block(src: &[u8; 64], dst: &mut [u8], stride: usize) {
    for j in 0..8 {
        for i in 0..8 {
            let v = src[j * 8 + i] as u16 * 0x0101;
            dst[j * stride + i] = (v & 0xFF) as u8;
            dst[(j + 1) * stride + i] = (v & 0xFF) as u8;
        }
    }
}

fn binkb_quant_tables() -> ([[i32; 64]; 16], [[i32; 64]; 16]) {
    static S: [i64; 64] = [
        1073741824, 1489322693, 1402911301, 1262586814, 1073741824, 843633538, 581104888, 296244703,
        1489322693, 2065749918, 1945893874, 1751258219, 1489322693, 1170153332, 806015634, 410903207,
        1402911301, 1945893874, 1832991949, 1649649171, 1402911301, 1102260336, 759250125, 387062357,
        1262586814, 1751258219, 1649649171, 1484645031, 1262586814, 992008094, 683307060, 348346918,
        1073741824, 1489322693, 1402911301, 1262586814, 1073741824, 843633538, 581104888, 296244703,
        843633538, 1170153332, 1102260336, 992008094, 843633538, 662838617, 456571181, 232757969,
        581104888, 806015634, 759250125, 683307060, 581104888, 456571181, 314491699, 160326478,
        296244703, 410903207, 387062357, 348346918, 296244703, 232757969, 160326478, 81733730,
    ];
    let mut inv_scan = [0usize; 64];
    for i in 0..64 {
        inv_scan[BINK_SCAN[i] as usize] = i;
    }
    let mut intra = [[0i32; 64]; 16];
    let mut inter = [[0i32; 64]; 16];
    for j in 0..16 {
        for i in 0..64 {
            let k = inv_scan[i];
            intra[j][k] = (BINKB_INTRA_SEED[i] as i64 * S[i] * BINKB_NUM[j] as i64 / (BINKB_DEN[j] as i64 * (1i64 << 18))) as i32;
            inter[j][k] = (BINKB_INTER_SEED[i] as i64 * S[i] * BINKB_NUM[j] as i64 / (BINKB_DEN[j] as i64 * (1i64 << 18))) as i32;
        }
    }
    (intra, inter)
}

const BINKB_RUNBITS: [i32; 64] = [
    2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

#[derive(Debug)]
pub struct BinkDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    version: u8,
    has_alpha: bool,
    swap_planes: bool,
    frame_num: u64,
    last: [Vec<u8>; 4],
    bundles: Vec<Bundle>,
    col_high: [Tree; 16],
    col_lastval: usize,
}

impl Default for BinkDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0, version: 0, has_alpha: false, swap_planes: false,
            frame_num: 0,
            last: Default::default(),
            bundles: Vec::new(), col_high: [Tree::default(); 16], col_lastval: 0,
        }
    }
}

impl BinkDecoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn get_value(&mut self, bundle: usize) -> i32 {
        let b = &mut self.bundles[bundle];
        if bundle < SRC_X_OFF || bundle == SRC_RUN {
            let v = b.data[b.cur_ptr] as i32;
            b.cur_ptr += 1;
            v
        } else if bundle == SRC_X_OFF || bundle == SRC_Y_OFF {
            let v = b.data[b.cur_ptr] as i8 as i32;
            b.cur_ptr += 1;
            v
        } else {
            let o = b.cur_ptr;
            let v = i16::from_le_bytes([b.data[o], b.data[o + 1]]) as i32;
            b.cur_ptr += 2;
            v
        }
    }

    fn binkb_get_value(&mut self, bundle: usize) -> i32 {
        let bits = BINKB_BUNDLE_SIZES[bundle];
        let b = &mut self.bundles[bundle];
        if bits <= 8 {
            let val = b.data[b.cur_ptr] as i32;
            b.cur_ptr += 1;
            if BINKB_BUNDLE_SIGNED[bundle] { val as i8 as i32 } else { val }
        } else {
            let o = b.cur_ptr;
            let v = i16::from_le_bytes([b.data[o], b.data[o + 1]]) as i32;
            b.cur_ptr += 2;
            v
        }
    }

    fn binkb_read_bundle(&mut self, gb: &mut GetBitContext, bundle_num: usize) -> Result<(), i32> {
        let bits = BINKB_BUNDLE_SIZES[bundle_num];
        let mask = 1 << (bits - 1);
        let issigned = BINKB_BUNDLE_SIGNED[bundle_num];
        let len = {
            let b = &mut self.bundles[bundle_num];
            check_read_val(gb, b)?
        };
        if len < 0 {
            return Ok(());
        }
        let b = &mut self.bundles[bundle_num];
        if b.data.len() - b.cur_dec < (len as usize) * (1 + (bits > 8) as usize) {
            return Err(AVERROR_INVALIDDATA);
        }
        if bits <= 8 {
            for _ in 0..len {
                let v = gb.get_bits(bits) as i32;
                b.data[b.cur_dec] = if issigned { (v - mask) as u8 } else { v as u8 };
                b.cur_dec += 1;
            }
        } else {
            for _ in 0..len {
                let v = gb.get_bits(bits) as i32;
                let v = if issigned { v - mask } else { v };
                b.data[b.cur_dec..b.cur_dec + 2].copy_from_slice(&(v as i16).to_le_bytes());
                b.cur_dec += 2;
            }
        }
        Ok(())
    }

    fn binkb_init_bundles(&mut self) {
        for i in 0..BINKB_NB_SRC {
            self.bundles[i].cur_dec = 0;
            self.bundles[i].cur_ptr = 0;
            self.bundles[i].exhausted = false;
            self.bundles[i].len = 13;
        }
    }

    fn read_bundle(&mut self, gb: &mut GetBitContext, bundle_num: usize) -> Result<(), i32> {
        if bundle_num == SRC_COLORS {
            for i in 0..16 {
                let mut t = self.col_high[i];
                read_tree(gb, &mut t)?;
                self.col_high[i] = t;
            }
            self.col_lastval = 0;
        }
        if bundle_num != SRC_INTRA_DC && bundle_num != SRC_INTER_DC {
            let mut t = self.bundles[bundle_num].tree;
            read_tree(gb, &mut t)?;
            self.bundles[bundle_num].tree = t;
        }
        self.bundles[bundle_num].cur_dec = 0;
        self.bundles[bundle_num].cur_ptr = 0;
        self.bundles[bundle_num].exhausted = false;
        Ok(())
    }

    fn read_colors2(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let b = &mut self.bundles[SRC_COLORS];
        let t = check_read_val(gb, b)?;
        if t < 0 { return Ok(()); }
        let dec_end = b.cur_dec + t as usize;
        if dec_end > b.data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let version = self.version;
        if gb.get_bits1() != 0 {
            let tree = self.col_high[self.col_lastval].clone();
            self.col_lastval = get_huff(gb, &tree) as usize;
            let lo = get_huff(gb, &self.bundles[SRC_COLORS].tree.clone());
            let mut v = ((self.col_lastval as i32) << 4) | lo;
            if version < b'i' {
                let sign = ((v as i8) >> 7) as i32;
                v = ((v & 0x7F) ^ sign) - sign + 0x80;
            }
            let b = &mut self.bundles[SRC_COLORS];
            for i in b.cur_dec..dec_end {
                b.data[i] = v as u8;
            }
            b.cur_dec = dec_end;
        } else {
            while self.bundles[SRC_COLORS].cur_dec < dec_end {
                if gb.bits_left() < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let tree = self.col_high[self.col_lastval].clone();
                self.col_lastval = get_huff(gb, &tree) as usize;
                let lo = get_huff(gb, &self.bundles[SRC_COLORS].tree.clone());
                let mut v = ((self.col_lastval as i32) << 4) | lo;
                if version < b'i' {
                    let sign = ((v as i8) >> 7) as i32;
                    v = ((v & 0x7F) ^ sign) - sign + 0x80;
                }
                let b = &mut self.bundles[SRC_COLORS];
                b.data[b.cur_dec] = v as u8;
                b.cur_dec += 1;
            }
        }
        Ok(())
    }
}

impl BinkDecoder {
    fn put_pixels8(dst: &mut [u8], src: &[u8], stride: usize, _h: usize) {
        let snap: Vec<u8> = src.to_vec();
        for r in 0..8 {
            dst[r * stride..r * stride + 8].copy_from_slice(&snap[r * stride..r * stride + 8]);
        }
    }

    fn decode_plane_new(
        &mut self,
        gb: &mut GetBitContext,
        plane: &mut [u8],
        prev: &[u8],
        has_prev: bool,
        is_chroma: bool,
    ) -> Result<(), i32> {
        let stride = self.width as usize >> (is_chroma as usize);
        let bw = if is_chroma { (self.width as usize + 15) >> 4 } else { (self.width as usize + 7) >> 3 };
        let bh = if is_chroma { (self.height as usize + 15) >> 4 } else { (self.height as usize + 7) >> 3 };
        let width = self.width as usize >> (is_chroma as usize);
        let height = self.height as usize >> (is_chroma as usize);
        if self.version == b'k' && gb.get_bits1() != 0 {
            let fill = gb.get_bits(8) as u8;
            for r in 0..height {
                plane[r * stride..r * stride + width].fill(fill);
            }
            if gb.get_bits_count() & 0x1F != 0 {
                gb.skip_bits_long(32 - (gb.get_bits_count() & 0x1F));
            }
            return Ok(());
        }
        // init lengths
        let aw = ((width.max(8) + 7) / 8) * 8;
        self.bundles[SRC_BLOCK_TYPES].len = log2_u32(((aw >> 3) + 511) as u32) + 1;
        self.bundles[SRC_SUB_BLOCK_TYPES].len = log2_u32(((aw >> 4) + 511) as u32) + 1;
        self.bundles[SRC_COLORS].len = log2_u32((bw * 64 + 511) as u32) + 1;
        let dclen = log2_u32(((aw >> 3) + 511) as u32) + 1;
        self.bundles[SRC_INTRA_DC].len = dclen;
        self.bundles[SRC_INTER_DC].len = dclen;
        self.bundles[SRC_X_OFF].len = dclen;
        self.bundles[SRC_Y_OFF].len = dclen;
        self.bundles[SRC_PATTERN].len = log2_u32(((bw << 3) + 511) as u32) + 1;
        self.bundles[SRC_RUN].len = log2_u32((bw * 48 + 511) as u32) + 1;
        for i in 0..NB_SRC {
            self.read_bundle(gb, i)?;
        }
        let ref_start_ok = has_prev;
        let mut coordmap = [0usize; 64];
        for i in 0..64 {
            coordmap[i] = (i & 7) + (i >> 3) * stride;
        }
        let mut ublock = [0u8; 64];
        let mut block16 = [0i16; 64];
        let mut dctblock = [0i32; 64];
        let mut coef_idx = [0i32; 64];
        for by in 0..bh {
            {
                let mut b = self.bundles[SRC_BLOCK_TYPES].clone();
                let r = read_block_types(gb, &mut b, self.version);
                self.bundles[SRC_BLOCK_TYPES] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_SUB_BLOCK_TYPES].clone();
                let r = read_block_types(gb, &mut b, self.version);
                self.bundles[SRC_SUB_BLOCK_TYPES] = b;
                r?;
            }
            self.read_colors2(gb)?;
            {
                let mut b = self.bundles[SRC_PATTERN].clone();
                let r = read_patterns(gb, &mut b);
                self.bundles[SRC_PATTERN] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_X_OFF].clone();
                let r = read_motion_values(gb, &mut b);
                self.bundles[SRC_X_OFF] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_Y_OFF].clone();
                let r = read_motion_values(gb, &mut b);
                self.bundles[SRC_Y_OFF] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_INTRA_DC].clone();
                let r = read_dcs(gb, &mut b, 11, 0);
                self.bundles[SRC_INTRA_DC] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_INTER_DC].clone();
                let r = read_dcs(gb, &mut b, 11, 1);
                self.bundles[SRC_INTER_DC] = b;
                r?;
            }
            {
                let mut b = self.bundles[SRC_RUN].clone();
                let r = read_runs(gb, &mut b);
                self.bundles[SRC_RUN] = b;
                r?;
            }
            let mut bx = 0usize;
            while bx < bw {
                let blk = self.get_value(SRC_BLOCK_TYPES);
                if ((by & 1) != 0 || (bx & 1) != 0) && blk == 1 {
                    bx += 1;
                    continue;
                }
                let dst_off = by * 8 * stride + bx * 8;
                let prev_off = by * 8 * stride + bx * 8;
                match blk {
                    0 => {
                        // SKIP: copy from prev
                        let srcp: &[u8] = if has_prev { prev } else { plane };
                        let s = srcp.to_vec();
                        for r in 0..8 {
                            plane[dst_off + r * stride..dst_off + r * stride + 8]
                                .copy_from_slice(&s[prev_off + r * stride..prev_off + r * stride + 8]);
                        }
                    }
                    1 => {
                        // SCALED 16x16
                        let sub = self.get_value(SRC_SUB_BLOCK_TYPES);
                        match sub {
                            3 => {
                                // RUN_BLOCK (subset value: RUN_BLOCK=3 in enum? C enum: RUN_BLOCK comes after MOTION=2 -> 3)
                                if gb.bits_left() < 4 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let scan = &BINK_PATTERNS[(gb.get_bits(4) as usize) * 64..];
                                let mut scanp = 0usize;
                                let mut i = 0i32;
                                loop {
                                    let run = self.get_value(SRC_RUN) + 1;
                                    i += run;
                                    if i > 64 {
                                        return Err(AVERROR_INVALIDDATA);
                                    }
                                    if gb.get_bits1() != 0 {
                                        let v = self.get_value(SRC_COLORS) as u8;
                                        for _ in 0..run {
                                            ublock[scan[scanp] as usize] = v;
                                            scanp += 1;
                                        }
                                    } else {
                                        for _ in 0..run {
                                            ublock[scan[scanp] as usize] = self.get_value(SRC_COLORS) as u8;
                                            scanp += 1;
                                        }
                                    }
                                    if i >= 63 {
                                        break;
                                    }
                                }
                                if i == 63 {
                                    ublock[scan[scanp] as usize] = self.get_value(SRC_COLORS) as u8;
                                }
                            }
                            5 => {
                                dctblock = [0; 64];
                                dctblock[0] = self.get_value(SRC_INTRA_DC);
                                let mut coef_count = 0i32;
                                let qi = read_dct_coeffs(gb, &mut dctblock, &mut coef_count, &mut coef_idx, -1)?;
                                unquantize(&mut dctblock, &BINK_INTRA_QUANT[qi as usize * 64..qi as usize * 64 + 64].try_into().unwrap(), coef_count, &coef_idx);
                                // idct_put into ublock (stride 8)
                                let mut tmp = [0u8; 64];
                                idct_put(&mut tmp, 8, &dctblock);
                                ublock = tmp;
                            }
                            6 => {
                                let v = self.get_value(SRC_COLORS) as u8;
                                for r in 0..16 {
                                    plane[by * 8 * stride + r * stride + bx * 8..by * 8 * stride + r * stride + bx * 8 + 16].fill(v);
                                }
                                bx += 1;
                                continue;
                            }
                            7 => {
                                let mut col = [0i32; 2];
                                for i in 0..2 {
                                    col[i] = self.get_value(SRC_COLORS);
                                }
                                for j in 0..8 {
                                    let mut v = self.get_value(SRC_PATTERN);
                                    for i in 0..8 {
                                        ublock[i + j * 8] = col[(v & 1) as usize] as u8;
                                        v >>= 1;
                                    }
                                }
                            }
                            9 => {
                                for j in 0..8 {
                                    for i in 0..8 {
                                        ublock[i + j * 8] = self.get_value(SRC_COLORS) as u8;
                                    }
                                }
                            }
                            _ => return Err(AVERROR_INVALIDDATA),
                        }
                        // scale ublock (8x8) -> dst 16x16 stride
                        Self::scale_block(&ublock, &mut plane[dst_off..], stride);
                        bx += 1;
                    }
                    2 => {
                        // MOTION
                        let xoff = self.get_value(SRC_X_OFF);
                        let yoff = self.get_value(SRC_Y_OFF);
                        let refoff = (prev_off as i64) + xoff as i64 + yoff as i64 * stride as i64;
                        let ref_ok = ref_start_ok && refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64;
                        if ref_ok {
                            let srcp = if has_prev { prev.to_vec() } else { plane.to_vec() };
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                    }
                    3 => {
                        // RUN_BLOCK 8x8
                        if gb.bits_left() < 4 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let scan = &BINK_PATTERNS[(gb.get_bits(4) as usize) * 64..];
                        let mut scanp = 0usize;
                        let mut i = 0i32;
                        loop {
                            let run = self.get_value(SRC_RUN) + 1;
                            i += run;
                            if i > 64 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if gb.get_bits1() != 0 {
                                let v = self.get_value(SRC_COLORS) as u8;
                                for _ in 0..run {
                                    plane[dst_off + coordmap[scan[scanp] as usize]] = v;
                                    scanp += 1;
                                }
                            } else {
                                for _ in 0..run {
                                    plane[dst_off + coordmap[scan[scanp] as usize]] = self.get_value(SRC_COLORS) as u8;
                                    scanp += 1;
                                }
                            }
                            if i >= 63 {
                                break;
                            }
                        }
                        if i == 63 {
                            plane[dst_off + coordmap[scan[scanp] as usize]] = self.get_value(SRC_COLORS) as u8;
                        }
                    }
                    4 => {
                        // RESIDUE
                        let xoff = self.get_value(SRC_X_OFF);
                        let yoff = self.get_value(SRC_Y_OFF);
                        let refoff = (prev_off as i64) + xoff as i64 + yoff as i64 * stride as i64;
                        let ref_ok = ref_start_ok && refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64;
                        if ref_ok {
                            let srcp = if has_prev { prev.to_vec() } else { plane.to_vec() };
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                        block16 = [0; 64];
                        let v = gb.get_bits(7) as i32;
                        read_residue(gb, &mut block16, v)?;
                        for r in 0..8 {
                            for c in 0..8 {
                                let o = dst_off + r * stride + c;
                                plane[o] = plane[o].wrapping_add(block16[r * 8 + c] as u8);
                            }
                        }
                    }
                    5 => {
                        dctblock = [0; 64];
                        dctblock[0] = self.get_value(SRC_INTRA_DC);
                        let mut coef_count = 0i32;
                        let qi = read_dct_coeffs(gb, &mut dctblock, &mut coef_count, &mut coef_idx, -1)?;
                        unquantize(&mut dctblock, &BINK_INTRA_QUANT[qi as usize * 64..qi as usize * 64 + 64].try_into().unwrap(), coef_count, &coef_idx);
                        idct_put(&mut plane[dst_off..], stride, &dctblock);
                    }
                    6 => {
                        let v = self.get_value(SRC_COLORS) as u8;
                        for r in 0..8 {
                            plane[dst_off + r * stride..dst_off + r * stride + 8].fill(v);
                        }
                    }
                    7 => {
                        // INTER: motion + DCT add
                        let xoff = self.get_value(SRC_X_OFF);
                        let yoff = self.get_value(SRC_Y_OFF);
                        let refoff = (prev_off as i64) + xoff as i64 + yoff as i64 * stride as i64;
                        let ref_ok = ref_start_ok && refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64;
                        if ref_ok {
                            let srcp = if has_prev { prev.to_vec() } else { plane.to_vec() };
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                        dctblock = [0; 64];
                        dctblock[0] = self.get_value(SRC_INTER_DC);
                        let mut coef_count = 0i32;
                        let qi = read_dct_coeffs(gb, &mut dctblock, &mut coef_count, &mut coef_idx, -1)?;
                        unquantize(&mut dctblock, &BINK_INTER_QUANT[qi as usize * 64..qi as usize * 64 + 64].try_into().unwrap(), coef_count, &coef_idx);
                        idct_add(&mut plane[dst_off..], stride, &dctblock);
                    }
                    8 => {
                        let mut col = [0i32; 2];
                        for i in 0..2 {
                            col[i] = self.get_value(SRC_COLORS);
                        }
                        for r in 0..8 {
                            let mut v = self.get_value(SRC_PATTERN);
                            for c in 0..8 {
                                plane[dst_off + r * stride + c] = col[(v & 1) as usize] as u8;
                                v >>= 1;
                            }
                        }
                    }
                    9 => {
                        for r in 0..8 {
                            let o = self.bundles[SRC_COLORS].cur_ptr;
                            plane[dst_off + r * stride..dst_off + r * stride + 8]
                                .copy_from_slice(&self.bundles[SRC_COLORS].data[o + r * 8..o + r * 8 + 8]);
                        }
                        self.bundles[SRC_COLORS].cur_ptr += 64;
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
                bx += 1;
            }
        }
        if gb.get_bits_count() & 0x1F != 0 {
            gb.skip_bits_long(32 - (gb.get_bits_count() & 0x1F));
        }
        Ok(())
    }

    fn scale_block(src: &[u8; 64], dst: &mut [u8], stride: usize) {
        for j in 0..8 {
            for i in 0..8 {
                let v = src[j * 8 + i];
                dst[j * 2 * stride + i * 2] = v;
                dst[j * 2 * stride + i * 2 + 1] = v;
                dst[(j * 2 + 1) * stride + i * 2] = v;
                dst[(j * 2 + 1) * stride + i * 2 + 1] = v;
            }
        }
    }

    fn decode_plane_b(&mut self, gb: &mut GetBitContext, plane: &mut [u8], is_chroma: bool, is_key: bool) -> Result<(), i32> {
        let stride = self.width as usize >> (is_chroma as usize);
        let bw = if is_chroma { (self.width as usize + 15) >> 4 } else { (self.width as usize + 7) >> 3 };
        let bh = if is_chroma { (self.height as usize + 15) >> 4 } else { (self.height as usize + 7) >> 3 };
        let (intra_q, inter_q) = binkb_quant_tables();
        let ybias = if is_key { -15 } else { 0 };
        let mut coordmap = [0usize; 64];
        for i in 0..64 {
            coordmap[i] = (i & 7) + (i >> 3) * stride;
        }
        for by in 0..bh {
            for i in 0..BINKB_NB_SRC {
                self.binkb_read_bundle(gb, i)?;
            }
            for bx in 0..bw {
                let dst_off = by * 8 * stride + bx * 8;
                let blk = self.binkb_get_value(BINKB_SRC_BLOCK_TYPES);
                match blk {
                    0 => {}
                    1 => {
                        if gb.bits_left() < 4 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let scan = &BINK_PATTERNS[(gb.get_bits(4) as usize) * 64..];
                        let mut scanp = 0usize;
                        let mut i = 0i32;
                        loop {
                            let mode = gb.get_bits1();
                            let run = gb.get_bits(BINKB_RUNBITS[i as usize]) + 1;
                            i += run as i32;
                            if i > 64 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if mode != 0 {
                                let v = self.binkb_get_value(BINKB_SRC_COLORS) as u8;
                                for _ in 0..run {
                                    plane[dst_off + coordmap[scan[scanp] as usize]] = v;
                                    scanp += 1;
                                }
                            } else {
                                for _ in 0..run {
                                    plane[dst_off + coordmap[scan[scanp] as usize]] = self.binkb_get_value(BINKB_SRC_COLORS) as u8;
                                    scanp += 1;
                                }
                            }
                            if i >= 63 {
                                break;
                            }
                        }
                        if i == 63 {
                            plane[dst_off + coordmap[scan[scanp] as usize]] = self.binkb_get_value(BINKB_SRC_COLORS) as u8;
                        }
                    }
                    2 => {
                        let mut dctblock = [0i32; 64];
                        dctblock[0] = self.binkb_get_value(BINKB_SRC_INTRA_DC);
                        let qp = self.binkb_get_value(BINKB_SRC_INTRA_Q);
                        let mut coef_count = 0i32;
                        let mut coef_idx = [0i32; 64];
                        let qi = read_dct_coeffs(gb, &mut dctblock, &mut coef_count, &mut coef_idx, qp)?;
                        unquantize(&mut dctblock, &intra_q[qi as usize], coef_count, &coef_idx);
                        idct_put(&mut plane[dst_off..], stride, &dctblock);
                    }
                    3 => {
                        let xoff = self.binkb_get_value(BINKB_SRC_X_OFF);
                        let yoff = self.binkb_get_value(BINKB_SRC_Y_OFF) + ybias;
                        let refoff = dst_off as i64 + xoff as i64 + yoff as i64 * stride as i64;
                        if refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64 {
                            let srcp = plane.to_vec();
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                        let mut block = [0i16; 64];
                        let v = self.binkb_get_value(BINKB_SRC_INTER_COEFS);
                        read_residue(gb, &mut block, v)?;
                        for r in 0..8 {
                            for c in 0..8 {
                                let o = dst_off + r * stride + c;
                                plane[o] = plane[o].wrapping_add(block[r * 8 + c] as u8);
                            }
                        }
                    }
                    4 => {
                        let xoff = self.binkb_get_value(BINKB_SRC_X_OFF);
                        let yoff = self.binkb_get_value(BINKB_SRC_Y_OFF) + ybias;
                        let refoff = dst_off as i64 + xoff as i64 + yoff as i64 * stride as i64;
                        if refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64 {
                            let srcp = plane.to_vec();
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                        let mut dctblock = [0i32; 64];
                        dctblock[0] = self.binkb_get_value(BINKB_SRC_INTER_DC);
                        let qp = self.binkb_get_value(BINKB_SRC_INTER_Q);
                        let mut coef_count = 0i32;
                        let mut coef_idx = [0i32; 64];
                        let qi = read_dct_coeffs(gb, &mut dctblock, &mut coef_count, &mut coef_idx, qp)?;
                        unquantize(&mut dctblock, &inter_q[qi as usize], coef_count, &coef_idx);
                        idct_add(&mut plane[dst_off..], stride, &dctblock);
                    }
                    5 => {
                        let v = self.binkb_get_value(BINKB_SRC_COLORS) as u8;
                        for r in 0..8 {
                            plane[dst_off + r * stride..dst_off + r * stride + 8].fill(v);
                        }
                    }
                    6 => {
                        let mut col = [0i32; 2];
                        for i in 0..2 {
                            col[i] = self.binkb_get_value(BINKB_SRC_COLORS);
                        }
                        for r in 0..8 {
                            let mut v = self.binkb_get_value(BINKB_SRC_PATTERN);
                            for c in 0..8 {
                                plane[dst_off + r * stride + c] = col[(v & 1) as usize] as u8;
                                v >>= 1;
                            }
                        }
                    }
                    7 => {
                        let xoff = self.binkb_get_value(BINKB_SRC_X_OFF);
                        let yoff = self.binkb_get_value(BINKB_SRC_Y_OFF) + ybias;
                        let refoff = dst_off as i64 + xoff as i64 + yoff as i64 * stride as i64;
                        if refoff >= 0 && refoff <= ((bw - 1 + (bh - 1) * stride) * 8) as i64 {
                            let srcp = plane.to_vec();
                            let ro = refoff as usize;
                            for r in 0..8 {
                                plane[dst_off + r * stride..dst_off + r * stride + 8]
                                    .copy_from_slice(&srcp[ro + r * stride..ro + r * stride + 8]);
                            }
                        }
                    }
                    8 => {
                        let o = self.bundles[BINKB_SRC_COLORS].cur_ptr;
                        for r in 0..8 {
                            plane[dst_off + r * stride..dst_off + r * stride + 8]
                                .copy_from_slice(&self.bundles[BINKB_SRC_COLORS].data[o + r * 8..o + r * 8 + 8]);
                        }
                        self.bundles[BINKB_SRC_COLORS].cur_ptr += 64;
                    }
                    _ => return Err(AVERROR_INVALIDDATA),
                }
            }
        }
        if gb.get_bits_count() & 0x1F != 0 {
            gb.skip_bits_long(32 - (gb.get_bits_count() & 0x1F));
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let mut planes: [Vec<u8>; 4] = [
            self.last[0].clone(),
            self.last[1].clone(),
            self.last[2].clone(),
            self.last[3].clone(),
        ];
        if planes[0].len() != w * h {
            planes[0] = vec![0u8; w * h];
            planes[1] = vec![0u8; cw * ch];
            planes[2] = vec![0u8; cw * ch];
            planes[3] = vec![0u8; w * h];
        }
        let mut gb = GetBitContext::init_get_bits(data);
        if self.has_alpha {
            if self.version >= b'i' {
                gb.skip_bits_long(32);
            }
            let prev = planes[3].clone();
            self.decode_plane_new(&mut gb, &mut planes[3], &prev, !prev.is_empty(), false)?;
        }
        if self.version >= b'i' {
            gb.skip_bits_long(32);
        }
        self.frame_num += 1;
        for plane in 0..3 {
            let plane_idx = if plane == 0 || !self.swap_planes { plane } else { plane ^ 3 };
            let is_chroma = plane != 0;
            let prev = planes[plane_idx].clone();
            if self.version > b'b' {
                self.decode_plane_new(&mut gb, &mut planes[plane_idx], &prev, !prev.is_empty(), is_chroma)?;
            } else {
                self.decode_plane_b(&mut gb, &mut planes[plane_idx], is_chroma, self.frame_num == 1)?;
            }
            if gb.bits_left() <= 0 {
                break;
            }
        }
        if self.version > b'b' {
            self.last = planes.clone();
        } else {
            self.last = planes.clone();
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = if self.has_alpha { 33 } else { 0 };
        frame.buf[0] = Some(AVBuffer::from_bytes(&planes[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&planes[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&planes[2]));
        frame.linesize[2] = cw as i32;
        if self.has_alpha {
            frame.buf[3] = Some(AVBuffer::from_bytes(&planes[3]));
            frame.linesize[3] = w as i32;
        }
        Ok(frame)
    }
}

impl Decoder for BinkDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.version = (par.codec_tag >> 24) as u8;
        let flags = le32(&par.extradata, 0);
        self.has_alpha = flags & 0x0010_0000 != 0;
        self.swap_planes = self.version >= b'h';
        let w = par.width as usize;
        let h = par.height as usize;
        let bw = (w + 7) >> 3;
        let bh = (h + 7) >> 3;
        let blocks = bw * bh;
        self.bundles = (0..NB_SRC).map(|_| Bundle::new(blocks * 64)).collect();
        // BINKB bundles share one allocation in C; sizes differ per type but cur buffers are blocks*64 each - fine.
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
                let f = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(f);
                Ok(())
            }
        }
    }
    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_BINKVIDEO
    }
    fn name(&self) -> &'static str {
        "binkvideo"
    }
}
