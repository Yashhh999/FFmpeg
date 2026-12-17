//! CABAC entropy decoding for H.264.
//!
//! Port of FFmpeg release/9.1 `libavcodec/h264_cabac.c`, `cabac.c` and
//! `cabac_functions.h` for frame pictures, 4:2:0, 8-bit. The range coder is
//! the FFmpeg 16-bit `CABAC_BITS` representation; tables are copied verbatim
//! from the C sources.

use super::*;

#[path = "h264_cabac_tables.rs"]
mod cabac_tables;

use cabac_tables::{CABAC_CONTEXT_INIT_I, CABAC_CONTEXT_INIT_PB, CABAC_TABLES};

const CABAC_BITS: u32 = 16;
const CABAC_MASK: i32 = (1 << CABAC_BITS) - 1;
const NORM_SHIFT_OFFSET: usize = 0;
const LPS_RANGE_OFFSET: usize = 512;
const MLPS_STATE_OFFSET: usize = 1024;
const LAST_COEFF_FLAG_OFFSET_8X8_OFFSET: usize = 1280;

/// `CABACContext` (cabac.h) plus the 1024 context states of one slice.
pub(super) struct Cabac {
    low: i32,
    range: i32,
    /// Byte position in `data` (the C `bytestream`).
    pos: usize,
    /// Slice data, zero padded so unchecked reads are safe.
    data: Vec<u8>,
    /// `cabac_state[1024]`.
    states: [u8; 1024],
}

impl Cabac {
    pub(super) fn new() -> Self {
        Self { low: 0, range: 0x1FE, pos: 0, data: Vec::new(), states: [0; 1024] }
    }

    /// `ff_init_cabac_decoder` (CABAC_BITS == 16). The C code picks one of
    /// two equivalent initial representations based on the buffer address
    /// alignment; the aligned ("even") one is used here.
    pub(super) fn init(&mut self, data: &[u8]) -> H264Result<()> {
        self.data.clear();
        self.data.extend_from_slice(data);
        self.data.resize(data.len() + 64, 0);
        self.reset_at(0)
    }

    /// Re-initialise the arithmetic decoder at byte `start` of `data`.
    pub(super) fn reset_at(&mut self, start: usize) -> H264Result<()> {
        let b0 = self.byte(start) as i32;
        let b1 = self.byte(start + 1) as i32;
        let b2 = self.byte(start + 2) as i32;
        self.low = (b0 << 18) + (b1 << 10) + (b2 << 2) + 2;
        self.pos = start + 3;
        self.range = 0x1FE;
        if (self.range << (CABAC_BITS + 1)) < self.low {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    #[inline]
    fn byte(&self, i: usize) -> u8 {
        self.data.get(i).copied().unwrap_or(0)
    }

    #[inline]
    fn refill(&mut self) {
        self.low = self
            .low
            .wrapping_add((self.byte(self.pos) as i32) << 9)
            .wrapping_add((self.byte(self.pos + 1) as i32) << 1)
            .wrapping_sub(CABAC_MASK);
        self.pos += 2;
    }

    #[inline]
    fn refill2(&mut self) {
        let i = self.low.trailing_zeros() as i32 - CABAC_BITS as i32;
        if !(0..32).contains(&i) {
            return;
        }
        let mut x = -CABAC_MASK;
        x = x
            .wrapping_add((self.byte(self.pos) as i32) << 9)
            .wrapping_add((self.byte(self.pos + 1) as i32) << 1);
        self.low = self.low.wrapping_add(((x as u32) << i) as i32);
        self.pos += 2;
    }

    /// `get_cabac_inline`.
    #[inline]
    pub(super) fn get(&mut self, ctx: usize) -> i32 {
        let c = ctx & 1023;
        let mut s = self.states[c] as i32;
        let range_lps = CABAC_TABLES[LPS_RANGE_OFFSET + 2 * ((self.range & 0xC0) as usize) + s as usize]
            as i32;
        self.range = self.range.wrapping_sub(range_lps);
        let lps_mask = (self.range.wrapping_shl(17).wrapping_sub(self.low)) >> 31;
        self.low = self.low.wrapping_sub((self.range << 17) & lps_mask);
        self.range = self.range.wrapping_add((range_lps.wrapping_sub(self.range)) & lps_mask);
        s ^= lps_mask;
        self.states[c] = CABAC_TABLES[MLPS_STATE_OFFSET + (128 + s) as usize];
        let bit = s & 1;
        let shift = CABAC_TABLES[NORM_SHIFT_OFFSET + (self.range as usize & 511)] as u32;
        self.range <<= shift;
        self.low = self.low.wrapping_shl(shift);
        if self.low & CABAC_MASK == 0 {
            self.refill2();
        }
        bit
    }

    /// `get_cabac_bypass`.
    #[inline]
    pub(super) fn bypass(&mut self) -> i32 {
        self.low = self.low.wrapping_add(self.low);
        if self.low & CABAC_MASK == 0 {
            self.refill();
        }
        let range = self.range << (CABAC_BITS + 1);
        let bit = if self.low < range {
            0
        } else {
            self.low = self.low.wrapping_sub(range);
            1
        };
        bit
    }

    /// `get_cabac_bypass_sign`.
    #[inline]
    pub(super) fn bypass_sign(&mut self, val: i32) -> i32 {
        self.low = self.low.wrapping_add(self.low);
        if self.low & CABAC_MASK == 0 {
            self.refill();
        }
        let mut range = self.range << (CABAC_BITS + 1);
        self.low = self.low.wrapping_sub(range);
        let mask = self.low >> 31;
        range &= mask;
        self.low = self.low.wrapping_add(range);
        let ret = (val ^ mask).wrapping_sub(mask);
        ret
    }

    /// `get_cabac_terminate`; returns the number of bytes consumed when the
    /// end-of-slice bin is 1, else 0.
    pub(super) fn terminate(&mut self) -> usize {
        self.range -= 2;
        let range = self.range << (CABAC_BITS + 1);
        if self.low < range {
            // renorm_cabac_decoder_once
            let shift = ((self.range as u32).wrapping_sub(0x100) >> 31) as u32;
            self.range = self.range.wrapping_shl(shift);
            self.low = self.low.wrapping_shl(shift);
            if self.low & CABAC_MASK == 0 {
                self.refill();
            }
            0
        } else {
            self.pos
        }
    }

    /// `ff_h264_init_cabac_states`.
    pub(super) fn init_states(
        &mut self,
        qscale: i32,
        bit_depth_luma: i32,
        slice_type_nos: i32,
        cabac_init_idc: u32,
    ) {
        let slice_qp = (qscale - 6 * (bit_depth_luma - 8)).clamp(0, 51);
        let tab: &[[i8; 2]; 1024] = if slice_type_nos == AV_PICTURE_TYPE_I {
            &CABAC_CONTEXT_INIT_I
        } else {
            &CABAC_CONTEXT_INIT_PB[(cabac_init_idc as usize).min(2)]
        };
        for i in 0..1024 {
            let mut pre = 2 * (((tab[i][0] as i32 * slice_qp) >> 4) + tab[i][1] as i32) - 127;
            pre ^= pre >> 31;
            if pre > 124 {
                pre = 124 + (pre & 1);
            }
            self.states[i] = pre as u8;
        }
    }

    /// Bytes of the bytestream consumed so far (for error checks).
    pub(super) fn overread(&self, end: usize) -> isize {
        self.pos as isize - end as isize
    }
}

/// `ff_h264_b_mb_type_info` / `ff_h264_b_sub_mb_type_info` are in
/// `h264_tables.rs` as `B_MB_TYPE_INFO` / `B_SUB_MB_TYPE_INFO`.

impl H264Decoder {
    /// `decode_cabac_intra_mb_type`.
    fn decode_cabac_intra_mb_type(&mut self, ctx_base: usize, intra_slice: bool) -> i32 {
        let mut state = ctx_base;
        if intra_slice {
            let mut ctx = 0usize;
            if self.sl.left_type[LTOP] & (MB_TYPE_INTRA16X16 | MB_TYPE_INTRA_PCM) != 0 {
                ctx += 1;
            }
            if self.sl.top_type & (MB_TYPE_INTRA16X16 | MB_TYPE_INTRA_PCM) != 0 {
                ctx += 1;
            }
            if self.sl.cabac.get(state + ctx) == 0 {
                return 0; // I4x4
            }
            state += 2;
        } else if self.sl.cabac.get(state) == 0 {
            return 0; // I4x4
        }

        if self.sl.cabac.terminate() != 0 {
            return 25; // PCM
        }

        let mut mb_type = 1; // I16x16
        mb_type += 12 * self.sl.cabac.get(state + 1); // cbp_luma != 0
        if self.sl.cabac.get(state + 2) != 0 {
            // cbp_chroma
            let is = usize::from(intra_slice);
            mb_type += 4 + 4 * self.sl.cabac.get(state + 2 + is);
        }
        let is = usize::from(intra_slice);
        mb_type += 2 * self.sl.cabac.get(state + 3 + is);
        mb_type += self.sl.cabac.get(state + 3 + 2 * is);
        mb_type
    }

    /// `decode_cabac_mb_skip`.
    fn decode_cabac_mb_skip(&mut self, mb_x: usize, mb_y: usize) -> i32 {
        let _ = (mb_x, mb_y);
        let mb_xy = self.sl.mb_xy;
        let mba_xy = mb_xy as isize - 1;
        let mbb_xy = mb_xy as isize - self.mb_stride as isize;
        let mut ctx = 0usize;
        let pic = self.cur.as_ref().unwrap();
        let slice_num = self.sl.slice_num;
        if pic.slice_at(mba_xy) == slice_num && !is_skip(pic.mb_type_at(mba_xy)) {
            ctx += 1;
        }
        if pic.slice_at(mbb_xy) == slice_num && !is_skip(pic.mb_type_at(mbb_xy)) {
            ctx += 1;
        }
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            ctx += 13;
        }
        self.sl.cabac.get(11 + ctx)
    }

    /// `decode_cabac_mb_intra4x4_pred_mode`.
    fn decode_cabac_mb_intra4x4_pred_mode(&mut self, pred_mode: i32) -> i32 {
        if self.sl.cabac.get(68) != 0 {
            return pred_mode;
        }
        let mut mode = self.sl.cabac.get(69);
        mode += 2 * self.sl.cabac.get(69);
        mode += 4 * self.sl.cabac.get(69);
        mode + i32::from(mode >= pred_mode)
    }

    /// `decode_cabac_mb_chroma_pre_mode`.
    fn decode_cabac_mb_chroma_pre_mode(&mut self) -> i32 {
        let mba_xy = self.sl.left_mb_xy[LTOP] as isize;
        let mbb_xy = self.sl.top_mb_xy;
        let mut ctx = 0usize;
        {
            let pic = self.cur.as_ref().unwrap();
            if self.sl.left_type[LTOP] != 0 && pic.chroma_pred_mode_at(mba_xy) != 0 {
                ctx += 1;
            }
            if self.sl.top_type != 0 && pic.chroma_pred_mode_at(mbb_xy) != 0 {
                ctx += 1;
            }
        }
        if self.sl.cabac.get(64 + ctx) == 0 {
            return 0;
        }
        if self.sl.cabac.get(64 + 3) == 0 {
            return 1;
        }
        if self.sl.cabac.get(64 + 3) == 0 {
            2
        } else {
            3
        }
    }

    /// `decode_cabac_mb_cbp_luma`.
    fn decode_cabac_mb_cbp_luma(&mut self) -> u32 {
        let cbp_a = self.sl.left_cbp;
        let cbp_b = self.sl.top_cbp;
        let mut cbp = 0u32;
        let mut ctx = usize::from(cbp_a & 0x02 == 0) + 2 * usize::from(cbp_b & 0x04 == 0);
        cbp += self.sl.cabac.get(73 + ctx) as u32;
        ctx = usize::from(cbp & 0x01 == 0) + 2 * usize::from(cbp_b & 0x08 == 0);
        cbp += (self.sl.cabac.get(73 + ctx) as u32) << 1;
        ctx = usize::from(cbp_a & 0x08 == 0) + 2 * usize::from(cbp & 0x01 == 0);
        cbp += (self.sl.cabac.get(73 + ctx) as u32) << 2;
        ctx = usize::from(cbp & 0x04 == 0) + 2 * usize::from(cbp & 0x02 == 0);
        cbp += (self.sl.cabac.get(73 + ctx) as u32) << 3;
        cbp
    }

    /// `decode_cabac_mb_cbp_chroma`.
    fn decode_cabac_mb_cbp_chroma(&mut self) -> u32 {
        let cbp_a = (self.sl.left_cbp >> 4) & 0x03;
        let cbp_b = (self.sl.top_cbp >> 4) & 0x03;
        let mut ctx = 0usize;
        if cbp_a > 0 {
            ctx += 1;
        }
        if cbp_b > 0 {
            ctx += 2;
        }
        if self.sl.cabac.get(77 + ctx) == 0 {
            return 0;
        }
        ctx = 4;
        if cbp_a == 2 {
            ctx += 1;
        }
        if cbp_b == 2 {
            ctx += 2;
        }
        1 + self.sl.cabac.get(77 + ctx) as u32
    }

    /// `decode_cabac_p_mb_sub_type`.
    fn decode_cabac_p_mb_sub_type(&mut self) -> u32 {
        if self.sl.cabac.get(21) != 0 {
            return 0; // 8x8
        }
        if self.sl.cabac.get(22) == 0 {
            return 1; // 8x4
        }
        if self.sl.cabac.get(23) != 0 {
            return 2; // 4x8
        }
        3 // 4x4
    }

    /// `decode_cabac_b_mb_sub_type`.
    fn decode_cabac_b_mb_sub_type(&mut self) -> u32 {
        if self.sl.cabac.get(36) == 0 {
            return 0; // B_Direct_8x8
        }
        if self.sl.cabac.get(37) == 0 {
            return 1 + self.sl.cabac.get(39) as u32; // B_L0_8x8, B_L1_8x8
        }
        let mut typ = 3u32;
        if self.sl.cabac.get(38) != 0 {
            if self.sl.cabac.get(39) != 0 {
                return 11 + self.sl.cabac.get(39) as u32; // B_L1_4x4, B_Bi_4x4
            }
            typ += 4;
        }
        typ += 2 * self.sl.cabac.get(39) as u32;
        typ += self.sl.cabac.get(39) as u32;
        typ
    }

    /// `decode_cabac_mb_ref`.
    fn decode_cabac_mb_ref(&mut self, list: usize, n: usize) -> i32 {
        let refa = self.sl.ref_cache[list][SCAN8[n] as usize - 1] as i32;
        let refb = self.sl.ref_cache[list][SCAN8[n] as usize - 8] as i32;
        let mut r = 0i32;
        let mut ctx = 0usize;
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            let dm = MB_TYPE_DIRECT2 >> 1;
            if refa > 0 && self.sl.direct_cache[SCAN8[n] as usize - 1] & (dm as u8) == 0 {
                ctx += 1;
            }
            if refb > 0 && self.sl.direct_cache[SCAN8[n] as usize - 8] & (dm as u8) == 0 {
                ctx += 2;
            }
        } else {
            if refa > 0 {
                ctx += 1;
            }
            if refb > 0 {
                ctx += 2;
            }
        }
        while self.sl.cabac.get(54 + ctx) != 0 {
            r += 1;
            ctx = (ctx >> 2) + 4;
            if r >= 32 {
                return -1;
            }
        }
        r
    }

    /// `decode_cabac_mb_mvd`; returns `(mvd, mvda)` where `mvda` is the
    /// absolute MVD magnitude used for the neighbouring context.
    fn decode_cabac_mb_mvd(&mut self, mut ctxbase: usize, amvd: i32) -> (i32, i32) {
        let ctx = ctxbase as i32 + ((amvd - 3) >> 31) + ((amvd - 33) >> 31) + 2;
        if self.sl.cabac.get(ctx.max(0) as usize) == 0 {
            return (0, 0);
        }
        let mut mvd = 1i32;
        ctxbase += 3;
        while mvd < 9 && self.sl.cabac.get(ctxbase) != 0 {
            if mvd < 4 {
                ctxbase += 1;
            }
            mvd += 1;
        }
        let mvda;
        if mvd >= 9 {
            let mut k = 3i32;
            while self.sl.cabac.bypass() != 0 {
                mvd += 1 << k;
                k += 1;
                if k > 24 {
                    return (i32::MIN, 0);
                }
            }
            while k > 0 {
                k -= 1;
                mvd += self.sl.cabac.bypass() << k;
            }
            mvda = mvd.min(70);
        } else {
            mvda = mvd;
        }
        (self.sl.cabac.bypass_sign(-mvd), mvda)
    }

    /// `amp;DECODE_CABAC_MB_MVD`: decode one list/partition MVD and add it to `mx`/`my`.
    fn decode_cabac_mb_mvd_pair(&mut self, list: usize, n: usize) -> H264Result<(i32, i32, i32, i32)> {
        let base = SCAN8[n] as usize;
        let amvd0 = self.sl.mvd_cache[list][base - 1][0] as i32
            + self.sl.mvd_cache[list][base - 8][0] as i32;
        let amvd1 = self.sl.mvd_cache[list][base - 1][1] as i32
            + self.sl.mvd_cache[list][base - 8][1] as i32;
        let (mxd, mpx) = self.decode_cabac_mb_mvd(40, amvd0);
        let (myd, mpy) = self.decode_cabac_mb_mvd(47, amvd1);
        if mxd == i32::MIN || myd == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok((mxd, myd, mpx, mpy))
    }

}

/// `get_cabac_cbf_ctx`: coded-block-flag context index.
fn get_cabac_cbf_ctx(
    nnz_cache: &[u8; 15 * 8],
    left_cbp: i32,
    top_cbp: i32,
    cat: usize,
    idx: usize,
    is_dc: bool,
) -> usize {
    const BASE_CTX: [usize; 14] =
        [85, 89, 93, 97, 101, 1012, 460, 464, 468, 1016, 472, 476, 480, 1020];
    let (nza, nzb): (i32, i32);
    if is_dc {
        if cat == 3 {
            let i = idx - CHROMA_DC_BLOCK_INDEX;
            nza = ((left_cbp >> (6 + i)) & 0x01) as i32;
            nzb = ((top_cbp >> (6 + i)) & 0x01) as i32;
        } else {
            let i = idx - LUMA_DC_BLOCK_INDEX;
            nza = left_cbp & (0x100 << i);
            nzb = top_cbp & (0x100 << i);
        }
    } else {
        nza = nnz_cache[SCAN8[idx] as usize - 1] as i32;
        nzb = nnz_cache[SCAN8[idx] as usize - 8] as i32;
    }
    let mut ctx = 0usize;
    if nza > 0 {
        ctx += 1;
    }
    if nzb > 0 {
        ctx += 2;
    }
    BASE_CTX[cat] + ctx
}

/// `decode_cabac_residual_internal` for 8-bit 4:2:0 frame pictures.
#[allow(clippy::too_many_arguments)]
fn decode_cabac_residual_internal(
    cabac: &mut Cabac,
    nnz_cache: &mut [u8; 15 * 8],
    block: &mut [i32],
    cat: usize,
    n: usize,
    scantable: &[u8],
    qmul: Option<&[u32]>,
    max_coeff: usize,
    is_dc: bool,
    cbp_entry: Option<&mut u16>,
    bd: u32,
) {
    const SIG_OFF: [usize; 14] = [
        105, 120, 134, 149, 152, 402, 484, 499, 513, 660, 528, 543, 557, 718,
    ];
    const LAST_OFF: [usize; 14] = [
        166, 181, 195, 210, 213, 417, 572, 587, 601, 690, 616, 631, 645, 748,
    ];
    const ABS_OFF: [usize; 14] = [
        227, 237, 247, 257, 266, 426, 952, 962, 972, 708, 982, 992, 1002, 766,
    ];
    const SIG_COEFF_OFFSET_8X8: [usize; 63] = [
        0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10,
        9, 8, 7, 7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, 12, 13, 11, 6, 9, 14,
        10, 9, 11, 12, 13, 11, 14, 10, 12,
    ];
    const COEFF_ABS_LEVEL1_CTX: [usize; 8] = [1, 2, 3, 4, 0, 0, 0, 0];
    const COEFF_ABS_LEVELGT1_CTX: [usize; 8] = [5, 5, 5, 5, 6, 7, 8, 9];
    const COEFF_ABS_LEVEL_TRANSITION: [[usize; 8]; 2] =
        [[1, 2, 3, 3, 4, 5, 6, 7], [4, 4, 4, 4, 5, 6, 7, 7]];

    let mut index = [0usize; 64];
    let mut coeff_count = 0usize;
    let mut node_ctx = 0usize;

    let sig_base = SIG_OFF[cat];
    let last_base = LAST_OFF[cat];
    let abs_base = ABS_OFF[cat];

    if !is_dc && max_coeff == 64 {
        let mut last = 0usize;
        while last < 63 {
            if cabac.get(sig_base + SIG_COEFF_OFFSET_8X8[last]) != 0 {
                index[coeff_count] = last;
                coeff_count += 1;
                let loff = CABAC_TABLES[LAST_COEFF_FLAG_OFFSET_8X8_OFFSET + last] as usize;
                if cabac.get(last_base + loff) != 0 {
                    last = 64;
                    break;
                }
            }
            last += 1;
        }
        if last == 63 {
            index[coeff_count] = last;
            coeff_count += 1;
        }
    } else {
        let coefs = max_coeff - 1;
        let mut last = 0usize;
        while last < coefs {
            if cabac.get(sig_base + last) != 0 {
                index[coeff_count] = last;
                coeff_count += 1;
                if cabac.get(last_base + last) != 0 {
                    last = max_coeff;
                    break;
                }
            }
            last += 1;
        }
        if last == max_coeff - 1 {
            index[coeff_count] = last;
            coeff_count += 1;
        }
    }

    if is_dc {
        if let Some(entry) = cbp_entry {
            if cat == 3 {
                *entry |= 0x40 << (n - CHROMA_DC_BLOCK_INDEX);
            } else {
                *entry |= 0x100 << (n - LUMA_DC_BLOCK_INDEX);
            }
        }
        nnz_cache[SCAN8[n] as usize] = coeff_count as u8;
    } else if max_coeff == 64 {
        fill_rect(nnz_cache, SCAN8[n] as usize, 2, 2, 8, coeff_count as u8);
    } else {
        nnz_cache[SCAN8[n] as usize] = coeff_count as u8;
    }

    while coeff_count > 0 {
        coeff_count -= 1;
        let j = scantable.get(index[coeff_count]).copied().unwrap_or(0) as usize;
        if j >= block.len() {
            continue;
        }
        let ctx = COEFF_ABS_LEVEL1_CTX[node_ctx] + abs_base;
        if cabac.get(ctx) == 0 {
            node_ctx = COEFF_ABS_LEVEL_TRANSITION[0][node_ctx];
            if is_dc {
                block[j] = coef_store(cabac.bypass_sign(-1), bd);
            } else {
                let q = qmul.and_then(|q| q.get(j)).copied().unwrap_or(1 << 6) as i32;
                block[j] = coef_store(cabac.bypass_sign(-q).wrapping_add(32) >> 6, bd);
            }
        } else {
            let mut coeff_abs = 2u32;
            let ctx = COEFF_ABS_LEVELGT1_CTX[node_ctx] + abs_base;
            node_ctx = COEFF_ABS_LEVEL_TRANSITION[1][node_ctx];
            while coeff_abs < 15 && cabac.get(ctx) != 0 {
                coeff_abs += 1;
            }
            if coeff_abs >= 15 {
                let mut jj = 0usize;
                while cabac.bypass() != 0 && jj < 16 + 7 {
                    jj += 1;
                }
                coeff_abs = 1;
                while jj > 0 {
                    jj -= 1;
                    coeff_abs += coeff_abs + cabac.bypass() as u32;
                }
                coeff_abs += 14;
            }
            if is_dc {
                block[j] = coef_store(cabac.bypass_sign(-(coeff_abs as i32)), bd);
            } else {
                let q = qmul.and_then(|q| q.get(j)).copied().unwrap_or(1 << 6) as i32;
                block[j] = coef_store(
                    cabac
                        .bypass_sign(-(coeff_abs as i32))
                        .wrapping_mul(q)
                        .wrapping_add(32)
                        >> 6,
                    bd,
                );
            }
        }
    }
}

/// Coded-block-flag plus residual decode (`decode_cabac_residual_dc` /
/// `_nondc`).
#[allow(clippy::too_many_arguments)]
fn decode_cabac_residual(
    cabac: &mut Cabac,
    nnz_cache: &mut [u8; 15 * 8],
    block: &mut [i32],
    cat: usize,
    n: usize,
    scantable: &[u8],
    qmul: Option<&[u32]>,
    max_coeff: usize,
    is_dc: bool,
    left_cbp: i32,
    top_cbp: i32,
    cbp_entry: Option<&mut u16>,
    bd: u32,
) {
    let ctx = get_cabac_cbf_ctx(nnz_cache, left_cbp, top_cbp, cat, n, is_dc);
    if cabac.get(ctx) == 0 {
        if max_coeff == 64 {
            fill_rect(nnz_cache, SCAN8[n] as usize, 2, 2, 8, 0);
        } else {
            nnz_cache[SCAN8[n] as usize] = 0;
        }
        return;
    }
    decode_cabac_residual_internal(
        cabac, nnz_cache, block, cat, n, scantable, qmul, max_coeff, is_dc, cbp_entry, bd,
    );
}

impl H264Decoder {
    /// 8x8 scan for CABAC (`zigzag_scan8x8` or its q0 variant).
    fn scan_8x8_cabac(&self) -> &'static [u8; 64] {
        let tb = self.cur_sps.as_ref().map(|s| s.transform_bypass).unwrap_or(false);
        if self.sl.qscale != 0 || !tb {
            &SCAN_TABLES.get_or_init(init_scan_tables).zigzag8x8
        } else {
            &ZIGZAG_DIRECT
        }
    }

    /// `decode_cabac_luma_residual` for 4:2:0 (p == 0).
    fn decode_cabac_luma_residual(&mut self, mb_type: u32, cbp: u32) {
        let qscale = self.sl.qscale;
        let pps = self.cur_pps.clone().unwrap();
        let scan: &'static [u8; 16] = self.scan_4x4();
        let scan8x8: &'static [u8; 64] = self.scan_8x8_cabac();
        let mb_xy = self.sl.mb_xy;
        let left_cbp = self.sl.left_cbp;
        let top_cbp = self.sl.top_cbp;
        let bd = self.bit_depth;
        let SliceCtx { cabac, non_zero_count_cache, mb, mb_luma_dc, .. } = &mut self.sl;
        let cbp_entry = &mut self.cur.as_mut().unwrap().cbp_table[mb_xy];
        if is_intra16x16(mb_type) {
            mb_luma_dc[0] = [0; 16];
            decode_cabac_residual(
                cabac, non_zero_count_cache, &mut mb_luma_dc[0], 0, LUMA_DC_BLOCK_INDEX,
                scan, None, 16, true, left_cbp, top_cbp, Some(cbp_entry), bd,
            );
            if cbp & 15 != 0 {
                let qmul = &pps.dequant4_coeff[0][qscale as usize];
                for i4x4 in 0..16 {
                    let index = i4x4;
                    let base = index * 16;
                    decode_cabac_residual(
                        cabac, non_zero_count_cache, &mut mb[base..base + 16], 1, index,
                        &scan[1..], Some(qmul), 15, false, left_cbp, top_cbp, None, bd,
                    );
                }
            } else {
                fill_rect(non_zero_count_cache, SCAN8[0] as usize, 4, 4, 8, 0);
            }
        } else {
            let cqm = if is_intra(mb_type) { 0 } else { 3 };
            for i8x8 in 0..4usize {
                if cbp & (1 << i8x8) != 0 {
                    if is_8x8dct(mb_type) {
                        let index = 4 * i8x8;
                        let base = 64 * i8x8;
                        // 4:2:0: no coded-block-flag bin for 8x8 luma blocks
                        // (implied by the CBP bit) - see h264_cabac.c
                        // decode_cabac_residual_nondc.
                        decode_cabac_residual_internal(
                            cabac, non_zero_count_cache, &mut mb[base..base + 64], 5, index,
                            scan8x8, Some(&pps.dequant8_coeff[cqm][qscale as usize]), 64, false,
                            None, bd,
                        );
                    } else {
                        let qmul = &pps.dequant4_coeff[cqm][qscale as usize];
                        for i4x4 in 0..4 {
                            let index = 4 * i8x8 + i4x4;
                            let base = index * 16;
                            decode_cabac_residual(
                                cabac, non_zero_count_cache, &mut mb[base..base + 16], 2, index,
                                scan, Some(qmul), 16, false, left_cbp, top_cbp, None, bd,
                            );
                        }
                    }
                } else {
                    let b = SCAN8[4 * i8x8] as usize;
                    fill_rect(non_zero_count_cache, b, 2, 2, 8, 0);
                }
            }
        }
    }

    /// `ff_h264_decode_mb_cabac` (frame pictures, 4:2:0, 8-bit).
    pub(super) fn decode_mb_cabac(&mut self) -> H264Result<()> {
        let mb_xy = self.sl.mb_xy;
        let pps = self.cur_pps.clone().unwrap();
        let bit_depth_luma = self.cur_sps.as_ref().unwrap().bit_depth_luma;
        let mut dct8x8_allowed = pps.transform_8x8_mode;
        let mut mb_type: u32;
        let mut partition_count: u32 = 0;
        let mut cbp: u32 = 0;


        if self.sl.sh.slice_type_nos != AV_PICTURE_TYPE_I {
            let skip = self.decode_cabac_mb_skip(self.sl.mb_x, self.sl.mb_y);
            if skip != 0 {
                self.decode_mb_skip();
                let pic = self.cur.as_mut().unwrap();
                pic.cbp_table[mb_xy] = 0;
                pic.chroma_pred_mode_set(mb_xy, 0);
                self.sl.last_qscale_diff = 0;
                return Ok(());
            }
        }
        self.sl.prev_mb_skipped = false;

        self.fill_decode_neighbors(0);

        let mut intra_idx: Option<u32> = None;
        if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
            let mut ctx = 0usize;
            if !is_direct(self.sl.left_type[LTOP].wrapping_sub(1)) {
                ctx += 1;
            }
            if !is_direct(self.sl.top_type.wrapping_sub(1)) {
                ctx += 1;
            }
            if self.sl.cabac.get(27 + ctx) == 0 {
                mb_type = 0; // B_Direct_16x16
            } else if self.sl.cabac.get(27 + 3) == 0 {
                mb_type = 1 + self.sl.cabac.get(27 + 5) as u32; // B_L[01]_16x16
            } else {
                let mut bits = self.sl.cabac.get(27 + 4) << 3;
                bits += self.sl.cabac.get(27 + 5) << 2;
                bits += self.sl.cabac.get(27 + 5) << 1;
                bits += self.sl.cabac.get(27 + 5);
                if bits < 8 {
                    mb_type = bits as u32 + 3; // B_Bi_16x16 through B_L1_L0_16x8
                } else if bits == 13 {
                    intra_idx = Some(self.decode_cabac_intra_mb_type(32, false) as u32);
                    mb_type = 0;
                } else if bits == 14 {
                    mb_type = 11; // B_L1_L0_8x16
                } else if bits == 15 {
                    mb_type = 22; // B_8x8
                } else {
                    bits = (bits << 1) + self.sl.cabac.get(27 + 5);
                    mb_type = (bits as u32).wrapping_sub(4); // B_L0_Bi_* through B_Bi_Bi_*
                }
            }
            if intra_idx.is_none() {
                if mb_type >= 23 {
                    return Err(AVERROR_INVALIDDATA);
                }
                partition_count = B_MB_TYPE_INFO[mb_type as usize].partition_count as u32;
                mb_type = B_MB_TYPE_INFO[mb_type as usize].typ;
            }
        } else if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_P {
            if self.sl.cabac.get(14) == 0 {
                // P-type
                if self.sl.cabac.get(15) == 0 {
                    // P_L0_D16x16, P_8x8
                    mb_type = 3 * self.sl.cabac.get(16) as u32;
                } else {
                    // P_L0_D8x16, P_L0_D16x8
                    mb_type = 2 - self.sl.cabac.get(17) as u32;
                }
                partition_count = P_MB_TYPE_INFO[mb_type as usize].partition_count as u32;
                mb_type = P_MB_TYPE_INFO[mb_type as usize].typ;
            } else {
                intra_idx = Some(self.decode_cabac_intra_mb_type(17, false) as u32);
                mb_type = 0;
            }
        } else {
            intra_idx = Some(self.decode_cabac_intra_mb_type(3, true) as u32);
            mb_type = 0;
        }

        if let Some(idx) = intra_idx {
            if idx > 25 {
                return Err(AVERROR_INVALIDDATA);
            }
            partition_count = 0;
            let info = I_MB_TYPE_INFO[idx as usize];
            cbp = info.cbp as u32;
            self.sl.intra16x16_pred_mode = info.pred_mode;
            mb_type = info.typ;
        }

        self.cur.as_mut().unwrap().slice_set(mb_xy, self.sl.slice_num);

        if is_intra_pcm(mb_type) {
            let mb_size = MB_SIZES[self.cur_sps.as_ref().unwrap().chroma_format_idc as usize]
                * bit_depth_luma as usize
                >> 3;
            let mut ptr = self.sl.cabac.pos;
            if self.sl.cabac.low & 0x1 != 0 {
                ptr -= 1;
            }
            if self.sl.cabac.low & 0x1FF != 0 {
                ptr -= 1;
            }
            let end = self.sl.cabac.data.len().saturating_sub(64);
            if ptr > end || end - ptr < mb_size {
                return Err(AVERROR_INVALIDDATA);
            }
            let raw: Vec<u8> = self.sl.cabac.data[ptr..ptr + mb_size].to_vec();
            let (bd, hsub, vsub) = (self.bit_depth, self.hsub, self.vsub);
            let (mx, my) = (self.sl.mb_x * 16, self.sl.mb_y * 16);
            let pic = self.cur.as_mut().unwrap();
            pcm_samples_to_planes(pic, &raw, mb_size * 8, bd, hsub, vsub, mx, my);
            pic.cbp_table[mb_xy] = 0xf7ef;
            pic.chroma_pred_mode_set(mb_xy, 0);
            pic.qscale_set(mb_xy, 0);
            pic.non_zero_count[mb_xy] = [16; 48];
            pic.mb_type_set(mb_xy, mb_type);
            self.sl.last_qscale_diff = 0;
            self.sl.cabac.reset_at(ptr + mb_size)?;
            return Ok(());
        }

        self.fill_decode_caches(mb_type);

        if is_intra(mb_type) {
            if is_intra4x4(mb_type) {
                if dct8x8_allowed && self.sl.cabac.get(399 + self.sl.neighbor_transform_size as usize) != 0 {
                    mb_type |= MB_TYPE_8X8DCT;
                    for i in (0..16).step_by(4) {
                        let pred = self.pred_intra_mode(i) as i32;
                        let mode = self.decode_cabac_mb_intra4x4_pred_mode(pred);
                        fill_rect(&mut self.sl.intra4x4_pred_mode_cache, SCAN8[i] as usize, 2, 2, 8, mode as i8);
                    }
                } else {
                    for i in 0..16 {
                        let pred = self.pred_intra_mode(i) as i32;
                        self.sl.intra4x4_pred_mode_cache[SCAN8[i] as usize] =
                            self.decode_cabac_mb_intra4x4_pred_mode(pred) as i8;
                    }
                }
                self.write_back_intra_pred_mode();
                let top = self.sl.top_samples_available;
                let left = self.sl.left_samples_available;
                Self::check_intra4x4_pred_mode(&mut self.sl.intra4x4_pred_mode_cache, top, left)?;
            } else {
                let top = self.sl.top_samples_available;
                let left = self.sl.left_samples_available;
                let m = self.sl.intra16x16_pred_mode;
                self.sl.intra16x16_pred_mode = Self::check_intra_pred_mode(m, top, left, false)?;
            }
            let raw_mode = self.decode_cabac_mb_chroma_pre_mode();
            self.cur.as_mut().unwrap().chroma_pred_mode_set(mb_xy, raw_mode as u8);
            let top = self.sl.top_samples_available;
            let left = self.sl.left_samples_available;
            let mode = Self::check_intra_pred_mode(raw_mode, top, left, true)?;
            self.sl.chroma_pred_mode = mode as usize;
        } else if partition_count == 4 {
            let mut sub_partition_count = [0u32; 4];
            if self.sl.sh.slice_type_nos == AV_PICTURE_TYPE_B {
                for i in 0..4 {
                    let t = self.decode_cabac_b_mb_sub_type();
                    if t >= 13 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sub_partition_count[i] = B_SUB_MB_TYPE_INFO[t as usize].partition_count as u32;
                    self.sl.sub_mb_type[i] = B_SUB_MB_TYPE_INFO[t as usize].typ;
                }
                if is_direct(
                    self.sl.sub_mb_type[0]
                        | self.sl.sub_mb_type[1]
                        | self.sl.sub_mb_type[2]
                        | self.sl.sub_mb_type[3],
                ) {
                    self.pred_direct_motion(&mut mb_type);
                    self.sl.ref_cache[0][SCAN8[4] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[1][SCAN8[4] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[0][SCAN8[12] as usize] = PART_NOT_AVAILABLE;
                    self.sl.ref_cache[1][SCAN8[12] as usize] = PART_NOT_AVAILABLE;
                    for i in 0..4 {
                        fill_rect(&mut self.sl.direct_cache, SCAN8[4 * i] as usize, 2, 2, 8, (self.sl.sub_mb_type[i] >> 1) as u8);
                    }
                }
            } else {
                for i in 0..4 {
                    let t = self.decode_cabac_p_mb_sub_type();
                    if t >= 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sub_partition_count[i] = P_SUB_MB_TYPE_INFO[t as usize].partition_count as u32;
                    self.sl.sub_mb_type[i] = P_SUB_MB_TYPE_INFO[t as usize].typ;
                }
            }

            let mut reft = [[-1i32; 4]; 2];
            for list in 0..self.list_count as usize {
                let rc = self.ref_count[list];
                for i in 0..4 {
                    if is_direct(self.sl.sub_mb_type[i]) {
                        continue;
                    }
                    if is_dir(self.sl.sub_mb_type[i], 0, list) {
                        let r = if rc > 1 {
                            let v = self.decode_cabac_mb_ref(list, 4 * i);
                            if v >= rc {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            v
                        } else {
                            0
                        };
                        reft[list][i] = r;
                    }
                    // The C code stores the (possibly -1) ref for every
                    // non-direct sub-block, not only the directed ones.
                    let b = SCAN8[4 * i] as usize;
                    self.sl.ref_cache[list][b + 1] = reft[list][i] as i8;
                    self.sl.ref_cache[list][b + 8] = reft[list][i] as i8;
                    self.sl.ref_cache[list][b + 9] = reft[list][i] as i8;
                }
            }

            if dct8x8_allowed {
                dct8x8_allowed = self.get_dct8x8_allowed();
            }

            for list in 0..self.list_count as usize {
                for i in 0..4 {
                    self.sl.ref_cache[list][SCAN8[4 * i] as usize] =
                        self.sl.ref_cache[list][SCAN8[4 * i] as usize + 1];
                    if is_direct(self.sl.sub_mb_type[i]) {
                        fill_rect(&mut self.sl.mvd_cache[list], SCAN8[4 * i] as usize, 2, 2, 8, [0, 0]);
                        continue;
                    }
                    if is_dir(self.sl.sub_mb_type[i], 0, list) {
                        let sub_mb_type = self.sl.sub_mb_type[i];
                        let block_width = if sub_mb_type & (MB_TYPE_16X16 | MB_TYPE_16X8) != 0 { 2 } else { 1 };
                        for j in 0..sub_partition_count[i] as usize {
                            let index = 4 * i + block_width * j;
                            let rf = self.sl.ref_cache[list][SCAN8[index] as usize];
                            let (mut mx, mut my) = self.pred_motion(index, block_width, list, rf);
                            let (mxd, myd, mpx, mpy) = self.decode_cabac_mb_mvd_pair(list, index)?;
                            mx += mxd;
                            my += myd;
                            let base = SCAN8[index] as usize;
                            if sub_mb_type & MB_TYPE_16X16 != 0 {
                                self.sl.mv_cache[list][base + 1] = [mx as i16, my as i16];
                                self.sl.mv_cache[list][base + 8] = [mx as i16, my as i16];
                                self.sl.mv_cache[list][base + 9] = [mx as i16, my as i16];
                                self.sl.mvd_cache[list][base + 1] = [mpx as u8, mpy as u8];
                                self.sl.mvd_cache[list][base + 8] = [mpx as u8, mpy as u8];
                                self.sl.mvd_cache[list][base + 9] = [mpx as u8, mpy as u8];
                            } else if sub_mb_type & MB_TYPE_16X8 != 0 {
                                self.sl.mv_cache[list][base + 1] = [mx as i16, my as i16];
                                self.sl.mvd_cache[list][base + 1] = [mpx as u8, mpy as u8];
                            } else if sub_mb_type & MB_TYPE_8X16 != 0 {
                                self.sl.mv_cache[list][base + 8] = [mx as i16, my as i16];
                                self.sl.mvd_cache[list][base + 8] = [mpx as u8, mpy as u8];
                            }
                            self.sl.mv_cache[list][base] = [mx as i16, my as i16];
                            self.sl.mvd_cache[list][base] = [mpx as u8, mpy as u8];
                        }
                    } else {
                        fill_rect(&mut self.sl.mv_cache[list], SCAN8[4 * i] as usize, 2, 2, 8, [0, 0]);
                        fill_rect(&mut self.sl.mvd_cache[list], SCAN8[4 * i] as usize, 2, 2, 8, [0, 0]);
                    }
                }
            }
        } else if is_direct(mb_type) {
            self.pred_direct_motion(&mut mb_type);
            fill_rect(&mut self.sl.mvd_cache[0], SCAN8[0] as usize, 4, 4, 8, [0, 0]);
            fill_rect(&mut self.sl.mvd_cache[1], SCAN8[0] as usize, 4, 4, 8, [0, 0]);
            let d8 = self.cur_sps.as_ref().map(|s| s.direct_8x8_inference_flag).unwrap_or(true);
            if !d8 {
                dct8x8_allowed = false;
            }
        } else {
            if is_16x16(mb_type) {
                for list in 0..self.list_count as usize {
                    if is_dir(mb_type, 0, list) {
                        let rc = self.ref_count[list];
                        let r = if rc > 1 {
                            let v = self.decode_cabac_mb_ref(list, 0);
                            if v >= rc {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            v
                        } else {
                            0
                        };
                        fill_rect(&mut self.sl.ref_cache[list], SCAN8[0] as usize, 4, 4, 8, r as i8);
                    }
                }
                for list in 0..self.list_count as usize {
                    if is_dir(mb_type, 0, list) {
                        let rf = self.sl.ref_cache[list][SCAN8[0] as usize];
                        let (mut mx, mut my) = self.pred_motion(0, 4, list, rf);
                        let (mxd, myd, mpx, mpy) = self.decode_cabac_mb_mvd_pair(list, 0)?;
                        mx += mxd;
                        my += myd;
                        fill_rect(&mut self.sl.mvd_cache[list], SCAN8[0] as usize, 4, 4, 8, [mpx as u8, mpy as u8]);
                        fill_rect(&mut self.sl.mv_cache[list], SCAN8[0] as usize, 4, 4, 8, [mx as i16, my as i16]);
                    }
                }
            } else if is_16x8(mb_type) {
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        if is_dir(mb_type, i, list) {
                            let rc = self.ref_count[list];
                            let r = if rc > 1 {
                                let v = self.decode_cabac_mb_ref(list, 8 * i);
                                if v >= rc {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                v
                            } else {
                                0
                            };
                            fill_rect(&mut self.sl.ref_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, r as i8);
                        } else {
                            fill_rect(&mut self.sl.ref_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, LIST_NOT_USED);
                        }
                    }
                }
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        if is_dir(mb_type, i, list) {
                            let rf = self.sl.ref_cache[list][SCAN8[0] as usize + 16 * i];
                            let (mut mx, mut my) = self.pred_16x8_motion(8 * i, list, rf);
                            let (mxd, myd, mpx, mpy) = self.decode_cabac_mb_mvd_pair(list, 8 * i)?;
                            mx += mxd;
                            my += myd;
                            fill_rect(&mut self.sl.mvd_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, [mpx as u8, mpy as u8]);
                            fill_rect(&mut self.sl.mv_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, [mx as i16, my as i16]);
                        } else {
                            fill_rect(&mut self.sl.mvd_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, [0, 0]);
                            fill_rect(&mut self.sl.mv_cache[list], SCAN8[0] as usize + 16 * i, 4, 2, 8, [0, 0]);
                        }
                    }
                }
            } else {
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        if is_dir(mb_type, i, list) {
                            let rc = self.ref_count[list];
                            let r = if rc > 1 {
                                let v = self.decode_cabac_mb_ref(list, 4 * i);
                                if v >= rc {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                v
                            } else {
                                0
                            };
                            fill_rect(&mut self.sl.ref_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, r as i8);
                        } else {
                            fill_rect(&mut self.sl.ref_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, LIST_NOT_USED);
                        }
                    }
                }
                for list in 0..self.list_count as usize {
                    for i in 0..2 {
                        if is_dir(mb_type, i, list) {
                            let rf = self.sl.ref_cache[list][SCAN8[0] as usize + 2 * i];
                            let (mut mx, mut my) = self.pred_8x16_motion(i * 4, list, rf);
                            let (mxd, myd, mpx, mpy) = self.decode_cabac_mb_mvd_pair(list, 4 * i)?;
                            mx += mxd;
                            my += myd;
                            fill_rect(&mut self.sl.mvd_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, [mpx as u8, mpy as u8]);
                            fill_rect(&mut self.sl.mv_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, [mx as i16, my as i16]);
                        } else {
                            fill_rect(&mut self.sl.mvd_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, [0, 0]);
                            fill_rect(&mut self.sl.mv_cache[list], SCAN8[0] as usize + 2 * i, 2, 4, 8, [0, 0]);
                        }
                    }
                }
            }
        }

        if is_inter(mb_type) {
            self.cur.as_mut().unwrap().chroma_pred_mode_set(mb_xy, 0);
            self.write_back_motion(mb_type);
        }

        if !is_intra16x16(mb_type) {
            cbp = self.decode_cabac_mb_cbp_luma();
            cbp |= self.decode_cabac_mb_cbp_chroma() << 4;
        }
        self.sl.cbp = cbp;
        self.cur.as_mut().unwrap().cbp_table[mb_xy] = cbp as u16;
        if dct8x8_allowed && (cbp & 15) != 0 && !is_intra(mb_type) {
            if self.sl.cabac.get(399 + self.sl.neighbor_transform_size as usize) != 0 {
                mb_type |= MB_TYPE_8X8DCT;
            }
        }
        self.cur.as_mut().unwrap().mb_type_set(mb_xy, mb_type);

        if cbp != 0 || is_intra16x16(mb_type) {
            // decode_cabac_mb_dqp
            if self.sl.cabac.get(60 + usize::from(self.sl.last_qscale_diff != 0)) != 0 {
                let mut val = 1i32;
                let mut ctx = 2usize;
                let max_qp = 51 + 6 * (bit_depth_luma - 8);
                while self.sl.cabac.get(60 + ctx) != 0 {
                    ctx = 3;
                    val += 1;
                    if val > 2 * max_qp {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                val = if val & 1 != 0 { (val + 1) >> 1 } else { -((val + 1) >> 1) };
                self.sl.last_qscale_diff = val;
                self.sl.qscale += val;
                if self.sl.qscale as u32 > max_qp as u32 {
                    if self.sl.qscale < 0 {
                        self.sl.qscale += max_qp + 1;
                    } else {
                        self.sl.qscale -= max_qp + 1;
                    }
                }
                let pps = self.cur_pps.clone().unwrap();
                self.sl.chroma_qp[0] = pps.chroma_qp(0, self.sl.qscale);
                self.sl.chroma_qp[1] = pps.chroma_qp(1, self.sl.qscale);
            } else {
                self.sl.last_qscale_diff = 0;
            }

            self.decode_cabac_luma_residual(mb_type, cbp);

            // Chroma residual (4:2:0).
            let scan: &'static [u8; 16] = self.scan_4x4();
            let pps = self.cur_pps.clone().unwrap();
            let left_cbp = self.sl.left_cbp;
            let top_cbp = self.sl.top_cbp;
            let mb_xy = self.sl.mb_xy;
            let intra = is_intra(mb_type);
            let chroma_qp = self.sl.chroma_qp;
            let bd = self.bit_depth;
            let SliceCtx { cabac, non_zero_count_cache, mb, .. } = &mut self.sl;
            let cbp_entry = &mut self.cur.as_mut().unwrap().cbp_table[mb_xy];
            if cbp & 0x30 != 0 {
                for c in 0..2usize {
                    let base = 256 + 256 * c;
                    decode_cabac_residual(
                        cabac, non_zero_count_cache, &mut mb[base..], 3,
                        CHROMA_DC_BLOCK_INDEX + c, &CHROMA_DC_SCAN, None, 4, true, left_cbp,
                        top_cbp, Some(cbp_entry), bd,
                    );
                }
            }
            if cbp & 0x20 != 0 {
                for c in 0..2usize {
                    let qmul = &pps.dequant4_coeff[c + 1 + if intra { 0 } else { 3 }]
                        [chroma_qp[c] as usize];
                    for i in 0..4usize {
                        let index = 16 + 16 * c + i;
                        let base = index * 16;
                        decode_cabac_residual(
                            cabac, non_zero_count_cache, &mut mb[base..base + 16], 4, index,
                            &scan[1..], Some(qmul), 15, false, left_cbp, top_cbp, None, bd,
                        );
                    }
                }
            } else {
                fill_rect(non_zero_count_cache, SCAN8[16] as usize, 4, 4, 8, 0);
                fill_rect(non_zero_count_cache, SCAN8[32] as usize, 4, 4, 8, 0);
            }
            let qscale = self.sl.qscale;
            self.cur.as_mut().unwrap().qscale_set(mb_xy, qscale);
        } else {
            fill_rect(&mut self.sl.non_zero_count_cache, SCAN8[0] as usize, 4, 4, 8, 0);
            fill_rect(&mut self.sl.non_zero_count_cache, SCAN8[16] as usize, 4, 4, 8, 0);
            fill_rect(&mut self.sl.non_zero_count_cache, SCAN8[32] as usize, 4, 4, 8, 0);
            self.sl.last_qscale_diff = 0;
            let qscale = self.sl.qscale;
            self.cur.as_mut().unwrap().qscale_set(mb_xy, qscale);
        }

        self.write_back_non_zero_count();
        Ok(())
    }
}
