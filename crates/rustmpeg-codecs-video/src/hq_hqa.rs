//! Canopus HQ/HQA decoder - literal port of `libavcodec/hq_hqa.c`,
//! `libavcodec/hq_common.c`, `libavcodec/hq_hqadsp.c` and
//! `libavcodec/canopus.c` (release/9.1).
//!
//! HQ frames are YUV422P and carry their dimensions/slice layout in a
//! profile table; HQA frames are YUVA422P with dimensions in the packet and a
//! fixed 8-slice layout. Both use the Canopus variant of the AAN IDCT
//! (`hq_idct_put`) and a shared AC run/level VLC. The big literal tables live
//! in [`crate::hq_hqa_tables`].

use crate::hq_hqa_tables::{
    HqProfile, HQ_AC_LENS, HQ_AC_SYM, HQ_PROFILE, HQ_QUANT_MAP, NUM_HQ_AC_ENTRIES, NUM_HQ_PROFILES,
    NUM_HQ_QUANTS, QMATS,
};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{get_vlc2, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HQ_HQA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUVA422P, AV_PIX_FMT_YUV422P};
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;
use std::sync::OnceLock;

/// `ff_zigzag_direct` (libavcodec/mpeg12data.c).
const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `HQ_CBP_VLC_BITS`.
const HQ_CBP_VLC_BITS: i32 = 5;
/// `HQ_AC_INVALID_RUN` (hq_hqadata.h).
const HQ_AC_INVALID_RUN: i32 = 0;

/// `ff_hq_cbp_vlc` (hq_common.c) as `(sym, len)` entries, index = 5-bit code.
/// Built from `LEN2/LEN4/LEN5` with `sym = _sym << 4 | _sym`.
const HQ_CBP_VLC: [(u8, u8); 32] = {
    let mut t = [(0u8, 0u8); 32];
    let mut i = 0;
    // LEN2(0xF): 8 entries of length 2.
    while i < 8 {
        t[i] = (0xFF, 2);
        i += 1;
    }
    // LEN4 groups (2 entries each).
    let len4 = [0x0u8, 0xE, 0xD, 0xB, 0x7, 0x3, 0xC, 0x5, 0xA];
    let mut g = 0;
    while g < len4.len() {
        let s = len4[g] << 4 | len4[g];
        t[i] = (s, 4);
        t[i + 1] = (s, 4);
        i += 2;
        g += 1;
    }
    // LEN5.
    let len5 = [0x9u8, 0x6, 0x1, 0x2, 0x4, 0x8];
    let mut g = 0;
    while g < len5.len() {
        t[i] = (len5[g] << 4 | len5[g], 5);
        i += 1;
        g += 1;
    }
    t
};

fn get_cbp(gb: &mut GetBitContext) -> i32 {
    let idx = gb.show_bits(HQ_CBP_VLC_BITS) as usize & 31;
    let (sym, len) = HQ_CBP_VLC[idx];
    gb.skip_bits(i32::from(len));
    i32::from(sym)
}

// ------------------------------------------------------- Canopus AAN IDCT

const FIX_1_082: i32 = 17734;
const FIX_1_847: i32 = 30274;
const FIX_1_414: i32 = 23170;
const FIX_2_613: i32 = 21407; // divided by two to fit the range

#[inline]
fn idctmul(a: i32, b: i32) -> i32 {
    ((a as u32).wrapping_mul(b as u32) as i32) >> 16
}

fn idct_row(blk: &mut [i16; 64], off: usize) {
    let s = |i: usize| blk[off + i] as i32;
    let tmp0 = s(5) - s(3);
    let tmp1 = s(5) + s(3);
    let tmp2 = s(1) - s(7);
    let tmp3 = s(1) + s(7);
    let tmp4 = tmp3 - tmp1;
    let tmp5 = idctmul(tmp0.wrapping_add(tmp2), FIX_1_847);
    let tmp6 = idctmul(tmp2, FIX_1_082).wrapping_sub(tmp5);
    let tmp7 = tmp5.wrapping_sub(idctmul(tmp0, FIX_2_613).wrapping_mul(2));
    let tmp8 = tmp3.wrapping_add(tmp1);
    let tmp9 = tmp7.wrapping_mul(4).wrapping_sub(tmp8);
    let tmp_a = idctmul(tmp4, FIX_1_414).wrapping_mul(4).wrapping_sub(tmp9);
    let tmp_b = tmp6.wrapping_mul(4).wrapping_add(tmp_a);
    let tmp_c = s(2).wrapping_add(s(6));
    let tmp_d = s(2).wrapping_sub(s(6));
    let tmp_e = s(0).wrapping_sub(s(4));
    let tmp_f = s(0).wrapping_add(s(4));

    let tmp10 = idctmul(tmp_d, FIX_1_414).wrapping_mul(4).wrapping_sub(tmp_c);
    let tmp11 = tmp_e.wrapping_sub(tmp10);
    let tmp12 = tmp_f.wrapping_sub(tmp_c);
    let tmp13 = tmp_e.wrapping_add(tmp10);
    let tmp14 = tmp_f.wrapping_add(tmp_c);

    blk[off] = tmp14.wrapping_add(tmp8) as i16;
    blk[off + 1] = tmp13.wrapping_add(tmp9) as i16;
    blk[off + 2] = tmp11.wrapping_add(tmp_a) as i16;
    blk[off + 3] = tmp12.wrapping_sub(tmp_b) as i16;
    blk[off + 4] = tmp12.wrapping_add(tmp_b) as i16;
    blk[off + 5] = tmp11.wrapping_sub(tmp_a) as i16;
    blk[off + 6] = tmp13.wrapping_sub(tmp9) as i16;
    blk[off + 7] = tmp14.wrapping_sub(tmp8) as i16;
}

fn idct_col(blk: &mut [i16; 64], off: usize) {
    let s = |i: usize| blk[off + i * 8] as i32;
    let tmp0 = s(5) - s(3);
    let tmp1 = s(5) + s(3);
    let tmp2 = s(1).wrapping_mul(2).wrapping_sub(s(7) >> 2);
    let tmp3 = s(1).wrapping_mul(2).wrapping_add(s(7) >> 2);
    let tmp4 = tmp3 - tmp1;
    let tmp5 = idctmul(tmp0.wrapping_add(tmp2), FIX_1_847);
    let tmp6 = idctmul(tmp2, FIX_1_082).wrapping_sub(tmp5);
    let tmp7 = tmp5.wrapping_sub(idctmul(tmp0, FIX_2_613).wrapping_mul(2));
    let tmp8 = (tmp3.wrapping_add(tmp1)) >> 1;
    let tmp9 = tmp7.wrapping_mul(2).wrapping_sub(tmp8);
    let tmp_a = idctmul(tmp4, FIX_1_414).wrapping_mul(2).wrapping_sub(tmp9);
    let tmp_b = tmp6.wrapping_mul(2).wrapping_add(tmp_a);
    let tmp_c = (s(2).wrapping_add(s(6) >> 1)) >> 1;
    let tmp_d = s(2).wrapping_sub(s(6) >> 1);
    let tmp_e = (s(0) >> 1)
        .wrapping_sub(s(4) >> 1)
        .wrapping_add(0x2020);
    let tmp_f = (s(0) >> 1)
        .wrapping_add(s(4) >> 1)
        .wrapping_add(0x2020);

    let tmp10 = idctmul(tmp_d, FIX_1_414).wrapping_mul(2).wrapping_sub(tmp_c);
    let tmp11 = tmp_e.wrapping_sub(tmp10);
    let tmp12 = tmp_f.wrapping_sub(tmp_c);
    let tmp13 = tmp_e.wrapping_add(tmp10);
    let tmp14 = tmp_f.wrapping_add(tmp_c);

    blk[off] = (tmp14.wrapping_add(tmp8) >> 6) as i16;
    blk[off + 8] = (tmp13.wrapping_add(tmp9) >> 6) as i16;
    blk[off + 16] = (tmp11.wrapping_add(tmp_a) >> 6) as i16;
    blk[off + 24] = (tmp12.wrapping_sub(tmp_b) >> 6) as i16;
    blk[off + 32] = (tmp12.wrapping_add(tmp_b) >> 6) as i16;
    blk[off + 40] = (tmp11.wrapping_sub(tmp_a) >> 6) as i16;
    blk[off + 48] = (tmp13.wrapping_sub(tmp9) >> 6) as i16;
    blk[off + 56] = (tmp14.wrapping_sub(tmp8) >> 6) as i16;
}

/// `hq_idct_put`.
fn hq_idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    for i in 0..8 {
        idct_row(block, i * 8);
    }
    for i in 0..8 {
        idct_col(block, i);
    }
    for i in 0..8 {
        for j in 0..8 {
            if let Some(p) = dst.get_mut(i * stride + j) {
                *p = clip_uint8(i32::from(block[j + i * 8]));
            }
        }
    }
}

#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

// ------------------------------------------------------------ VLC tables

struct HqTables {
    /// `hq_quants[i][j][k]` = pointer to `qmats[hq_quant_map[i][j][k]]`.
    quants: [[[&'static [i32; 64]; 4]; 2]; 16],
    /// `hq_ac_rvlc` - the RL VLC, symbols are `level << 7 | (run - 1)`.
    ac: VlcTable,
}

fn tables() -> &'static HqTables {
    static T: OnceLock<HqTables> = OnceLock::new();
    T.get_or_init(|| {
        let mut quants: [[[&'static [i32; 64]; 4]; 2]; 16] =
            [[[&QMATS[0]; 4]; 2]; 16];
        for i in 0..NUM_HQ_QUANTS {
            for j in 0..2 {
                for k in 0..4 {
                    quants[i][j][k] = &QMATS[HQ_QUANT_MAP[i][j][k] as usize];
                }
            }
        }
        let lens: Vec<i8> = (0..NUM_HQ_AC_ENTRIES)
            .map(|i| HQ_AC_LENS[i] as i8)
            .collect();
        let syms: Vec<i32> = (0..NUM_HQ_AC_ENTRIES)
            .map(|i| i32::from(HQ_AC_SYM[i]))
            .collect();
        let ac = VlcTable::init_from_lengths(9, &lens, Some(&syms), 0)
            .expect("hq AC VLC");
        HqTables { quants, ac }
    })
}

// ------------------------------------------------------------- bytestream

#[derive(Clone, Copy)]
struct GetByte<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> GetByte<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn bytes_left(&self) -> usize {
        self.data.len() - self.pos
    }
    fn get_byte(&mut self) -> u8 {
        match self.data.get(self.pos) {
            Some(&v) => {
                self.pos += 1;
                v
            }
            None => 0,
        }
    }
    fn peek_le32(&self) -> u32 {
        if self.bytes_left() < 4 {
            return 0;
        }
        u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap())
    }
    fn get_le32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn get_be16(&mut self) -> u16 {
        if self.bytes_left() < 2 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u16::from_be_bytes(self.data[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        v
    }
    fn get_be24(&mut self) -> u32 {
        if self.bytes_left() < 3 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_be_bytes([0, self.data[self.pos], self.data[self.pos + 1], self.data[self.pos + 2]]);
        self.pos += 3;
        v
    }
    fn get_be32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_be_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn skip(&mut self, n: usize) {
        self.pos += n.min(self.bytes_left());
    }
}

// -------------------------------------------------------------- decoder

/// Canopus HQ/HQA decoder (`ff_hq_hqa_decoder`).
pub struct HqHqaDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    /// Scratch blocks: `[12][64]`.
    block: [[i16; 64]; 12],
    planes: [Vec<u8>; 4],
    strides: [usize; 4],
    widths: [usize; 4],
    heights: [usize; 4],
    coded_w: usize,
    coded_h: usize,
    width: usize,
    height: usize,
    pix_fmt: i32,
}

impl Default for HqHqaDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            block: [[0; 64]; 12],
            planes: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            strides: [0; 4],
            widths: [0; 4],
            heights: [0; 4],
            coded_w: 0,
            coded_h: 0,
            width: 0,
            height: 0,
            pix_fmt: -1,
        }
    }
}

impl HqHqaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_frame(&mut self, pix_fmt: i32, width: usize, height: usize) {
        self.pix_fmt = pix_fmt;
        self.width = width;
        self.height = height;
        self.coded_w = align32((width + 15) & !15);
        self.coded_h = align32((height + 15) & !15);
        let cw = (self.coded_w + 1) / 2;
        if pix_fmt == AV_PIX_FMT_YUVA422P {
            self.widths = [self.coded_w, cw, cw, self.coded_w];
            self.heights = [self.coded_h, self.coded_h, self.coded_h, self.coded_h];
            self.strides = [self.coded_w, cw, cw, self.coded_w];
        } else {
            self.widths = [self.coded_w, cw, cw, 0];
            self.heights = [self.coded_h, self.coded_h, self.coded_h, 0];
            self.strides = [self.coded_w, cw, cw, 0];
        }
        for i in 0..4 {
            self.planes[i] = vec![0u8; self.strides[i] * self.heights[i]];
        }
    }

    /// `put_blocks`.
    #[allow(clippy::too_many_arguments)]
    fn put_blocks(&mut self, plane: usize, x: usize, y: usize, ilace: bool, b0: usize, b1: usize) {
        let stride = self.strides[plane];
        let step = if ilace { stride * 2 } else { stride };
        let len = self.planes[plane].len();
        let mut blk0 = self.block[b0];
        if y * stride + x < len {
            hq_idct_put(&mut self.planes[plane][y * stride + x..], step, &mut blk0);
        }
        let y1 = y + if ilace { 1 } else { 8 };
        let mut blk1 = self.block[b1];
        if y1 * stride + x < len {
            hq_idct_put(&mut self.planes[plane][y1 * stride + x..], step, &mut blk1);
        }
    }

    /// `hq_decode_block`.
    fn hq_decode_block(
        gb: &mut GetBitContext,
        block: &mut [i16; 64],
        qsel: usize,
        is_chroma: usize,
        is_hqa: bool,
    ) -> Result<(), i32> {
        let t = tables();
        let q: &[i32; 64];
        if !is_hqa {
            block[0] = (gb.get_sbits(9).wrapping_mul(64)) as i16;
            q = t.quants[qsel][is_chroma][gb.get_bits(2) as usize];
        } else {
            q = t.quants[qsel][is_chroma][gb.get_bits(2) as usize];
            block[0] = (gb.get_sbits(9).wrapping_mul(64)) as i16;
        }
        let mut pos: i32 = 0;
        loop {
            let sym = get_vlc2(&t.ac, gb, 2);
            // A real entry is `level << 7 | (run - 1)`; the invalid entry is
            // remapped to symbol 0 with run 0 (hq_ac_rvlc post-processing).
            let (level, run) = if sym == -1 {
                (0, HQ_AC_INVALID_RUN)
            } else {
                (sym >> 7, sym & 0x7F)
            };
            if run == HQ_AC_INVALID_RUN {
                return Err(AVERROR_INVALIDDATA);
            }
            pos += run;
            if pos >= 64 {
                break;
            }
            let idx = ZIGZAG_DIRECT[pos as usize] as usize;
            let v = (level as u32).wrapping_mul(q[pos as usize] as u32) as i32 >> 12;
            block[idx] = v as i16;
        }
        Ok(())
    }

    /// `hq_decode_mb`.
    fn hq_decode_mb(&mut self, gb: &mut GetBitContext, x: usize, y: usize) -> Result<(), i32> {
        for b in self.block.iter_mut().take(8) {
            *b = [0i16; 64];
        }
        let qgroup = gb.get_bits(4) as usize;
        let flag = gb.get_bits1() != 0;
        for i in 0..8 {
            Self::hq_decode_block(gb, &mut self.block[i], qgroup, usize::from(i >= 4), false)?;
        }
        self.put_blocks(0, x, y, flag, 0, 2);
        self.put_blocks(0, x + 8, y, flag, 1, 3);
        self.put_blocks(2, x >> 1, y, flag, 4, 5);
        self.put_blocks(1, x >> 1, y, flag, 6, 7);
        Ok(())
    }

    /// `hqa_decode_mb`.
    fn hqa_decode_mb(&mut self, gb: &mut GetBitContext, qgroup: usize, x: usize, y: usize) -> Result<(), i32> {
        if gb.bits_left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        for b in self.block.iter_mut() {
            *b = [0i16; 64];
        }
        for b in self.block.iter_mut() {
            b[0] = -128 * (1 << 6);
        }
        let mut cbp = get_cbp(gb);
        let mut flag = false;
        if cbp != 0 {
            flag = gb.get_bits1() != 0;
            if cbp & 0x3 != 0 {
                cbp |= 0x500;
            }
            if cbp & 0xC != 0 {
                cbp |= 0xA00;
            }
            for i in 0..12 {
                if cbp & (1 << i) == 0 {
                    continue;
                }
                Self::hq_decode_block(gb, &mut self.block[i], qgroup, usize::from(i >= 8), true)?;
            }
        }
        self.put_blocks(3, x, y, flag, 0, 2);
        self.put_blocks(3, x + 8, y, flag, 1, 3);
        self.put_blocks(0, x, y, flag, 4, 6);
        self.put_blocks(0, x + 8, y, flag, 5, 7);
        self.put_blocks(2, x >> 1, y, flag, 8, 9);
        self.put_blocks(1, x >> 1, y, flag, 10, 11);
        Ok(())
    }

    /// `hqa_decode_slice`.
    fn hqa_decode_slice(
        &mut self,
        gb: &mut GetBitContext,
        quant: usize,
        slice_no: usize,
        w: usize,
        h: usize,
    ) -> Result<(), i32> {
        let mut i = 0;
        while i < h {
            let off = (slice_no * 16 + i * 3) & 0x70;
            let mut j = off;
            while j < w {
                self.hqa_decode_mb(gb, quant, j, i)?;
                j += 128;
            }
            i += 16;
        }
        Ok(())
    }

    /// `hqa_decode_frame`.
    fn hqa_decode_frame(&mut self, gbc: &mut GetByte<'_>, data_size: usize) -> Result<(), i32> {
        const NUM_SLICES: usize = 8;
        if gbc.bytes_left() < 8 + 4 * (NUM_SLICES + 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        let src = &gbc.data[gbc.pos..];
        let width = gbc.get_be16() as usize;
        let height = gbc.get_be16() as usize;
        self.alloc_frame(AV_PIX_FMT_YUVA422P, width, height);
        let quant = gbc.get_byte() as usize;
        gbc.skip(3);
        if quant >= NUM_HQ_QUANTS {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut slice_off = [0u32; NUM_SLICES + 1];
        for s in slice_off.iter_mut() {
            *s = gbc.get_be32().wrapping_sub(4);
        }
        for slice in 0..NUM_SLICES {
            if slice_off[slice] < ((NUM_SLICES + 1) * 3) as u32
                || slice_off[slice] >= slice_off[slice + 1]
                || slice_off[slice + 1] as usize > data_size
            {
                break;
            }
            let start = slice_off[slice] as usize;
            let end = slice_off[slice + 1] as usize;
            let mut gb = GetBitContext::init_get_bits(src.get(start..end).unwrap_or(&[]));
            self.hqa_decode_slice(&mut gb, quant, slice, width, height)?;
        }
        Ok(())
    }

    /// `hq_decode_frame`.
    fn hq_decode_frame(
        &mut self,
        gbc: &mut GetByte<'_>,
        prof_num: usize,
        data_size: usize,
    ) -> Result<(), i32> {
        let profile: &HqProfile = if prof_num >= NUM_HQ_PROFILES {
            &HQ_PROFILE[0]
        } else {
            &HQ_PROFILE[prof_num]
        };
        if gbc.bytes_left() < 3 * (profile.num_slices as usize + 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.alloc_frame(AV_PIX_FMT_YUV422P, profile.width as usize, profile.height as usize);
        let src = &gbc.data[gbc.pos..];
        let mut slice_off = [0u32; 21];
        for s in slice_off.iter_mut().take(profile.num_slices as usize + 1) {
            *s = gbc.get_be24().wrapping_sub(4);
        }
        let mut next_off: i64 = 0;
        let mut perm_off = profile.tab_offset;
        for slice in 0..profile.num_slices as usize {
            let start_off = next_off;
            next_off = (profile.tab_h as i64) * (slice as i64 + 1) / profile.num_slices as i64;
            if slice_off[slice] < ((profile.num_slices as usize + 1) * 3) as u32
                || slice_off[slice] >= slice_off[slice + 1]
                || slice_off[slice + 1] as usize > data_size
            {
                break;
            }
            let start = slice_off[slice] as usize;
            let end = slice_off[slice + 1] as usize;
            let mut gb = GetBitContext::init_get_bits(src.get(start..end).unwrap_or(&[]));
            let count = (next_off - start_off) * i64::from(profile.tab_w);
            for _ in 0..count {
                let px = *crate::hq_hqa_tables::HQ_PERMS.get(perm_off).unwrap_or(&0) as usize;
                let py = *crate::hq_hqa_tables::HQ_PERMS.get(perm_off + 1).unwrap_or(&0) as usize;
                self.hq_decode_mb(&mut gb, px * 16, py * 16)?;
                perm_off += 2;
            }
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gbc = GetByte::new(data);
        let info_tag = gbc.peek_le32();
        if info_tag == u32::from_le_bytes(*b"INFO") {
            gbc.skip(4);
            let info_size = gbc.get_le32() as i32;
            if info_size < 0 || gbc.bytes_left() < info_size as usize {
                return Err(AVERROR_INVALIDDATA);
            }
            // ff_canopus_parse_info_tag: aspect ratio + field order only,
            // no pixel data.
            let info_start = gbc.pos;
            parse_info_tag(&data[info_start..info_start + info_size as usize]);
            gbc.skip(info_size as usize);
        }
        let data_size = gbc.bytes_left();
        if data_size < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let tag = gbc.get_le32();
        if (tag & 0x00FF_FFFF) == (u32::from_le_bytes(*b"UVC ") & 0x00FF_FFFF) {
            self.hq_decode_frame(&mut gbc, (tag >> 24) as usize, data_size)?;
        } else if tag == u32::from_le_bytes(*b"HQA1") {
            self.hqa_decode_frame(&mut gbc, data_size)?;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = AVFrame::new();
        frame.width = self.width as i32;
        frame.height = self.height as i32;
        frame.format = self.pix_fmt;
        for i in 0..4 {
            frame.linesize[i] = self.strides[i] as i32;
        }
        for i in 0..4 {
            if !self.planes[i].is_empty() {
                frame.buf[i] = Some(AVBuffer::from_bytes(&self.planes[i]));
            }
        }
        Ok(frame)
    }
}

/// `ff_canopus_parse_info_tag` (only the metadata side effects; pixels are
/// untouched). Kept for the INFO size validation contract.
fn parse_info_tag(src: &[u8]) {
    let mut gbc = GetByte::new(src);
    gbc.skip(8);
    let _par_x = gbc.get_le32();
    let _par_y = gbc.get_le32();
    if src.len() == 0x18 {
        return;
    }
    gbc.skip(16);
    gbc.skip(8);
    let _field_order = gbc.get_le32();
}

/// Align a plane width like `av_frame_get_buffer` (32-byte alignment).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

impl Decoder for HqHqaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width.max(0) as usize;
        self.height = par.height.max(0) as usize;
        let _ = tables();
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
                let frame = self.decode(pkt.data())?;
                self.queue.push_back(frame);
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HQ_HQA
    }

    fn name(&self) -> &'static str {
        "hq_hqa"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ac_table_covers_all_16bit_patterns() {
        let t = tables();
        let mut missing = Vec::new();
        for v in 0u32..=0xFFFF {
            let bytes = (v as u16).to_be_bytes();
            let mut gb = GetBitContext::init_get_bits(&bytes);
            if get_vlc2(&t.ac, &mut gb, 2) == -1 {
                missing.push(v as u16);
            }
        }
        assert!(missing.is_empty(), "incomplete AC VLC: {missing:04x?}");
    }
}
