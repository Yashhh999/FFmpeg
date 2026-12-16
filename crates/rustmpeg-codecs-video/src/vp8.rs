//! VP8 decoder.
//!
//! Port of FFmpeg release/9.1:
//!   libavcodec/vp8.c          (frame header, segmentation, quantisation,
//!                              macroblock modes, motion vectors, coefficients,
//!                              intra/inter prediction, loop filter, reference
//!                              frame management)
//!   libavcodec/vp8dsp.c      (IDCT, WHT, loop filters, 6-tap/bilinear MC)
//!   libavcodec/vp8data.c/.h  (static tables, see `vp8_tables.rs`)
//!   libavcodec/vpx_rac.c/.h + vp89_rac.h (boolean arithmetic decoder)
//!   libavcodec/h264pred.c / h264pred_template.c (the H.264-style intra
//!                              predictors VP8 reuses, plus the VP8-specific
//!                              variants)
//!   libavcodec/videodsp_template.c (emulated_edge_mc)
//!
//! Supported: 8-bit YUV420P, VP8 key frames and inter frames, all four
//! coefficient partitions, segmentation (map + feature data), loop filter
//! (normal/simple with filter level deltas), intra 4x4/16x16 modes, inter
//! 16x16 / 16x8 / 8x16 / 8x8 / 4x4 split-MV modes, golden/altref reference
//! frames with refresh flags, DCT/WHT coefficient decoding with dequant,
//! bilinear and 6-tap subpel motion compensation, chroma MC and edge
//! emulation.  Single-threaded: the output is bit-identical to FFmpeg's C
//! reference (threading only reorders work).
//!
//! Documented limits: WebM alpha side data (not representable on the raw
//! packet path) is ignored; profile 1-3 use the bilinear MC / chroma-MV
//! rounding paths exactly as FFmpeg does.  There is no VP7 support (a
//! separate FFmpeg decoder) and no hardware acceleration hooks.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP8;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::rc::Rc;

#[path = "vp8_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (vp8.h)
// ============================================================================

const FRAME_NONE: i32 = -1;
const FRAME_CURRENT: usize = 0;
const FRAME_PREVIOUS: usize = 1;
const FRAME_GOLDEN: usize = 2;
const FRAME_ALTREF: usize = 3;

/// Sentinel for 4x4 intra prediction in `mb->mode`.
#[allow(non_upper_case_globals)]
const MODE_I4x4: u8 = 4;

const MVMODE_ZERO: u8 = MODE_I4x4 + 1;
const MVMODE_MV: u8 = MODE_I4x4 + 2;
const MVMODE_SPLIT: u8 = MODE_I4x4 + 3;

const SPLITMVMODE_16X8: u8 = 0;
const SPLITMVMODE_8X16: u8 = 1;
const SPLITMVMODE_8X8: u8 = 2;
const SPLITMVMODE_4X4: u8 = 3;
const SPLITMVMODE_NONE: u8 = 4;

/// H.264/VP8 prediction mode numbers (h264pred.h).
const VERT_PRED: u8 = 0;
const HOR_PRED: u8 = 1;
const DC_PRED: u8 = 2;
const DIAG_DOWN_LEFT_PRED: u8 = 3;
const DIAG_DOWN_RIGHT_PRED: u8 = 4;
const VERT_RIGHT_PRED: u8 = 5;
const HOR_DOWN_PRED: u8 = 6;
const VERT_LEFT_PRED: u8 = 7;
const HOR_UP_PRED: u8 = 8;
const TM_VP8_PRED: u8 = 9;
const VERT_VP8_PRED: u8 = 10;
const DC_127_PRED: u8 = 12;
const DC_129_PRED: u8 = 13;
const HOR_VP8_PRED: u8 = 14;

const DC_PRED8X8: u8 = 0;
const HOR_PRED8X8: u8 = 1;
const VERT_PRED8X8: u8 = 2;
const PLANE_PRED8X8: u8 = 3;
const LEFT_DC_PRED8X8: u8 = 4;
const TOP_DC_PRED8X8: u8 = 5;
const DC_128_PRED8X8: u8 = 6;
const DC_127_PRED8X8: u8 = 7;
const DC_129_PRED8X8: u8 = 8;

/// `MARGIN` in vp8.c is 16<<2 = 64 for MV bounds; the pixel margin below is
/// this port's own guard space around each plane so that the border-swap and
/// loop-filter reads that upstream performs just outside the visible picture
/// stay in bounds (upstream relies on allocator padding there).
const MV_MARGIN: i32 = 16 << 2;
const PIXEL_MARGIN: usize = 32;

const EDGE_EMU_LINESIZE: usize = 32;

// ============================================================================
// Boolean arithmetic decoder (vpx_rac.c / vpx_rac.h / vp89_rac.h)
// ============================================================================

/// VP8/VP9 range decoder.  `bits` is stored negated exactly like upstream.
///
/// `buffer`/`end` are absolute offsets into `data` (the whole packet):
/// upstream's `end` only gates refills, a 16-bit refill may still read the
/// byte at `end` (which belongs to the next partition, or is packet padding).
struct VpxRangeCoder<'a> {
    high: i32,
    bits: i32,
    buffer: usize,
    end: usize,
    code_word: u32,
    end_reached: i32,
    data: &'a [u8],
}

impl<'a> VpxRangeCoder<'a> {
    /// `ff_vpx_init_range_decoder` on `data[start..start + len]`.
    fn new(data: &'a [u8], start: usize, len: usize) -> Result<Self, i32> {
        if len < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        // bytestream_get_be24: missing bytes are zero (upstream relies on
        // AV_INPUT_BUFFER_PADDING_SIZE zero padding).
        let mut word = 0u32;
        for i in 0..3 {
            word = (word << 8) | u32::from(data.get(start + i).copied().unwrap_or(0));
        }
        Ok(Self {
            high: 255,
            bits: -16,
            buffer: start + 3,
            end: start + len,
            code_word: word,
            end_reached: 0,
            data,
        })
    }

    /// `vpx_rac_is_end`.
    fn is_end(&mut self) -> bool {
        if self.end <= self.buffer && self.bits >= 0 {
            self.end_reached += 1;
        }
        self.end_reached > 10
    }

    /// `vpx_rac_renorm`.
    fn renorm(&mut self) -> u32 {
        let shift = i32::from(FF_VPX_NORM_SHIFT[self.high as usize]);
        let mut bits = self.bits;
        let mut code_word = self.code_word;

        self.high <<= shift;
        code_word <<= shift;
        bits += shift;
        if bits >= 0 && self.buffer < self.end {
            // bytestream_get_be16 (+ AV_INPUT_BUFFER_PADDING zero padding):
            // the second byte may sit at `end` (next partition) but is still
            // part of the packet buffer upstream.
            let hi = u32::from(self.data[self.buffer]);
            let lo = u32::from(self.data.get(self.buffer + 1).copied().unwrap_or(0));
            let word = (hi << 8) | lo;
            code_word |= word.wrapping_shl(bits as u32);
            bits -= 16;
            self.buffer += 2;
        }
        self.bits = bits;
        self.code_word = code_word;
        code_word
    }

    /// `vpx_rac_get_prob`.
    fn get_prob(&mut self, prob: u8) -> i32 {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) * i32::from(prob)) >> 8);
        let low_shift = (low as u32) << 16;
        let bit = i32::from(code_word >= low_shift);
        if bit != 0 {
            self.high -= low;
            self.code_word = code_word - low_shift;
        } else {
            self.high = low;
            self.code_word = code_word;
        }
        bit
    }

    /// `vpx_rac_get_prob_branchy`.
    fn get_prob_branchy(&mut self, prob: u8) -> i32 {
        let code_word = self.renorm();
        let low = 1 + (((self.high - 1) * i32::from(prob)) >> 8);
        let low_shift = (low as u32) << 16;
        if code_word >= low_shift {
            self.high -= low;
            self.code_word = code_word - low_shift;
            return 1;
        }
        self.high = low;
        self.code_word = code_word;
        0
    }

    /// `vpx_rac_get` (equiprobable) is not used by the VP8 syntax.
    #[allow(dead_code)]
    fn get(&mut self) -> i32 {
        let code_word = self.renorm();
        let low = (self.high + 1) >> 1;
        let low_shift = (low as u32) << 16;
        let bit = code_word >= low_shift;
        if bit {
            self.high -= low;
            self.code_word = code_word - low_shift;
        } else {
            self.high = low;
            self.code_word = code_word;
        }
        i32::from(bit)
    }

    /// `vp89_rac_get`.
    fn get_bool(&mut self) -> i32 {
        self.get_prob(128)
    }

    /// `vp89_rac_get_uint`.
    fn get_uint(&mut self, bits: u32) -> i32 {
        let mut value = 0i32;
        for _ in 0..bits {
            value = (value << 1) | self.get_bool();
        }
        value
    }

    /// `vp8_rac_get_sint`.
    fn get_sint(&mut self, bits: u32) -> i32 {
        if self.get_bool() == 0 {
            return 0;
        }
        let v = self.get_uint(bits);
        if self.get_bool() != 0 {
            -v
        } else {
            v
        }
    }

    /// `vp8_rac_get_nn`.
    fn get_nn(&mut self) -> i32 {
        let v = self.get_uint(7) << 1;
        v + i32::from(v == 0)
    }

    /// `vp89_rac_get_tree`.
    fn get_tree(&mut self, tree: &[[i8; 2]], probs: &[u8]) -> i32 {
        let mut i = 0i32;
        loop {
            i = i32::from(tree[i as usize][self.get_prob(probs[i as usize]) as usize]);
            if i <= 0 {
                return -i;
            }
        }
    }
}

// ============================================================================
// Motion vectors / macroblocks
// ============================================================================

/// `VP8mv` - packed `{ int16_t x, y }`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Mv {
    x: i16,
    y: i16,
}

impl Mv {
    /// `AV_RN32A` on a little-endian machine.
    fn to_u32(self) -> u32 {
        u32::from(self.x as u16) | (u32::from(self.y as u16) << 16)
    }

    fn from_u32(v: u32) -> Self {
        Self {
            x: v as u16 as i16,
            y: (v >> 16) as u16 as i16,
        }
    }

    /// SWAR negation of both components (vp8.c `MV_EDGE_CHECK`).
    fn swar_negate(self) -> Self {
        let mv = !self.to_u32();
        let mv = ((mv & 0x7fff_7fff).wrapping_add(0x0001_0001)) ^ (mv & 0x8000_8000);
        Self::from_u32(mv)
    }
}

/// `VP8Macroblock`.
#[derive(Clone, Copy)]
struct Macroblock {
    skip: u8,
    mode: u8,
    ref_frame: u8,
    partitioning: u8,
    chroma_pred_mode: u8,
    segment: u8,
    intra4x4_pred_mode_mb: [u8; 16],
    intra4x4_pred_mode_top: [u8; 4],
    mv: Mv,
    bmv: [Mv; 16],
}

impl Default for Macroblock {
    fn default() -> Self {
        Self {
            skip: 0,
            mode: 0,
            ref_frame: 0,
            partitioning: 0,
            chroma_pred_mode: 0,
            segment: 0,
            intra4x4_pred_mode_mb: [0; 16],
            intra4x4_pred_mode_top: [0; 4],
            mv: Mv::default(),
            bmv: [Mv::default(); 16],
        }
    }
}

/// `VP8mvbounds`.
#[derive(Clone, Copy, Default)]
struct MvBounds {
    min: (i32, i32),
    max: (i32, i32),
}

/// `VP8FilterStrength`.
#[derive(Clone, Copy, Default)]
struct FilterStrength {
    filter_level: u8,
    inner_limit: u8,
    inner_filter: u8,
}

// ============================================================================
// Planes / frames
// ============================================================================

/// A single image plane with a guard margin on every side.  The origin of the
/// picture is at `(PIXEL_MARGIN, PIXEL_MARGIN)`.
struct Plane {
    data: Vec<u8>,
    stride: usize,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        let stride = width + 2 * PIXEL_MARGIN;
        Self {
            data: vec![0; stride * (height + 2 * PIXEL_MARGIN)],
            stride,
        }
    }

    #[inline]
    fn idx(&self, x: isize, y: isize) -> usize {
        let px = x + PIXEL_MARGIN as isize;
        let py = y + PIXEL_MARGIN as isize;
        debug_assert!(px >= 0 && py >= 0);
        py as usize * self.stride + px as usize
    }

    #[inline]
    fn get(&self, x: isize, y: isize) -> u8 {
        self.data[self.idx(x, y)]
    }
}

/// One decoded picture plus its per-macroblock segment map (`VP8Frame`).
struct FrameBuf {
    y: Plane,
    u: Plane,
    v: Plane,
    seg_map: Vec<u8>,
}

// ============================================================================
// Persistent coding state
// ============================================================================

/// Updatable token/mode probabilities (`s->prob[2]`).
#[derive(Clone)]
struct ProbTables {
    segmentid: [u8; 3],
    mbskip: u8,
    intra: u8,
    last: u8,
    golden: u8,
    pred16x16: [u8; 4],
    pred8x8c: [u8; 3],
    token: [[[[u8; 11]; 3]; 16]; 4],
    mvc: [[u8; 19]; 2],
}

impl Default for ProbTables {
    fn default() -> Self {
        Self {
            segmentid: [0; 3],
            mbskip: 0,
            intra: 0,
            last: 0,
            golden: 0,
            pred16x16: [0; 4],
            pred8x8c: [0; 3],
            token: [[[[0; 11]; 3]; 16]; 4],
            mvc: [[0; 19]; 2],
        }
    }
}

impl ProbTables {
    /// `vp78_reset_probability_tables`.
    fn reset_token(&mut self) {
        for i in 0..4 {
            for j in 0..16 {
                self.token[i][j] = VP8_TOKEN_DEFAULT_PROBS[i][usize::from(VP8_COEFF_BAND[j])];
            }
        }
    }
}

/// `s->segmentation`.
#[derive(Clone, Copy, Default)]
struct Segmentation {
    enabled: u8,
    absolute_vals: u8,
    update_map: u8,
    update_feature_data: u8,
    base_quant: [i8; 4],
    filter_level: [i8; 4],
}

/// `s->lf_delta`.
#[derive(Clone, Copy, Default)]
struct LfDelta {
    enabled: u8,
    update: u8,
    mode: [i8; 8],
    ref_delta: [i8; 4],
}

/// `s->filter`.
#[derive(Clone, Copy, Default)]
struct FilterHeader {
    simple: u8,
    level: u8,
    sharpness: u8,
}

/// `s->qmat[i]`.
#[derive(Clone, Copy, Default)]
struct QMat {
    luma_qmul: [i16; 2],
    luma_dc_qmul: [i16; 2],
    chroma_qmul: [i16; 2],
}

/// Raw quantiser indices (`s->quant`).
#[derive(Clone, Copy, Default)]
struct QuantRaw {
    yac_qi: i32,
    ydc_delta: i32,
    y2dc_delta: i32,
    y2ac_delta: i32,
    uvdc_delta: i32,
    uvac_delta: i32,
}

/// Which MC filter table a frame uses (profile 0: 6-tap, 1-3: bilinear).
#[derive(Clone, Copy, PartialEq, Eq)]
enum McTable {
    Epel,
    Bilinear,
}

// ============================================================================
// Small math helpers
// ============================================================================

/// `av_clip_uint8`.
#[inline]
fn clip_u8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// `av_clip_uintp2(a, p)` for p in 1..=31 (upstream 9.1 saturates negatives).
#[inline]
fn clip_uintp2(a: i32, p: u32) -> i32 {
    if a < 0 {
        0
    } else if a & !((1i32 << p) - 1) != 0 {
        (1i32 << p) - 1
    } else {
        a
    }
}

/// `clip_int8`: `cm[(n) + 0x80] - 0x80`.
#[inline]
fn clip_int8(n: i32) -> i32 {
    n.clamp(-128, 127)
}

/// `av_clip`.
#[inline]
fn clip_i32(a: i32, min: i32, max: i32) -> i32 {
    a.clamp(min, max)
}

// ============================================================================
// IDCT / WHT (vp8dsp.c)
// ============================================================================

/// Coefficient storage: luma block (y, x) at `y*4+x`, chroma at
/// `16 + ch*4 + b` (mirrors `td->block[6][4][16]`).
type BlockSet = [[i16; 16]; 24];

#[inline]
fn mul_20091(a: i32) -> i32 {
    ((a * 20091) >> 16) + a
}

#[inline]
fn mul_35468(a: i32) -> i32 {
    (a * 35468) >> 16
}

/// `vp8_luma_dc_wht`.
fn luma_dc_wht(block: &mut BlockSet, dc: &mut [i16; 16]) {
    for i in 0..4 {
        let d0 = i32::from(dc[i]);
        let d1 = i32::from(dc[4 + i]);
        let d2 = i32::from(dc[8 + i]);
        let d3 = i32::from(dc[12 + i]);
        let t0 = d0 + d3;
        let t1 = d1 + d2;
        let t2 = d1 - d2;
        let t3 = d0 - d3;
        dc[i] = (t0 + t1) as i16;
        dc[4 + i] = (t3 + t2) as i16;
        dc[8 + i] = (t0 - t1) as i16;
        dc[12 + i] = (t3 - t2) as i16;
    }
    for i in 0..4 {
        let t0 = i32::from(dc[i * 4]) + i32::from(dc[i * 4 + 3]) + 3;
        let t1 = i32::from(dc[i * 4 + 1]) + i32::from(dc[i * 4 + 2]);
        let t2 = i32::from(dc[i * 4 + 1]) - i32::from(dc[i * 4 + 2]);
        let t3 = i32::from(dc[i * 4]) - i32::from(dc[i * 4 + 3]) + 3;
        for k in 0..4 {
            dc[i * 4 + k] = 0;
        }
        block[i * 4][0] = ((t0 + t1) >> 3) as i16;
        block[i * 4 + 1][0] = ((t3 + t2) >> 3) as i16;
        block[i * 4 + 2][0] = ((t0 - t1) >> 3) as i16;
        block[i * 4 + 3][0] = ((t3 - t2) >> 3) as i16;
    }
}

/// `vp8_luma_dc_wht_dc`.
fn luma_dc_wht_dc(block: &mut BlockSet, dc: &mut [i16; 16]) {
    let val = (i32::from(dc[0]) + 3) >> 3;
    dc[0] = 0;
    for i in 0..4 {
        for j in 0..4 {
            block[i * 4 + j][0] = val as i16;
        }
    }
}

/// `vp8_idct_add`.
fn idct_add(dst: &mut [u8], off: usize, stride: usize, block: &mut [i16; 16]) {
    let mut tmp = [0i16; 16];
    for i in 0..4 {
        let b0 = i32::from(block[i]);
        let b1 = i32::from(block[4 + i]);
        let b2 = i32::from(block[8 + i]);
        let b3 = i32::from(block[12 + i]);
        let t0 = b0 + b2;
        let t1 = b0 - b2;
        let t2 = mul_35468(b1) - mul_20091(b3);
        let t3 = mul_20091(b1) + mul_35468(b3);
        block[i] = 0;
        block[4 + i] = 0;
        block[8 + i] = 0;
        block[12 + i] = 0;
        tmp[i * 4] = (t0 + t3) as i16;
        tmp[i * 4 + 1] = (t1 + t2) as i16;
        tmp[i * 4 + 2] = (t1 - t2) as i16;
        tmp[i * 4 + 3] = (t0 - t3) as i16;
    }
    for i in 0..4 {
        let t0 = i32::from(tmp[i]) + i32::from(tmp[8 + i]);
        let t1 = i32::from(tmp[i]) - i32::from(tmp[8 + i]);
        let t2 = mul_35468(i32::from(tmp[4 + i])) - mul_20091(i32::from(tmp[12 + i]));
        let t3 = mul_20091(i32::from(tmp[4 + i])) + mul_35468(i32::from(tmp[12 + i]));
        let o = off + i * stride;
        dst[o] = clip_u8(i32::from(dst[o]) + ((t0 + t3 + 4) >> 3));
        dst[o + 1] = clip_u8(i32::from(dst[o + 1]) + ((t1 + t2 + 4) >> 3));
        dst[o + 2] = clip_u8(i32::from(dst[o + 2]) + ((t1 - t2 + 4) >> 3));
        dst[o + 3] = clip_u8(i32::from(dst[o + 3]) + ((t0 - t3 + 4) >> 3));
    }
}

/// `vp8_idct_dc_add`.
fn idct_dc_add(dst: &mut [u8], off: usize, stride: usize, block: &mut [i16; 16]) {
    let dc = (i32::from(block[0]) + 4) >> 3;
    block[0] = 0;
    for i in 0..4 {
        let o = off + i * stride;
        for k in 0..4 {
            dst[o + k] = clip_u8(i32::from(dst[o + k]) + dc);
        }
    }
}

/// `vp8_idct_dc_add4y`.
fn idct_dc_add4y(dst: &mut [u8], off: usize, stride: usize, blocks: &mut [[i16; 16]; 4]) {
    for (i, b) in blocks.iter_mut().enumerate() {
        idct_dc_add(dst, off + i * 4, stride, b);
    }
}

/// `vp8_idct_dc_add4uv`.
fn idct_dc_add4uv(dst: &mut [u8], off: usize, stride: usize, blocks: &mut [[i16; 16]; 4]) {
    idct_dc_add(dst, off, stride, &mut blocks[0]);
    idct_dc_add(dst, off + 4, stride, &mut blocks[1]);
    idct_dc_add(dst, off + 4 * stride, stride, &mut blocks[2]);
    idct_dc_add(dst, off + 4 * stride + 4, stride, &mut blocks[3]);
}

// ============================================================================
// Loop filter (vp8dsp.c LOOP_FILTER macros, VP8 variants)
// ============================================================================

#[inline]
fn lp(dst: &[u8], off: usize, k: isize, stride: usize) -> i32 {
    i32::from(dst[(off as isize + k * stride as isize) as usize])
}

/// `vp8_simple_limit`.
fn simple_limit(dst: &[u8], off: usize, stride: usize, flim: i32) -> bool {
    let p0 = lp(dst, off, -1, stride);
    let q0 = lp(dst, off, 0, stride);
    let p1 = lp(dst, off, -2, stride);
    let q1 = lp(dst, off, 1, stride);
    2 * (p0 - q0).abs() + ((p1 - q1).abs() >> 1) <= flim
}

/// `vp8_normal_limit`.
fn normal_limit(dst: &[u8], off: usize, stride: usize, e: i32, i: i32) -> bool {
    let p3 = lp(dst, off, -4, stride);
    let p2 = lp(dst, off, -3, stride);
    let p1 = lp(dst, off, -2, stride);
    let p0 = lp(dst, off, -1, stride);
    let q0 = lp(dst, off, 0, stride);
    let q1 = lp(dst, off, 1, stride);
    let q2 = lp(dst, off, 2, stride);
    let q3 = lp(dst, off, 3, stride);
    simple_limit(dst, off, stride, e)
        && (p3 - p2).abs() <= i
        && (p2 - p1).abs() <= i
        && (p1 - p0).abs() <= i
        && (q3 - q2).abs() <= i
        && (q2 - q1).abs() <= i
        && (q1 - q0).abs() <= i
}

/// `hev`.
fn hev(dst: &[u8], off: usize, stride: usize, thresh: i32) -> bool {
    let p1 = lp(dst, off, -2, stride);
    let p0 = lp(dst, off, -1, stride);
    let q0 = lp(dst, off, 0, stride);
    let q1 = lp(dst, off, 1, stride);
    (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh
}

/// `vp8_filter_common`.
fn filter_common(dst: &mut [u8], off: usize, stride: usize, is4tap: bool) {
    let p1 = lp(dst, off, -2, stride);
    let p0 = lp(dst, off, -1, stride);
    let q0 = lp(dst, off, 0, stride);
    let q1 = lp(dst, off, 1, stride);

    let mut a = 3 * (q0 - p0);
    if is4tap {
        a += clip_int8(p1 - q1);
    }
    a = clip_int8(a);

    let f1 = (a + 4).min(127) >> 3;
    let f2 = (a + 3).min(127) >> 3;

    let i = (off as isize - stride as isize) as usize;
    dst[i] = clip_u8(p0 + f2);
    dst[off] = clip_u8(q0 - f1);

    if !is4tap {
        let a = (f1 + 1) >> 1;
        let i2 = (off as isize - 2 * stride as isize) as usize;
        dst[i2] = clip_u8(p1 + a);
        dst[off + stride] = clip_u8(q1 - a);
    }
}

/// `filter_mbedge`.
fn filter_mbedge(dst: &mut [u8], off: usize, stride: usize) {
    let p2 = lp(dst, off, -3, stride);
    let p1 = lp(dst, off, -2, stride);
    let p0 = lp(dst, off, -1, stride);
    let q0 = lp(dst, off, 0, stride);
    let q1 = lp(dst, off, 1, stride);
    let q2 = lp(dst, off, 2, stride);

    let w = clip_int8(p1 - q1);
    let w = clip_int8(w + 3 * (q0 - p0));

    let a0 = (27 * w + 63) >> 7;
    let a1 = (18 * w + 63) >> 7;
    let a2 = (9 * w + 63) >> 7;

    dst[(off as isize - 3 * stride as isize) as usize] = clip_u8(p2 + a2);
    dst[(off as isize - 2 * stride as isize) as usize] = clip_u8(p1 + a1);
    dst[(off as isize - stride as isize) as usize] = clip_u8(p0 + a0);
    dst[off] = clip_u8(q0 - a0);
    dst[off + stride] = clip_u8(q1 - a1);
    dst[off + 2 * stride] = clip_u8(q2 - a2);
}

fn loop_filter(
    dst: &mut [u8],
    off: usize,
    stridea: usize,
    strideb: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    size: usize,
) {
    for i in 0..size {
        let p = off + i * stridea;
        if normal_limit(dst, p, strideb, flim_e, flim_i) {
            if hev(dst, p, strideb, hev_thresh) {
                filter_common(dst, p, strideb, true);
            } else {
                filter_mbedge(dst, p, strideb);
            }
        }
    }
}

fn loop_filter_inner(
    dst: &mut [u8],
    off: usize,
    stridea: usize,
    strideb: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    size: usize,
) {
    for i in 0..size {
        let p = off + i * stridea;
        if normal_limit(dst, p, strideb, flim_e, flim_i) {
            let hv = hev(dst, p, strideb, hev_thresh);
            filter_common(dst, p, strideb, hv);
        }
    }
}

fn loop_filter_simple(dst: &mut [u8], off: usize, stridea: usize, strideb: usize, flim: i32, size: usize) {
    for i in 0..size {
        let p = off + i * stridea;
        if simple_limit(dst, p, strideb, flim) {
            filter_common(dst, p, strideb, true);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn loop_filter8uv(
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    off: usize,
    stridea: usize,
    strideb: usize,
    f_e: i32,
    f_i: i32,
    hev_thresh: i32,
) {
    loop_filter(dst_u, off, stridea, strideb, f_e, f_i, hev_thresh, 8);
    loop_filter(dst_v, off, stridea, strideb, f_e, f_i, hev_thresh, 8);
}

#[allow(clippy::too_many_arguments)]
fn loop_filter8uv_inner(
    dst_u: &mut [u8],
    dst_v: &mut [u8],
    off: usize,
    stridea: usize,
    strideb: usize,
    f_e: i32,
    f_i: i32,
    hev_thresh: i32,
) {
    loop_filter_inner(dst_u, off, stridea, strideb, f_e, f_i, hev_thresh, 8);
    loop_filter_inner(dst_v, off, stridea, strideb, f_e, f_i, hev_thresh, 8);
}

// ============================================================================
// Motion compensation (vp8dsp.c)
// ============================================================================

fn put_pixels(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
) {
    for y in 0..h {
        let d = doff + y * dstride;
        let s = soff + y * sstride;
        dst[d..d + size].copy_from_slice(&src[s..s + size]);
    }
}

#[allow(clippy::too_many_arguments)]
fn epel_h(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    mx: i32,
    taps: usize,
) {
    let f = SUBPEL_FILTERS[(mx - 1) as usize];
    for y in 0..h {
        for x in 0..size {
            let s = soff + y * sstride + x;
            let s0 = i32::from(src[s]);
            let s1 = i32::from(src[s - 1]);
            let sm1 = i32::from(src[s + 1]);
            let sm2 = i32::from(src[s + 2]);
            let val = if taps == 4 {
                f[2] * s0 - f[1] * s1 + f[3] * sm1 - f[4] * sm2
            } else {
                f[2] * s0 - f[1] * s1 + f[0] * i32::from(src[s - 2]) + f[3] * sm1
                    - f[4] * sm2
                    + f[5] * i32::from(src[s + 3])
            };
            dst[doff + y * dstride + x] = clip_u8((val + 64) >> 7);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn epel_v(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    my: i32,
    taps: usize,
) {
    let f = SUBPEL_FILTERS[(my - 1) as usize];
    for y in 0..h {
        for x in 0..size {
            let s = soff + y * sstride + x;
            let s0 = i32::from(src[s]);
            let s1 = i32::from(src[s - sstride]);
            let sm1 = i32::from(src[s + sstride]);
            let sm2 = i32::from(src[s + 2 * sstride]);
            let val = if taps == 4 {
                f[2] * s0 - f[1] * s1 + f[3] * sm1 - f[4] * sm2
            } else {
                f[2] * s0 - f[1] * s1 + f[0] * i32::from(src[s - 2 * sstride]) + f[3] * sm1
                    - f[4] * sm2
                    + f[5] * i32::from(src[s + 3 * sstride])
            };
            dst[doff + y * dstride + x] = clip_u8((val + 64) >> 7);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn epel_hv(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    mx: i32,
    my: i32,
    htaps: usize,
    vtaps: usize,
) {
    let fh = SUBPEL_FILTERS[(mx - 1) as usize];
    let fv = SUBPEL_FILTERS[(my - 1) as usize];
    let voff = if vtaps == 4 { 1usize } else { 2usize };
    let rows = h + vtaps - 1;
    let mut tmp = [0u8; (2 * 16 + 6 - 1) * 16];

    for y in 0..rows {
        for x in 0..size {
            let s = (soff as isize + (y as isize - voff as isize) * sstride as isize + x as isize) as usize;
            let s0 = i32::from(src[s]);
            let s1 = i32::from(src[s - 1]);
            let sm1 = i32::from(src[s + 1]);
            let sm2 = i32::from(src[s + 2]);
            let val = if htaps == 4 {
                fh[2] * s0 - fh[1] * s1 + fh[3] * sm1 - fh[4] * sm2
            } else {
                fh[2] * s0 - fh[1] * s1 + fh[0] * i32::from(src[s - 2]) + fh[3] * sm1
                    - fh[4] * sm2
                    + fh[5] * i32::from(src[s + 3])
            };
            tmp[y * size + x] = clip_u8((val + 64) >> 7);
        }
    }

    for y in 0..h {
        for x in 0..size {
            let t = |k: isize| i32::from(tmp[((y + voff) as isize + k) as usize * size + x]);
            let val = if vtaps == 4 {
                fv[2] * t(0) - fv[1] * t(-1) + fv[3] * t(1) - fv[4] * t(2)
            } else {
                fv[2] * t(0) - fv[1] * t(-1) + fv[0] * t(-2) + fv[3] * t(1) - fv[4] * t(2)
                    + fv[5] * t(3)
            };
            dst[doff + y * dstride + x] = clip_u8((val + 64) >> 7);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bilinear_h(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    mx: i32,
) {
    let a = 8 - mx;
    let b = mx;
    for y in 0..h {
        for x in 0..size {
            let s = soff + y * sstride + x;
            dst[doff + y * dstride + x] =
                ((a * i32::from(src[s]) + b * i32::from(src[s + 1]) + 4) >> 3) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bilinear_v(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    my: i32,
) {
    let c = 8 - my;
    let d = my;
    for y in 0..h {
        for x in 0..size {
            let s = soff + y * sstride + x;
            dst[doff + y * dstride + x] =
                ((c * i32::from(src[s]) + d * i32::from(src[s + sstride]) + 4) >> 3) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bilinear_hv(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    size: usize,
    mx: i32,
    my: i32,
) {
    let a = 8 - mx;
    let b = mx;
    let c = 8 - my;
    let d = my;
    let mut tmp = [0u8; (2 * 16 + 1) * 16];
    for y in 0..h + 1 {
        for x in 0..size {
            let s = soff + y * sstride + x;
            tmp[y * size + x] =
                ((a * i32::from(src[s]) + b * i32::from(src[s + 1]) + 4) >> 3) as u8;
        }
    }
    for y in 0..h {
        for x in 0..size {
            dst[doff + y * dstride + x] = ((c * i32::from(tmp[y * size + x])
                + d * i32::from(tmp[(y + 1) * size + x])
                + 4)
                >> 3) as u8;
        }
    }
}

/// Dispatch to the epel/bilinear MC function selected by the C function
/// pointer tables (`put_pixels_tab[size][my_idx][mx_idx]`).
#[allow(clippy::too_many_arguments)]
fn mc_dispatch(
    dst: &mut [u8],
    doff: usize,
    dstride: usize,
    src: &[u8],
    soff: usize,
    sstride: usize,
    h: usize,
    mx: i32,
    my: i32,
    table: McTable,
    size_idx: usize,
) {
    let size = [16usize, 8, 4][size_idx];
    let mx_idx = SUBPEL_IDX[0][mx as usize] as usize;
    let my_idx = SUBPEL_IDX[0][my as usize] as usize;
    match table {
        McTable::Epel => {
            let htaps = if mx == 0 {
                0
            } else if mx % 2 == 1 {
                4
            } else {
                6
            };
            let vtaps = if my == 0 {
                0
            } else if my % 2 == 1 {
                4
            } else {
                6
            };
            match (htaps, vtaps) {
                (0, 0) => put_pixels(dst, doff, dstride, src, soff, sstride, h, size),
                (_, 0) => epel_h(dst, doff, dstride, src, soff, sstride, h, size, mx, htaps),
                (0, _) => epel_v(dst, doff, dstride, src, soff, sstride, h, size, my, vtaps),
                _ => epel_hv(
                    dst, doff, dstride, src, soff, sstride, h, size, mx, my, htaps, vtaps,
                ),
            }
        }
        McTable::Bilinear => match (my_idx, mx_idx) {
            (0, 0) => put_pixels(dst, doff, dstride, src, soff, sstride, h, size),
            (0, _) => bilinear_h(dst, doff, dstride, src, soff, sstride, h, size, mx),
            (_, 0) => bilinear_v(dst, doff, dstride, src, soff, sstride, h, size, my),
            _ => bilinear_hv(dst, doff, dstride, src, soff, sstride, h, size, mx, my),
        },
    }
}

/// `emulated_edge_mc`: fills `dst` with `block_w x block_h` pixels read from
/// `src` at `(src_x, src_y)`, replicating the frame edges (`w x h` frame).
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    dst: &mut [u8],
    buf_stride: usize,
    src: &[u8],
    src_stride: usize,
    src_origin: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    for by in 0..block_h {
        let sy = (src_y + by as i32).clamp(0, h as i32 - 1) as usize;
        for bx in 0..block_w {
            let sx = (src_x + bx as i32).clamp(0, w as i32 - 1) as usize;
            dst[by * buf_stride + bx] = src[src_origin + sy * src_stride + sx];
        }
    }
}

// ============================================================================
// Intra prediction (h264pred.c / h264pred_template.c, VP8 selection)
// ============================================================================

fn check_dc_pred8x8_mode(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    if mb_x == 0 {
        if mb_y > 0 {
            TOP_DC_PRED8X8
        } else {
            DC_128_PRED8X8
        }
    } else if mb_y > 0 {
        mode
    } else {
        LEFT_DC_PRED8X8
    }
}

fn check_tm_pred8x8_mode(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    if mb_x == 0 {
        if mb_y > 0 {
            VERT_PRED8X8
        } else {
            DC_129_PRED8X8
        }
    } else if mb_y > 0 {
        mode
    } else {
        HOR_PRED8X8
    }
}

fn check_intra_pred8x8_mode_emuedge(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    match mode {
        DC_PRED8X8 => check_dc_pred8x8_mode(mode, mb_x, mb_y),
        VERT_PRED8X8 => {
            if mb_y == 0 {
                DC_127_PRED8X8
            } else {
                mode
            }
        }
        HOR_PRED8X8 => {
            if mb_x == 0 {
                DC_129_PRED8X8
            } else {
                mode
            }
        }
        PLANE_PRED8X8 => check_tm_pred8x8_mode(mode, mb_x, mb_y),
        _ => mode,
    }
}

fn check_tm_pred4x4_mode(mode: u8, mb_x: usize, mb_y: usize) -> u8 {
    if mb_x == 0 {
        if mb_y > 0 {
            VERT_VP8_PRED
        } else {
            DC_129_PRED
        }
    } else if mb_y > 0 {
        mode
    } else {
        HOR_VP8_PRED
    }
}

fn check_intra_pred4x4_mode_emuedge(mode: u8, mb_x: usize, mb_y: usize, copy_buf: &mut bool) -> u8 {
    match mode {
        VERT_PRED => {
            if mb_x == 0 && mb_y > 0 {
                *copy_buf = true;
                return mode;
            }
            if mb_y == 0 {
                DC_127_PRED
            } else {
                mode
            }
        }
        DIAG_DOWN_LEFT_PRED | VERT_LEFT_PRED => {
            if mb_y == 0 {
                DC_127_PRED
            } else {
                mode
            }
        }
        HOR_PRED => {
            if mb_y == 0 {
                *copy_buf = true;
                return mode;
            }
            if mb_x == 0 {
                DC_129_PRED
            } else {
                mode
            }
        }
        HOR_UP_PRED => {
            if mb_x == 0 {
                DC_129_PRED
            } else {
                mode
            }
        }
        TM_VP8_PRED => check_tm_pred4x4_mode(mode, mb_x, mb_y),
        DC_PRED | DIAG_DOWN_RIGHT_PRED | VERT_RIGHT_PRED | HOR_DOWN_PRED => {
            if mb_y == 0 || mb_x == 0 {
                *copy_buf = true;
            }
            mode
        }
        _ => mode,
    }
}

/// 4x4 predictor.  `p`/`off`/`stride` address both the prediction buffer and
/// its already-reconstructed top/left neighbours, exactly like upstream.
fn pred4x4(mode: u8, p: &mut [u8], off: usize, stride: usize, tr: &[u8; 4]) {
    #[inline]
    fn top(p: &[u8], off: usize, stride: usize, k: usize) -> i32 {
        i32::from(p[off - stride + k])
    }
    #[inline]
    fn left(p: &[u8], off: usize, stride: usize, k: usize) -> i32 {
        i32::from(p[off - 1 + k * stride])
    }
    #[inline]
    fn put(p: &mut [u8], off: usize, stride: usize, x: usize, y: usize, v: i32) {
        p[off + y * stride + x] = v as u8;
    }

    let t = |k: usize| -> i32 {
        if k < 4 {
            top(p, off, stride, k)
        } else {
            i32::from(tr[k - 4])
        }
    };

    match mode {
        VERT_PRED => {
            // pred4x4_vertical_vp8
            let lt = i32::from(p[off - stride - 1]);
            let tt = [lt, t(0), t(1), t(2), t(3), t(4)];
            let v: [i32; 4] = [
                (tt[0] + 2 * tt[1] + tt[2] + 2) >> 2,
                (tt[1] + 2 * tt[2] + tt[3] + 2) >> 2,
                (tt[2] + 2 * tt[3] + tt[4] + 2) >> 2,
                (tt[3] + 2 * tt[4] + tt[5] + 2) >> 2,
            ];
            for y in 0..4 {
                for x in 0..4 {
                    put(p, off, stride, x, y, v[x]);
                }
            }
        }
        HOR_PRED => {
            // pred4x4_horizontal_vp8
            let lt = i32::from(p[off - stride - 1]);
            let l = [lt, left(p, off, stride, 0), left(p, off, stride, 1), left(p, off, stride, 2), left(p, off, stride, 3)];
            for y in 0..4 {
                let v = (l[y] + 2 * l[y + 1] + l[(y + 2).min(4)] + 2) >> 2;
                for x in 0..4 {
                    put(p, off, stride, x, y, v);
                }
            }
        }
        DC_PRED => {
            let mut dc = 4;
            for k in 0..4 {
                dc += top(p, off, stride, k) + left(p, off, stride, k);
            }
            let dc = dc >> 3;
            for y in 0..4 {
                for x in 0..4 {
                    put(p, off, stride, x, y, dc);
                }
            }
        }
        DIAG_DOWN_LEFT_PRED => {
            let t0 = t(0);
            let t1 = t(1);
            let t2 = t(2);
            let t3 = t(3);
            let t4 = t(4);
            let t5 = t(5);
            let t6 = t(6);
            let t7 = t(7);
            put(p, off, stride, 0, 0, (t0 + t2 + 2 * t1 + 2) >> 2);
            put(p, off, stride, 1, 0, (t1 + t3 + 2 * t2 + 2) >> 2);
            put(p, off, stride, 0, 1, (t1 + t3 + 2 * t2 + 2) >> 2);
            put(p, off, stride, 2, 0, (t2 + t4 + 2 * t3 + 2) >> 2);
            put(p, off, stride, 1, 1, (t2 + t4 + 2 * t3 + 2) >> 2);
            put(p, off, stride, 0, 2, (t2 + t4 + 2 * t3 + 2) >> 2);
            put(p, off, stride, 3, 0, (t3 + t5 + 2 * t4 + 2) >> 2);
            put(p, off, stride, 2, 1, (t3 + t5 + 2 * t4 + 2) >> 2);
            put(p, off, stride, 1, 2, (t3 + t5 + 2 * t4 + 2) >> 2);
            put(p, off, stride, 0, 3, (t3 + t5 + 2 * t4 + 2) >> 2);
            put(p, off, stride, 3, 1, (t4 + t6 + 2 * t5 + 2) >> 2);
            put(p, off, stride, 2, 2, (t4 + t6 + 2 * t5 + 2) >> 2);
            put(p, off, stride, 1, 3, (t4 + t6 + 2 * t5 + 2) >> 2);
            put(p, off, stride, 3, 2, (t5 + t7 + 2 * t6 + 2) >> 2);
            put(p, off, stride, 2, 3, (t5 + t7 + 2 * t6 + 2) >> 2);
            put(p, off, stride, 3, 3, (t6 + 3 * t7 + 2) >> 2);
        }
        DIAG_DOWN_RIGHT_PRED => {
            let lt = i32::from(p[off - stride - 1]);
            let l = [left(p, off, stride, 0), left(p, off, stride, 1), left(p, off, stride, 2), left(p, off, stride, 3)];
            let t0 = t(0);
            let t1 = t(1);
            let t2 = t(2);
            let t3 = t(3);
            put(p, off, stride, 0, 3, (l[3] + 2 * l[2] + l[1] + 2) >> 2);
            put(p, off, stride, 0, 2, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(p, off, stride, 1, 3, (l[2] + 2 * l[1] + l[0] + 2) >> 2);
            put(p, off, stride, 0, 1, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(p, off, stride, 1, 2, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(p, off, stride, 2, 3, (l[1] + 2 * l[0] + lt + 2) >> 2);
            put(p, off, stride, 0, 0, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 1, 1, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 2, 2, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 3, 3, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 1, 0, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 2, 1, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 3, 2, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 2, 0, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 3, 1, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 3, 0, (t1 + 2 * t2 + t3 + 2) >> 2);
        }
        VERT_RIGHT_PRED => {
            let lt = i32::from(p[off - stride - 1]);
            let l = [left(p, off, stride, 0), left(p, off, stride, 1), left(p, off, stride, 2)];
            let t0 = t(0);
            let t1 = t(1);
            let t2 = t(2);
            let t3 = t(3);
            put(p, off, stride, 0, 0, (lt + t0 + 1) >> 1);
            put(p, off, stride, 1, 2, (lt + t0 + 1) >> 1);
            put(p, off, stride, 1, 0, (t0 + t1 + 1) >> 1);
            put(p, off, stride, 2, 2, (t0 + t1 + 1) >> 1);
            put(p, off, stride, 2, 0, (t1 + t2 + 1) >> 1);
            put(p, off, stride, 3, 2, (t1 + t2 + 1) >> 1);
            put(p, off, stride, 3, 0, (t2 + t3 + 1) >> 1);
            put(p, off, stride, 0, 1, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 1, 3, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 1, 1, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 2, 3, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 2, 1, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 3, 3, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 3, 1, (t1 + 2 * t2 + t3 + 2) >> 2);
            put(p, off, stride, 0, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(p, off, stride, 0, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
        }
        VERT_LEFT_PRED => {
            // pred4x4_vertical_left_vp8
            let t0 = t(0);
            let t1 = t(1);
            let t2 = t(2);
            let t3 = t(3);
            let t4 = t(4);
            let t5 = t(5);
            let t6 = t(6);
            let t7 = t(7);
            put(p, off, stride, 0, 0, (t0 + t1 + 1) >> 1);
            put(p, off, stride, 1, 0, (t1 + t2 + 1) >> 1);
            put(p, off, stride, 0, 2, (t1 + t2 + 1) >> 1);
            put(p, off, stride, 2, 0, (t2 + t3 + 1) >> 1);
            put(p, off, stride, 1, 2, (t2 + t3 + 1) >> 1);
            put(p, off, stride, 3, 0, (t3 + t4 + 1) >> 1);
            put(p, off, stride, 2, 2, (t3 + t4 + 1) >> 1);
            put(p, off, stride, 0, 1, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 1, 1, (t1 + 2 * t2 + t3 + 2) >> 2);
            put(p, off, stride, 0, 3, (t1 + 2 * t2 + t3 + 2) >> 2);
            put(p, off, stride, 2, 1, (t2 + 2 * t3 + t4 + 2) >> 2);
            put(p, off, stride, 1, 3, (t2 + 2 * t3 + t4 + 2) >> 2);
            put(p, off, stride, 3, 1, (t3 + 2 * t4 + t5 + 2) >> 2);
            put(p, off, stride, 2, 3, (t3 + 2 * t4 + t5 + 2) >> 2);
            put(p, off, stride, 3, 2, (t4 + 2 * t5 + t6 + 2) >> 2);
            put(p, off, stride, 3, 3, (t5 + 2 * t6 + t7 + 2) >> 2);
        }
        HOR_UP_PRED => {
            let l = [left(p, off, stride, 0), left(p, off, stride, 1), left(p, off, stride, 2), left(p, off, stride, 3)];
            put(p, off, stride, 0, 0, (l[0] + l[1] + 1) >> 1);
            put(p, off, stride, 1, 0, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(p, off, stride, 2, 0, (l[1] + l[2] + 1) >> 1);
            put(p, off, stride, 0, 1, (l[1] + l[2] + 1) >> 1);
            put(p, off, stride, 3, 0, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(p, off, stride, 1, 1, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
            put(p, off, stride, 2, 1, (l[2] + l[3] + 1) >> 1);
            put(p, off, stride, 0, 2, (l[2] + l[3] + 1) >> 1);
            put(p, off, stride, 3, 1, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            put(p, off, stride, 1, 2, (l[2] + 2 * l[3] + l[3] + 2) >> 2);
            put(p, off, stride, 3, 2, l[3]);
            put(p, off, stride, 1, 3, l[3]);
            put(p, off, stride, 0, 3, l[3]);
            put(p, off, stride, 2, 2, l[3]);
            put(p, off, stride, 2, 3, l[3]);
            put(p, off, stride, 3, 3, l[3]);
        }
        HOR_DOWN_PRED => {
            let lt = i32::from(p[off - stride - 1]);
            let l = [left(p, off, stride, 0), left(p, off, stride, 1), left(p, off, stride, 2), left(p, off, stride, 3)];
            let t0 = t(0);
            let t1 = t(1);
            let t2 = t(2);
            put(p, off, stride, 0, 0, (lt + l[0] + 1) >> 1);
            put(p, off, stride, 2, 1, (lt + l[0] + 1) >> 1);
            put(p, off, stride, 1, 0, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 3, 1, (l[0] + 2 * lt + t0 + 2) >> 2);
            put(p, off, stride, 2, 0, (lt + 2 * t0 + t1 + 2) >> 2);
            put(p, off, stride, 3, 0, (t0 + 2 * t1 + t2 + 2) >> 2);
            put(p, off, stride, 0, 1, (l[0] + l[1] + 1) >> 1);
            put(p, off, stride, 2, 2, (l[0] + l[1] + 1) >> 1);
            put(p, off, stride, 1, 1, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(p, off, stride, 3, 2, (lt + 2 * l[0] + l[1] + 2) >> 2);
            put(p, off, stride, 0, 2, (l[1] + l[2] + 1) >> 1);
            put(p, off, stride, 2, 3, (l[1] + l[2] + 1) >> 1);
            put(p, off, stride, 1, 2, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(p, off, stride, 3, 3, (l[0] + 2 * l[1] + l[2] + 2) >> 2);
            put(p, off, stride, 0, 3, (l[2] + l[3] + 1) >> 1);
            put(p, off, stride, 1, 3, (l[1] + 2 * l[2] + l[3] + 2) >> 2);
        }
        TM_VP8_PRED => {
            let lt = i32::from(p[off - stride - 1]);
            for y in 0..4 {
                for x in 0..4 {
                    let v = top(p, off, stride, x) + left(p, off, stride, y) - lt;
                    put(p, off, stride, x, y, i32::from(clip_u8(v)));
                }
            }
        }
        VERT_VP8_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    let v = top(p, off, stride, x);
                    put(p, off, stride, x, y, v);
                }
            }
        }
        HOR_VP8_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    let v = left(p, off, stride, y);
                    put(p, off, stride, x, y, v);
                }
            }
        }
        DC_127_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    put(p, off, stride, x, y, 127);
                }
            }
        }
        DC_129_PRED => {
            for y in 0..4 {
                for x in 0..4 {
                    put(p, off, stride, x, y, 129);
                }
            }
        }
        _ => {}
    }
}

/// 8x8 chroma predictors as VP8 selects them.
fn pred8x8(mode: u8, pl: &mut Plane, x: usize, y: usize) {
    let stride = pl.stride;
    let off = pl.idx(x as isize, y as isize);
    let p = &mut pl.data;
    match mode {
        DC_PRED8X8 => {
            // pred8x8_dc_rv40
            let mut dc0 = 0i32;
            for i in 0..4 {
                dc0 += i32::from(p[off - 1 + i * stride]) + i32::from(p[off + i - stride]);
                dc0 += i32::from(p[off + 4 + i - stride]);
                dc0 += i32::from(p[off - 1 + (i + 4) * stride]);
            }
            let dc = ((dc0 + 8) >> 4) as u8;
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        HOR_PRED8X8 => {
            for yy in 0..8 {
                let v = p[off - 1 + yy * stride];
                for xx in 0..8 {
                    p[off + yy * stride + xx] = v;
                }
            }
        }
        VERT_PRED8X8 => {
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = p[off - stride + xx];
                }
            }
        }
        PLANE_PRED8X8 => {
            // pred8x8_tm_vp8
            let tl = i32::from(p[off - stride - 1]);
            for yy in 0..8 {
                let l = i32::from(p[off - 1 + yy * stride]);
                for xx in 0..8 {
                    let t = i32::from(p[off - stride + xx]);
                    p[off + yy * stride + xx] = clip_u8(t + l - tl);
                }
            }
        }
        LEFT_DC_PRED8X8 => {
            // pred8x8_left_dc_rv40
            let mut dc0 = 0i32;
            for i in 0..8 {
                dc0 += i32::from(p[off - 1 + i * stride]);
            }
            let dc = ((dc0 + 4) >> 3) as u8;
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        TOP_DC_PRED8X8 => {
            // pred8x8_top_dc_rv40
            let mut dc0 = 0i32;
            for i in 0..8 {
                dc0 += i32::from(p[off + i - stride]);
            }
            let dc = ((dc0 + 4) >> 3) as u8;
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        DC_128_PRED8X8 => {
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = 128;
                }
            }
        }
        DC_127_PRED8X8 => {
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = 127;
                }
            }
        }
        DC_129_PRED8X8 => {
            for yy in 0..8 {
                for xx in 0..8 {
                    p[off + yy * stride + xx] = 129;
                }
            }
        }
        _ => {}
    }
}

/// 16x16 luma predictors as VP8 selects them.
fn pred16x16(mode: u8, pl: &mut Plane, x: usize, y: usize) {
    let stride = pl.stride;
    let off = pl.idx(x as isize, y as isize);
    let p = &mut pl.data;
    match mode {
        DC_PRED8X8 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += i32::from(p[off - 1 + i * stride]);
            }
            for i in 0..16 {
                dc += i32::from(p[off + i - stride]);
            }
            let dc = ((dc + 16) >> 5) as u8;
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        HOR_PRED8X8 => {
            for yy in 0..16 {
                let v = p[off - 1 + yy * stride];
                for xx in 0..16 {
                    p[off + yy * stride + xx] = v;
                }
            }
        }
        VERT_PRED8X8 => {
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = p[off - stride + xx];
                }
            }
        }
        PLANE_PRED8X8 => {
            // pred16x16_tm_vp8
            let tl = i32::from(p[off - stride - 1]);
            for yy in 0..16 {
                let l = i32::from(p[off - 1 + yy * stride]);
                for xx in 0..16 {
                    let t = i32::from(p[off - stride + xx]);
                    p[off + yy * stride + xx] = clip_u8(t + l - tl);
                }
            }
        }
        LEFT_DC_PRED8X8 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += i32::from(p[off - 1 + i * stride]);
            }
            let dc = ((dc + 8) >> 4) as u8;
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        TOP_DC_PRED8X8 => {
            let mut dc = 0i32;
            for i in 0..16 {
                dc += i32::from(p[off + i - stride]);
            }
            let dc = ((dc + 8) >> 4) as u8;
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = dc;
                }
            }
        }
        DC_128_PRED8X8 => {
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = 128;
                }
            }
        }
        DC_127_PRED8X8 => {
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = 127;
                }
            }
        }
        DC_129_PRED8X8 => {
            for yy in 0..16 {
                for xx in 0..16 {
                    p[off + yy * stride + xx] = 129;
                }
            }
        }
        _ => {}
    }
}

// ============================================================================
// Per-macroblock scratch (VP8ThreadData, single thread)
// ============================================================================

struct ThreadData {
    block: BlockSet,
    block_dc: [i16; 16],
    nz: [[u8; 4]; 6],
    left_nnz: [u8; 9],
}

impl Default for ThreadData {
    fn default() -> Self {
        Self {
            block: [[0; 16]; 24],
            block_dc: [0; 16],
            nz: [[0; 4]; 6],
            left_nnz: [0; 9],
        }
    }
}

// ============================================================================
// Top border exchange (vp8.c backup_mb_border / xchg_mb_border)
// ============================================================================

fn swap8(tb: &mut [u8], tboff: usize, plane: &mut Plane, poff: usize, xchg: bool) {
    if xchg {
        for k in 0..8 {
            let (a, b) = (tboff + k, poff + k);
            let tv = tb[a];
            tb[a] = plane.data[b];
            plane.data[b] = tv;
        }
    } else {
        plane.data[poff..poff + 8].copy_from_slice(&tb[tboff..tboff + 8]);
    }
}

fn xchg_mb_border(
    tb: &mut [u8],
    frame: &mut FrameBuf,
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    simple: bool,
    xchg: bool,
) {
    let e = |i: usize, k: usize| i * 32 + k;
    let y_off = frame.y.idx((mb_x * 16) as isize, (mb_y * 16) as isize - 1);
    let u_off = frame.u.idx((mb_x * 8) as isize, (mb_y * 8) as isize - 1);
    let v_off = frame.v.idx((mb_x * 8) as isize, (mb_y * 8) as isize - 1);

    swap8(tb, e(mb_x, 8), &mut frame.y, y_off - 8, xchg);
    swap8(tb, e(mb_x + 1, 0), &mut frame.y, y_off, xchg);
    swap8(tb, e(mb_x + 1, 8), &mut frame.y, y_off + 8, true);
    if mb_x < mb_width - 1 {
        swap8(tb, e(mb_x + 2, 0), &mut frame.y, y_off + 16, true);
    }
    if !simple || mb_y == 0 {
        swap8(tb, e(mb_x, 16), &mut frame.u, u_off - 8, xchg);
        swap8(tb, e(mb_x, 24), &mut frame.v, v_off - 8, xchg);
        swap8(tb, e(mb_x + 1, 16), &mut frame.u, u_off, true);
        swap8(tb, e(mb_x + 1, 24), &mut frame.v, v_off, true);
    }
}

fn backup_mb_border(tb: &mut [u8], frame: &FrameBuf, mb_x: usize, mb_y: usize, simple: bool) {
    let e = (mb_x + 1) * 32;
    let y_off = frame.y.idx((mb_x * 16) as isize, (mb_y * 16 + 15) as isize);
    tb[e..e + 16].copy_from_slice(&frame.y.data[y_off..y_off + 16]);
    if !simple {
        let u_off = frame.u.idx((mb_x * 8) as isize, (mb_y * 8 + 7) as isize);
        let v_off = frame.v.idx((mb_x * 8) as isize, (mb_y * 8 + 7) as isize);
        tb[e + 16..e + 24].copy_from_slice(&frame.u.data[u_off..u_off + 8]);
        tb[e + 24..e + 32].copy_from_slice(&frame.v.data[v_off..v_off + 8]);
    }
}

#[inline]
fn read4(p: &[u8], off: usize) -> [u8; 4] {
    [p[off], p[off + 1], p[off + 2], p[off + 3]]
}

// ============================================================================
// Intra prediction driver (vp8.c intra_predict)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn intra_predict(
    frame: &mut FrameBuf,
    tb: &mut [u8],
    mb: &Macroblock,
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    deblock: bool,
    simple: bool,
    td: &mut ThreadData,
) {
    if mb_y > 0 && deblock {
        xchg_mb_border(tb, frame, mb_x, mb_y, mb_width, simple, true);
    }

    if usize::from(mb.mode) < usize::from(MODE_I4x4) {
        let mode = check_intra_pred8x8_mode_emuedge(mb.mode, mb_x, mb_y);
        pred16x16(mode, &mut frame.y, mb_x * 16, mb_y * 16);
    } else {
        let linesize = frame.y.stride;
        let base = frame.y.idx((mb_x * 16) as isize, (mb_y * 16) as isize);
        let lo = 127u8;
        let hi = 129u8;
        let tr_top = [lo; 4];
        let right_edge = mb_x == mb_width - 1;
        let tr_clamped = if mb_y > 0 && right_edge {
            [frame.y.get((mb_x * 16 + 15) as isize, (mb_y * 16 - 1) as isize); 4]
        } else {
            [0; 4]
        };

        if mb.skip != 0 {
            for g in 0..4 {
                td.nz[g] = [0; 4];
            }
        }

        for yy in 0..4 {
            let ptr = base + yy * 4 * linesize;
            for xx in 0..4 {
                let mut copy = false;
                let mut copy_dst = [0u8; 40];
                let mut dst_off = ptr + 4 * xx;
                let mut dst_stride = linesize;

                let topright: [u8; 4] = if (yy == 0 || xx == 3) && mb_y == 0 {
                    tr_top
                } else if xx == 3 {
                    if right_edge {
                        tr_clamped
                    } else {
                        read4(&frame.y.data, (base as isize - linesize as isize + 16) as usize)
                    }
                } else {
                    read4(
                        &frame.y.data,
                        (ptr as isize + 4 - linesize as isize + 4 * xx as isize) as usize,
                    )
                };

                let mode = check_intra_pred4x4_mode_emuedge(
                    mb.intra4x4_pred_mode_mb[yy * 4 + xx],
                    mb_x + xx,
                    mb_y + yy,
                    &mut copy,
                );

                if copy {
                    dst_off = 12;
                    dst_stride = 8;
                    if mb_y + yy == 0 {
                        copy_dst[3] = lo;
                        copy_dst[4..8].fill(lo);
                    } else {
                        copy_dst[4..8].copy_from_slice(&read4(
                            &frame.y.data,
                            (ptr as isize + 4 * xx as isize - linesize as isize) as usize,
                        ));
                        if mb_x + xx == 0 {
                            copy_dst[3] = hi;
                        } else {
                            copy_dst[3] =
                                frame.y.data[(ptr as isize + 4 * xx as isize - linesize as isize - 1) as usize];
                        }
                    }
                    if mb_x + xx == 0 {
                        copy_dst[11] = hi;
                        copy_dst[19] = hi;
                        copy_dst[27] = hi;
                        copy_dst[35] = hi;
                    } else {
                        copy_dst[11] = frame.y.data[(ptr as isize + 4 * xx as isize - 1) as usize];
                        copy_dst[19] =
                            frame.y.data[(ptr as isize + 4 * xx as isize + linesize as isize - 1) as usize];
                        copy_dst[27] = frame.y
                            .data[(ptr as isize + 4 * xx as isize + 2 * linesize as isize - 1) as usize];
                        copy_dst[35] = frame.y
                            .data[(ptr as isize + 4 * xx as isize + 3 * linesize as isize - 1) as usize];
                    }
                }

                if copy {
                    pred4x4(mode, &mut copy_dst, dst_off, dst_stride, &topright);
                    for k in 0..4 {
                        let d = ptr + 4 * xx + k * linesize;
                        frame.y.data[d..d + 4].copy_from_slice(&copy_dst[12 + 8 * k..12 + 8 * k + 4]);
                    }
                } else {
                    pred4x4(mode, &mut frame.y.data, dst_off, dst_stride, &topright);
                }

                let nnz = td.nz[yy][xx];
                if nnz != 0 {
                    let b = &mut td.block[yy * 4 + xx];
                    if nnz == 1 {
                        idct_dc_add(&mut frame.y.data, ptr + 4 * xx, linesize, b);
                    } else {
                        idct_add(&mut frame.y.data, ptr + 4 * xx, linesize, b);
                    }
                }
            }
        }
    }

    let mode = check_intra_pred8x8_mode_emuedge(mb.chroma_pred_mode, mb_x, mb_y);
    pred8x8(mode, &mut frame.u, mb_x * 8, mb_y * 8);
    pred8x8(mode, &mut frame.v, mb_x * 8, mb_y * 8);

    if mb_y > 0 && deblock {
        xchg_mb_border(tb, frame, mb_x, mb_y, mb_width, simple, false);
    }
}

// ============================================================================
// Inter prediction (vp8.c vp8_mc_luma / vp8_mc_chroma / vp8_mc_part)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn mc_luma(
    frame: &mut FrameBuf,
    dx: usize,
    dy: usize,
    refp: &FrameBuf,
    mv: Mv,
    x_off: i32,
    y_off: i32,
    block_w: usize,
    block_h: usize,
    width: usize,
    height: usize,
    table: McTable,
    emu: &mut [u8; 21 * EDGE_EMU_LINESIZE],
) {
    let size_idx = match block_w {
        16 => 0,
        8 => 1,
        _ => 2,
    };
    let dst_off = frame.y.idx(dx as isize, dy as isize);
    if mv.x != 0 || mv.y != 0 {
        let mx = (i32::from(mv.x) * 2) & 7;
        let mx_idx = SUBPEL_IDX[0][mx as usize];
        let my = (i32::from(mv.y) * 2) & 7;
        let my_idx = SUBPEL_IDX[0][my as usize];
        let x_off = x_off + (i32::from(mv.x) >> 2);
        let y_off = y_off + (i32::from(mv.y) >> 2);

        let need_emu = x_off < mx_idx
            || x_off >= width as i32 - block_w as i32 - SUBPEL_IDX[2][mx as usize]
            || y_off < my_idx
            || y_off >= height as i32 - block_h as i32 - SUBPEL_IDX[2][my as usize];

        if need_emu {
            emulated_edge_mc(
                emu,
                EDGE_EMU_LINESIZE,
                &refp.y.data,
                refp.y.stride,
                refp.y.idx(0, 0),
                block_w + SUBPEL_IDX[1][mx as usize] as usize,
                block_h + SUBPEL_IDX[1][my as usize] as usize,
                x_off - mx_idx,
                y_off - my_idx,
                width,
                height,
            );
            let soff = mx_idx as usize + EDGE_EMU_LINESIZE * my_idx as usize;
            mc_dispatch(
                &mut frame.y.data,
                dst_off,
                frame.y.stride,
                emu,
                soff,
                EDGE_EMU_LINESIZE,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
        } else {
            let soff = refp.y.idx(x_off as isize, y_off as isize);
            mc_dispatch(
                &mut frame.y.data,
                dst_off,
                frame.y.stride,
                &refp.y.data,
                soff,
                refp.y.stride,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
        }
    } else {
        let soff = refp.y.idx(x_off as isize, y_off as isize);
        mc_dispatch(
            &mut frame.y.data,
            dst_off,
            frame.y.stride,
            &refp.y.data,
            soff,
            refp.y.stride,
            block_h,
            0,
            0,
            table,
            size_idx,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_chroma(
    frame: &mut FrameBuf,
    dx: usize,
    dy: usize,
    refp: &FrameBuf,
    mv: Mv,
    x_off: i32,
    y_off: i32,
    block_w: usize,
    block_h: usize,
    width: usize,
    height: usize,
    table: McTable,
    emu: &mut [u8; 21 * EDGE_EMU_LINESIZE],
) {
    let size_idx = if block_w == 4 { 2 } else { 1 };
    let duv_off = frame.u.idx(dx as isize, dy as isize);
    if mv.x != 0 || mv.y != 0 {
        let mx = i32::from(mv.x) & 7;
        let mx_idx = SUBPEL_IDX[0][mx as usize];
        let my = i32::from(mv.y) & 7;
        let my_idx = SUBPEL_IDX[0][my as usize];
        let x_off = x_off + (i32::from(mv.x) >> 3);
        let y_off = y_off + (i32::from(mv.y) >> 3);

        let need_emu = x_off < mx_idx
            || x_off >= width as i32 - block_w as i32 - SUBPEL_IDX[2][mx as usize]
            || y_off < my_idx
            || y_off >= height as i32 - block_h as i32 - SUBPEL_IDX[2][my as usize];

        if need_emu {
            emulated_edge_mc(
                emu,
                EDGE_EMU_LINESIZE,
                &refp.u.data,
                refp.u.stride,
                refp.u.idx(0, 0),
                block_w + SUBPEL_IDX[1][mx as usize] as usize,
                block_h + SUBPEL_IDX[1][my as usize] as usize,
                x_off - mx_idx,
                y_off - my_idx,
                width,
                height,
            );
            let soff = mx_idx as usize + EDGE_EMU_LINESIZE * my_idx as usize;
            mc_dispatch(
                &mut frame.u.data,
                duv_off,
                frame.u.stride,
                emu,
                soff,
                EDGE_EMU_LINESIZE,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
            emulated_edge_mc(
                emu,
                EDGE_EMU_LINESIZE,
                &refp.v.data,
                refp.v.stride,
                refp.v.idx(0, 0),
                block_w + SUBPEL_IDX[1][mx as usize] as usize,
                block_h + SUBPEL_IDX[1][my as usize] as usize,
                x_off - mx_idx,
                y_off - my_idx,
                width,
                height,
            );
            mc_dispatch(
                &mut frame.v.data,
                duv_off,
                frame.v.stride,
                emu,
                soff,
                EDGE_EMU_LINESIZE,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
        } else {
            let soff = refp.u.idx(x_off as isize, y_off as isize);
            mc_dispatch(
                &mut frame.u.data,
                duv_off,
                frame.u.stride,
                &refp.u.data,
                soff,
                refp.u.stride,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
            let soff = refp.v.idx(x_off as isize, y_off as isize);
            mc_dispatch(
                &mut frame.v.data,
                duv_off,
                frame.v.stride,
                &refp.v.data,
                soff,
                refp.v.stride,
                block_h,
                mx,
                my,
                table,
                size_idx,
            );
        }
    } else {
        let soff = refp.u.idx(x_off as isize, y_off as isize);
        mc_dispatch(
            &mut frame.u.data,
            duv_off,
            frame.u.stride,
            &refp.u.data,
            soff,
            refp.u.stride,
            block_h,
            0,
            0,
            table,
            size_idx,
        );
        let soff = refp.v.idx(x_off as isize, y_off as isize);
        mc_dispatch(
            &mut frame.v.data,
            duv_off,
            frame.v.stride,
            &refp.v.data,
            soff,
            refp.v.stride,
            block_h,
            0,
            0,
            table,
            size_idx,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_part(
    frame: &mut FrameBuf,
    refp: &FrameBuf,
    x_off: i32,
    y_off: i32,
    bx_off: i32,
    by_off: i32,
    block_w: usize,
    block_h: usize,
    width: usize,
    height: usize,
    mv: Mv,
    table: McTable,
    profile: u8,
    emu: &mut [u8; 21 * EDGE_EMU_LINESIZE],
) {
    let mut uvmv = mv;
    mc_luma(
        frame,
        (x_off + bx_off) as usize,
        (y_off + by_off) as usize,
        refp,
        mv,
        x_off + bx_off,
        y_off + by_off,
        block_w,
        block_h,
        width,
        height,
        table,
        emu,
    );
    if profile == 3 {
        uvmv.x &= !7;
        uvmv.y &= !7;
    }
    let x_off = x_off >> 1;
    let y_off = y_off >> 1;
    let bx_off = bx_off >> 1;
    let by_off = by_off >> 1;
    let width = width >> 1;
    let height = height >> 1;
    let block_w = block_w >> 1;
    let block_h = block_h >> 1;
    mc_chroma(
        frame,
        (x_off + bx_off) as usize,
        (y_off + by_off) as usize,
        refp,
        uvmv,
        x_off + bx_off,
        y_off + by_off,
        block_w,
        block_h,
        width,
        height,
        table,
        emu,
    );
}

#[allow(clippy::too_many_arguments)]
fn inter_predict(
    frame: &mut FrameBuf,
    framep: &[Option<Rc<FrameBuf>>; 4],
    mb: &Macroblock,
    mb_x: usize,
    mb_y: usize,
    mb_width: usize,
    mb_height: usize,
    table: McTable,
    profile: u8,
    emu: &mut [u8; 21 * EDGE_EMU_LINESIZE],
) {
    let x_off = (mb_x << 4) as i32;
    let y_off = (mb_y << 4) as i32;
    let width = 16 * mb_width;
    let height = 16 * mb_height;
    let refp = framep[mb.ref_frame as usize].as_ref().expect("reference frame");
    let bmv = mb.bmv;

    match mb.partitioning {
        SPLITMVMODE_NONE => mc_part(
            frame, refp, x_off, y_off, 0, 0, 16, 16, width, height, mb.mv, table, profile, emu,
        ),
        SPLITMVMODE_4X4 => {
            for y in 0..4 {
                for x in 0..4 {
                    mc_luma(
                        frame,
                        (x_off as usize) + 4 * x,
                        (y_off as usize) + 4 * y,
                        refp,
                        bmv[4 * y + x],
                        4 * x as i32 + x_off,
                        4 * y as i32 + y_off,
                        4,
                        4,
                        width,
                        height,
                        table,
                        emu,
                    );
                }
            }
            let x_off = x_off >> 1;
            let y_off = y_off >> 1;
            let width = width >> 1;
            let height = height >> 1;
            for y in 0..2 {
                for x in 0..2 {
                    let mut uvmv = Mv::default();
                    let mut sx = 0i32;
                    let mut sy = 0i32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let b = bmv[(2 * y + dy) * 4 + 2 * x + dx];
                            sx += i32::from(b.x);
                            sy += i32::from(b.y);
                        }
                    }
                    uvmv.x = ((sx + 2 + if sx < 0 { -1 } else { 0 }) >> 2) as i16;
                    uvmv.y = ((sy + 2 + if sy < 0 { -1 } else { 0 }) >> 2) as i16;
                    if profile == 3 {
                        uvmv.x &= !7;
                        uvmv.y &= !7;
                    }
                    mc_chroma(
                        frame,
                        (x_off as usize) + 4 * x,
                        (y_off as usize) + 4 * y,
                        refp,
                        uvmv,
                        4 * x as i32 + x_off,
                        4 * y as i32 + y_off,
                        4,
                        4,
                        width,
                        height,
                        table,
                        emu,
                    );
                }
            }
        }
        SPLITMVMODE_16X8 => {
            mc_part(
                frame, refp, x_off, y_off, 0, 0, 16, 8, width, height, bmv[0], table, profile, emu,
            );
            mc_part(
                frame, refp, x_off, y_off, 0, 8, 16, 8, width, height, bmv[1], table, profile, emu,
            );
        }
        SPLITMVMODE_8X16 => {
            mc_part(
                frame, refp, x_off, y_off, 0, 0, 8, 16, width, height, bmv[0], table, profile, emu,
            );
            mc_part(
                frame, refp, x_off, y_off, 8, 0, 8, 16, width, height, bmv[1], table, profile, emu,
            );
        }
        SPLITMVMODE_8X8 => {
            mc_part(
                frame, refp, x_off, y_off, 0, 0, 8, 8, width, height, bmv[0], table, profile, emu,
            );
            mc_part(
                frame, refp, x_off, y_off, 8, 0, 8, 8, width, height, bmv[1], table, profile, emu,
            );
            mc_part(
                frame, refp, x_off, y_off, 0, 8, 8, 8, width, height, bmv[2], table, profile, emu,
            );
            mc_part(
                frame, refp, x_off, y_off, 8, 8, 8, 8, width, height, bmv[3], table, profile, emu,
            );
        }
        _ => {}
    }
}

// ============================================================================
// IDCT driver (vp8.c idct_mb)
// ============================================================================

fn idct_mb(frame: &mut FrameBuf, mb: &Macroblock, td: &mut ThreadData, mb_x: usize, mb_y: usize) {
    let linesize = frame.y.stride;
    let uvlinesize = frame.u.stride;
    let mb_off = frame.y.idx((mb_x * 16) as isize, (mb_y * 16) as isize);
    if mb.mode != MODE_I4x4 {
        for y in 0..4 {
            let nnz4 = u32::from_le_bytes(td.nz[y]);
            if nnz4 != 0 {
                let y_dst = mb_off + 4 * y * linesize;
                if nnz4 & !0x0101_0101 != 0 {
                    let mut n = nnz4;
                    for x in 0..4 {
                        let byte = (n & 0xff) as u8;
                        let b = &mut td.block[y * 4 + x];
                        if byte == 1 {
                            idct_dc_add(&mut frame.y.data, y_dst + 4 * x, linesize, b);
                        } else if byte > 1 {
                            idct_add(&mut frame.y.data, y_dst + 4 * x, linesize, b);
                        }
                        n >>= 8;
                        if n == 0 {
                            break;
                        }
                    }
                } else {
                    let blocks: &mut [[i16; 16]; 4] =
                        (&mut td.block[y * 4..y * 4 + 4]).try_into().unwrap();
                    idct_dc_add4y(&mut frame.y.data, y_dst, linesize, blocks);
                }
            }
        }
    }
    for ch in 0..2 {
        let nnz4 = u32::from_le_bytes(td.nz[4 + ch]);
        if nnz4 != 0 {
            let u_off = frame.u.idx((mb_x * 8) as isize, (mb_y * 8) as isize);
            let v_off = frame.v.idx((mb_x * 8) as isize, (mb_y * 8) as isize);
            let (dst, ch_off) = if ch == 0 {
                (&mut frame.u.data, u_off)
            } else {
                (&mut frame.v.data, v_off)
            };
            if nnz4 & !0x0101_0101 != 0 {
                let mut n = nnz4;
                'outer: for y in 0..2 {
                    for x in 0..2 {
                        let byte = (n & 0xff) as u8;
                        let b = &mut td.block[16 + ch * 4 + (y << 1) + x];
                        let off = ch_off + 4 * x + 4 * y * uvlinesize;
                        if byte == 1 {
                            idct_dc_add(dst, off, uvlinesize, b);
                        } else if byte > 1 {
                            idct_add(dst, off, uvlinesize, b);
                        }
                        n >>= 8;
                        if n == 0 {
                            break 'outer;
                        }
                    }
                }
            } else {
                let blocks: &mut [[i16; 16]; 4] =
                    (&mut td.block[16 + ch * 4..16 + ch * 4 + 4]).try_into().unwrap();
                idct_dc_add4uv(dst, ch_off, uvlinesize, blocks);
            }
        }
    }
}

// ============================================================================
// Loop filter driver (vp8.c filter_level_for_mb / filter_mb)
// ============================================================================

fn filter_level_for_mb(
    segmentation: &Segmentation,
    filter: &FilterHeader,
    lf_delta: &LfDelta,
    mb: &Macroblock,
    keyframe: bool,
) -> FilterStrength {
    let _ = keyframe;
    let mut filter_level = if segmentation.enabled != 0 {
        let mut fl = i32::from(segmentation.filter_level[mb.segment as usize]);
        if segmentation.absolute_vals == 0 {
            fl += i32::from(filter.level);
        }
        fl
    } else {
        i32::from(filter.level)
    };

    if lf_delta.enabled != 0 {
        filter_level += i32::from(lf_delta.ref_delta[mb.ref_frame as usize]);
        filter_level += i32::from(lf_delta.mode[mb.mode as usize]);
    }

    filter_level = clip_uintp2(filter_level, 6);

    let mut interior_limit = filter_level;
    if filter.sharpness != 0 {
        interior_limit >>= (u32::from(filter.sharpness) + 3) >> 2;
        interior_limit = interior_limit.min(9 - i32::from(filter.sharpness));
    }
    interior_limit = interior_limit.max(1);

    FilterStrength {
        filter_level: filter_level as u8,
        inner_limit: interior_limit as u8,
        inner_filter: u8::from(
            mb.skip == 0 || mb.mode == MODE_I4x4 || mb.mode == MVMODE_SPLIT,
        ),
    }
}

fn filter_mb(frame: &mut FrameBuf, f: &FilterStrength, mb_x: usize, mb_y: usize, keyframe: bool) {
    let filter_level = i32::from(f.filter_level);
    if filter_level == 0 {
        return;
    }
    let inner_limit = i32::from(f.inner_limit);
    let inner_filter = f.inner_filter != 0;

    let bedge_lim_y = filter_level * 2 + inner_limit;
    let bedge_lim_uv = bedge_lim_y;
    let mbedge_lim = bedge_lim_y + 4;
    let hev_thresh = i32::from(HEV_THRESH_LUT[usize::from(keyframe)][filter_level as usize]);

    let y_off = frame.y.idx((mb_x * 16) as isize, (mb_y * 16) as isize);
    let u_off = frame.u.idx((mb_x * 8) as isize, (mb_y * 8) as isize);
    let ys = frame.y.stride;
    let uvs = frame.u.stride;

    if mb_x > 0 {
        loop_filter(
            &mut frame.y.data, y_off, ys, 1, mbedge_lim, inner_limit, hev_thresh, 16,
        );
        loop_filter8uv(
            &mut frame.u.data,
            &mut frame.v.data,
            u_off,
            uvs,
            1,
            mbedge_lim,
            inner_limit,
            hev_thresh,
        );
    }

    if inner_filter {
        for k in 1..4 {
            loop_filter_inner(
                &mut frame.y.data,
                y_off + 4 * k,
                ys,
                1,
                bedge_lim_y,
                inner_limit,
                hev_thresh,
                16,
            );
        }
        loop_filter8uv_inner(
            &mut frame.u.data,
            &mut frame.v.data,
            u_off + 4,
            uvs,
            1,
            bedge_lim_uv,
            inner_limit,
            hev_thresh,
        );
    }

    if mb_y > 0 {
        loop_filter(
            &mut frame.y.data, y_off, 1, ys, mbedge_lim, inner_limit, hev_thresh, 16,
        );
        loop_filter8uv(
            &mut frame.u.data,
            &mut frame.v.data,
            u_off,
            1,
            uvs,
            mbedge_lim,
            inner_limit,
            hev_thresh,
        );
    }

    if inner_filter {
        for k in 1..4 {
            loop_filter_inner(
                &mut frame.y.data,
                y_off + 4 * k * ys,
                1,
                ys,
                bedge_lim_y,
                inner_limit,
                hev_thresh,
                16,
            );
        }
        loop_filter8uv_inner(
            &mut frame.u.data,
            &mut frame.v.data,
            u_off + 4 * uvs,
            1,
            uvs,
            bedge_lim_uv,
            inner_limit,
            hev_thresh,
        );
    }
}

fn filter_mb_simple(frame: &mut FrameBuf, f: &FilterStrength, mb_x: usize, mb_y: usize) {
    let filter_level = i32::from(f.filter_level);
    if filter_level == 0 {
        return;
    }
    let inner_limit = i32::from(f.inner_limit);
    let inner_filter = f.inner_filter != 0;

    let bedge_lim = 2 * filter_level + inner_limit;
    let mbedge_lim = bedge_lim + 4;

    let y_off = frame.y.idx((mb_x * 16) as isize, (mb_y * 16) as isize);
    let ys = frame.y.stride;

    if mb_x > 0 {
        loop_filter_simple(&mut frame.y.data, y_off, ys, 1, mbedge_lim, 16);
    }
    if inner_filter {
        for k in 1..4 {
            loop_filter_simple(&mut frame.y.data, y_off + 4 * k, ys, 1, bedge_lim, 16);
        }
    }
    if mb_y > 0 {
        loop_filter_simple(&mut frame.y.data, y_off, 1, ys, mbedge_lim, 16);
    }
    if inner_filter {
        for k in 1..4 {
            loop_filter_simple(&mut frame.y.data, y_off + 4 * k * ys, 1, ys, bedge_lim, 16);
        }
    }
}

// ============================================================================
// Coefficient decoding (vp8.c decode_block_coeffs / decode_mb_coeffs)
// ============================================================================

/// `vp8_rac_get_coeff` (DCTextra).
fn vp8_rac_get_coeff(c: &mut VpxRangeCoder, prob: &[u8]) -> i32 {
    let mut v = 0i32;
    let mut k = 0usize;
    loop {
        v = (v << 1) + c.get_prob(prob[k]);
        k += 1;
        if prob[k] == 0 {
            break;
        }
    }
    v
}

fn decode_block_coeffs_internal<'a>(
    r: &mut VpxRangeCoder,
    block: &mut [i16; 16],
    probs: &'a [[[u8; 11]; 3]; 16],
    mut i: usize,
    mut token_prob: &'a [u8],
    qmul: &[i16; 2],
    scan: &[u8; 16],
) -> usize {
    let mut skip_eob = true;
    loop {
        if !skip_eob && r.get_prob_branchy(token_prob[0]) == 0 {
            break; // DCT_EOB
        }
        skip_eob = false;

        if r.get_prob_branchy(token_prob[1]) == 0 {
            // DCT_0
            i += 1;
            if i == 16 {
                break;
            }
            token_prob = &probs[i][0];
            skip_eob = true;
            continue;
        }

        let coeff: i32;
        if r.get_prob_branchy(token_prob[2]) == 0 {
            // DCT_1
            coeff = 1;
            token_prob = &probs[(i + 1).min(15)][1];
        } else {
            if r.get_prob_branchy(token_prob[3]) == 0 {
                // DCT 2,3,4
                let mut c = r.get_prob_branchy(token_prob[4]);
                if c != 0 {
                    c += r.get_prob(token_prob[5]);
                }
                coeff = c + 2;
            } else if r.get_prob_branchy(token_prob[6]) == 0 {
                if r.get_prob_branchy(token_prob[7]) == 0 {
                    // DCT_CAT1
                    coeff = 5 + r.get_prob(VP8_DCT_CAT1_PROB[0]);
                } else {
                    // DCT_CAT2
                    coeff = 7 + (r.get_prob(VP8_DCT_CAT2_PROB[0]) << 1)
                        + r.get_prob(VP8_DCT_CAT2_PROB[1]);
                }
            } else {
                // DCT_CAT3 and up
                let a = r.get_prob(token_prob[8]);
                let b = r.get_prob(token_prob[9 + a as usize]);
                let cat = ((a << 1) + b) as usize;
                let mut c = 3 + (8 << cat);
                c += vp8_rac_get_coeff(r, &VP8_DCT_CAT_PROB[cat]);
                coeff = c;
            }
            token_prob = &probs[(i + 1).min(15)][2];
        }

        let sign = r.get_prob(128) != 0;
        let q = i32::from(qmul[usize::from(i > 0)]);
        let v = if sign { -coeff } else { coeff };
        block[scan[i] as usize] = v.wrapping_mul(q) as i16;

        i += 1;
        if i >= 16 {
            break;
        }
    }
    i
}

fn decode_block_coeffs(
    c: &mut VpxRangeCoder,
    block: &mut [i16; 16],
    probs: &[[[u8; 11]; 3]; 16],
    i: usize,
    zero_nhood: usize,
    qmul: &[i16; 2],
    scan: &[u8; 16],
) -> usize {
    let token_prob = &probs[i][zero_nhood];
    if c.get_prob_branchy(token_prob[0]) == 0 {
        return 0; // DCT_EOB
    }
    decode_block_coeffs_internal(c, block, probs, i, token_prob, qmul, scan)
}

fn decode_mb_coeffs(
    c: &mut VpxRangeCoder,
    prob: &ProbTables,
    qmat: &QMat,
    mb: &mut Macroblock,
    td: &mut ThreadData,
    t_nnz: &mut [u8; 9],
) {
    let mut luma_start = 0usize;
    let mut luma_ctx = 3usize;
    let mut nnz_total = 0usize;
    let mut block_dc = 0u8;

    if mb.mode != MODE_I4x4 && mb.mode != MVMODE_SPLIT {
        let nnz_pred = usize::from(t_nnz[8] + td.left_nnz[8]);
        let nnz = decode_block_coeffs(
            c,
            &mut td.block_dc,
            &prob.token[1],
            0,
            nnz_pred,
            &qmat.luma_dc_qmul,
            &ZIGZAG_SCAN,
        );
        td.left_nnz[8] = u8::from(nnz != 0);
        t_nnz[8] = td.left_nnz[8];
        if nnz != 0 {
            nnz_total += nnz;
            block_dc = 1;
            if nnz == 1 {
                luma_dc_wht_dc(&mut td.block, &mut td.block_dc);
            } else {
                luma_dc_wht(&mut td.block, &mut td.block_dc);
            }
        }
        luma_start = 1;
        luma_ctx = 0;
    }

    for y in 0..4 {
        for x in 0..4 {
            let nnz_pred = usize::from(td.left_nnz[y] + t_nnz[x]);
            let nnz = decode_block_coeffs(
                c,
                &mut td.block[y * 4 + x],
                &prob.token[luma_ctx],
                luma_start,
                nnz_pred,
                &qmat.luma_qmul,
                &ZIGZAG_SCAN,
            );
            td.nz[y][x] = nnz as u8 + block_dc;
            td.left_nnz[y] = u8::from(nnz != 0);
            t_nnz[x] = td.left_nnz[y];
            nnz_total += nnz;
        }
    }

    for i in 4..6 {
        for y in 0..2 {
            for x in 0..2 {
                let nnz_pred = usize::from(td.left_nnz[i + 2 * y] + t_nnz[i + 2 * x]);
                let nnz = decode_block_coeffs(
                    c,
                    &mut td.block[16 + (i - 4) * 4 + (y << 1) + x],
                    &prob.token[2],
                    0,
                    nnz_pred,
                    &qmat.chroma_qmul,
                    &ZIGZAG_SCAN,
                );
                td.nz[i][(y << 1) + x] = nnz as u8;
                td.left_nnz[i + 2 * y] = u8::from(nnz != 0);
                t_nnz[i + 2 * x] = td.left_nnz[i + 2 * y];
                nnz_total += nnz;
            }
        }
    }

    if nnz_total == 0 {
        mb.skip = 1;
    }
}

// ============================================================================
// Motion vector / macroblock mode parsing (vp8.c)
// ============================================================================

fn clamp_mv(bounds: &MvBounds, dst: &mut Mv, src: Mv) {
    let min_x = clip_i32(bounds.min.0, i32::from(i16::MIN), i32::from(i16::MAX));
    let max_x = clip_i32(bounds.max.0, i32::from(i16::MIN), i32::from(i16::MAX));
    let min_y = clip_i32(bounds.min.1, i32::from(i16::MIN), i32::from(i16::MAX));
    let max_y = clip_i32(bounds.max.1, i32::from(i16::MIN), i32::from(i16::MAX));
    dst.x = clip_i32(i32::from(src.x), min_x, max_x) as i16;
    dst.y = clip_i32(i32::from(src.y), min_y, max_y) as i16;
}

/// `read_mv_component` (17.1).
fn read_mv_component(c: &mut VpxRangeCoder, p: &[u8; 19]) -> i32 {
    let mut x = 0i32;
    if c.get_prob_branchy(p[0]) != 0 {
        for i in 0..3 {
            x += c.get_prob(p[9 + i]) << i;
        }
        for i in (4..=9).rev() {
            x += c.get_prob(p[9 + i]) << i;
        }
        if (x & 0xFFF0) == 0 || c.get_prob(p[12]) != 0 {
            x += 8;
        }
    } else {
        let mut ps = 2usize;
        let mut bit = c.get_prob(p[ps]);
        ps += 1 + 3 * bit as usize;
        x += 4 * bit;
        bit = c.get_prob(p[ps]);
        ps += 1 + bit as usize;
        x += 2 * bit;
        x += c.get_prob(p[ps]);
    }
    if x != 0 && c.get_prob(p[1]) != 0 {
        -x
    } else {
        x
    }
}

fn get_submv_prob(left: Mv, top: Mv) -> &'static [u8; 3] {
    if left == top {
        &VP8_SUBMV_PROB[4 - usize::from(left.to_u32() != 0)]
    } else if top.to_u32() == 0 {
        &VP8_SUBMV_PROB[2]
    } else {
        &VP8_SUBMV_PROB[1 - usize::from(left.to_u32() != 0)]
    }
}

/// `decode_splitmvs` (16.4).  Returns the number of motion vectors parsed.
fn decode_splitmvs(
    c: &mut VpxRangeCoder,
    mvc: &[[u8; 19]; 2],
    mb: &mut Macroblock,
    left: &Macroblock,
    top: &Macroblock,
) -> usize {
    let mbsplits_left = &VP8_MBSPLITS[left.partitioning as usize];
    let mbsplits_top = &VP8_MBSPLITS[top.partitioning as usize];

    let part_idx = if c.get_prob_branchy(VP8_MBSPLIT_PROB[0]) != 0 {
        if c.get_prob_branchy(VP8_MBSPLIT_PROB[1]) != 0 {
            SPLITMVMODE_16X8 + c.get_prob(VP8_MBSPLIT_PROB[2]) as u8
        } else {
            SPLITMVMODE_8X8
        }
    } else {
        SPLITMVMODE_4X4
    };

    let num = usize::from(VP8_MBSPLIT_COUNT[part_idx as usize]);
    let mbsplits_cur = &VP8_MBSPLITS[part_idx as usize];
    let firstidx = &VP8_MBFIRSTIDX[part_idx as usize];
    mb.partitioning = part_idx;

    for n in 0..num {
        let k = usize::from(firstidx[n]);
        let left_mv = if k & 3 == 0 {
            left.bmv[usize::from(mbsplits_left[k + 3])]
        } else {
            mb.bmv[usize::from(mbsplits_cur[k - 1])]
        };
        let above_mv = if k <= 3 {
            top.bmv[usize::from(mbsplits_top[k + 12])]
        } else {
            mb.bmv[usize::from(mbsplits_cur[k - 4])]
        };

        let submv_prob = get_submv_prob(left_mv, above_mv);

        if c.get_prob_branchy(submv_prob[0]) != 0 {
            if c.get_prob_branchy(submv_prob[1]) != 0 {
                if c.get_prob_branchy(submv_prob[2]) != 0 {
                    mb.bmv[n].y = mb
                        .mv
                        .y
                        .wrapping_add(read_mv_component(c, &mvc[0]) as i16);
                    mb.bmv[n].x = mb
                        .mv
                        .x
                        .wrapping_add(read_mv_component(c, &mvc[1]) as i16);
                } else {
                    mb.bmv[n] = Mv::default();
                }
            } else {
                mb.bmv[n] = above_mv;
            }
        } else {
            mb.bmv[n] = left_mv;
        }
    }
    num
}

#[allow(clippy::too_many_arguments)]
fn decode_mvs(
    c: &mut VpxRangeCoder,
    mv_bounds: &MvBounds,
    mb: &mut Macroblock,
    left: &Macroblock,
    top: &Macroblock,
    topleft: &Macroblock,
    sign_bias: &[i8; 4],
    mvc: &[[u8; 19]; 2],
) {
    let cur_sign_bias = sign_bias[mb.ref_frame as usize];
    let mut near_mv = [Mv::default(); 4];
    let mut cnt = [0u8; 4];
    let mut idx = 0usize;

    let edges = [top, left, topleft];
    for (n, edge) in edges.iter().enumerate() {
        let edge_ref = edge.ref_frame as usize;
        if edge_ref != FRAME_CURRENT {
            let mut mv = edge.mv;
            if mv.to_u32() != 0 {
                if cur_sign_bias != sign_bias[edge_ref] {
                    mv = mv.swar_negate();
                }
                if n == 0 || mv != near_mv[idx] {
                    idx += 1;
                    near_mv[idx] = mv;
                }
                cnt[idx] += 1 + u8::from(n != 2);
            } else {
                cnt[0] += 1 + u8::from(n != 2);
            }
        }
    }

    mb.partitioning = SPLITMVMODE_NONE;
    if c.get_prob_branchy(VP8_MODE_CONTEXTS[cnt[0] as usize][0] as u8) != 0 {
        mb.mode = MVMODE_MV;

        if cnt[3] != 0 && near_mv[1].to_u32() == near_mv[1 + 2].to_u32() {
            cnt[1] += 1;
        }
        if cnt[2] > cnt[1] {
            cnt.swap(1, 2);
            near_mv.swap(1, 2);
        }

        if c.get_prob_branchy(VP8_MODE_CONTEXTS[cnt[1] as usize][1] as u8) != 0 {
            if c.get_prob_branchy(VP8_MODE_CONTEXTS[cnt[2] as usize][2] as u8) != 0 {
                let sel = usize::from(cnt[1] >= cnt[0]);
                clamp_mv(mv_bounds, &mut mb.mv, near_mv[sel]);
                cnt[3] = ((u8::from(left.mode == MVMODE_SPLIT)
                    + u8::from(top.mode == MVMODE_SPLIT))
                    * 2)
                    + u8::from(topleft.mode == MVMODE_SPLIT);
                if c.get_prob_branchy(VP8_MODE_CONTEXTS[cnt[3] as usize][3] as u8) != 0 {
                    mb.mode = MVMODE_SPLIT;
                    let num = decode_splitmvs(c, mvc, mb, left, top);
                    mb.mv = mb.bmv[num - 1];
                } else {
                    mb.mv.y = mb.mv.y.wrapping_add(read_mv_component(c, &mvc[0]) as i16);
                    mb.mv.x = mb.mv.x.wrapping_add(read_mv_component(c, &mvc[1]) as i16);
                    mb.bmv[0] = mb.mv;
                }
            } else {
                clamp_mv(mv_bounds, &mut mb.mv, near_mv[2]);
                mb.bmv[0] = mb.mv;
            }
        } else {
            clamp_mv(mv_bounds, &mut mb.mv, near_mv[1]);
            mb.bmv[0] = mb.mv;
        }
    } else {
        mb.mode = MVMODE_ZERO;
        mb.mv = Mv::default();
        mb.bmv[0] = mb.mv;
    }
}

fn decode_intra4x4_modes(
    c: &mut VpxRangeCoder,
    mb: &mut Macroblock,
    top_intra: &[u8; 4],
    left: &mut [u8; 4],
    keyframe: bool,
) {
    let mut intra4x4 = [0u8; 16];
    let mut top = *top_intra;
    if keyframe {
        for y in 0..4 {
            for x in 0..4 {
                let ctx = &VP8_PRED4X4_PROB_INTRA[top[x] as usize][left[y] as usize];
                let mode = c.get_tree(&VP8_PRED4X4_TREE, ctx) as u8;
                left[y] = mode;
                top[x] = mode;
                intra4x4[y * 4 + x] = mode;
            }
        }
    } else {
        for slot in intra4x4.iter_mut() {
            *slot = c.get_tree(&VP8_PRED4X4_TREE, &VP8_PRED4X4_PROB_INTER) as u8;
        }
    }
    mb.intra4x4_pred_mode_mb = intra4x4;
    mb.intra4x4_pred_mode_top = top;
}

#[allow(clippy::too_many_arguments)]
fn decode_mb_mode(
    c: &mut VpxRangeCoder,
    segmentation: &Segmentation,
    prob: &ProbTables,
    keyframe: bool,
    mbskip_enabled: bool,
    segment_slot: &mut u8,
    prev_segment: Option<u8>,
    left: &Macroblock,
    top: &Macroblock,
    topleft: &Macroblock,
    left_intra4x4: &mut [u8; 4],
    mv_bounds: &MvBounds,
    sign_bias: &[i8; 4],
) -> Macroblock {
    let mut mb = Macroblock::default();

    let mut segment = *segment_slot;
    if segmentation.update_map != 0 {
        let bit = c.get_prob(prob.segmentid[0]);
        segment = c.get_prob(prob.segmentid[1 + bit as usize]) as u8 + 2 * bit as u8;
    } else if segmentation.enabled != 0 {
        segment = prev_segment.unwrap_or(segment);
    }
    *segment_slot = segment;
    mb.segment = segment;

    mb.skip = if mbskip_enabled {
        c.get_prob(prob.mbskip) as u8
    } else {
        0
    };

    if keyframe {
        mb.mode = c.get_tree(&VP8_PRED16X16_TREE_INTRA, &VP8_PRED16X16_PROB_INTRA) as u8;
        if mb.mode == MODE_I4x4 {
            decode_intra4x4_modes(c, &mut mb, &top.intra4x4_pred_mode_top, left_intra4x4, true);
        } else {
            let modes = VP8_PRED4X4_MODE[mb.mode as usize];
            mb.intra4x4_pred_mode_top = [modes; 4];
            *left_intra4x4 = [modes; 4];
        }
        mb.chroma_pred_mode = c.get_tree(&VP8_PRED8X8C_TREE, &VP8_PRED8X8C_PROB_INTRA) as u8;
        mb.ref_frame = FRAME_CURRENT as u8;
    } else if c.get_prob_branchy(prob.intra) != 0 {
        // inter MB, 16.2
        if c.get_prob_branchy(prob.last) != 0 {
            mb.ref_frame = if c.get_prob(prob.golden) != 0 {
                FRAME_ALTREF as u8
            } else {
                FRAME_GOLDEN as u8
            };
        } else {
            mb.ref_frame = FRAME_PREVIOUS as u8;
        }
        // motion vectors, 16.3
        decode_mvs(c, mv_bounds, &mut mb, left, top, topleft, sign_bias, &prob.mvc);
    } else {
        // intra MB, 16.1
        mb.mode = c.get_tree(&VP8_PRED16X16_TREE_INTER, &prob.pred16x16) as u8;
        if mb.mode == MODE_I4x4 {
            decode_intra4x4_modes(c, &mut mb, &top.intra4x4_pred_mode_top, left_intra4x4, false);
        }
        mb.chroma_pred_mode = c.get_tree(&VP8_PRED8X8C_TREE, &prob.pred8x8c) as u8;
        mb.ref_frame = FRAME_CURRENT as u8;
        mb.partitioning = SPLITMVMODE_NONE;
        mb.bmv[0] = Mv::default();
    }

    mb
}

// ============================================================================
// Frame-header helpers (vp8.c)
// ============================================================================

fn parse_segment_info(c: &mut VpxRangeCoder, seg: &mut Segmentation, prob: &mut ProbTables) {
    seg.update_map = c.get_bool() as u8;
    seg.update_feature_data = c.get_bool() as u8;

    if seg.update_feature_data != 0 {
        seg.absolute_vals = c.get_bool() as u8;
        for i in 0..4 {
            seg.base_quant[i] = c.get_sint(7) as i8;
        }
        for i in 0..4 {
            seg.filter_level[i] = c.get_sint(6) as i8;
        }
    }
    if seg.update_map != 0 {
        for i in 0..3 {
            prob.segmentid[i] = if c.get_bool() != 0 {
                c.get_uint(8) as u8
            } else {
                255
            };
        }
    }
}

fn update_lf_deltas(c: &mut VpxRangeCoder, lf: &mut LfDelta) {
    for i in 0..4 {
        if c.get_bool() != 0 {
            lf.ref_delta[i] = c.get_uint(6) as i8;
            if c.get_bool() != 0 {
                lf.ref_delta[i] = -lf.ref_delta[i];
            }
        }
    }
    for i in MODE_I4x4 as usize..=MVMODE_SPLIT as usize {
        if c.get_bool() != 0 {
            lf.mode[i] = c.get_uint(6) as i8;
            if c.get_bool() != 0 {
                lf.mode[i] = -lf.mode[i];
            }
        }
    }
}

fn get_quants(
    c: &mut VpxRangeCoder,
    seg: &Segmentation,
    quant: &mut QuantRaw,
    qmat: &mut [QMat; 4],
) {
    quant.yac_qi = c.get_uint(7);
    quant.ydc_delta = c.get_sint(4);
    quant.y2dc_delta = c.get_sint(4);
    quant.y2ac_delta = c.get_sint(4);
    quant.uvdc_delta = c.get_sint(4);
    quant.uvac_delta = c.get_sint(4);

    for i in 0..4 {
        let base_qi = if seg.enabled != 0 {
            let mut b = i32::from(seg.base_quant[i]);
            if seg.absolute_vals == 0 {
                b += quant.yac_qi;
            }
            b
        } else {
            quant.yac_qi
        };

        qmat[i].luma_qmul[0] =
            i16::from(VP8_DC_QLOOKUP[clip_uintp2(base_qi + quant.ydc_delta, 7) as usize]);
        qmat[i].luma_qmul[1] =
            VP8_AC_QLOOKUP[clip_uintp2(base_qi, 7) as usize] as i16;
        qmat[i].luma_dc_qmul[0] =
            i16::from(VP8_DC_QLOOKUP[clip_uintp2(base_qi + quant.y2dc_delta, 7) as usize]) * 2;
        qmat[i].luma_dc_qmul[1] = ((i32::from(VP8_AC_QLOOKUP
            [clip_uintp2(base_qi + quant.y2ac_delta, 7) as usize])
            * 101581)
            >> 16) as i16;
        qmat[i].chroma_qmul[0] =
            i16::from(VP8_DC_QLOOKUP[clip_uintp2(base_qi + quant.uvdc_delta, 7) as usize]);
        qmat[i].chroma_qmul[1] =
            VP8_AC_QLOOKUP[clip_uintp2(base_qi + quant.uvac_delta, 7) as usize] as i16;

        qmat[i].luma_dc_qmul[1] = qmat[i].luma_dc_qmul[1].max(8);
        qmat[i].chroma_qmul[0] = qmat[i].chroma_qmul[0].min(132);
    }
}

fn ref_to_update(c: &mut VpxRangeCoder, update: bool, reference: usize) -> i32 {
    if update {
        return FRAME_CURRENT as i32;
    }
    match c.get_uint(2) {
        1 => FRAME_PREVIOUS as i32,
        2 => {
            if reference == FRAME_GOLDEN {
                FRAME_ALTREF as i32
            } else {
                FRAME_GOLDEN as i32
            }
        }
        _ => FRAME_NONE,
    }
}

fn update_refs(c: &mut VpxRangeCoder, update_golden: &mut i32, update_altref: &mut i32) {
    let ug = c.get_bool() != 0;
    let ua = c.get_bool() != 0;
    *update_golden = ref_to_update(c, ug, FRAME_GOLDEN);
    *update_altref = ref_to_update(c, ua, FRAME_ALTREF);
}

fn update_probability_tables(c: &mut VpxRangeCoder, prob: &mut ProbTables) {
    for i in 0..4 {
        for j in 0..8 {
            for k in 0..3 {
                for l in 0..11 {
                    if c.get_prob_branchy(FF_VP8_TOKEN_UPDATE_PROBS[i][j][k][l]) != 0 {
                        let p = c.get_uint(8) as u8;
                        let mut m = 0;
                        while VP8_COEFF_BAND_INDEXES[j][m] >= 0 {
                            prob.token[i][VP8_COEFF_BAND_INDEXES[j][m] as usize][k][l] = p;
                            m += 1;
                        }
                    }
                }
            }
        }
    }
}

fn update_pred16x16_pred8x8_mvc(c: &mut VpxRangeCoder, prob: &mut ProbTables) {
    if c.get_bool() != 0 {
        for i in 0..4 {
            prob.pred16x16[i] = c.get_uint(8) as u8;
        }
    }
    if c.get_bool() != 0 {
        for i in 0..3 {
            prob.pred8x8c[i] = c.get_uint(8) as u8;
        }
    }
    for i in 0..2 {
        for j in 0..19 {
            if c.get_prob_branchy(VP8_MV_UPDATE_PROB[i][j]) != 0 {
                prob.mvc[i][j] = c.get_nn() as u8;
            }
        }
    }
}

// ============================================================================
// Decoder state
// ============================================================================

struct Vp8State {
    keyframe: bool,
    profile: u8,
    invisible: bool,
    colorspace: u8,
    fullrange: u8,
    segmentation: Segmentation,
    filter: FilterHeader,
    lf_delta: LfDelta,
    prob: [ProbTables; 2],
    qmat: [QMat; 4],
    quant: QuantRaw,
    sign_bias: [i8; 4],
    update_last: bool,
    update_golden: i32,
    update_altref: i32,
    update_probabilities: bool,
    mbskip_enabled: bool,
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,
    allocated: bool,
    frames: [Option<Rc<FrameBuf>>; 4],
    macroblocks: Vec<Macroblock>,
    intra4x4_pred_mode_left: [u8; 4],
    top_nnz: Vec<[u8; 9]>,
    top_border: Vec<u8>,
    deblock_filter: bool,
}

impl Default for Vp8State {
    fn default() -> Self {
        let s = Self {
            keyframe: false,
            profile: 0,
            invisible: false,
            colorspace: 0,
            fullrange: 0,
            segmentation: Segmentation::default(),
            filter: FilterHeader::default(),
            lf_delta: LfDelta::default(),
            prob: [ProbTables::default(), ProbTables::default()],
            qmat: [QMat::default(); 4],
            quant: QuantRaw::default(),
            sign_bias: [0; 4],
            update_last: false,
            update_golden: FRAME_NONE,
            update_altref: FRAME_NONE,
            update_probabilities: true,
            mbskip_enabled: false,
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            allocated: false,
            frames: Default::default(),
            macroblocks: Vec::new(),
            intra4x4_pred_mode_left: [0; 4],
            top_nnz: Vec::new(),
            top_border: Vec::new(),
            deblock_filter: false,
        };
        // vp78_decode_init: scan is the fixed zigzag for VP8.
        s
    }
}

impl Vp8State {
    fn flush_frames(&mut self) {
        for f in &mut self.frames {
            *f = None;
        }
    }

    fn alloc_buffers(&mut self) {
        let stride = self.mb_width + 2;
        self.macroblocks = vec![Macroblock::default(); stride * (self.mb_height + 2)];
        self.top_nnz = vec![[0u8; 9]; self.mb_width];
        self.top_border = vec![0u8; (self.mb_width + 1) * 32];
        self.allocated = true;
    }
}

fn make_output_frame(
    cur: &FrameBuf,
    width: usize,
    height: usize,
    pts: i64,
    duration: i64,
    time_base: rustmpeg_util::AVRational,
) -> AVFrame {
    let cw = (width + 1) / 2;
    let ch = (height + 1) / 2;
    let mut frame = AVFrame::new();
    frame.format = AV_PIX_FMT_YUV420P;
    frame.width = width as i32;
    frame.height = height as i32;
    frame.pts = pts;
    frame.pkt_duration = duration;
    frame.time_base = time_base;

    let dims = [(width, height), (cw, ch), (cw, ch)];
    for (pi, (pw, ph)) in dims.iter().enumerate() {
        let src = match pi {
            0 => &cur.y,
            1 => &cur.u,
            _ => &cur.v,
        };
        let mut out = Vec::with_capacity(pw * ph);
        for y in 0..*ph {
            let row = src.idx(0, y as isize);
            out.extend_from_slice(&src.data[row..row + *pw]);
        }
        frame.buf[pi] = Some(AVBuffer::from_bytes(&out));
        frame.data_offset[pi] = 0;
        frame.linesize[pi] = *pw as i32;
    }
    frame
}

// ============================================================================
// Frame decode (vp8.c vp78_decode_frame, single-threaded VP8 path)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn decode_packet(
    s: &mut Vp8State,
    pkt: &[u8],
    pts: i64,
    duration: i64,
    time_base: rustmpeg_util::AVRational,
) -> Result<Option<AVFrame>, i32> {
    if pkt.len() < 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    let keyframe = pkt[0] & 1 == 0;
    let profile = (pkt[0] >> 1) & 7;
    let invisible = pkt[0] & 0x10 == 0;
    let header_size =
        (u32::from(pkt[0]) | (u32::from(pkt[1]) << 8) | (u32::from(pkt[2]) << 16)) >> 5;
    let mut pos = 3usize;

    s.keyframe = keyframe;
    s.profile = profile;
    s.invisible = invisible;

    if header_size as i64 > pkt.len() as i64 - 3 - 7 * i64::from(keyframe) {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut width = s.width as i32;
    let mut height = s.height as i32;

    if keyframe {
        if pkt[3] != 0x9d || pkt[4] != 0x01 || pkt[5] != 0x2a {
            return Err(AVERROR_INVALIDDATA);
        }
        width = (i32::from(pkt[6]) | (i32::from(pkt[7]) << 8)) & 0x3fff;
        height = (i32::from(pkt[8]) | (i32::from(pkt[9]) << 8)) & 0x3fff;
        pos += 7;

        s.update_golden = FRAME_CURRENT as i32;
        s.update_altref = FRAME_CURRENT as i32;
        s.prob[0].reset_token();
        s.prob[0].pred16x16 = VP8_PRED16X16_PROB_INTER;
        s.prob[0].pred8x8c = VP8_PRED8X8C_PROB_INTER;
        s.prob[0].mvc = VP8_MV_DEFAULT_PROB;
        s.segmentation = Segmentation::default();
        s.lf_delta = LfDelta::default();
    }

    let mut c = VpxRangeCoder::new(pkt, pos, header_size as usize)?;
    pos += header_size as usize;

    if keyframe {
        s.colorspace = c.get_bool() as u8;
        s.fullrange = c.get_bool() as u8;
    }

    s.segmentation.enabled = c.get_bool() as u8;
    if s.segmentation.enabled != 0 {
        parse_segment_info(&mut c, &mut s.segmentation, &mut s.prob[0]);
    } else {
        s.segmentation.update_map = 0;
    }

    s.filter.simple = c.get_bool() as u8;
    s.filter.level = c.get_uint(6) as u8;
    s.filter.sharpness = c.get_uint(3) as u8;

    s.lf_delta.enabled = c.get_bool() as u8;
    if s.lf_delta.enabled != 0 {
        s.lf_delta.update = c.get_bool() as u8;
        if s.lf_delta.update != 0 {
            update_lf_deltas(&mut c, &mut s.lf_delta);
        }
    }

    // setup_partitions
    let num_coeff_partitions = 1usize << c.get_uint(2);
    let sizes_pos = pos;
    if (pkt.len() as i64) - (pos as i64) - 3 * (num_coeff_partitions as i64 - 1) < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    pos += 3 * (num_coeff_partitions - 1);
    let mut coeff_coders: Vec<VpxRangeCoder> = Vec::with_capacity(num_coeff_partitions);
    for i in 0..num_coeff_partitions - 1 {
        let size = usize::from(pkt[sizes_pos + 3 * i])
            | (usize::from(pkt[sizes_pos + 3 * i + 1]) << 8)
            | (usize::from(pkt[sizes_pos + 3 * i + 2]) << 16);
        if pkt.len() - pos < size {
            return Err(AVERROR_INVALIDDATA);
        }
        coeff_coders.push(VpxRangeCoder::new(pkt, pos, size)?);
        pos += size;
    }
    coeff_coders.push(VpxRangeCoder::new(pkt, pos, pkt.len() - pos)?);

    if width <= 0 || height <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mb_width = ((width + 15) / 16) as usize;
    let mb_height = ((height + 15) / 16) as usize;

    if s.width != width as usize
        || s.height != height as usize
        || s.mb_width != mb_width
        || s.mb_height != mb_height
        || !s.allocated
    {
        s.flush_frames();
        s.width = width as usize;
        s.height = height as usize;
        s.mb_width = mb_width;
        s.mb_height = mb_height;
        s.alloc_buffers();
    }

    get_quants(&mut c, &s.segmentation, &mut s.quant, &mut s.qmat);

    if !keyframe {
        let mut ug = s.update_golden;
        let mut ua = s.update_altref;
        update_refs(&mut c, &mut ug, &mut ua);
        s.update_golden = ug;
        s.update_altref = ua;
        s.sign_bias[FRAME_GOLDEN] = c.get_bool() as i8;
        s.sign_bias[FRAME_ALTREF] = c.get_bool() as i8;
    }

    s.update_probabilities = c.get_bool() != 0;
    if !s.update_probabilities {
        s.prob[1] = s.prob[0].clone();
    }
    s.update_last = keyframe || c.get_bool() != 0;

    update_probability_tables(&mut c, &mut s.prob[0]);

    s.mbskip_enabled = c.get_bool() != 0;
    if s.mbskip_enabled {
        s.prob[0].mbskip = c.get_uint(8) as u8;
    }

    if !keyframe {
        s.prob[0].intra = c.get_uint(8) as u8;
        s.prob[0].last = c.get_uint(8) as u8;
        s.prob[0].golden = c.get_uint(8) as u8;
        update_pred16x16_pred8x8_mvc(&mut c, &mut s.prob[0]);
    }

    s.deblock_filter = s.filter.level != 0;


    let prev_frame = s.frames[FRAME_CURRENT].clone();

    if !keyframe
        && (s.frames[FRAME_PREVIOUS].is_none()
            || s.frames[FRAME_GOLDEN].is_none()
            || s.frames[FRAME_ALTREF].is_none())
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut cur = FrameBuf {
        y: Plane::new(mb_width * 16, mb_height * 16),
        u: Plane::new(mb_width * 8, mb_height * 8),
        v: Plane::new(mb_width * 8, mb_height * 8),
        seg_map: vec![0u8; mb_width * mb_height],
    };

    // vp78_decode_frame buffer preparation
    let mb_stride = mb_width + 2;
    for m in s.macroblocks[0..mb_stride].iter_mut() {
        *m = Macroblock::default();
    }
    for t in s.top_nnz.iter_mut() {
        *t = [0; 9];
    }
    if keyframe {
        for x in 0..mb_width {
            s.macroblocks[x + 1].intra4x4_pred_mode_top = [DC_PRED; 4];
        }
    }

    let simple = s.filter.simple != 0;
    let deblock = s.deblock_filter;
    let table = if profile == 0 {
        McTable::Epel
    } else {
        McTable::Bilinear
    };
    let mut td = ThreadData::default();
    let mut emu = [0u8; 21 * EDGE_EMU_LINESIZE];
    let mut strengths = vec![FilterStrength::default(); mb_width];

    for mb_y in 0..mb_height {
        s.intra4x4_pred_mode_left = [DC_PRED; 4];
        td.left_nnz = [0; 9];
        let row_start = (mb_y + 1) * mb_stride;
        s.macroblocks[row_start - 1] = Macroblock::default();
        let mut mv_min_x = -MV_MARGIN;
        let mut mv_max_x = (((mb_width - 1) << 6) as i32) + MV_MARGIN;
        let mv_min_y = -MV_MARGIN - 64 * mb_y as i32;
        let mv_max_y = (((mb_height - 1) << 6) as i32) + MV_MARGIN - 64 * mb_y as i32;

        for mb_x in 0..mb_width {
            if c.is_end() {
                return Err(AVERROR_INVALIDDATA);
            }
            let mb_xy = mb_y * mb_width + mb_x;
            let idx = row_start + mb_x + 1;
            let left = s.macroblocks[idx - 1];
            let top = s.macroblocks[idx - mb_stride];
            let topleft = s.macroblocks[idx - mb_stride - 1];
            let mv_bounds = MvBounds {
                min: (mv_min_x, mv_min_y),
                max: (mv_max_x, mv_max_y),
            };
            let prev_seg = prev_frame.as_ref().map(|f| f.seg_map[mb_xy]);
            let top = top;
            let mut seg = cur.seg_map[mb_xy];
            let mut mb = decode_mb_mode(
                &mut c,
                &s.segmentation,
                &s.prob[0],
                keyframe,
                s.mbskip_enabled,
                &mut seg,
                prev_seg,
                &left,
                &top,
                &topleft,
                &mut s.intra4x4_pred_mode_left,
                &mv_bounds,
                &s.sign_bias,
            );
            cur.seg_map[mb_xy] = seg;

            if mb.skip == 0 {
                let cidx = mb_y & (num_coeff_partitions - 1);
                if coeff_coders[cidx].is_end() {
                    return Err(AVERROR_INVALIDDATA);
                }
                decode_mb_coeffs(
                    &mut coeff_coders[cidx],
                    &s.prob[0],
                    &s.qmat[mb.segment as usize],
                    &mut mb,
                    &mut td,
                    &mut s.top_nnz[mb_x],
                );
            }

            s.macroblocks[idx] = mb;


            if mb.mode <= MODE_I4x4 {
                intra_predict(
                    &mut cur,
                    &mut s.top_border,
                    &mb,
                    mb_x,
                    mb_y,
                    mb_width,
                    deblock,
                    simple,
                    &mut td,
                );
            } else {
                inter_predict(
                    &mut cur,
                    &s.frames,
                    &mb,
                    mb_x,
                    mb_y,
                    mb_width,
                    mb_height,
                    table,
                    profile,
                    &mut emu,
                );
            }

            if mb.skip == 0 {
                idct_mb(&mut cur, &mb, &mut td, mb_x, mb_y);
            } else {                for k in 0..8 {
                    td.left_nnz[k] = 0;
                    s.top_nnz[mb_x][k] = 0;
                }
                if mb.mode != MODE_I4x4 && mb.mode != MVMODE_SPLIT {
                    td.left_nnz[8] = 0;
                    s.top_nnz[mb_x][8] = 0;
                }
            }

            if deblock {
                strengths[mb_x] =
                    filter_level_for_mb(&s.segmentation, &s.filter, &s.lf_delta, &mb, keyframe);
            }

            mv_min_x -= 64;
            mv_max_x -= 64;
        }

        if deblock {
            for mb_x in 0..mb_width {
                backup_mb_border(&mut s.top_border, &cur, mb_x, mb_y, simple);
                if simple {
                    filter_mb_simple(&mut cur, &strengths[mb_x], mb_x, mb_y);
                } else {
                    filter_mb(&mut cur, &strengths[mb_x], mb_x, mb_y, keyframe);
                }
            }
        }
    }

    let cur = Rc::new(cur);
    let mut next: [Option<Rc<FrameBuf>>; 4] = Default::default();
    next[FRAME_CURRENT] = Some(cur.clone());
    let pick = |idx: i32, cur: &Rc<FrameBuf>, frames: &[Option<Rc<FrameBuf>>; 4]| {
        if idx as usize == FRAME_CURRENT {
            Some(cur.clone())
        } else {
            frames[idx as usize].clone()
        }
    };
    next[FRAME_ALTREF] = if s.update_altref != FRAME_NONE {
        pick(s.update_altref, &cur, &s.frames)
    } else {
        s.frames[FRAME_ALTREF].clone()
    };
    next[FRAME_GOLDEN] = if s.update_golden != FRAME_NONE {
        pick(s.update_golden, &cur, &s.frames)
    } else {
        s.frames[FRAME_GOLDEN].clone()
    };
    next[FRAME_PREVIOUS] = if s.update_last {
        Some(cur.clone())
    } else {
        s.frames[FRAME_PREVIOUS].clone()
    };
    s.frames = next;

    if !s.update_probabilities {
        s.prob[0] = s.prob[1].clone();
    }

    if s.invisible {
        return Ok(None);
    }
    Ok(Some(make_output_frame(
        &cur, s.width, s.height, pts, duration, time_base,
    )))
}

// ============================================================================
// Public decoder
// ============================================================================

/// VP8 decoder (`AV_CODEC_ID_VP8`).
pub struct Vp8Decoder {
    s: Vp8State,
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    actually_webp: bool,
}

impl Default for Vp8Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp8Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: Vp8State::default(),
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            actually_webp: false,
        }
    }

    /// Visible dimensions of the last decoded frame `(width, height)`.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.s.width, self.s.height)
    }
}

impl Decoder for Vp8Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.s = Vp8State::default();
        self.queue.clear();
        self.flushed = false;
        self.actually_webp = par.codec_tag == u32::from_le_bytes(*b"WEBP");
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.flushed = false;
                if self.actually_webp && !self.s.keyframe {
                    // WebP is intra-only; the next packet's keyframe bit is
                    // checked inside decode_packet.
                }
                let frame = decode_packet(&mut self.s, pkt.data(), pkt.pts, pkt.duration, pkt.time_base)?;
                if let Some(f) = frame {
                    self.queue.push_back(f);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            Ok(f)
        } else if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.s.flush_frames();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP8
    }

    fn name(&self) -> &'static str {
        "vp8"
    }
}
