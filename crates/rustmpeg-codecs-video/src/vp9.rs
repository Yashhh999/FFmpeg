//! VP9 decoder.
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1:
//!   libavcodec/vp9.c            (frame header parsing, tile setup/decoding,
//!                                loop filter scheduling, reference management)
//!   libavcodec/vp9block.c       (mode info, coefficient tokens, edge masks)
//!   libavcodec/vp9mvs.c         (motion vector prediction)
//!   libavcodec/vp9recon.c       (intra/inter reconstruction, transform add)
//!   libavcodec/vp9dsp_template.c (intra predictors, inverse transforms,
//!                                loop filter kernels, motion compensation)
//!   libavcodec/vp9lpf.c        (loop filter driver)
//!   libavcodec/vp9data.c/.h    (static tables, see `vp9_tables.rs`)
//!   libavcodec/vpx_rac.h + vp89_rac.h (boolean arithmetic decoder)
//!
//! Supported: profile 0, 8-bit, 4:2:0 streams; key frames and inter frames
//! (single reference and compound reconstruction, MV prediction, subpel MC,
//! segmentation, loop filter, all block/transform sizes, lossless WHT,
//! superframe parsing, multiple tiles).
//!
//! Pixel-exact against the FFmpeg 9.1 reference on every YUV420 plane of
//! every frame for all VP9 oracle fixtures: key frames (64x48, odd 66x50,
//! lossless), inter frames (`-g 5`, a 2 s `-g 10` stream, a scene-cut stream,
//! `-frame-parallel 0` probability adaptation, error-resilient and lossless
//! inter frames, 320x192 and 640x360 multi-tile streams).
//!
//! Limits (rejected or documented):
//!   * other profiles/bit depths/chroma subsampling -> AVERROR_PATCHWELCOME
//!   * show_existing_frame -> AVERROR_PATCHWELCOME
//!   * scaled reference frames -> AVERROR_PATCHWELCOME
//!
//! Single-threaded: the output is bit-identical to FFmpeg's C reference
//! (threading only reorders work).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

#[path = "vp9_tables.rs"]
mod tables;
use tables::*;

// ============================================================================
// Constants (vp9.h, vp9shared.h, vp9dec.h)
// ============================================================================

// enum TxfmMode
pub const TX_4X4: usize = 0;
pub const TX_8X8: usize = 1;
pub const TX_16X16: usize = 2;
pub const TX_32X32: usize = 3;
pub const TX_SWITCHABLE: usize = 4;

// enum TxfmType
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TxfmType {
    DCT_DCT,
    DCT_ADST,
    ADST_DCT,
    ADST_ADST,
}

// enum IntraPredMode
pub const VERT_PRED: u8 = 0;
pub const HOR_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DIAG_DOWN_LEFT_PRED: u8 = 3;
pub const DIAG_DOWN_RIGHT_PRED: u8 = 4;
pub const VERT_RIGHT_PRED: u8 = 5;
pub const HOR_DOWN_PRED: u8 = 6;
pub const VERT_LEFT_PRED: u8 = 7;
pub const HOR_UP_PRED: u8 = 8;
pub const TM_VP8_PRED: u8 = 9;
pub const LEFT_DC_PRED: u8 = 10;
pub const TOP_DC_PRED: u8 = 11;
pub const DC_128_PRED: u8 = 12;
pub const DC_127_PRED: u8 = 13;
pub const DC_129_PRED: u8 = 14;

// enum FilterMode
pub const FILTER_8TAP_SMOOTH: usize = 0;
pub const FILTER_8TAP_REGULAR: usize = 1;
pub const FILTER_8TAP_SHARP: usize = 2;
pub const FILTER_BILINEAR: usize = 3;
pub const FILTER_SWITCHABLE: usize = 4;

// enum BlockPartition (vp9shared.h)
pub const PARTITION_NONE: usize = 0;
pub const PARTITION_H: usize = 1;
pub const PARTITION_V: usize = 2;
pub const PARTITION_SPLIT: usize = 3;

// enum BlockLevel
pub const BL_64X64: usize = 0;
pub const BL_32X32: usize = 1;
pub const BL_16X16: usize = 2;
pub const BL_8X8: usize = 3;

// enum BlockSize
pub const BS_64x64: usize = 0;
pub const BS_64x32: usize = 1;
pub const BS_32x64: usize = 2;
pub const BS_32x32: usize = 3;
pub const BS_32x16: usize = 4;
pub const BS_16x32: usize = 5;
pub const BS_16x16: usize = 6;
pub const BS_16x8: usize = 7;
pub const BS_8x16: usize = 8;
pub const BS_8x8: usize = 9;
pub const BS_8x4: usize = 10;
pub const BS_4x8: usize = 11;
pub const BS_4x4: usize = 12;

// enum InterPredMode
pub const NEARESTMV: u8 = 10;
pub const NEARMV: u8 = 11;
pub const ZEROMV: u8 = 12;
pub const NEWMV: u8 = 13;

// enum CompPredMode
pub const PRED_SINGLEREF: usize = 0;
pub const PRED_COMPREF: usize = 1;
pub const PRED_SWITCHABLE: usize = 2;

const VP9_SYNCCODE: u32 = 0x498342;

/// Guard pixels around every plane.  C VP9 relies on the frame buffer's
/// allocation padding for block overhangs and loop filter reach; this port
/// keeps an explicit margin so all of that stays in bounds.
const PIXEL_MARGIN: usize = 64;

// ============================================================================
// Basic data structures (vp9shared.h / vp9dec.h)
// ============================================================================

/// `VP9mv` - packed `{ int16_t x, y }`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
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

    /// SWAR negation of both components (vp8.c `MV_EDGE_CHECK` style).
    #[allow(dead_code)]
    fn swar_negate(self) -> Self {
        let mv = !self.to_u32();
        let mv = ((mv & 0x7fff_7fff).wrapping_add(0x0001_0001)) ^ (mv & 0x8000_8000);
        Self::from_u32(mv)
    }
}

/// `VP9mvrefPair`.
#[derive(Clone, Copy, Default)]
#[allow(dead_code)]
pub struct MvrefPair {
    pub mv: [Mv; 2],
    pub ref_: [i8; 2],
}

/// Segment feature data (`VP9BitstreamHeader.segmentation.feat[]`).
#[derive(Clone, Copy)]
pub struct SegFeat {
    pub q_enabled: bool,
    pub lf_enabled: bool,
    pub ref_enabled: bool,
    pub skip_enabled: bool,
    pub ref_val: u8,
    pub q_val: i16,
    pub lf_val: i8,
    pub qmul: [[i16; 2]; 2],
    pub lflvl: [[u8; 2]; 4],
}

impl Default for SegFeat {
    fn default() -> Self {
        Self {
            q_enabled: false,
            lf_enabled: false,
            ref_enabled: false,
            skip_enabled: false,
            ref_val: 0,
            q_val: 0,
            lf_val: 0,
            qmul: [[0; 2]; 2],
            lflvl: [[0; 2]; 4],
        }
    }
}

/// `VP9BitstreamHeader.segmentation`.
#[derive(Clone, Copy)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal: bool,
    pub absolute_vals: bool,
    pub prob: [u8; 7],
    pub pred_prob: [u8; 3],
    pub feat: [SegFeat; 8],
}

impl Default for Segmentation {
    fn default() -> Self {
        Self {
            enabled: false,
            update_map: false,
            temporal: false,
            absolute_vals: false,
            prob: [0; 7],
            pred_prob: [0; 3],
            feat: [SegFeat::default(); 8],
        }
    }
}

/// `VP9BitstreamHeader.lf_delta`.
#[derive(Clone, Copy)]
pub struct LfDelta {
    pub enabled: bool,
    pub updated: bool,
    pub mode: [i8; 2],
    pub ref_: [i8; 4],
}

impl Default for LfDelta {
    fn default() -> Self {
        Self {
            enabled: false,
            updated: false,
            mode: [0; 2],
            ref_: [0; 4],
        }
    }
}

/// `VP9BitstreamHeader.tiling`.
#[derive(Clone, Copy, Default)]
pub struct Tiling {
    pub log2_tile_cols: u32,
    pub log2_tile_rows: u32,
    pub tile_cols: usize,
    pub tile_rows: usize,
}

/// `VP9BitstreamHeader` (persistent per-stream header state).
#[derive(Clone)]
pub struct Header {
    pub profile: u8,
    pub bpp: u8,
    pub keyframe: bool,
    pub invisible: bool,
    pub errorres: bool,
    pub intraonly: bool,
    pub resetctx: u8,
    pub refreshrefmask: u8,
    pub highprecisionmvs: bool,
    pub filtermode: usize,
    pub allowcompinter: bool,
    pub refreshctx: bool,
    pub parallelmode: bool,
    pub framectxid: u8,
    pub use_last_frame_mvs: bool,
    pub refidx: [u8; 3],
    pub signbias: [u8; 3],
    pub fixcompref: u8,
    pub varcompref: [u8; 2],
    pub filter_level: u8,
    pub filter_sharpness: i8,
    pub lf_delta: LfDelta,
    pub yac_qi: u8,
    pub ydc_qdelta: i8,
    pub uvdc_qdelta: i8,
    pub uvac_qdelta: i8,
    pub lossless: bool,
    pub segmentation: Segmentation,
    pub txfmmode: usize,
    pub comppredmode: usize,
    pub tiling: Tiling,
    pub uncompressed_header_size: usize,
    pub compressed_header_size: usize,
}

impl Default for Header {
    fn default() -> Self {
        Self {
            profile: 0,
            bpp: 0,
            keyframe: false,
            invisible: false,
            errorres: false,
            intraonly: false,
            resetctx: 0,
            refreshrefmask: 0,
            highprecisionmvs: false,
            filtermode: FILTER_SWITCHABLE,
            allowcompinter: false,
            refreshctx: false,
            parallelmode: false,
            framectxid: 0,
            use_last_frame_mvs: false,
            refidx: [0; 3],
            signbias: [0; 3],
            fixcompref: 0,
            varcompref: [0; 2],
            filter_level: 0,
            filter_sharpness: -1,
            lf_delta: LfDelta::default(),
            yac_qi: 0,
            ydc_qdelta: 0,
            uvdc_qdelta: 0,
            uvac_qdelta: 0,
            lossless: false,
            segmentation: Segmentation::default(),
            txfmmode: TX_4X4,
            comppredmode: PRED_SINGLEREF,
            tiling: Tiling::default(),
            uncompressed_header_size: 0,
            compressed_header_size: 0,
        }
    }
}

/// `VP9Filter`: per-superblock loop filter strength and edge masks.
#[derive(Clone, Copy)]
pub struct Vp9Filter {
    pub level: [u8; 8 * 8],
    /// `mask[0=y, 1=uv][0=col, 1=row][8 rows][4: 0=16, 1=8, 2=4, 3=inner4]`
    pub mask: [[[[u8; 4]; 8]; 2]; 2],
}

impl Default for Vp9Filter {
    fn default() -> Self {
        Self {
            level: [0; 8 * 8],
            mask: [[[[0; 4]; 8]; 2]; 2],
        }
    }
}

/// `VP9Block`.
#[derive(Clone, Copy)]
pub struct Vp9Block {
    pub seg_id: u8,
    pub intra: u8,
    pub comp: u8,
    pub ref_: [u8; 2],
    pub mode: [u8; 4],
    pub uvmode: u8,
    pub skip: u8,
    pub filter: usize,
    pub mv: [[Mv; 2]; 4],
    pub bs: usize,
    pub tx: usize,
    pub uvtx: usize,
    pub bl: usize,
    pub bp: usize,
}

impl Default for Vp9Block {
    fn default() -> Self {
        Self {
            seg_id: 0,
            intra: 0,
            comp: 0,
            ref_: [0; 2],
            mode: [0; 4],
            uvmode: 0,
            skip: 0,
            filter: 0,
            mv: [[Mv::default(); 2]; 4],
            bs: 0,
            tx: 0,
            uvtx: 0,
            bl: 0,
            bp: 0,
        }
    }
}

/// ProbContext array type used by the probability contexts.
pub type CoefProbs3 = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];

/// `VP9Context.prob_ctx[]`.
#[derive(Clone, Copy)]
pub struct ProbCtx {
    pub p: ProbContext,
    pub coef: CoefProbs3,
}

impl Default for ProbCtx {
    fn default() -> Self {
        Self {
            p: DEFAULT_PROBS,
            coef: DEFAULT_COEF_PROBS,
        }
    }
}

/// `VP9Context.prob` (the current frame's probability model).
#[derive(Clone, Copy)]
pub struct Prob {
    pub p: ProbContext,
    pub coef: [[[[[[u8; 11]; 6]; 6]; 2]; 2]; 4],
}

impl Default for Prob {
    fn default() -> Self {
        Self {
            p: DEFAULT_PROBS,
            coef: [[[[[[0; 11]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

/// `VP9Context.filter_lut`.
#[derive(Clone, Copy)]
pub struct FilterLut {
    pub lim_lut: [u8; 64],
    pub mblim_lut: [u8; 64],
}

impl Default for FilterLut {
    fn default() -> Self {
        Self {
            lim_lut: [0; 64],
            mblim_lut: [0; 64],
        }
    }
}

/// Per-component MV probability counts (`VP9TileData.counts.mv_comp[]`).
#[derive(Clone, Copy)]
pub struct MvCompCounts {
    pub sign: [u32; 2],
    pub classes: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fp: [[u32; 4]; 2],
    pub fp: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

impl Default for MvCompCounts {
    fn default() -> Self {
        Self {
            sign: [0; 2],
            classes: [0; 11],
            class0: [0; 2],
            bits: [[0; 2]; 10],
            class0_fp: [[0; 4]; 2],
            fp: [0; 4],
            class0_hp: [0; 2],
            hp: [0; 2],
        }
    }
}

/// `VP9TileData.counts` (symbol counts for probability adaptation).
#[derive(Clone, Copy)]
pub struct Counts {
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub filter: [[u32; 3]; 4],
    pub mv_mode: [[u32; 4]; 7],
    pub intra: [[u32; 2]; 4],
    pub comp: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub tx32p: [[u32; 4]; 2],
    pub tx16p: [[u32; 3]; 2],
    pub tx8p: [[u32; 2]; 2],
    pub skip: [[u32; 2]; 3],
    pub mv_joint: [u32; 4],
    pub mv_comp: [MvCompCounts; 2],
    pub partition: [[[u32; 4]; 4]; 4],
    pub coef: [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4],
    pub eob: [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4],
}

impl Default for Counts {
    fn default() -> Self {
        Self {
            y_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            filter: [[0; 3]; 4],
            mv_mode: [[0; 4]; 7],
            intra: [[0; 2]; 4],
            comp: [[0; 2]; 5],
            single_ref: [[[0; 2]; 2]; 5],
            comp_ref: [[0; 2]; 5],
            tx32p: [[0; 4]; 2],
            tx16p: [[0; 3]; 2],
            tx8p: [[0; 2]; 2],
            skip: [[0; 2]; 3],
            mv_joint: [0; 4],
            mv_comp: [MvCompCounts::default(); 2],
            partition: [[[0; 4]; 4]; 4],
            coef: [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4],
            eob: [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4],
        }
    }
}

// ============================================================================
// Bit reader (get_bits.h semantics: MSB-first, overread returns zero bits)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    index: usize, // in bits
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, index: 0 }
    }

    /// `get_bits`: reads up to 32 bits MSB-first; past the end reads zeros.
    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.index >> 3;
            let bit = 7 - (self.index & 7);
            let b = if byte < self.data.len() {
                (self.data[byte] >> bit) & 1
            } else {
                0
            };
            v = (v << 1) | u32::from(b);
            self.index += 1;
        }
        v
    }

    fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    /// `get_sbits`: sign-extends from bit n-1.
    fn get_sbits(&mut self, n: u32) -> i32 {
        let v = self.get_bits(n) as i32;
        let shift = 32 - n;
        (v << shift) >> shift
    }

    fn skip_bits(&mut self, n: u32) {
        self.index += n as usize;
    }

    fn bits_count(&self) -> usize {
        self.index
    }

    fn align(&mut self) {
        self.index = (self.index + 7) & !7;
    }
}

/// The sign bit is at the end, not the start, of a bit sequence.
fn get_sbits_inv(gb: &mut BitReader, n: u32) -> i32 {
    let v = gb.get_bits(n) as i32;
    if gb.get_bits1() != 0 { -v } else { v }
}

/// `decode012` (vp8.h).
fn decode012(gb: &mut BitReader) -> u32 {
    let n = gb.get_bits1();
    if n == 0 { 0 } else { gb.get_bits1() + 1 }
}

// ============================================================================
// Boolean arithmetic decoder (vpx_rac.h / vp89_rac.h)
// ============================================================================

/// VP9 range decoder.  `bits` is stored negated exactly like upstream.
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
        // ff_vpx_norm_shift[high]: 8 - bit_length(high), zero for high == 0.
        let shift = if self.high == 0 {
            0
        } else {
            8 - (32 - (self.high as u32).leading_zeros() as i32)
        };
        let mut bits = self.bits;
        let mut code_word = self.code_word;

        self.high <<= shift;
        code_word <<= shift;
        bits += shift;
        if bits >= 0 && self.buffer < self.end {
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

    /// `vpx_rac_get` (equiprobable).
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
// Probability update (vp9.c update_prob)
// ============================================================================

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        return v;
    }
    if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

const INV_MAP_TABLE: [u8; 255] = [
    7, 20, 33, 46, 59, 72, 85, 98, 111, 124, 137, 150, 163, 176, 189, 202, 215, 228, 241, 254, 1,
    2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 78,
    79, 80, 81, 82, 83, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 99, 100, 101, 102,
    103, 104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 138, 139, 140, 141,
    142, 143, 144, 145, 146, 147, 148, 149, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160,
    161, 162, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 177, 178, 179, 180,
    181, 182, 183, 184, 185, 186, 187, 188, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199,
    200, 201, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 216, 217, 218, 219,
    220, 221, 222, 223, 224, 225, 226, 227, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238,
    239, 240, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 253,
];

/// `adapt_prob` (vp9prob.c).
fn adapt_prob(p: &mut u8, ct0: u32, ct1: u32, max_count: u32, update_factor: u32) {
    let ct = ct0 + ct1;
    if ct == 0 {
        return;
    }
    let n = max_count.min(ct);
    let update_factor = (update_factor * n) / max_count;
    let p1 = i32::from(*p);
    let p2 = ((((ct0 as i64) << 8) + i64::from(ct >> 1)) / i64::from(ct)) as i32;
    let p2 = p2.clamp(1, 255);
    *p = (p1 + (((p2 - p1) * update_factor as i32 + 128) >> 8)) as u8;
}

impl DecCtx {
    /// `ff_vp9_adapt_probs` (vp9prob.c).
    fn adapt_probs(&mut self, counts: &Counts) {
        let cidx = self.h.framectxid as usize;
        let uf: u32 = if self.h.keyframe || self.h.intraonly || !self.last_keyframe {
            112
        } else {
            128
        };

        // coefficients
        for i in 0..4 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..6 {
                        for m in 0..6 {
                            if l == 0 && m >= 3 {
                                break;
                            }
                            let pp = &mut self.prob_ctx[cidx].coef[i][j][k][l][m];
                            let e = &counts.eob[i][j][k][l][m];
                            let c = &counts.coef[i][j][k][l][m];
                            adapt_prob(&mut pp[0], e[0], e[1], 24, uf);
                            adapt_prob(&mut pp[1], c[0], c[1] + c[2], 24, uf);
                            adapt_prob(&mut pp[2], c[1], c[2], 24, uf);
                        }
                    }
                }
            }
        }

        let p = &mut self.prob_ctx[cidx].p;
        if self.h.keyframe || self.h.intraonly {
            p.skip = self.prob.p.skip;
            p.tx32p = self.prob.p.tx32p;
            p.tx16p = self.prob.p.tx16p;
            p.tx8p = self.prob.p.tx8p;
            return;
        }

        // skip flag
        for i in 0..3 {
            adapt_prob(&mut p.skip[i], counts.skip[i][0], counts.skip[i][1], 20, 128);
        }

        // intra/inter flag
        for i in 0..4 {
            adapt_prob(&mut p.intra[i], counts.intra[i][0], counts.intra[i][1], 20, 128);
        }

        // comppred flag
        if self.h.comppredmode == PRED_SWITCHABLE {
            for i in 0..5 {
                adapt_prob(&mut p.comp[i], counts.comp[i][0], counts.comp[i][1], 20, 128);
            }
        }

        // reference frames
        if self.h.comppredmode != PRED_SINGLEREF {
            for i in 0..5 {
                adapt_prob(&mut p.comp_ref[i], counts.comp_ref[i][0], counts.comp_ref[i][1], 20, 128);
            }
        }

        if self.h.comppredmode != PRED_COMPREF {
            for i in 0..5 {
                let pp = &mut p.single_ref[i];
                let c = &counts.single_ref[i];
                adapt_prob(&mut pp[0], c[0][0], c[0][1], 20, 128);
                adapt_prob(&mut pp[1], c[1][0], c[1][1], 20, 128);
            }
        }

        // block partitioning
        for i in 0..4 {
            for j in 0..4 {
                let pp = &mut p.partition[i][j];
                let c = &counts.partition[i][j];
                adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
                adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
                adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
            }
        }

        // tx size
        if self.h.txfmmode == TX_SWITCHABLE {
            for i in 0..2 {
                let c16 = &counts.tx16p[i];
                let c32 = &counts.tx32p[i];
                adapt_prob(&mut p.tx8p[i], counts.tx8p[i][0], counts.tx8p[i][1], 20, 128);
                adapt_prob(&mut p.tx16p[i][0], c16[0], c16[1] + c16[2], 20, 128);
                adapt_prob(&mut p.tx16p[i][1], c16[1], c16[2], 20, 128);
                adapt_prob(&mut p.tx32p[i][0], c32[0], c32[1] + c32[2] + c32[3], 20, 128);
                adapt_prob(&mut p.tx32p[i][1], c32[1], c32[2] + c32[3], 20, 128);
                adapt_prob(&mut p.tx32p[i][2], c32[2], c32[3], 20, 128);
            }
        }

        // interpolation filter
        if self.h.filtermode == FILTER_SWITCHABLE {
            for i in 0..4 {
                let pp = &mut p.filter[i];
                let c = &counts.filter[i];
                adapt_prob(&mut pp[0], c[0], c[1] + c[2], 20, 128);
                adapt_prob(&mut pp[1], c[1], c[2], 20, 128);
            }
        }

        // inter modes
        for i in 0..7 {
            let pp = &mut p.mv_mode[i];
            let c = &counts.mv_mode[i];
            adapt_prob(&mut pp[0], c[2], c[1] + c[0] + c[3], 20, 128);
            adapt_prob(&mut pp[1], c[0], c[1] + c[3], 20, 128);
            adapt_prob(&mut pp[2], c[1], c[3], 20, 128);
        }

        // mv joints
        {
            let pp = &mut p.mv_joint;
            let c = &counts.mv_joint;
            adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
        }

        // mv components
        for i in 0..2 {
            adapt_prob(&mut p.mv_comp[i].sign, counts.mv_comp[i].sign[0], counts.mv_comp[i].sign[1], 20, 128);

            let pp = &mut p.mv_comp[i].classes;
            let c = &counts.mv_comp[i].classes;
            let mut sum = c[1] + c[2] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9] + c[10];
            adapt_prob(&mut pp[0], c[0], sum, 20, 128);
            sum -= c[1];
            adapt_prob(&mut pp[1], c[1], sum, 20, 128);
            sum -= c[2] + c[3];
            adapt_prob(&mut pp[2], c[2] + c[3], sum, 20, 128);
            adapt_prob(&mut pp[3], c[2], c[3], 20, 128);
            sum -= c[4] + c[5];
            adapt_prob(&mut pp[4], c[4] + c[5], sum, 20, 128);
            adapt_prob(&mut pp[5], c[4], c[5], 20, 128);
            sum -= c[6];
            adapt_prob(&mut pp[6], c[6], sum, 20, 128);
            adapt_prob(&mut pp[7], c[7] + c[8], c[9] + c[10], 20, 128);
            adapt_prob(&mut pp[8], c[7], c[8], 20, 128);
            adapt_prob(&mut pp[9], c[9], c[10], 20, 128);

            adapt_prob(&mut p.mv_comp[i].class0, counts.mv_comp[i].class0[0], counts.mv_comp[i].class0[1], 20, 128);
            let pp = &mut p.mv_comp[i].bits;
            let c2 = &counts.mv_comp[i].bits;
            for j in 0..10 {
                adapt_prob(&mut pp[j], c2[j][0], c2[j][1], 20, 128);
            }

            for j in 0..2 {
                let pp = &mut p.mv_comp[i].class0_fp[j];
                let c = &counts.mv_comp[i].class0_fp[j];
                adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
                adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
                adapt_prob(&mut pp[2], c[2], c[3], 20, 128);
            }
            let pp = &mut p.mv_comp[i].fp;
            let c = &counts.mv_comp[i].fp;
            adapt_prob(&mut pp[0], c[0], c[1] + c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[1], c[1], c[2] + c[3], 20, 128);
            adapt_prob(&mut pp[2], c[2], c[3], 20, 128);

            if self.h.highprecisionmvs {
                adapt_prob(&mut p.mv_comp[i].class0_hp, counts.mv_comp[i].class0_hp[0], counts.mv_comp[i].class0_hp[1], 20, 128);
                adapt_prob(&mut p.mv_comp[i].hp, counts.mv_comp[i].hp[0], counts.mv_comp[i].hp[1], 20, 128);
            }
        }

        // y intra modes
        for i in 0..4 {
            let pp = &mut p.y_mode[i];
            let c = &counts.y_mode[i];
            let mut sum = c[0] + c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
            adapt_prob(&mut pp[0], c[DC_PRED as usize], sum, 20, 128);
            sum -= c[TM_VP8_PRED as usize];
            adapt_prob(&mut pp[1], c[TM_VP8_PRED as usize], sum, 20, 128);
            sum -= c[VERT_PRED as usize];
            adapt_prob(&mut pp[2], c[VERT_PRED as usize], sum, 20, 128);
            let mut s2 = c[HOR_PRED as usize] + c[DIAG_DOWN_RIGHT_PRED as usize] + c[VERT_RIGHT_PRED as usize];
            sum -= s2;
            adapt_prob(&mut pp[3], s2, sum, 20, 128);
            s2 -= c[HOR_PRED as usize];
            adapt_prob(&mut pp[4], c[HOR_PRED as usize], s2, 20, 128);
            adapt_prob(&mut pp[5], c[DIAG_DOWN_RIGHT_PRED as usize], c[VERT_RIGHT_PRED as usize], 20, 128);
            sum -= c[DIAG_DOWN_LEFT_PRED as usize];
            adapt_prob(&mut pp[6], c[DIAG_DOWN_LEFT_PRED as usize], sum, 20, 128);
            sum -= c[VERT_LEFT_PRED as usize];
            adapt_prob(&mut pp[7], c[VERT_LEFT_PRED as usize], sum, 20, 128);
            adapt_prob(&mut pp[8], c[HOR_DOWN_PRED as usize], c[HOR_UP_PRED as usize], 20, 128);
        }

        // uv intra modes
        for i in 0..10 {
            let pp = &mut p.uv_mode[i];
            let c = &counts.uv_mode[i];
            let mut sum = c[0] + c[1] + c[3] + c[4] + c[5] + c[6] + c[7] + c[8] + c[9];
            adapt_prob(&mut pp[0], c[DC_PRED as usize], sum, 20, 128);
            sum -= c[TM_VP8_PRED as usize];
            adapt_prob(&mut pp[1], c[TM_VP8_PRED as usize], sum, 20, 128);
            sum -= c[VERT_PRED as usize];
            adapt_prob(&mut pp[2], c[VERT_PRED as usize], sum, 20, 128);
            let mut s2 = c[HOR_PRED as usize] + c[DIAG_DOWN_RIGHT_PRED as usize] + c[VERT_RIGHT_PRED as usize];
            sum -= s2;
            adapt_prob(&mut pp[3], s2, sum, 20, 128);
            s2 -= c[HOR_PRED as usize];
            adapt_prob(&mut pp[4], c[HOR_PRED as usize], s2, 20, 128);
            adapt_prob(&mut pp[5], c[DIAG_DOWN_RIGHT_PRED as usize], c[VERT_RIGHT_PRED as usize], 20, 128);
            sum -= c[DIAG_DOWN_LEFT_PRED as usize];
            adapt_prob(&mut pp[6], c[DIAG_DOWN_LEFT_PRED as usize], sum, 20, 128);
            sum -= c[VERT_LEFT_PRED as usize];
            adapt_prob(&mut pp[7], c[VERT_LEFT_PRED as usize], sum, 20, 128);
            adapt_prob(&mut pp[8], c[HOR_DOWN_PRED as usize], c[HOR_UP_PRED as usize], 20, 128);
        }
    }
}

/// Differential forward probability update.
fn update_prob(c: &mut VpxRangeCoder, p: i32) -> u8 {
    let d: i32;
    if c.get_bool() == 0 {
        d = c.get_uint(4);
    } else if c.get_bool() == 0 {
        d = c.get_uint(4) + 16;
    } else if c.get_bool() == 0 {
        d = c.get_uint(5) + 32;
    } else {
        let mut d2 = c.get_uint(7);
        if d2 >= 65 {
            d2 = (d2 << 1) - 65 + c.get_bool();
        }
        d = d2 + 64;
        debug_assert!(d < INV_MAP_TABLE.len() as i32);
    }
    let d = d.clamp(0, INV_MAP_TABLE.len() as i32 - 1) as usize;
    let r = if p <= 128 {
        1 + inv_recenter_nonneg(i32::from(INV_MAP_TABLE[d]), p - 1)
    } else {
        255 - inv_recenter_nonneg(i32::from(INV_MAP_TABLE[d]), 255 - p)
    };
    r as u8
}


// ============================================================================
// Frames and planes
// ============================================================================

/// A single image plane with a guard margin on every side.  The origin of the
/// picture is at `(PIXEL_MARGIN, PIXEL_MARGIN)`.
pub struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl Plane {
    fn new(width: usize, height: usize) -> Self {
        let stride = width + 2 * PIXEL_MARGIN;
        Self {
            data: vec![0; stride * (height + 2 * PIXEL_MARGIN)],
            stride,
            w: width,
            h: height,
        }
    }

    #[inline]
    fn idx(&self, x: usize, y: usize) -> usize {
        (y + PIXEL_MARGIN) * self.stride + x + PIXEL_MARGIN
    }

    #[inline]
    fn get(&self, x: usize, y: usize) -> u8 {
        self.data[self.idx(x, y)]
    }

    #[inline]
    fn get_clamped(&self, x: usize, y: usize) -> u8 {
        self.get(x.min(self.w - 1), y.min(self.h - 1))
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize, v: u8) {
        let i = self.idx(x, y);
        self.data[i] = v;
    }
}

/// One decoded picture plus its per-8x8-block segment map (`VP9Frame`).
pub struct FrameBuf {
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
    pub seg_map: Vec<u8>,
    /// Visible (coded) dimensions in pixels, as AVFrame.width/height.
    pub frame_w: usize,
    pub frame_h: usize,
}

impl FrameBuf {
    fn new(sb_cols: usize, sb_rows: usize) -> Self {
        let w = sb_cols * 64;
        let h = sb_rows * 64;
        Self {
            y: Plane::new(w, h),
            u: Plane::new(w / 2, h / 2),
            v: Plane::new(w / 2, h / 2),
            seg_map: vec![0; 64 * sb_cols * sb_rows],
            frame_w: w,
            frame_h: h,
        }
    }

    fn plane(&self, p: usize) -> &Plane {
        match p {
            0 => &self.y,
            1 => &self.u,
            _ => &self.v,
        }
    }

    fn plane_mut(&mut self, p: usize) -> &mut Plane {
        match p {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }
}

// ============================================================================
// Intra predictors (vp9dsp_template.c)
// ============================================================================

/// `a` buffer offset: C uses `uint8_t a_buf[96]; uint8_t *a = &a_buf[32];`
/// so top[-1] == a[31] and top[i] == a[32 + i].
const A_OFF: usize = 32;

fn clip_pixel(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn avg3(x: i32, y: i32, z: i32) -> i32 {
    (x + 2 * y + z + 2) >> 2
}

#[inline]
fn avg2(x: i32, y: i32) -> i32 {
    (x + y + 1) >> 1
}

/// top[i] with C pointer semantics (i may be -1).
#[inline]
fn top_at(a: &[u8; 96], i: isize) -> i32 {
    i32::from(a[(A_OFF as isize + i) as usize])
}

fn pred_vert(size: usize, dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    for y in 0..size {
        dst[y * stride..y * stride + size].copy_from_slice(&a[A_OFF..A_OFF + size]);
    }
}

fn pred_hor(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    for y in 0..size {
        let v = left[size - 1 - y];
        dst[y * stride..y * stride + size].fill(v);
    }
}

fn pred_tm(size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let tl = i32::from(a[A_OFF - 1]);
    for y in 0..size {
        let l_m_tl = i32::from(left[size - 1 - y]) - tl;
        for x in 0..size {
            dst[y * stride + x] = clip_pixel(i32::from(a[A_OFF + x]) + l_m_tl);
        }
    }
}

fn pred_dc(size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += i32::from(left[i]) + i32::from(a[A_OFF + i]);
    }
    let _ = stride;
    let dc = ((sum + size as i32) >> (size.trailing_zeros() + 1)) as u8;
    for y in 0..size {
        dst[y * stride..y * stride + size].fill(dc);
    }
}

fn pred_dc_left(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += i32::from(left[i]);
    }
    let dc = ((sum + size as i32 / 2) >> size.trailing_zeros()) as u8;
    for y in 0..size {
        dst[y * stride..y * stride + size].fill(dc);
    }
}

fn pred_dc_top(size: usize, dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    let mut sum = 0i32;
    for i in 0..size {
        sum += i32::from(a[A_OFF + i]);
    }
    let dc = ((sum + size as i32 / 2) >> size.trailing_zeros()) as u8;
    for y in 0..size {
        dst[y * stride..y * stride + size].fill(dc);
    }
}

fn pred_dc_val(size: usize, dst: &mut [u8], stride: usize, val: u8) {
    for y in 0..size {
        dst[y * stride..y * stride + size].fill(val);
    }
}

// ---- diagonal down-left ----

fn pred_diag_downleft_4x4(dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let (a0, a1, a2, a3, a4, a5, a6, a7) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7));
    dst[0] = ((a0 + a1 * 2 + a2 + 2) >> 2) as u8;
    let v = ((a1 + a2 * 2 + a3 + 2) >> 2) as u8;
    dst[1] = v;
    dst[stride] = v;
    let v = ((a2 + a3 * 2 + a4 + 2) >> 2) as u8;
    dst[2] = v;
    dst[stride + 1] = v;
    dst[2 * stride] = v;
    let v = ((a3 + a4 * 2 + a5 + 2) >> 2) as u8;
    dst[3] = v;
    dst[stride + 2] = v;
    dst[2 * stride + 1] = v;
    dst[3 * stride] = v;
    let v = ((a4 + a5 * 2 + a6 + 2) >> 2) as u8;
    dst[stride + 3] = v;
    dst[2 * stride + 2] = v;
    dst[3 * stride + 1] = v;
    let v = ((a5 + a6 * 2 + a7 + 2) >> 2) as u8;
    dst[2 * stride + 3] = v;
    dst[3 * stride + 2] = v;
    dst[3 * stride + 3] = a7 as u8;
}

fn pred_diag_downleft(size: usize, dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let mut v = vec![0i32; size - 1];
    for i in 0..size - 2 {
        v[i] = avg3(t(i), t(i + 1), t(i + 2));
    }
    v[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size {
        for i in 0..size - 1 - j {
            dst[j * stride + i] = v[j + i] as u8;
        }
        let fill = a[A_OFF + size - 1];
        dst[j * stride + size - 1 - j..j * stride + size].fill(fill);
    }
}

// ---- diagonal down-right ----

fn pred_diag_downright_4x4(dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let tl = i32::from(a[A_OFF - 1]);
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    dst[3 * stride] = ((l1 + l2 * 2 + l3 + 2) >> 2) as u8;
    let v = ((l0 + l1 * 2 + l2 + 2) >> 2) as u8;
    dst[2 * stride] = v;
    dst[3 * stride + 1] = v;
    let v = ((tl + l0 * 2 + l1 + 2) >> 2) as u8;
    dst[stride] = v;
    dst[2 * stride + 1] = v;
    dst[3 * stride + 2] = v;
    let v = ((l0 + tl * 2 + a0 + 2) >> 2) as u8;
    dst[0] = v;
    dst[stride + 1] = v;
    dst[2 * stride + 2] = v;
    dst[3 * stride + 3] = v;
    let v = ((tl + a0 * 2 + a1 + 2) >> 2) as u8;
    dst[1] = v;
    dst[stride + 2] = v;
    dst[2 * stride + 3] = v;
    let v = ((a0 + a1 * 2 + a2 + 2) >> 2) as u8;
    dst[2] = v;
    dst[stride + 3] = v;
    dst[3] = ((a1 + a2 * 2 + a3 + 2) >> 2) as u8;
}

fn pred_diag_downright(size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let mut v = vec![0i32; size + size - 1];
    for i in 0..size - 2 {
        v[i] = avg3(l(i), l(i + 1), l(i + 2));
        v[size + 1 + i] = avg3(t(i), t(i + 1), t(i + 2));
    }
    v[size - 2] = avg3(l(size - 2), l(size - 1), i32::from(a[A_OFF - 1]));
    v[size - 1] = avg3(l(size - 1), i32::from(a[A_OFF - 1]), t(0));
    v[size] = avg3(i32::from(a[A_OFF - 1]), t(0), t(1));
    for j in 0..size {
        for i in 0..size {
            dst[j * stride + i] = v[size - 1 - j + i] as u8;
        }
    }
}

// ---- vertical right ----

fn pred_vert_right_4x4(dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let tl = i32::from(a[A_OFF - 1]);
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let (a0, a1, a2, a3) = (t(0), t(1), t(2), t(3));
    let (l0, l1, l2) = (l(3), l(2), l(1));
    dst[3 * stride] = ((l0 + l1 * 2 + l2 + 2) >> 2) as u8;
    dst[2 * stride] = ((tl + l0 * 2 + l1 + 2) >> 2) as u8;
    let v = avg2(tl, a0) as u8;
    dst[0] = v;
    dst[2 * stride + 1] = v;
    let v = ((l0 + tl * 2 + a0 + 2) >> 2) as u8;
    dst[stride] = v;
    dst[3 * stride + 1] = v;
    let v = avg2(a0, a1) as u8;
    dst[1] = v;
    dst[2 * stride + 2] = v;
    let v = ((tl + a0 * 2 + a1 + 2) >> 2) as u8;
    dst[stride + 1] = v;
    dst[3 * stride + 2] = v;
    let v = avg2(a1, a2) as u8;
    dst[2] = v;
    dst[2 * stride + 3] = v;
    let v = ((a0 + a1 * 2 + a2 + 2) >> 2) as u8;
    dst[stride + 2] = v;
    dst[3 * stride + 3] = v;
    dst[3] = avg2(a2, a3) as u8;
    dst[stride + 3] = ((a1 + a2 * 2 + a3 + 2) >> 2) as u8;
}

fn pred_vert_right(size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let n = size + size / 2 - 1;
    let mut ve = vec![0i32; n];
    let mut vo = vec![0i32; n];
    for i in 0..size / 2 - 2 {
        vo[i] = avg3(l(i * 2 + 3), l(i * 2 + 2), l(i * 2 + 1));
        ve[i] = avg3(l(i * 2 + 4), l(i * 2 + 3), l(i * 2 + 2));
    }
    vo[size / 2 - 2] = avg3(l(size - 1), l(size - 2), l(size - 3));
    ve[size / 2 - 2] = avg3(i32::from(a[A_OFF - 1]), l(size - 1), l(size - 2));
    ve[size / 2 - 1] = avg2(i32::from(a[A_OFF - 1]), t(0));
    vo[size / 2 - 1] = avg3(l(size - 1), i32::from(a[A_OFF - 1]), t(0));
    for i in 0..size - 1 {
        ve[size / 2 + i] = avg2(t(i), t(i + 1));
        vo[size / 2 + i] = avg3(top_at(a, i as isize - 1), t(i), t(i + 1));
    }
    for j in 0..size / 2 {
        for i in 0..size {
            dst[(2 * j) * stride + i] = ve[size / 2 - 1 - j + i] as u8;
            dst[(2 * j + 1) * stride + i] = vo[size / 2 - 1 - j + i] as u8;
        }
    }
}

// ---- horizontal down ----

fn pred_hor_down_4x4(dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let tl = i32::from(a[A_OFF - 1]);
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let (a0, a1, a2) = (t(0), t(1), t(2));
    let (l0, l1, l2, l3) = (l(3), l(2), l(1), l(0));
    dst[2] = ((tl + a0 * 2 + a1 + 2) >> 2) as u8;
    dst[3] = ((a0 + a1 * 2 + a2 + 2) >> 2) as u8;
    let v = avg2(tl, l0) as u8;
    dst[0] = v;
    dst[stride + 2] = v;
    let v = ((a0 + tl * 2 + l0 + 2) >> 2) as u8;
    dst[1] = v;
    dst[stride + 3] = v;
    let v = avg2(l0, l1) as u8;
    dst[stride] = v;
    dst[2 * stride + 2] = v;
    let v = ((tl + l0 * 2 + l1 + 2) >> 2) as u8;
    dst[stride + 1] = v;
    dst[2 * stride + 3] = v;
    let v = avg2(l1, l2) as u8;
    dst[2 * stride] = v;
    dst[3 * stride + 2] = v;
    let v = ((l0 + l1 * 2 + l2 + 2) >> 2) as u8;
    dst[2 * stride + 1] = v;
    dst[3 * stride + 3] = v;
    dst[3 * stride] = avg2(l2, l3) as u8;
    dst[3 * stride + 1] = ((l1 + l2 * 2 + l3 + 2) >> 2) as u8;
}

fn pred_hor_down(size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let l = |i: usize| i32::from(left[i]);
    let mut v = vec![0i32; size * 3 - 2];
    for i in 0..size - 2 {
        v[i * 2] = avg2(l(i + 1), l(i));
        v[i * 2 + 1] = avg3(l(i + 2), l(i + 1), l(i));
        v[size * 2 + i] = avg3(top_at(a, i as isize - 1), t(i), t(i + 1));
    }
    v[size * 2 - 2] = avg2(i32::from(a[A_OFF - 1]), l(size - 1));
    v[size * 2 - 4] = avg2(l(size - 1), l(size - 2));
    v[size * 2 - 1] = avg3(t(0), i32::from(a[A_OFF - 1]), l(size - 1));
    v[size * 2 - 3] = avg3(i32::from(a[A_OFF - 1]), l(size - 1), l(size - 2));
    for j in 0..size {
        for i in 0..size {
            dst[j * stride + i] = v[size * 2 - 2 - j * 2 + i] as u8;
        }
    }
}

// ---- vertical left ----

fn pred_vert_left_4x4(dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let (a0, a1, a2, a3, a4, a5, a6) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6));
    dst[0] = avg2(a0, a1) as u8;
    dst[stride] = avg3(a0, a1, a2) as u8;
    let v = avg2(a1, a2) as u8;
    dst[1] = v;
    dst[2 * stride] = v;
    let v = avg3(a1, a2, a3) as u8;
    dst[stride + 1] = v;
    dst[3 * stride] = v;
    let v = avg2(a2, a3) as u8;
    dst[2] = v;
    dst[2 * stride + 1] = v;
    let v = avg3(a2, a3, a4) as u8;
    dst[stride + 2] = v;
    dst[3 * stride + 1] = v;
    let v = avg2(a3, a4) as u8;
    dst[3] = v;
    dst[2 * stride + 2] = v;
    let v = avg3(a3, a4, a5) as u8;
    dst[stride + 3] = v;
    dst[3 * stride + 2] = v;
    dst[2 * stride + 3] = avg2(a4, a5) as u8;
    dst[3 * stride + 3] = avg3(a4, a5, a6) as u8;
}

fn pred_vert_left(size: usize, dst: &mut [u8], stride: usize, a: &[u8; 96]) {
    let t = |i: usize| i32::from(a[A_OFF + i]);
    let mut ve = vec![0i32; size - 1];
    let mut vo = vec![0i32; size - 1];
    for i in 0..size - 2 {
        ve[i] = avg2(t(i), t(i + 1));
        vo[i] = avg3(t(i), t(i + 1), t(i + 2));
    }
    ve[size - 2] = avg2(t(size - 2), t(size - 1));
    vo[size - 2] = (t(size - 2) + t(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size - j - 1 {
            dst[(2 * j) * stride + i] = ve[j + i] as u8;
            dst[(2 * j + 1) * stride + i] = vo[j + i] as u8;
        }
        let fill = a[A_OFF + size - 1];
        dst[(2 * j) * stride + size - j - 1..(2 * j) * stride + size].fill(fill);
        dst[(2 * j + 1) * stride + size - j - 1..(2 * j + 1) * stride + size].fill(fill);
    }
}

// ---- horizontal up ----

fn pred_hor_up_4x4(dst: &mut [u8], stride: usize, left: &[u8]) {
    let l = |i: usize| i32::from(left[i]);
    let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
    dst[0] = avg2(l0, l1) as u8;
    dst[1] = avg3(l0, l1, l2) as u8;
    let v = avg2(l1, l2) as u8;
    dst[stride] = v;
    dst[2] = v;
    let v = avg3(l1, l2, l3) as u8;
    dst[stride + 1] = v;
    dst[3] = v;
    let v = avg2(l2, l3) as u8;
    dst[2 * stride] = v;
    dst[stride + 2] = v;
    let v = ((l2 + l3 * 3 + 2) >> 2) as u8;
    dst[2 * stride + 1] = v;
    dst[stride + 3] = v;
    dst[3 * stride] = l3 as u8;
    dst[3 * stride + 1] = l3 as u8;
    dst[2 * stride + 2] = l3 as u8;
    dst[2 * stride + 3] = l3 as u8;
    dst[3 * stride + 2] = l3 as u8;
    dst[3 * stride + 3] = l3 as u8;
}

fn pred_hor_up(size: usize, dst: &mut [u8], stride: usize, left: &[u8]) {
    let l = |i: usize| i32::from(left[i]);
    let mut v = vec![0i32; size * 2 - 2];
    for i in 0..size - 2 {
        v[i * 2] = avg2(l(i), l(i + 1));
        v[i * 2 + 1] = avg3(l(i), l(i + 1), l(i + 2));
    }
    v[size * 2 - 4] = avg2(l(size - 2), l(size - 1));
    v[size * 2 - 3] = (l(size - 2) + l(size - 1) * 3 + 2) >> 2;
    for j in 0..size / 2 {
        for i in 0..size {
            dst[j * stride + i] = v[j * 2 + i] as u8;
        }
    }
    for j in size / 2..size {
        let n = size * 2 - 2 - j * 2;
        for i in 0..n {
            dst[j * stride + i] = v[j * 2 + i] as u8;
        }
        let fill = left[size - 1];
        dst[j * stride + n..j * stride + size].fill(fill);
    }
}

/// Dispatch a (converted) intra prediction mode for a `size` x `size` block.
fn intra_predict(mode: u8, size: usize, dst: &mut [u8], stride: usize, left: &[u8], a: &[u8; 96]) {
    match mode {
        VERT_PRED => pred_vert(size, dst, stride, a),
        HOR_PRED => pred_hor(size, dst, stride, left),
        DC_PRED => pred_dc(size, dst, stride, left, a),
        DIAG_DOWN_LEFT_PRED => match size {
            4 => pred_diag_downleft_4x4(dst, stride, a),
            _ => pred_diag_downleft(size, dst, stride, a),
        },
        DIAG_DOWN_RIGHT_PRED => match size {
            4 => pred_diag_downright_4x4(dst, stride, left, a),
            _ => pred_diag_downright(size, dst, stride, left, a),
        },
        VERT_RIGHT_PRED => match size {
            4 => pred_vert_right_4x4(dst, stride, left, a),
            _ => pred_vert_right(size, dst, stride, left, a),
        },
        HOR_DOWN_PRED => match size {
            4 => pred_hor_down_4x4(dst, stride, left, a),
            _ => pred_hor_down(size, dst, stride, left, a),
        },
        VERT_LEFT_PRED => match size {
            4 => pred_vert_left_4x4(dst, stride, a),
            _ => pred_vert_left(size, dst, stride, a),
        },
        HOR_UP_PRED => match size {
            4 => pred_hor_up_4x4(dst, stride, left),
            _ => pred_hor_up(size, dst, stride, left),
        },
        TM_VP8_PRED => pred_tm(size, dst, stride, left, a),
        LEFT_DC_PRED => pred_dc_left(size, dst, stride, left),
        TOP_DC_PRED => pred_dc_top(size, dst, stride, a),
        DC_128_PRED => pred_dc_val(size, dst, stride, 128),
        DC_127_PRED => pred_dc_val(size, dst, stride, 127),
        DC_129_PRED => pred_dc_val(size, dst, stride, 129),
        _ => unreachable!(),
    }
}


// ============================================================================
// Inverse transforms (vp9dsp_template.c)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum TxfmKind {
    Dct,
    Adst,
    Wht,
}

fn tx_1d(
    size: usize,
    kind: TxfmKind,
    inp: &[i16],
    off: usize,
    stride: usize,
    out: &mut [i16],
    pass: usize,
) {
    match (size, kind) {
        (4, TxfmKind::Dct) => idct4_1d(inp, off, stride, out),
        (4, TxfmKind::Adst) => iadst4_1d(inp, off, stride, out),
        (4, TxfmKind::Wht) => iwht4_1d(inp, off, stride, out, pass),
        (8, TxfmKind::Dct) => idct8_1d(inp, off, stride, out),
        (8, TxfmKind::Adst) => iadst8_1d(inp, off, stride, out),
        (16, TxfmKind::Dct) => idct16_1d(inp, off, stride, out),
        (16, TxfmKind::Adst) => iadst16_1d(inp, off, stride, out),
        (32, TxfmKind::Dct) => idct32_1d(inp, off, stride, out),
        _ => unreachable!(),
    }
}

fn idct4_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0 = ((i(0) + i(2)) * 11585 + (1 << 13)) >> 14;
    let t1 = ((i(0) - i(2)) * 11585 + (1 << 13)) >> 14;
    let t2 = (i(1) * 6270 - i(3) * 15137 + (1 << 13)) >> 14;
    let t3 = (i(1) * 15137 + i(3) * 6270 + (1 << 13)) >> 14;
    out[0] = (t0 + t3) as i16;
    out[1] = (t1 + t2) as i16;
    out[2] = (t1 - t2) as i16;
    out[3] = (t0 - t3) as i16;
}

fn iadst4_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0 = 5283 * i(0) + 15212 * i(2) + 9929 * i(3);
    let t1 = 9929 * i(0) - 5283 * i(2) - 15212 * i(3);
    let t2 = 13377 * (i(0) - i(2) + i(3));
    let t3 = 13377 * i(1);
    out[0] = ((t0 + t3 + (1 << 13)) >> 14) as i16;
    out[1] = ((t1 + t3 + (1 << 13)) >> 14) as i16;
    out[2] = ((t2 + (1 << 13)) >> 14) as i16;
    out[3] = ((t0 + t1 - t3 + (1 << 13)) >> 14) as i16;
}

fn idct8_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0a = ((i(0) + i(4)) * 11585 + (1 << 13)) >> 14;
    let t1a = ((i(0) - i(4)) * 11585 + (1 << 13)) >> 14;
    let t2a = (i(2) * 6270 - i(6) * 15137 + (1 << 13)) >> 14;
    let t3a = (i(2) * 15137 + i(6) * 6270 + (1 << 13)) >> 14;
    let t4a = (i(1) * 3196 - i(7) * 16069 + (1 << 13)) >> 14;
    let t5a = (i(5) * 13623 - i(3) * 9102 + (1 << 13)) >> 14;
    let t6a = (i(5) * 9102 + i(3) * 13623 + (1 << 13)) >> 14;
    let t7a = (i(1) * 16069 + i(7) * 3196 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5a = t4a - t5a;
    let t7 = t7a + t6a;
    let t6a = t7a - t6a;

    let t5 = ((t6a - t5a) * 11585 + (1 << 13)) >> 14;
    let t6 = ((t6a + t5a) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0 + t7) as i16;
    out[1] = (t1 + t6) as i16;
    out[2] = (t2 + t5) as i16;
    out[3] = (t3 + t4) as i16;
    out[4] = (t3 - t4) as i16;
    out[5] = (t2 - t5) as i16;
    out[6] = (t1 - t6) as i16;
    out[7] = (t0 - t7) as i16;
}

fn iadst8_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0a = 16305 * i(7) + 1606 * i(0);
    let t1a = 1606 * i(7) - 16305 * i(0);
    let t2a = 14449 * i(5) + 7723 * i(2);
    let t3a = 7723 * i(5) - 14449 * i(2);
    let t4a = 10394 * i(3) + 12665 * i(4);
    let t5a = 12665 * i(3) - 10394 * i(4);
    let t6a = 4756 * i(1) + 15679 * i(6);
    let t7a = 15679 * i(1) - 4756 * i(6);

    let t0 = (t0a + t4a + (1 << 13)) >> 14;
    let t1 = (t1a + t5a + (1 << 13)) >> 14;
    let t2 = (t2a + t6a + (1 << 13)) >> 14;
    let t3 = (t3a + t7a + (1 << 13)) >> 14;
    let t4 = (t0a - t4a + (1 << 13)) >> 14;
    let t5 = (t1a - t5a + (1 << 13)) >> 14;
    let t6 = (t2a - t6a + (1 << 13)) >> 14;
    let t7 = (t3a - t7a + (1 << 13)) >> 14;

    let t4a = 15137 * t4 + 6270 * t5;
    let t5a = 6270 * t4 - 15137 * t5;
    let t6a = 15137 * t7 - 6270 * t6;
    let t7a = 6270 * t7 + 15137 * t6;

    out[0] = (t0 + t2) as i16;
    out[7] = (-(t1 + t3)) as i16;
    let t2 = t0 - t2;
    let t3 = t1 - t3;

    out[1] = (-((((1 << 13) + t4a + t6a) as i32) >> 14)) as i16;
    out[6] = (((((1 << 13) + t5a + t7a) as i32) >> 14)) as i16;
    let t6 = ((((1 << 13) + t4a - t6a) as i32) >> 14) as i64;
    let t7 = ((((1 << 13) + t5a - t7a) as i32) >> 14) as i64;

    out[3] = (-(((t2 + t3) as i32 * 11585 + (1 << 13)) >> 14)) as i16;
    out[4] = ((((t2 - t3) as i32 * 11585 + (1 << 13)) >> 14)) as i16;
    out[2] = ((((t6 + t7) as i32 * 11585 + (1 << 13)) >> 14)) as i16;
    out[5] = (-(((t6 - t7) as i32 * 11585 + (1 << 13)) >> 14)) as i16;
}

fn idct16_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0a = ((i(0) + i(8)) * 11585 + (1 << 13)) >> 14;
    let t1a = ((i(0) - i(8)) * 11585 + (1 << 13)) >> 14;
    let t2a = (i(4) * 6270 - i(12) * 15137 + (1 << 13)) >> 14;
    let t3a = (i(4) * 15137 + i(12) * 6270 + (1 << 13)) >> 14;
    let t4a = (i(2) * 3196 - i(14) * 16069 + (1 << 13)) >> 14;
    let t7a = (i(2) * 16069 + i(14) * 3196 + (1 << 13)) >> 14;
    let t5a = (i(10) * 13623 - i(6) * 9102 + (1 << 13)) >> 14;
    let t6a = (i(10) * 9102 + i(6) * 13623 + (1 << 13)) >> 14;
    let t8a = (i(1) * 1606 - i(15) * 16305 + (1 << 13)) >> 14;
    let t15a = (i(1) * 16305 + i(15) * 1606 + (1 << 13)) >> 14;
    let t9a = (i(9) * 12665 - i(7) * 10394 + (1 << 13)) >> 14;
    let t14a = (i(9) * 10394 + i(7) * 12665 + (1 << 13)) >> 14;
    let t10a = (i(5) * 7723 - i(11) * 14449 + (1 << 13)) >> 14;
    let t13a = (i(5) * 14449 + i(11) * 7723 + (1 << 13)) >> 14;
    let t11a = (i(13) * 15679 - i(3) * 4756 + (1 << 13)) >> 14;
    let t12a = (i(13) * 4756 + i(3) * 15679 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;

    let t5a = ((t6 - t5) * 11585 + (1 << 13)) >> 14;
    let t6a = ((t6 + t5) * 11585 + (1 << 13)) >> 14;
    let t9a = (t14 * 6270 - t9 * 15137 + (1 << 13)) >> 14;
    let t14a = (t14 * 15137 + t9 * 6270 + (1 << 13)) >> 14;
    let t10a = (-(t13 * 15137 + t10 * 6270) + (1 << 13)) >> 14;
    let t13a = (t13 * 6270 - t10 * 15137 + (1 << 13)) >> 14;

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4 = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7 = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;

    let t10a = ((t13 - t10) * 11585 + (1 << 13)) >> 14;
    let t13a = ((t13 + t10) * 11585 + (1 << 13)) >> 14;
    let t11 = ((t12a - t11a) * 11585 + (1 << 13)) >> 14;
    let t12 = ((t12a + t11a) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0a + t15a) as i16;
    out[1] = (t1a + t14) as i16;
    out[2] = (t2a + t13a) as i16;
    out[3] = (t3a + t12) as i16;
    out[4] = (t4 + t11) as i16;
    out[5] = (t5 + t10a) as i16;
    out[6] = (t6 + t9) as i16;
    out[7] = (t7 + t8a) as i16;
    out[8] = (t7 - t8a) as i16;
    out[9] = (t6 - t9) as i16;
    out[10] = (t5 - t10a) as i16;
    out[11] = (t4 - t11) as i16;
    out[12] = (t3a - t12) as i16;
    out[13] = (t2a - t13a) as i16;
    out[14] = (t1a - t14) as i16;
    out[15] = (t0a - t15a) as i16;
}

fn iadst16_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0 = i(15) * 16364 + i(0) * 804;
    let t1 = i(15) * 804 - i(0) * 16364;
    let t2 = i(13) * 15893 + i(2) * 3981;
    let t3 = i(13) * 3981 - i(2) * 15893;
    let t4 = i(11) * 14811 + i(4) * 7005;
    let t5 = i(11) * 7005 - i(4) * 14811;
    let t6 = i(9) * 13160 + i(6) * 9760;
    let t7 = i(9) * 9760 - i(6) * 13160;
    let t8 = i(7) * 11003 + i(8) * 12140;
    let t9 = i(7) * 12140 - i(8) * 11003;
    let t10 = i(5) * 8423 + i(10) * 14053;
    let t11 = i(5) * 14053 - i(10) * 8423;
    let t12 = i(3) * 5520 + i(12) * 15426;
    let t13 = i(3) * 15426 - i(12) * 5520;
    let t14 = i(1) * 2404 + i(14) * 16207;
    let t15 = i(1) * 16207 - i(14) * 2404;

    let t0a = ((1 << 13) + t0 + t8) >> 14;
    let t1a = ((1 << 13) + t1 + t9) >> 14;
    let t2a = ((1 << 13) + t2 + t10) >> 14;
    let t3a = ((1 << 13) + t3 + t11) >> 14;
    let t4a = ((1 << 13) + t4 + t12) >> 14;
    let t5a = ((1 << 13) + t5 + t13) >> 14;
    let t6a = ((1 << 13) + t6 + t14) >> 14;
    let t7a = ((1 << 13) + t7 + t15) >> 14;
    let t8a = ((1 << 13) + t0 - t8) >> 14;
    let t9a = ((1 << 13) + t1 - t9) >> 14;
    let t10a = ((1 << 13) + t2 - t10) >> 14;
    let t11a = ((1 << 13) + t3 - t11) >> 14;
    let t12a = ((1 << 13) + t4 - t12) >> 14;
    let t13a = ((1 << 13) + t5 - t13) >> 14;
    let t14a = ((1 << 13) + t6 - t14) >> 14;
    let t15a = ((1 << 13) + t7 - t15) >> 14;

    let t8 = t8a * 16069 + t9a * 3196;
    let t9 = t8a * 3196 - t9a * 16069;
    let t10 = t10a * 9102 + t11a * 13623;
    let t11 = t10a * 13623 - t11a * 9102;
    let t12 = t13a * 16069 - t12a * 3196;
    let t13 = t13a * 3196 + t12a * 16069;
    let t14 = t15a * 9102 - t14a * 13623;
    let t15 = t15a * 13623 + t14a * 9102;

    let t0 = t0a + t4a;
    let t1 = t1a + t5a;
    let t2 = t2a + t6a;
    let t3 = t3a + t7a;
    let t4 = t0a - t4a;
    let t5 = t1a - t5a;
    let t6 = t2a - t6a;
    let t7 = t3a - t7a;
    let t8a = ((1 << 13) + t8 + t12) >> 14;
    let t9a = ((1 << 13) + t9 + t13) >> 14;
    let t10a = ((1 << 13) + t10 + t14) >> 14;
    let t11a = ((1 << 13) + t11 + t15) >> 14;
    let t12a = ((1 << 13) + t8 - t12) >> 14;
    let t13a = ((1 << 13) + t9 - t13) >> 14;
    let t14a = ((1 << 13) + t10 - t14) >> 14;
    let t15a = ((1 << 13) + t11 - t15) >> 14;

    let t4a = t4 * 15137 + t5 * 6270;
    let t5a = t4 * 6270 - t5 * 15137;
    let t6a = t7 * 15137 - t6 * 6270;
    let t7a = t7 * 6270 + t6 * 15137;
    let t12 = t12a * 15137 + t13a * 6270;
    let t13 = t12a * 6270 - t13a * 15137;
    let t14 = t15a * 15137 - t14a * 6270;
    let t15 = t15a * 6270 + t14a * 15137;

    out[0] = (t0 + t2) as i16;
    out[15] = (-(t1 + t3)) as i16;
    let t2a = t0 - t2;
    let t3a = t1 - t3;
    out[3] = (-(((1 << 13) + t4a + t6a) >> 14)) as i16;
    out[12] = (((1 << 13) + t5a + t7a) >> 14) as i16;
    let t6 = ((1 << 13) + t4a - t6a) >> 14;
    let t7 = ((1 << 13) + t5a - t7a) >> 14;
    out[1] = (-(t8a + t10a)) as i16;
    out[14] = (t9a + t11a) as i16;
    let t10 = t8a - t10a;
    let t11 = t9a - t11a;
    out[2] = (((1 << 13) + t12 + t14) >> 14) as i16;
    out[13] = (-(((1 << 13) + t13 + t15) >> 14)) as i16;
    let t14a = ((1 << 13) + t12 - t14) >> 14;
    let t15a = ((1 << 13) + t13 - t15) >> 14;

    out[7] = ((-((t2a + t3a) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[8] = ((((t2a - t3a) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[4] = ((((t7 + t6) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[11] = ((((t7 - t6) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[6] = ((((t11 + t10) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[9] = ((((t11 - t10) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[5] = ((-((t14a + t15a) as i32) * 11585 + (1 << 13)) >> 14) as i16;
    out[10] = ((((t14a - t15a) as i32) * 11585 + (1 << 13)) >> 14) as i16;
}

fn idct32_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16]) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let t0a = ((i(0) + i(16)) * 11585 + (1 << 13)) >> 14;
    let t1a = ((i(0) - i(16)) * 11585 + (1 << 13)) >> 14;
    let t2a = (i(8) * 6270 - i(24) * 15137 + (1 << 13)) >> 14;
    let t3a = (i(8) * 15137 + i(24) * 6270 + (1 << 13)) >> 14;
    let t4a = (i(4) * 3196 - i(28) * 16069 + (1 << 13)) >> 14;
    let t7a = (i(4) * 16069 + i(28) * 3196 + (1 << 13)) >> 14;
    let t5a = (i(20) * 13623 - i(12) * 9102 + (1 << 13)) >> 14;
    let t6a = (i(20) * 9102 + i(12) * 13623 + (1 << 13)) >> 14;
    let t8a = (i(2) * 1606 - i(30) * 16305 + (1 << 13)) >> 14;
    let t15a = (i(2) * 16305 + i(30) * 1606 + (1 << 13)) >> 14;
    let t9a = (i(18) * 12665 - i(14) * 10394 + (1 << 13)) >> 14;
    let t14a = (i(18) * 10394 + i(14) * 12665 + (1 << 13)) >> 14;
    let t10a = (i(10) * 7723 - i(22) * 14449 + (1 << 13)) >> 14;
    let t13a = (i(10) * 14449 + i(22) * 7723 + (1 << 13)) >> 14;
    let t11a = (i(26) * 15679 - i(6) * 4756 + (1 << 13)) >> 14;
    let t12a = (i(26) * 4756 + i(6) * 15679 + (1 << 13)) >> 14;
    let t16a = (i(1) * 804 - i(31) * 16364 + (1 << 13)) >> 14;
    let t31a = (i(1) * 16364 + i(31) * 804 + (1 << 13)) >> 14;
    let t17a = (i(17) * 12140 - i(15) * 11003 + (1 << 13)) >> 14;
    let t30a = (i(17) * 11003 + i(15) * 12140 + (1 << 13)) >> 14;
    let t18a = (i(9) * 7005 - i(23) * 14811 + (1 << 13)) >> 14;
    let t29a = (i(9) * 14811 + i(23) * 7005 + (1 << 13)) >> 14;
    let t19a = (i(25) * 15426 - i(7) * 5520 + (1 << 13)) >> 14;
    let t28a = (i(25) * 5520 + i(7) * 15426 + (1 << 13)) >> 14;
    let t20a = (i(5) * 3981 - i(27) * 15893 + (1 << 13)) >> 14;
    let t27a = (i(5) * 15893 + i(27) * 3981 + (1 << 13)) >> 14;
    let t21a = (i(21) * 14053 - i(11) * 8423 + (1 << 13)) >> 14;
    let t26a = (i(21) * 8423 + i(11) * 14053 + (1 << 13)) >> 14;
    let t22a = (i(13) * 9760 - i(19) * 13160 + (1 << 13)) >> 14;
    let t25a = (i(13) * 13160 + i(19) * 9760 + (1 << 13)) >> 14;
    let t23a = (i(29) * 16207 - i(3) * 2404 + (1 << 13)) >> 14;
    let t24a = (i(29) * 2404 + i(3) * 16207 + (1 << 13)) >> 14;

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;
    let t16 = t16a + t17a;
    let t17 = t16a - t17a;
    let t18 = t19a - t18a;
    let t19 = t19a + t18a;
    let t20 = t20a + t21a;
    let t21 = t20a - t21a;
    let t22 = t23a - t22a;
    let t23 = t23a + t22a;
    let t24 = t24a + t25a;
    let t25 = t24a - t25a;
    let t26 = t27a - t26a;
    let t27 = t27a + t26a;
    let t28 = t28a + t29a;
    let t29 = t28a - t29a;
    let t30 = t31a - t30a;
    let t31 = t31a + t30a;

    let t5a = ((t6 - t5) * 11585 + (1 << 13)) >> 14;
    let t6a = ((t6 + t5) * 11585 + (1 << 13)) >> 14;
    let t9a = (t14 * 6270 - t9 * 15137 + (1 << 13)) >> 14;
    let t14a = (t14 * 15137 + t9 * 6270 + (1 << 13)) >> 14;
    let t10a = (-(t13 * 15137 + t10 * 6270) + (1 << 13)) >> 14;
    let t13a = (t13 * 6270 - t10 * 15137 + (1 << 13)) >> 14;
    let t17a = (t30 * 3196 - t17 * 16069 + (1 << 13)) >> 14;
    let t30a = (t30 * 16069 + t17 * 3196 + (1 << 13)) >> 14;
    let t18a = (-(t29 * 16069 + t18 * 3196) + (1 << 13)) >> 14;
    let t29a = (t29 * 3196 - t18 * 16069 + (1 << 13)) >> 14;
    let t21a = (t26 * 13623 - t21 * 9102 + (1 << 13)) >> 14;
    let t26a = (t26 * 9102 + t21 * 13623 + (1 << 13)) >> 14;
    let t22a = (-(t25 * 9102 + t22 * 13623) + (1 << 13)) >> 14;
    let t25a = (t25 * 13623 - t22 * 9102 + (1 << 13)) >> 14;

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4a = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7a = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;
    let t16a = t16 + t19;
    let t17 = t17a + t18a;
    let t18 = t17a - t18a;
    let t19a = t16 - t19;
    let t20a = t23 - t20;
    let t21 = t22a - t21a;
    let t22 = t22a + t21a;
    let t23a = t23 + t20;
    let t24a = t24 + t27;
    let t25 = t25a + t26a;
    let t26 = t25a - t26a;
    let t27a = t24 - t27;
    let t28a = t31 - t28;
    let t29 = t30a - t29a;
    let t30 = t30a + t29a;
    let t31a = t31 + t28;

    let t10a = ((t13 - t10) * 11585 + (1 << 13)) >> 14;
    let t13a = ((t13 + t10) * 11585 + (1 << 13)) >> 14;
    let t11 = ((t12a - t11a) * 11585 + (1 << 13)) >> 14;
    let t12 = ((t12a + t11a) * 11585 + (1 << 13)) >> 14;
    let t18a = (t29 * 6270 - t18 * 15137 + (1 << 13)) >> 14;
    let t29a = (t29 * 15137 + t18 * 6270 + (1 << 13)) >> 14;
    let t19 = (t28a * 6270 - t19a * 15137 + (1 << 13)) >> 14;
    let t28 = (t28a * 15137 + t19a * 6270 + (1 << 13)) >> 14;
    let t20 = (-(t27a * 15137 + t20a * 6270) + (1 << 13)) >> 14;
    let t27 = (t27a * 6270 - t20a * 15137 + (1 << 13)) >> 14;
    let t21a = (-(t26 * 15137 + t21 * 6270) + (1 << 13)) >> 14;
    let t26a = (t26 * 6270 - t21 * 15137 + (1 << 13)) >> 14;

    let t0 = t0a + t15a;
    let t1 = t1a + t14;
    let t2 = t2a + t13a;
    let t3 = t3a + t12;
    let t4 = t4a + t11;
    let t5a = t5 + t10a;
    let t6a = t6 + t9;
    let t7 = t7a + t8a;
    let t8 = t7a - t8a;
    let t9a = t6 - t9;
    let t10 = t5 - t10a;
    let t11a = t4a - t11;
    let t12a = t3a - t12;
    let t13 = t2a - t13a;
    let t14a = t1a - t14;
    let t15 = t0a - t15a;
    let t16 = t16a + t23a;
    let t17a = t17 + t22;
    let t18 = t18a + t21a;
    let t19a = t19 + t20;
    let t20a = t19 - t20;
    let t21 = t18a - t21a;
    let t22a = t17 - t22;
    let t23 = t16a - t23a;
    let t24 = t31a - t24a;
    let t25a = t30 - t25;
    let t26 = t29a - t26a;
    let t27a = t28 - t27;
    let t28a = t28 + t27;
    let t29 = t29a + t26a;
    let t30a = t30 + t25;
    let t31 = t31a + t24a;

    let t20 = ((t27a - t20a) * 11585 + (1 << 13)) >> 14;
    let t27 = ((t27a + t20a) * 11585 + (1 << 13)) >> 14;
    let t21a = ((t26 - t21) * 11585 + (1 << 13)) >> 14;
    let t26a = ((t26 + t21) * 11585 + (1 << 13)) >> 14;
    let t22 = ((t25a - t22a) * 11585 + (1 << 13)) >> 14;
    let t25 = ((t25a + t22a) * 11585 + (1 << 13)) >> 14;
    let t23a = ((t24 - t23) * 11585 + (1 << 13)) >> 14;
    let t24a = ((t24 + t23) * 11585 + (1 << 13)) >> 14;

    out[0] = (t0 + t31) as i16;
    out[1] = (t1 + t30a) as i16;
    out[2] = (t2 + t29) as i16;
    out[3] = (t3 + t28a) as i16;
    out[4] = (t4 + t27) as i16;
    out[5] = (t5a + t26a) as i16;
    out[6] = (t6a + t25) as i16;
    out[7] = (t7 + t24a) as i16;
    out[8] = (t8 + t23a) as i16;
    out[9] = (t9a + t22) as i16;
    out[10] = (t10 + t21a) as i16;
    out[11] = (t11a + t20) as i16;
    out[12] = (t12a + t19a) as i16;
    out[13] = (t13 + t18) as i16;
    out[14] = (t14a + t17a) as i16;
    out[15] = (t15 + t16) as i16;
    out[16] = (t15 - t16) as i16;
    out[17] = (t14a - t17a) as i16;
    out[18] = (t13 - t18) as i16;
    out[19] = (t12a - t19a) as i16;
    out[20] = (t11a - t20) as i16;
    out[21] = (t10 - t21a) as i16;
    out[22] = (t9a - t22) as i16;
    out[23] = (t8 - t23a) as i16;
    out[24] = (t7 - t24a) as i16;
    out[25] = (t6a - t25) as i16;
    out[26] = (t5a - t26a) as i16;
    out[27] = (t4 - t27) as i16;
    out[28] = (t3 - t28a) as i16;
    out[29] = (t2 - t29) as i16;
    out[30] = (t1 - t30a) as i16;
    out[31] = (t0 - t31) as i16;
}

fn iwht4_1d(inp: &[i16], off: usize, stride: usize, out: &mut [i16], pass: usize) {
    let i = |x: usize| i64::from(inp[off + x * stride]);
    let (mut t0, mut t1, mut t2, mut t3);
    if pass == 0 {
        t0 = i(0) >> 2;
        t1 = i(3) >> 2;
        t2 = i(1) >> 2;
        t3 = i(2) >> 2;
    } else {
        t0 = i(0);
        t1 = i(3);
        t2 = i(1);
        t3 = i(2);
    }
    t0 += t2;
    t3 -= t1;
    let t4 = (t0 - t3) >> 1;
    t1 = t4 - t1;
    t2 = t4 - t2;
    t0 -= t1;
    t3 += t2;
    out[0] = t0 as i16;
    out[1] = t1 as i16;
    out[2] = t2 as i16;
    out[3] = t3 as i16;
}

/// `itxfm_wrapper`: inverse transform + add to the prediction, zeroing `block`.
fn itxfm_add(
    dst: &mut [u8],
    dst_stride: usize,
    block: &mut [i16],
    eob: usize,
    size: usize,
    bits: u32,
    type_a: TxfmKind,
    type_b: TxfmKind,
) {
    let has_dconly = type_a == TxfmKind::Dct && type_b == TxfmKind::Dct;
    if has_dconly && eob == 1 {
        let t = ((((block[0] as i32) * 11585 + (1 << 13)) >> 14) * 11585 + (1 << 13)) >> 14;
        block[0] = 0;
        let mut dst = dst;
        for _ in 0..size {
            for j in 0..size {
                let add = if bits != 0 {
                    (t + (1 << (bits - 1))) >> bits
                } else {
                    t
                };
                dst[j * dst_stride] = clip_pixel(i32::from(dst[j * dst_stride]) + add);
            }
            dst = &mut dst[1..];
        }
        return;
    }

    let mut tmp = [0i16; 32 * 32];
    let mut out = [0i16; 32];
    for i in 0..size {
        tx_1d(size, type_a, block, i, size, &mut tmp[i * size..], 0);
    }
    block[..size * size].fill(0);
    let mut dst = dst;
    for i in 0..size {
        tx_1d(size, type_b, &tmp, i, size, &mut out, 1);
        for j in 0..size {
            let v = if bits != 0 {
                (i32::from(out[j]) + (1 << (bits - 1))) >> bits
            } else {
                i32::from(out[j])
            };
            dst[j * dst_stride] = clip_pixel(i32::from(dst[j * dst_stride]) + v);
        }
        dst = &mut dst[1..];
    }
}

/// `s->dsp.itxfm_add[tx][txtp]`.
fn itxfm_add_dispatch(
    tx: usize,
    txtp: TxfmType,
    dst: &mut [u8],
    dst_stride: usize,
    block: &mut [i16],
    eob: usize,
) {
    let (ta, tb) = match txtp {
        TxfmType::DCT_DCT => (TxfmKind::Dct, TxfmKind::Dct),
        TxfmType::DCT_ADST => (TxfmKind::Adst, TxfmKind::Dct),
        TxfmType::ADST_DCT => (TxfmKind::Dct, TxfmKind::Adst),
        TxfmType::ADST_ADST => (TxfmKind::Adst, TxfmKind::Adst),
    };
    match tx {
        TX_4X4 => itxfm_add(dst, dst_stride, block, eob, 4, 4, ta, tb),
        TX_8X8 => itxfm_add(dst, dst_stride, block, eob, 8, 5, ta, tb),
        TX_16X16 => itxfm_add(dst, dst_stride, block, eob, 16, 6, ta, tb),
        TX_32X32 => itxfm_add(dst, dst_stride, block, eob, 32, 6, TxfmKind::Dct, TxfmKind::Dct),
        4 => itxfm_add(dst, dst_stride, block, eob, 4, 0, TxfmKind::Wht, TxfmKind::Wht),
        _ => unreachable!(),
    }
}


// ============================================================================
// Loop filter (vp9dsp_template.c loop_filter + vp9lpf.c driver)
// ============================================================================

/// The 8-wide loop filter kernel over one edge line set.
///
/// `dst` is the plane data, `base` the index of the `q0` pixel, `stridea` the
/// direction along the edge (advance per filtered line), `strideb` the
/// direction across the edge (pixels before/after the edge).
#[allow(clippy::too_many_arguments)]
fn lf_kernel(
    dst: &mut [u8],
    base: usize,
    stride: usize,
    e: i32,
    i: i32,
    h: i32,
    stridea: isize,
    strideb: isize,
    wd: usize,
) {
    let _ = stride;
    for n in 0..8 {
        let o = base as isize + n as isize * stridea;
        let idx = |k: isize| (o + k * strideb) as usize;
        let p3 = i32::from(dst[idx(-4)]);
        let p2 = i32::from(dst[idx(-3)]);
        let p1 = i32::from(dst[idx(-2)]);
        let p0 = i32::from(dst[idx(-1)]);
        let q0 = i32::from(dst[idx(0)]);
        let q1 = i32::from(dst[idx(1)]);
        let q2 = i32::from(dst[idx(2)]);
        let q3 = i32::from(dst[idx(3)]);

        let fm = (p3 - p2).abs() <= i
            && (p2 - p1).abs() <= i
            && (p1 - p0).abs() <= i
            && (q1 - q0).abs() <= i
            && (q2 - q1).abs() <= i
            && (q3 - q2).abs() <= i
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            continue;
        }

        let mut flat8out = false;
        let mut p = [0i32; 8];
        let mut q = [0i32; 8];
        p[0] = p0;
        p[1] = p1;
        p[2] = p2;
        p[3] = p3;
        q[0] = q0;
        q[1] = q1;
        q[2] = q2;
        q[3] = q3;

        if wd >= 16 {
            let p7 = i32::from(dst[idx(-8)]);
            let p6 = i32::from(dst[idx(-7)]);
            let p5 = i32::from(dst[idx(-6)]);
            let p4 = i32::from(dst[idx(-5)]);
            let q4 = i32::from(dst[idx(4)]);
            let q5 = i32::from(dst[idx(5)]);
            let q6 = i32::from(dst[idx(6)]);
            let q7 = i32::from(dst[idx(7)]);
            p[4] = p4;
            p[5] = p5;
            p[6] = p6;
            p[7] = p7;
            q[4] = q4;
            q[5] = q5;
            q[6] = q6;
            q[7] = q7;
            flat8out = (p7 - p0).abs() <= 1
                && (p6 - p0).abs() <= 1
                && (p5 - p0).abs() <= 1
                && (p4 - p0).abs() <= 1
                && (q4 - q0).abs() <= 1
                && (q5 - q0).abs() <= 1
                && (q6 - q0).abs() <= 1
                && (q7 - q0).abs() <= 1;
        }

        let flat8in = if wd >= 8 {
            (p3 - p0).abs() <= 1
                && (p2 - p0).abs() <= 1
                && (p1 - p0).abs() <= 1
                && (q1 - q0).abs() <= 1
                && (q2 - q0).abs() <= 1
                && (q3 - q0).abs() <= 1
        } else {
            false
        };

        if wd >= 16 && flat8out && flat8in {
            let (p0, p1, p2, p3, p7) = (p[0], p[1], p[2], p[3], p[7]);
            let (p4, p5, p6) = (p[4], p[5], p[6]);
            let (q0, q1, q2, q3, q7) = (q[0], q[1], q[2], q[3], q[7]);
            let (q4, q5, q6) = (q[4], q[5], q[6]);
            let v = [
                (p7 + p7 + p7 + p7 + p7 + p7 + p7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4,
                (p7 + p7 + p7 + p7 + p7 + p7 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4,
                (p7 + p7 + p7 + p7 + p7 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4,
                (p7 + p7 + p7 + p7 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4,
                (p7 + p7 + p7 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8) >> 4,
                (p7 + p7 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5 + 8) >> 4,
                (p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6 + 8) >> 4,
                (p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7 + 8) >> 4,
                (p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 + q7 + 8) >> 4,
                (p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 + q7 + q7 + 8) >> 4,
                (p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 + q7 + q7 + q7 + 8) >> 4,
                (p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 + q7 + q7 + q7 + q7 + 8) >> 4,
                (p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4,
                (p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 + q7 + q7 + q7 + q7 + q7 + q7 + 8) >> 4,
            ];
            for (k, vv) in v.iter().enumerate() {
                dst[idx(-7 + k as isize)] = *vv as u8;
            }
        } else if wd >= 8 && flat8in {
            let v = [
                (p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3,
                (p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3,
                (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3,
                (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3,
                (p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3 + 4) >> 3,
                (p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3 + 4) >> 3,
            ];
            for (k, vv) in v.iter().enumerate() {
                dst[idx(-3 + k as isize)] = *vv as u8;
            }
        } else {
            let hev = (p1 - p0).abs() > h || (q1 - q0).abs() > h;
            if hev {
                let f = (p1 - q1).clamp(-128, 127);
                let f = (3 * (q0 - p0) + f).clamp(-128, 127);
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                dst[idx(-1)] = clip_pixel(p0 + f2);
                dst[idx(0)] = clip_pixel(q0 - f1);
            } else {
                let f = (3 * (q0 - p0)).clamp(-128, 127);
                let f1 = (f + 4).min(127) >> 3;
                let f2 = (f + 3).min(127) >> 3;
                dst[idx(-1)] = clip_pixel(p0 + f2);
                dst[idx(0)] = clip_pixel(q0 - f1);
                let f = (f1 + 1) >> 1;
                dst[idx(-2)] = clip_pixel(p1 + f);
                dst[idx(1)] = clip_pixel(q1 - f);
            }
        }
    }
}

/// One `loop_filter_h_*_8_c` / `loop_filter_v_*_8_c` call.
#[allow(clippy::too_many_arguments)]
fn lf8(plane: &mut Plane, x: usize, y: usize, e: i32, i: i32, h: i32, dir_v: bool, wd: usize) {
    let stride = plane.stride;
    let base = plane.idx(x, y);
    let (stridea, strideb) = if dir_v { (1isize, stride as isize) } else { (stride as isize, 1isize) };
    lf_kernel(&mut plane.data, base, stride, e, i, h, stridea, strideb, wd);
}

/// `loop_filter_[hv]_16_16_c`: two 16-wide 8-row filters.
fn lf16(plane: &mut Plane, x: usize, y: usize, e: i32, i: i32, h: i32, dir_v: bool) {
    lf8(plane, x, y, e, i, h, dir_v, 16);
    if dir_v {
        lf8(plane, x + 8, y, e, i, h, dir_v, 16);
    } else {
        lf8(plane, x, y + 8, e, i, h, dir_v, 16);
    }
}

/// `loop_filter_[hv]_[48][48]_16_c`: two mixed-width 8-row filters.
#[allow(clippy::too_many_arguments)]
fn lf_mix(
    plane: &mut Plane,
    x: usize,
    y: usize,
    e: i32,
    i: i32,
    h: i32,
    dir_v: bool,
    wd1: usize,
    wd2: usize,
) {
    lf8(plane, x, y, e & 0xff, i & 0xff, h & 0xff, dir_v, wd1);
    if dir_v {
        lf8(plane, x + 8, y, e >> 8, i >> 8, h >> 8, dir_v, wd2);
    } else {
        lf8(plane, x, y + 8, e >> 8, i >> 8, h >> 8, dir_v, wd2);
    }
}

/// `filter_plane_cols` (vp9lpf.c): filter vertical edges between columns.
#[allow(clippy::too_many_arguments)]
fn filter_plane_cols(
    plane: &mut Plane,
    col: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    dst_x: usize,
    dst_y: usize,
    lut: &FilterLut,
) {
    let mut lvl_off = 0usize;
    let mut y_px = dst_y;
    let mut y = 0usize;
    while y < 8 {
        let mut x_px = dst_x;
        let mut l_off = lvl_off;
        let hmask1 = mask[y];
        let hmask2 = mask[y + 1 + ss_v];
        let hm1 = u32::from(hmask1[0]) | u32::from(hmask1[1]) | u32::from(hmask1[2]);
        let hm13 = u32::from(hmask1[3]);
        let hm2 = u32::from(hmask2[1]) | u32::from(hmask2[2]);
        let hm23 = u32::from(hmask2[3]);
        let hm = hm1 | hm2 | hm13 | hm23;
        let mut x = 1u32;
        while hm & !(x - 1) != 0 {
            if col != 0 || x > 1 {
                if hm1 & x != 0 {
                    let mut l = lvl[l_off];
                    let mut hh = i32::from(l >> 4);
                    let mut e = i32::from(lut.mblim_lut[l as usize]);
                    let mut ii = i32::from(lut.lim_lut[l as usize]);
                    if u32::from(hmask1[0]) & x != 0 {
                        if u32::from(hmask2[0]) & x != 0 {
                            debug_assert_eq!(lvl[l_off + (8 << ss_v)], l);
                            lf16(plane, x_px, y_px, e, ii, hh, false);
                        } else {
                            lf8(plane, x_px, y_px, e, ii, hh, false, 16);
                        }
                    } else if hm2 & x != 0 {
                        l = lvl[l_off + (8 << ss_v)];
                        hh |= i32::from(l >> 4) << 8;
                        e |= i32::from(lut.mblim_lut[l as usize]) << 8;
                        ii |= i32::from(lut.lim_lut[l as usize]) << 8;
                        lf_mix(
                            plane,
                            x_px,
                            y_px,
                            e,
                            ii,
                            hh,
                            false,
                            if u32::from(hmask1[1]) & x != 0 { 8 } else { 4 },
                            if u32::from(hmask2[1]) & x != 0 { 8 } else { 4 },
                        );
                    } else {
                        lf8(
                            plane,
                            x_px,
                            y_px,
                            e,
                            ii,
                            hh,
                            false,
                            if u32::from(hmask1[1]) & x != 0 { 8 } else { 4 },
                        );
                    }
                } else if hm2 & x != 0 {
                    let l = lvl[l_off + (8 << ss_v)];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    lf8(
                        plane,
                        x_px,
                        y_px + 8,
                        e,
                        ii,
                        hh,
                        false,
                        if u32::from(hmask2[1]) & x != 0 { 8 } else { 4 },
                    );
                }
            }
            if ss_h != 0 {
                if x & 0xAA != 0 {
                    l_off += 2;
                }
            } else {
                if hm13 & x != 0 {
                    let l = lvl[l_off];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    if hm23 & x != 0 {
                        let l2 = lvl[l_off + (8 << ss_v)];
                        let hh2 = hh | (i32::from(l2 >> 4) << 8);
                        let e2 = e | (i32::from(lut.mblim_lut[l2 as usize]) << 8);
                        let ii2 = ii | (i32::from(lut.lim_lut[l2 as usize]) << 8);
                        lf_mix(plane, x_px + 4, y_px, e2, ii2, hh2, false, 4, 4);
                    } else {
                        lf8(plane, x_px + 4, y_px, e, ii, hh, false, 4);
                    }
                } else if hm23 & x != 0 {
                    let l = lvl[l_off + (8 << ss_v)];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    lf8(plane, x_px + 4, y_px + 8, e, ii, hh, false, 4);
                }
                l_off += 1;
            }
            x <<= 1;
            x_px += 8 >> ss_h;
        }
        y += 2 << ss_v;
        y_px += 16;
        lvl_off += 16 << ss_v;
    }
}

/// `filter_plane_rows` (vp9lpf.c): filter horizontal edges between rows.
#[allow(clippy::too_many_arguments)]
fn filter_plane_rows(
    plane: &mut Plane,
    row: usize,
    ss_h: usize,
    ss_v: usize,
    lvl: &[u8; 64],
    mask: &[[u8; 4]; 8],
    dst_x: usize,
    dst_y: usize,
    lut: &FilterLut,
) {
    let mut lvl_off = 0usize;
    let mut y_px = dst_y;
    for y in 0..8 {
        let mut x_px = dst_x;
        let mut l_off = lvl_off;
        let vmask = mask[y];
        let vm = u32::from(vmask[0]) | u32::from(vmask[1]) | u32::from(vmask[2]);
        let vm3 = u32::from(vmask[3]);
        let mut x = 1u32;
        while vm & !(x - 1) != 0 {
            if row != 0 || y != 0 {
                if vm & x != 0 {
                    let l = lvl[l_off];
                    let mut hh = i32::from(l >> 4);
                    let mut e = i32::from(lut.mblim_lut[l as usize]);
                    let mut ii = i32::from(lut.lim_lut[l as usize]);
                    if u32::from(vmask[0]) & x != 0 {
                        if u32::from(vmask[0]) & (x << (1 + ss_h)) != 0 {
                            debug_assert_eq!(lvl[l_off + 1 + ss_h], l);
                            lf16(plane, x_px, y_px, e, ii, hh, true);
                        } else {
                            lf8(plane, x_px, y_px, e, ii, hh, true, 16);
                        }
                    } else if vm & (x << (1 + ss_h)) != 0 {
                        let l2 = lvl[l_off + 1 + ss_h];
                        hh |= i32::from(l2 >> 4) << 8;
                        e |= i32::from(lut.mblim_lut[l2 as usize]) << 8;
                        ii |= i32::from(lut.lim_lut[l2 as usize]) << 8;
                        lf_mix(
                            plane,
                            x_px,
                            y_px,
                            e,
                            ii,
                            hh,
                            true,
                            if u32::from(vmask[1]) & x != 0 { 8 } else { 4 },
                            if u32::from(vmask[1]) & (x << (1 + ss_h)) != 0 { 8 } else { 4 },
                        );
                    } else {
                        lf8(
                            plane,
                            x_px,
                            y_px,
                            e,
                            ii,
                            hh,
                            true,
                            if u32::from(vmask[1]) & x != 0 { 8 } else { 4 },
                        );
                    }
                } else if vm & (x << (1 + ss_h)) != 0 {
                    let l = lvl[l_off + 1 + ss_h];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    lf8(
                        plane,
                        x_px + 8,
                        y_px,
                        e,
                        ii,
                        hh,
                        true,
                        if u32::from(vmask[1]) & (x << (1 + ss_h)) != 0 { 8 } else { 4 },
                    );
                }
            }
            if ss_v == 0 {
                if vm3 & x != 0 {
                    let l = lvl[l_off];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    if vm3 & (x << (1 + ss_h)) != 0 {
                        let l2 = lvl[l_off + 1 + ss_h];
                        let hh2 = hh | (i32::from(l2 >> 4) << 8);
                        let e2 = e | (i32::from(lut.mblim_lut[l2 as usize]) << 8);
                        let ii2 = ii | (i32::from(lut.lim_lut[l2 as usize]) << 8);
                        lf_mix(plane, x_px, y_px + 4, e2, ii2, hh2, true, 4, 4);
                    } else {
                        lf8(plane, x_px, y_px + 4, e, ii, hh, true, 4);
                    }
                } else if vm3 & (x << (1 + ss_h)) != 0 {
                    let l = lvl[l_off + 1 + ss_h];
                    let hh = i32::from(l >> 4);
                    let e = i32::from(lut.mblim_lut[l as usize]);
                    let ii = i32::from(lut.lim_lut[l as usize]);
                    lf8(plane, x_px + 8, y_px + 4, e, ii, hh, true, 4);
                }
            }
            x <<= 2 << ss_h;
            x_px += 16;
            l_off += 2 << ss_h;
        }
        if ss_v != 0 {
            if y & 1 != 0 {
                lvl_off += 16;
            }
        } else {
            lvl_off += 8;
        }
        y_px += 8 >> ss_v;
    }
}

/// `ff_vp9_loopfilter_sb`.
fn loopfilter_sb(
    frame: &mut FrameBuf,
    lflvl: &Vp9Filter,
    row: usize,
    col: usize,
    lut: &FilterLut,
    ss_h: usize,
    ss_v: usize,
) {
    let x = col * 8;
    let y = row * 8;
    {
        let plane = &mut frame.y;
        filter_plane_cols(plane, col, 0, 0, &lflvl.level, &lflvl.mask[0][0], x, y, lut);
        filter_plane_rows(plane, row, 0, 0, &lflvl.level, &lflvl.mask[0][1], x, y, lut);
    }
    let m = ss_h | ss_v;
    for p in 0..2 {
        let plane = frame.plane_mut(1 + p);
        let px = x >> ss_h;
        let py = y >> ss_v;
        filter_plane_cols(plane, col, ss_h, ss_v, &lflvl.level, &lflvl.mask[m][0], px, py, lut);
        filter_plane_rows(plane, row, ss_h, ss_v, &lflvl.level, &lflvl.mask[m][1], px, py, lut);
    }
}


// ============================================================================
// Tile data (VP9TileData)
// ============================================================================

/// Per-tile mutable state.
pub struct TileData {
    pub row: usize,
    pub row7: usize,
    pub col: usize,
    pub col7: usize,
    pub tile_col_start: usize,

    pub left_partition_ctx: [u8; 8],
    pub left_skip_ctx: [u8; 8],
    pub left_mode_ctx: [u8; 16],
    pub left_y_nnz_ctx: [u8; 16],
    pub left_uv_nnz_ctx: [[u8; 16]; 2],
    pub left_segpred_ctx: [u8; 8],
    pub left_txfm_ctx: [u8; 8],
    pub left_intra_ctx: [u8; 8],
    pub left_comp_ctx: [u8; 8],
    pub left_ref_ctx: [u8; 8],
    pub left_filter_ctx: [u8; 8],
    pub left_mv_ctx: [[Mv; 2]; 16],
    pub min_mv: Mv,
    pub max_mv: Mv,

    pub b: Vp9Block,

    /// Symbol counts for probability adaptation (`VP9TileData.counts`).
    pub counts: Counts,

    // coefficient buffers for one block
    pub block: [i16; 64 * 64],
    pub uvblock: [[i16; 32 * 32]; 2],
    pub eob: [u16; 16 * 16],
    pub uveob: [[u16; 8 * 8]; 2],

    /// Set when an unsupported feature is hit inside a tile.
    pub error_info: i32,
}

impl Default for TileData {
    fn default() -> Self {
        Self {
            row: 0,
            row7: 0,
            col: 0,
            col7: 0,
            tile_col_start: 0,
            left_partition_ctx: [0; 8],
            left_skip_ctx: [0; 8],
            left_mode_ctx: [0; 16],
            left_y_nnz_ctx: [0; 16],
            left_uv_nnz_ctx: [[0; 16]; 2],
            left_segpred_ctx: [0; 8],
            left_txfm_ctx: [0; 8],
            left_intra_ctx: [0; 8],
            left_comp_ctx: [0; 8],
            left_ref_ctx: [0; 8],
            left_filter_ctx: [0; 8],
            left_mv_ctx: [[Mv::default(); 2]; 16],
            min_mv: Mv::default(),
            max_mv: Mv::default(),
            b: Vp9Block::default(),
            counts: Counts::default(),
            block: [0; 64 * 64],
            uvblock: [[0; 32 * 32]; 2],
            eob: [0; 16 * 16],
            uveob: [[0; 8 * 8]; 2],
            error_info: 0,
        }
    }
}

/// `setctx_2d`.
fn setctx_2d(ptr: &mut [u8], stride: usize, w: usize, h: usize, v: u8) {
    for y in 0..h {
        ptr[y * stride..y * stride + w].fill(v);
    }
}

// ============================================================================
// Mode info parsing (vp9block.c decode_mode)
// ============================================================================

const MAX_TX_FOR_BL_BP: [usize; 13] = [
    TX_32X32, TX_32X32, TX_32X32, TX_32X32, TX_16X16, TX_16X16, TX_16X16, TX_8X8, TX_8X8, TX_8X8,
    TX_4X4, TX_4X4, TX_4X4,
];

const ABOVE_CTX: [u8; 13] =
    [0x0, 0x0, 0x8, 0x8, 0x8, 0xc, 0xc, 0xc, 0xe, 0xe, 0xe, 0xf, 0xf];
const LEFT_CTX: [u8; 13] = [0x0, 0x8, 0x0, 0x8, 0xc, 0x8, 0xc, 0xe, 0xc, 0xe, 0xf, 0xe, 0xf];

// ============================================================================
// Coefficient token decoding (vp9block.c decode_coeffs)
// ============================================================================

/// `decode_coeffs_b_generic` for 8-bit streams.
#[allow(clippy::too_many_arguments)]
fn decode_coeffs_b_generic(
    c: &mut VpxRangeCoder,
    coef: &mut [i16],
    n_coeffs: usize,
    is_tx32x32: bool,
    p: &[[[u8; 11]; 6]; 6],
    nnz_in: usize,
    scan: &[i16],
    nb: &[[i16; 2]],
    band_counts: &[i16; 8],
    qmul: &[i16; 2],
    cnt: &mut [[[u32; 3]; 6]; 6],
    eob: &mut [[[u32; 2]; 6]; 6],
) -> usize {
    let mut i = 0usize;
    let mut band = 0usize;
    let mut band_left = i32::from(band_counts[0]);
    let mut nnz = nnz_in;
    let mut tp: &[u8; 11] = &p[0][nnz];
    let mut cache = [0u8; 1024];

    'outer: loop {
        let val = c.get_prob_branchy(tp[0]);
        eob[band.min(5)][nnz][val as usize] += 1;
        if val == 0 {
            // eob
            break;
        }
        'skip: loop {
            if c.get_prob_branchy(tp[1]) == 0 {
                // zero token
                cnt[band.min(5)][nnz][0] += 1;
                band_left -= 1;
                if band_left == 0 {
                    band += 1;
                    band_left = i32::from(band_counts[band]);
                }
                cache[scan[i] as usize] = 0;
                nnz = (1 + usize::from(cache[nb[i][0] as usize])
                    + usize::from(cache[nb[i][1] as usize]))
                    >> 1;
                tp = &p[band.min(5)][nnz];
                i += 1;
                if i == n_coeffs {
                    break 'outer; // invalid input; blocks should end with EOB
                }
                continue 'skip;
            }

            let rc = scan[i] as usize;
            let val: i32;
            if c.get_prob_branchy(tp[2]) == 0 {
                // one
                cnt[band.min(5)][nnz][1] += 1;
                val = 1;
                cache[rc] = 1;
            } else {
                cnt[band.min(5)][nnz][2] += 1;
                if c.get_prob_branchy(tp[3]) == 0 {
                    // 2, 3, 4
                    if c.get_prob_branchy(tp[4]) == 0 {
                        val = 2;
                        cache[rc] = 2;
                    } else {
                        val = 3 + c.get_prob(tp[5]);
                        cache[rc] = 3;
                    }
                } else if c.get_prob_branchy(tp[6]) == 0 {
                    // cat1/2
                    cache[rc] = 4;
                    if c.get_prob_branchy(tp[7]) == 0 {
                        val = c.get_prob(159) + 5;
                    } else {
                        val = (c.get_prob(165) << 1) + 7 + c.get_prob(145);
                    }
                } else {
                    // cat 3-6
                    cache[rc] = 5;
                    if c.get_prob_branchy(tp[8]) == 0 {
                        if c.get_prob_branchy(tp[9]) == 0 {
                            val = 11
                                + (c.get_prob(173) << 2)
                                + (c.get_prob(148) << 1)
                                + c.get_prob(140);
                        } else {
                            val = 19
                                + (c.get_prob(176) << 3)
                                + (c.get_prob(155) << 2)
                                + (c.get_prob(140) << 1)
                                + c.get_prob(135);
                        }
                    } else if c.get_prob_branchy(tp[10]) == 0 {
                        val = (c.get_prob(180) << 4)
                            + 35
                            + (c.get_prob(157) << 3)
                            + (c.get_prob(141) << 2)
                            + (c.get_prob(134) << 1)
                            + c.get_prob(130);
                    } else {
                        let mut v = 67;
                        // 8-bit: no extra high bit depth bits
                        v += c.get_prob(254) << 13;
                        v += c.get_prob(254) << 12;
                        v += c.get_prob(254) << 11;
                        v += c.get_prob(252) << 10;
                        v += c.get_prob(249) << 9;
                        v += c.get_prob(243) << 8;
                        v += c.get_prob(230) << 7;
                        v += c.get_prob(196) << 6;
                        v += c.get_prob(177) << 5;
                        v += c.get_prob(153) << 4;
                        v += c.get_prob(140) << 3;
                        v += c.get_prob(133) << 2;
                        v += c.get_prob(130) << 1;
                        v += c.get_prob(129);
                        val = v;
                    }
                }
            }

            band_left -= 1;
            if band_left == 0 {
                band += 1;
                band_left = i32::from(band_counts[band]);
            }
            let sign = c.get_bool() != 0;
            let sv = if sign { -val } else { val };
            let qm = i32::from(qmul[usize::from(i > 0)]);
            coef[rc] = if is_tx32x32 {
                ((sv as u32).wrapping_mul(qm as u32) as i32 / 2) as i16
            } else {
                sv.wrapping_mul(qm) as i16
            };
            nnz = (1 + usize::from(cache[nb[i][0] as usize])
                + usize::from(cache[nb[i][1] as usize]))
                >> 1;
            // C reads p[band] one past the array on the final coefficient;
            // clamp so the (unused) read stays in bounds.
            tp = &p[band.min(5)][nnz];
            i += 1;
            if i >= n_coeffs {
                break 'outer;
            }
            continue 'outer;
        }
    }
    i
}

/// `ff_vp9_scans[tx][txtp]`.
fn scan(tx: usize, txtp: usize) -> (&'static [i16], &'static [[i16; 2]]) {
    match (tx, txtp) {
        (0, 0) => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB),
        (0, 1) => (&COL_SCAN_4X4, &COL_SCAN_4X4_NB),
        (0, 2) => (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NB),
        (0, _) => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB),
        (1, 0) => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NB),
        (1, 1) => (&COL_SCAN_8X8, &COL_SCAN_8X8_NB),
        (1, 2) => (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NB),
        (1, _) => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NB),
        (2, 0) => (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NB),
        (2, 1) => (&COL_SCAN_16X16, &COL_SCAN_16X16_NB),
        (2, 2) => (&ROW_SCAN_16X16, &ROW_SCAN_16X16_NB),
        (2, _) => (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NB),
        (3, _) => (&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32_NB),
        _ => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NB), // lossless
    }
}

const BAND_COUNTS: [[i16; 8]; 4] = [
    [1, 2, 3, 4, 3, 16 - 13, 0, 0],
    [1, 2, 3, 4, 11, 64 - 21, 0, 0],
    [1, 2, 3, 4, 11, 256 - 21, 0, 0],
    [1, 2, 3, 4, 11, 1024 - 21, 0, 0],
];

fn merge_ctx(arr: &mut [u8], end: usize, step: usize) {
    let mut n = 0;
    while n < end {
        let v = match step {
            2 => u32::from(u16::from_le_bytes([arr[n], arr[n + 1]])) != 0,
            4 => u32::from_le_bytes([arr[n], arr[n + 1], arr[n + 2], arr[n + 3]]) != 0,
            _ => u64::from_le_bytes([
                arr[n], arr[n + 1], arr[n + 2], arr[n + 3], arr[n + 4], arr[n + 5], arr[n + 6],
                arr[n + 7],
            ]) != 0,
        };
        arr[n] = u8::from(v);
        n += step;
    }
}

fn splat_ctx(arr: &mut [u8], end: usize, step: usize, cond: bool) {
    match step {
        2 => {
            let mut n = 1;
            while n < end {
                arr[n] = arr[n - 1];
                n += 2;
            }
        }
        4 => {
            let mut n = 0;
            while n < end {
                if cond {
                    let v = arr[n];
                    arr[n..n + 4].fill(v);
                } else {
                    let v = arr[n];
                    let cnt = (end - n - 1).min(3);
                    arr[n + 1..n + 1 + cnt].fill(v);
                }
                n += 4;
            }
        }
        _ => {
            let mut n = 0;
            while n < end {
                if cond {
                    let v = arr[n];
                    arr[n..n + 8].fill(v);
                } else {
                    let v = arr[n];
                    let cnt = (end - n - 1).min(7);
                    arr[n + 1..n + 1 + cnt].fill(v);
                }
                n += 8;
            }
        }
    }
}


// ============================================================================
// Block decode (vp9block.c ff_vp9_decode_block) and reconstruction
// ============================================================================

const EDGE_LEFT: u8 = 1;
const EDGE_TOP: u8 = 2;
const EDGE_TOPLEFT: u8 = 4;
const EDGE_TOPRIGHT: u8 = 8;
const EDGE_INVERT_LEFT: u8 = 16;

/// `edges[N_INTRA_PRED_MODES]` from vp9recon.c.
const EDGES: [u8; 15] = [
    EDGE_TOP,                                        // VERT_PRED
    EDGE_LEFT,                                       // HOR_PRED
    EDGE_TOP | EDGE_LEFT,                             // DC_PRED
    EDGE_TOP | EDGE_TOPRIGHT,                         // DIAG_DOWN_LEFT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT,              // DIAG_DOWN_RIGHT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT,              // VERT_RIGHT_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT,              // HOR_DOWN_PRED
    EDGE_TOP | EDGE_TOPRIGHT,                         // VERT_LEFT_PRED
    EDGE_LEFT | EDGE_INVERT_LEFT,                     // HOR_UP_PRED
    EDGE_LEFT | EDGE_TOP | EDGE_TOPLEFT,              // TM_VP8_PRED
    EDGE_LEFT,                                       // LEFT_DC_PRED
    EDGE_TOP,                                        // TOP_DC_PRED
    0,                                               // DC_128_PRED
    0,                                               // DC_127_PRED
    0,                                               // DC_129_PRED
];

/// `mode_conv[mode][have_left][have_top]`.
const MODE_CONV: [[[u8; 2]; 2]; 10] = [
    [[DC_127_PRED, VERT_PRED], [DC_127_PRED, VERT_PRED]],
    [[DC_129_PRED, DC_129_PRED], [HOR_PRED, HOR_PRED]],
    [[DC_128_PRED, TOP_DC_PRED], [LEFT_DC_PRED, DC_PRED]],
    [
        [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
        [DC_127_PRED, DIAG_DOWN_LEFT_PRED],
    ],
    [
        [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
        [DIAG_DOWN_RIGHT_PRED, DIAG_DOWN_RIGHT_PRED],
    ],
    [
        [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
        [VERT_RIGHT_PRED, VERT_RIGHT_PRED],
    ],
    [
        [HOR_DOWN_PRED, HOR_DOWN_PRED],
        [HOR_DOWN_PRED, HOR_DOWN_PRED],
    ],
    [
        [DC_127_PRED, VERT_LEFT_PRED],
        [DC_127_PRED, VERT_LEFT_PRED],
    ],
    [[DC_129_PRED, DC_129_PRED], [HOR_UP_PRED, HOR_UP_PRED]],
    [[DC_129_PRED, VERT_PRED], [HOR_PRED, TM_VP8_PRED]],
];

impl DecCtx {
    fn decode_mode(&mut self, c: &mut VpxRangeCoder, td: &mut TileData) {
        let mut b = td.b;
        let row = td.row;
        let col = td.col;
        let row7 = td.row7;
        let max_tx = MAX_TX_FOR_BL_BP[b.bs];
        let bw4 = usize::from(BWH_TAB[1][b.bs][0]);
        let w4 = (self.cols - col).min(bw4);
        let bh4 = usize::from(BWH_TAB[1][b.bs][1]);
        let h4 = (self.rows - row).min(bh4);
        let have_a = row > 0;
        let have_l = col > td.tile_col_start;

        // segment id
        if !self.h.segmentation.enabled {
            b.seg_id = 0;
        } else if self.h.keyframe || self.h.intraonly {
            b.seg_id = if !self.h.segmentation.update_map {
                0
            } else {
                c.get_tree(&SEGMENTATION_TREE, &self.h.segmentation.prob) as u8
            };
        } else if !self.h.segmentation.update_map
            || (self.h.segmentation.temporal
                && c.get_prob_branchy(
                    self.h.segmentation.pred_prob
                        [self.above_segpred_ctx[col] as usize + td.left_segpred_ctx[row7] as usize],
                ) != 0)
        {
            if !self.h.errorres {
                if let Some(refsegmap) = &self.segmap_ref {
                    let mut pred = 8u8;
                    for yy in 0..h4 {
                        let idx_base = (yy + row) * 8 * self.sb_cols + col;
                        for xx in 0..w4 {
                            pred = pred.min(refsegmap.get(idx_base + xx).copied().unwrap_or(0));
                        }
                    }
                    b.seg_id = pred;
                } else {
                    b.seg_id = 0;
                }
            } else {
                b.seg_id = 0;
            }
            self.above_segpred_ctx[col..col + w4].fill(1);
            td.left_segpred_ctx[row7..row7 + h4].fill(1);
        } else {
            b.seg_id = c.get_tree(&SEGMENTATION_TREE, &self.h.segmentation.prob) as u8;
            self.above_segpred_ctx[col..col + w4].fill(0);
            td.left_segpred_ctx[row7..row7 + h4].fill(0);
        }
        if self.h.segmentation.enabled
            && (self.h.segmentation.update_map || self.h.keyframe || self.h.intraonly)
        {
            if let Some(f) = &mut self.frame {
                setctx_2d(
                    &mut f.seg_map[row * 8 * self.sb_cols + col..],
                    8 * self.sb_cols,
                    bw4,
                    bh4,
                    b.seg_id,
                );
            }
        }

        // skip flag
        b.skip = u8::from(
            self.h.segmentation.enabled
                && self.h.segmentation.feat[b.seg_id as usize].skip_enabled,
        );
        if b.skip == 0 {
            let cc = usize::from(td.left_skip_ctx[row7] + self.above_skip_ctx[col]);
            b.skip = c.get_prob(self.prob.p.skip[cc]) as u8;
            td.counts.skip[cc][b.skip as usize] += 1;
        }

        // intra/inter
        if self.h.keyframe || self.h.intraonly {
            b.intra = 1;
        } else if self.h.segmentation.enabled
            && self.h.segmentation.feat[b.seg_id as usize].ref_enabled
        {
            b.intra = u8::from(self.h.segmentation.feat[b.seg_id as usize].ref_val == 0);
        } else {
            let cc: usize = if have_a && have_l {
                let mut cc = usize::from(self.above_intra_ctx[col] + td.left_intra_ctx[row7]);
                cc += usize::from(cc == 2);
                cc
            } else if have_a {
                2 * usize::from(self.above_intra_ctx[col])
            } else if have_l {
                2 * usize::from(td.left_intra_ctx[row7])
            } else {
                0
            };
            let bit = c.get_prob(self.prob.p.intra[cc]);
            td.counts.intra[cc][bit as usize] += 1;
            b.intra = u8::from(bit == 0);
        }

        // transform size
        if (b.intra != 0 || b.skip == 0) && self.h.txfmmode == TX_SWITCHABLE {
            let cc: usize = if have_a {
                if have_l {
                    let v = (if self.above_skip_ctx[col] != 0 {
                        max_tx as i32
                    } else {
                        i32::from(self.above_txfm_ctx[col])
                    }) + (if td.left_skip_ctx[row7] != 0 {
                        max_tx as i32
                    } else {
                        i32::from(td.left_txfm_ctx[row7])
                    });
                    usize::from(v > max_tx as i32)
                } else if self.above_skip_ctx[col] != 0 {
                    1
                } else {
                    usize::from(i32::from(self.above_txfm_ctx[col]) * 2 > max_tx as i32)
                }
            } else if have_l {
                if td.left_skip_ctx[row7] != 0 {
                    1
                } else {
                    usize::from(i32::from(td.left_txfm_ctx[row7]) * 2 > max_tx as i32)
                }
            } else {
                1
            };
            match max_tx {
                TX_32X32 => {
                    b.tx = c.get_prob(self.prob.p.tx32p[cc][0]) as usize;
                    if b.tx != 0 {
                        b.tx += c.get_prob(self.prob.p.tx32p[cc][1]) as usize;
                        if b.tx == 2 {
                            b.tx += c.get_prob(self.prob.p.tx32p[cc][2]) as usize;
                        }
                    }
                    td.counts.tx32p[cc][b.tx] += 1;
                }
                TX_16X16 => {
                    b.tx = c.get_prob(self.prob.p.tx16p[cc][0]) as usize;
                    if b.tx != 0 {
                        b.tx += c.get_prob(self.prob.p.tx16p[cc][1]) as usize;
                    }
                    td.counts.tx16p[cc][b.tx] += 1;
                }
                TX_8X8 => {
                    b.tx = c.get_prob(self.prob.p.tx8p[cc]) as usize;
                    td.counts.tx8p[cc][b.tx] += 1;
                }
                _ => {
                    b.tx = TX_4X4;
                }
            }
        } else {
            b.tx = max_tx.min(self.h.txfmmode);
        }

        // prediction modes
        let mut filter_id = 0usize;
        if self.h.keyframe || self.h.intraonly {
            let a_off = col * 2;
            let l_off = row7 * 2;
            b.comp = 0;
            if b.bs > BS_8x8 {
                b.mode[0] = c.get_tree(
                    &INTRAMODE_TREE,
                    &DEFAULT_KF_YMODE_PROBS[self.above_mode_ctx[a_off] as usize]
                        [td.left_mode_ctx[l_off] as usize],
                ) as u8;
                self.above_mode_ctx[a_off] = b.mode[0];
                if b.bs != BS_8x4 {
                    b.mode[1] = c.get_tree(
                        &INTRAMODE_TREE,
                        &DEFAULT_KF_YMODE_PROBS[self.above_mode_ctx[a_off + 1] as usize]
                            [b.mode[0] as usize],
                    ) as u8;
                    td.left_mode_ctx[l_off] = b.mode[1];
                    self.above_mode_ctx[a_off + 1] = b.mode[1];
                } else {
                    td.left_mode_ctx[l_off] = b.mode[0];
                    self.above_mode_ctx[a_off + 1] = b.mode[0];
                    b.mode[1] = b.mode[0];
                }
                if b.bs != BS_4x8 {
                    b.mode[2] = c.get_tree(
                        &INTRAMODE_TREE,
                        &DEFAULT_KF_YMODE_PROBS[self.above_mode_ctx[a_off] as usize]
                            [td.left_mode_ctx[l_off + 1] as usize],
                    ) as u8;
                    self.above_mode_ctx[a_off] = b.mode[2];
                    if b.bs != BS_8x4 {
                        b.mode[3] = c.get_tree(
                            &INTRAMODE_TREE,
                            &DEFAULT_KF_YMODE_PROBS[self.above_mode_ctx[a_off + 1] as usize]
                                [b.mode[2] as usize],
                        ) as u8;
                        td.left_mode_ctx[l_off + 1] = b.mode[3];
                        self.above_mode_ctx[a_off + 1] = b.mode[3];
                    } else {
                        td.left_mode_ctx[l_off + 1] = b.mode[2];
                        self.above_mode_ctx[a_off + 1] = b.mode[2];
                        b.mode[3] = b.mode[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    td.left_mode_ctx[l_off + 1] = b.mode[1];
                    self.above_mode_ctx[a_off + 1] = b.mode[1];
                    b.mode[3] = b.mode[1];
                }
            } else {
                b.mode[0] = c.get_tree(
                    &INTRAMODE_TREE,
                    &DEFAULT_KF_YMODE_PROBS[self.above_mode_ctx[a_off] as usize]
                        [td.left_mode_ctx[l_off] as usize],
                ) as u8;
                b.mode[3] = b.mode[0];
                b.mode[2] = b.mode[0];
                b.mode[1] = b.mode[0];
                let bw = usize::from(BWH_TAB[0][b.bs][0]);
                let bh = usize::from(BWH_TAB[0][b.bs][1]);
                self.above_mode_ctx[a_off..a_off + bw].fill(b.mode[0]);
                td.left_mode_ctx[l_off..l_off + bh].fill(b.mode[0]);
            }
            b.uvmode = c.get_tree(
                &INTRAMODE_TREE,
                &DEFAULT_KF_UVMODE_PROBS[b.mode[3] as usize],
            ) as u8;
        } else if b.intra != 0 {
            // Intra block inside an inter frame.
            b.comp = 0;
            if b.bs > BS_8x8 {
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]) as u8;
                td.counts.y_mode[0][b.mode[0] as usize] += 1;
                if b.bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]) as u8;
                    td.counts.y_mode[0][b.mode[1] as usize] += 1;
                } else {
                    b.mode[1] = b.mode[0];
                }
                if b.bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]) as u8;
                    td.counts.y_mode[0][b.mode[2] as usize] += 1;
                    if b.bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[0]) as u8;
                        td.counts.y_mode[0][b.mode[3] as usize] += 1;
                    } else {
                        b.mode[3] = b.mode[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mode[3] = b.mode[1];
                }
            } else {
                let sz = SIZE_GROUP[b.bs];
                b.mode[0] = c.get_tree(&INTRAMODE_TREE, &self.prob.p.y_mode[sz]) as u8;
                b.mode[1] = b.mode[0];
                b.mode[2] = b.mode[0];
                b.mode[3] = b.mode[0];
                td.counts.y_mode[sz][b.mode[3] as usize] += 1;
            }
            b.uvmode = c.get_tree(
                &INTRAMODE_TREE,
                &self.prob.p.uv_mode[b.mode[3] as usize],
            ) as u8;
            td.counts.uv_mode[b.mode[3] as usize][b.uvmode as usize] += 1;
        } else {
            // Inter block.
            if self.h.segmentation.enabled
                && self.h.segmentation.feat[b.seg_id as usize].ref_enabled
            {
                b.comp = 0;
                b.ref_[0] = self.h.segmentation.feat[b.seg_id as usize].ref_val - 1;
            } else {
                // comp_pred flag
                if self.h.comppredmode != PRED_SWITCHABLE {
                    b.comp = u8::from(self.h.comppredmode == PRED_COMPREF);
                } else {
                    let cc: usize = if have_a {
                        if have_l {
                            if self.above_comp_ctx[col] != 0 && td.left_comp_ctx[row7] != 0 {
                                4
                            } else if self.above_comp_ctx[col] != 0 {
                                2 + usize::from(
                                    td.left_intra_ctx[row7] != 0
                                        || td.left_ref_ctx[row7] == self.h.fixcompref,
                                )
                            } else if td.left_comp_ctx[row7] != 0 {
                                2 + usize::from(
                                    self.above_intra_ctx[col] != 0
                                        || self.above_ref_ctx[col] == self.h.fixcompref,
                                )
                            } else {
                                usize::from(
                                    ((self.above_intra_ctx[col] == 0
                                        && self.above_ref_ctx[col] == self.h.fixcompref) as u8)
                                        ^ ((td.left_intra_ctx[row7] == 0
                                            && td.left_ref_ctx[row7] == self.h.fixcompref)
                                            as u8),
                                )
                            }
                        } else if self.above_comp_ctx[col] != 0 {
                            3
                        } else {
                            usize::from(
                                self.above_intra_ctx[col] == 0
                                    && self.above_ref_ctx[col] == self.h.fixcompref,
                            )
                        }
                    } else if have_l {
                        if td.left_comp_ctx[row7] != 0 {
                            3
                        } else {
                            usize::from(
                                td.left_intra_ctx[row7] == 0
                                    && td.left_ref_ctx[row7] == self.h.fixcompref,
                            )
                        }
                    } else {
                        1
                    };
                    b.comp = c.get_prob(self.prob.p.comp[cc]) as u8;
                    td.counts.comp[cc][b.comp as usize] += 1;
                }

                if b.comp != 0 {
                    // two references
                    let fix_idx = self.h.signbias[self.h.fixcompref as usize] as usize;
                    let var_idx = 1 - fix_idx;
                    b.ref_[fix_idx] = self.h.fixcompref;
                    let cc: usize = if have_a {
                        if have_l {
                            if self.above_intra_ctx[col] != 0 {
                                if td.left_intra_ctx[row7] != 0 {
                                    2
                                } else {
                                    1 + 2 * usize::from(
                                        td.left_ref_ctx[row7] != self.h.varcompref[1],
                                    )
                                }
                            } else if td.left_intra_ctx[row7] != 0 {
                                1 + 2 * usize::from(
                                    self.above_ref_ctx[col] != self.h.varcompref[1],
                                )
                            } else {
                                let refl = td.left_ref_ctx[row7];
                                let refa = self.above_ref_ctx[col];
                                if refl == refa && refa == self.h.varcompref[1] {
                                    0
                                } else if td.left_comp_ctx[row7] == 0
                                    && self.above_comp_ctx[col] == 0
                                {
                                    if (refa == self.h.fixcompref
                                        && refl == self.h.varcompref[0])
                                        || (refl == self.h.fixcompref
                                            && refa == self.h.varcompref[0])
                                    {
                                        4
                                    } else if refa == refl {
                                        3
                                    } else {
                                        1
                                    }
                                } else if td.left_comp_ctx[row7] == 0 {
                                    if refa == self.h.varcompref[1]
                                        && refl != self.h.varcompref[1]
                                    {
                                        1
                                    } else if refl == self.h.varcompref[1]
                                        && refa != self.h.varcompref[1]
                                    {
                                        2
                                    } else {
                                        4
                                    }
                                } else if self.above_comp_ctx[col] == 0 {
                                    if refl == self.h.varcompref[1]
                                        && refa != self.h.varcompref[1]
                                    {
                                        1
                                    } else if refa == self.h.varcompref[1]
                                        && refl != self.h.varcompref[1]
                                    {
                                        2
                                    } else {
                                        4
                                    }
                                } else if refl == refa {
                                    4
                                } else {
                                    2
                                }
                            }
                        } else if self.above_intra_ctx[col] != 0 {
                            2
                        } else if self.above_comp_ctx[col] != 0 {
                            4 * usize::from(self.above_ref_ctx[col] != self.h.varcompref[1])
                        } else {
                            3 * usize::from(self.above_ref_ctx[col] != self.h.varcompref[1])
                        }
                    } else if have_l {
                        if td.left_intra_ctx[row7] != 0 {
                            2
                        } else if td.left_comp_ctx[row7] != 0 {
                            4 * usize::from(td.left_ref_ctx[row7] != self.h.varcompref[1])
                        } else {
                            3 * usize::from(td.left_ref_ctx[row7] != self.h.varcompref[1])
                        }
                    } else {
                        2
                    };
                    let bit = c.get_prob(self.prob.p.comp_ref[cc]) as usize;
                    td.counts.comp_ref[cc][bit] += 1;
                    b.ref_[var_idx] = self.h.varcompref[bit];
                } else {
                    // single reference
                    let cc: usize;
                    if have_a && self.above_intra_ctx[col] == 0 {
                        if have_l && td.left_intra_ctx[row7] == 0 {
                            if td.left_comp_ctx[row7] != 0 {
                                if self.above_comp_ctx[col] != 0 {
                                    cc = 1 + usize::from(
                                        self.h.fixcompref == 0
                                            || td.left_ref_ctx[row7] == 0
                                            || self.above_ref_ctx[col] == 0,
                                    );
                                } else {
                                    cc = 3 * usize::from(self.above_ref_ctx[col] == 0)
                                        + usize::from(
                                            self.h.fixcompref == 0
                                                || td.left_ref_ctx[row7] == 0,
                                        );
                                }
                            } else if self.above_comp_ctx[col] != 0 {
                                cc = 3 * usize::from(td.left_ref_ctx[row7] == 0)
                                    + usize::from(
                                        self.h.fixcompref == 0 || self.above_ref_ctx[col] == 0,
                                    );
                            } else {
                                cc = 2 * usize::from(td.left_ref_ctx[row7] == 0)
                                    + 2 * usize::from(self.above_ref_ctx[col] == 0);
                            }
                        } else if self.above_intra_ctx[col] != 0 {
                            cc = 2;
                        } else if self.above_comp_ctx[col] != 0 {
                            cc = 1 + usize::from(
                                self.h.fixcompref == 0 || self.above_ref_ctx[col] == 0,
                            );
                        } else {
                            cc = 4 * usize::from(self.above_ref_ctx[col] == 0);
                        }
                    } else if have_l && td.left_intra_ctx[row7] == 0 {
                        if td.left_intra_ctx[row7] != 0 {
                            cc = 2;
                        } else if td.left_comp_ctx[row7] != 0 {
                            cc = 1 + usize::from(
                                self.h.fixcompref == 0 || td.left_ref_ctx[row7] == 0,
                            );
                        } else {
                            cc = 4 * usize::from(td.left_ref_ctx[row7] == 0);
                        }
                    } else {
                        cc = 2;
                    }
                    let bit = c.get_prob(self.prob.p.single_ref[cc][0]);
                    td.counts.single_ref[cc][0][bit as usize] += 1;
                    if bit == 0 {
                        b.ref_[0] = 0;
                    } else {
                        // second single-ref bit
                        let cc: usize = if have_a {
                            if have_l {
                                if td.left_intra_ctx[row7] != 0 {
                                    if self.above_intra_ctx[col] != 0 {
                                        2
                                    } else if self.above_comp_ctx[col] != 0 {
                                        1 + 2 * usize::from(
                                            self.h.fixcompref == 1
                                                || self.above_ref_ctx[col] == 1,
                                        )
                                    } else if self.above_ref_ctx[col] == 0 {
                                        3
                                    } else {
                                        4 * usize::from(self.above_ref_ctx[col] == 1)
                                    }
                                } else if self.above_intra_ctx[col] != 0 {
                                    if td.left_intra_ctx[row7] != 0 {
                                        2
                                    } else if td.left_comp_ctx[row7] != 0 {
                                        1 + 2 * usize::from(
                                            self.h.fixcompref == 1
                                                || td.left_ref_ctx[row7] == 1,
                                        )
                                    } else if td.left_ref_ctx[row7] == 0 {
                                        3
                                    } else {
                                        4 * usize::from(td.left_ref_ctx[row7] == 1)
                                    }
                                } else if self.above_comp_ctx[col] != 0 {
                                    if td.left_comp_ctx[row7] != 0 {
                                        if td.left_ref_ctx[row7] == self.above_ref_ctx[col] {
                                            3 * usize::from(
                                                self.h.fixcompref == 1
                                                    || td.left_ref_ctx[row7] == 1,
                                            )
                                        } else {
                                            2
                                        }
                                    } else if td.left_ref_ctx[row7] == 0 {
                                        1 + 2 * usize::from(
                                            self.h.fixcompref == 1
                                                || self.above_ref_ctx[col] == 1,
                                        )
                                    } else {
                                        3 * usize::from(td.left_ref_ctx[row7] == 1)
                                            + usize::from(
                                                self.h.fixcompref == 1
                                                    || self.above_ref_ctx[col] == 1,
                                            )
                                    }
                                } else if td.left_comp_ctx[row7] != 0 {
                                    if self.above_ref_ctx[col] == 0 {
                                        1 + 2 * usize::from(
                                            self.h.fixcompref == 1
                                                || td.left_ref_ctx[row7] == 1,
                                        )
                                    } else {
                                        3 * usize::from(self.above_ref_ctx[col] == 1)
                                            + usize::from(
                                                self.h.fixcompref == 1
                                                    || td.left_ref_ctx[row7] == 1,
                                            )
                                    }
                                } else if self.above_ref_ctx[col] == 0 {
                                    if td.left_ref_ctx[row7] == 0 {
                                        3
                                    } else {
                                        4 * usize::from(td.left_ref_ctx[row7] == 1)
                                    }
                                } else if td.left_ref_ctx[row7] == 0 {
                                    4 * usize::from(self.above_ref_ctx[col] == 1)
                                } else {
                                    2 * usize::from(td.left_ref_ctx[row7] == 1)
                                        + 2 * usize::from(self.above_ref_ctx[col] == 1)
                                }
                            } else if self.above_intra_ctx[col] != 0
                                || (self.above_comp_ctx[col] == 0
                                    && self.above_ref_ctx[col] == 0)
                            {
                                2
                            } else if self.above_comp_ctx[col] != 0 {
                                3 * usize::from(
                                    self.h.fixcompref == 1 || self.above_ref_ctx[col] == 1,
                                )
                            } else {
                                4 * usize::from(self.above_ref_ctx[col] == 1)
                            }
                        } else if have_l {
                            if td.left_intra_ctx[row7] != 0
                                || (td.left_comp_ctx[row7] == 0 && td.left_ref_ctx[row7] == 0)
                            {
                                2
                            } else if td.left_comp_ctx[row7] != 0 {
                                3 * usize::from(
                                    self.h.fixcompref == 1 || td.left_ref_ctx[row7] == 1,
                                )
                            } else {
                                4 * usize::from(td.left_ref_ctx[row7] == 1)
                            }
                        } else {
                            2
                        };
                        let bit = c.get_prob(self.prob.p.single_ref[cc][1]);
                        td.counts.single_ref[cc][1][bit as usize] += 1;
                        b.ref_[0] = 1 + bit as u8;
                    }
                }
            }

            // mode for sub-8x8 blocks
            if b.bs <= BS_8x8 {
                if self.h.segmentation.enabled
                    && self.h.segmentation.feat[b.seg_id as usize].skip_enabled
                {
                    b.mode = [ZEROMV; 4];
                } else {
                    let cc = INTER_MODE_CTX_LUT[self.above_mode_ctx[col + MV_CTX_OFF[b.bs]] as usize]
                        [td.left_mode_ctx[row7 + MV_CTX_OFF[b.bs]] as usize]
                        as usize;
                    b.mode[0] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[0] as usize - 10] += 1;
                    b.mode[1] = b.mode[0];
                    b.mode[2] = b.mode[0];
                    b.mode[3] = b.mode[0];
                }
            }

            // filter
            if self.h.filtermode == FILTER_SWITCHABLE {
                let cc: usize = if have_a && self.above_mode_ctx[col] as u8 >= NEARESTMV {
                    if have_l && td.left_mode_ctx[row7] as u8 >= NEARESTMV {
                        if self.above_filter_ctx[col] == td.left_filter_ctx[row7] {
                            td.left_filter_ctx[row7] as usize
                        } else {
                            3
                        }
                    } else {
                        self.above_filter_ctx[col] as usize
                    }
                } else if have_l && td.left_mode_ctx[row7] as u8 >= NEARESTMV {
                    td.left_filter_ctx[row7] as usize
                } else {
                    3
                };
                filter_id = c.get_tree(&FILTER_TREE, &self.prob.p.filter[cc]) as usize;
                td.counts.filter[cc][filter_id] += 1;
                b.filter = FILTER_LUT[filter_id];
            } else {
                b.filter = self.h.filtermode;
            }

            // modes and MVs for blocks >= 8x8
            if b.bs > BS_8x8 {
                let cc = INTER_MODE_CTX_LUT[self.above_mode_ctx[col] as usize]
                    [td.left_mode_ctx[row7] as usize] as usize;
                b.mode[0] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[cc]) as u8;
                td.counts.mv_mode[cc][b.mode[0] as usize - 10] += 1;
                let m = b.mode[0];
                self.fill_mv(c, td, &mut b, 0, m, 0);
                if b.bs != BS_8x4 {
                    b.mode[1] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[1] as usize - 10] += 1;
                    let m = b.mode[1];
                    self.fill_mv(c, td, &mut b, 1, m, 1);
                } else {
                    b.mode[1] = b.mode[0];
                    b.mv[1] = b.mv[0];
                }
                if b.bs != BS_4x8 {
                    b.mode[2] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[cc]) as u8;
                    td.counts.mv_mode[cc][b.mode[2] as usize - 10] += 1;
                    let m = b.mode[2];
                    self.fill_mv(c, td, &mut b, 2, m, 2);
                    if b.bs != BS_8x4 {
                        b.mode[3] = c.get_tree(&INTER_MODE_TREE, &self.prob.p.mv_mode[cc]) as u8;
                        td.counts.mv_mode[cc][b.mode[3] as usize - 10] += 1;
                        let m = b.mode[3];
                        self.fill_mv(c, td, &mut b, 3, m, 3);
                    } else {
                        b.mode[3] = b.mode[2];
                        b.mv[3] = b.mv[2];
                    }
                } else {
                    b.mode[2] = b.mode[0];
                    b.mv[2] = b.mv[0];
                    b.mode[3] = b.mode[1];
                    b.mv[3] = b.mv[1];
                }
            } else {
                let m = b.mode[0];
                self.fill_mv(c, td, &mut b, 0, m, -1); // sb = -1
                b.mv[1] = b.mv[0];
                b.mv[2] = b.mv[0];
                b.mv[3] = b.mv[0];
            }
        }


        // update above/left contexts (SET_CTXS)
        for i in 0..bw4 {
            self.above_skip_ctx[col + i] = b.skip;
            self.above_txfm_ctx[col + i] = b.tx as u8;
            self.above_partition_ctx[col + i] = ABOVE_CTX[b.bs];
        }
        for i in 0..bh4 {
            td.left_skip_ctx[row7 + i] = b.skip;
            td.left_txfm_ctx[row7 + i] = b.tx as u8;
            td.left_partition_ctx[row7 + i] = LEFT_CTX[b.bs];
        }

        if !self.h.keyframe && !self.h.intraonly {
            let vref = b.ref_[if b.comp != 0 {
                self.h.signbias[self.h.varcompref[0] as usize] as usize
            } else {
                0
            }];
            for i in 0..bw4 {
                self.above_intra_ctx[col + i] = b.intra;
                self.above_comp_ctx[col + i] = b.comp;
                self.above_mode_ctx[col + i] = b.mode[3];
                if b.intra == 0 {
                    self.above_ref_ctx[col + i] = vref;
                    if self.h.filtermode == FILTER_SWITCHABLE {
                        self.above_filter_ctx[col + i] = filter_id as u8;
                    }
                }
            }
            for i in 0..bh4 {
                td.left_intra_ctx[row7 + i] = b.intra;
                td.left_comp_ctx[row7 + i] = b.comp;
                td.left_mode_ctx[row7 + i] = b.mode[3];
                if b.intra == 0 {
                    td.left_ref_ctx[row7 + i] = vref;
                    if self.h.filtermode == FILTER_SWITCHABLE {
                        td.left_filter_ctx[row7 + i] = filter_id as u8;
                    }
                }
            }

            if b.bs > BS_8x8 {
                let mv0 = b.mv[3][0];
                let mv1 = b.mv[3][1];
                td.left_mv_ctx[row7 * 2] = b.mv[1];
                td.left_mv_ctx[row7 * 2 + 1] = [mv0, mv1];
                self.above_mv_ctx[col * 2] = b.mv[2];
                self.above_mv_ctx[col * 2 + 1] = [mv0, mv1];
            } else {
                let mv0 = b.mv[3][0];
                let mv1 = b.mv[3][1];
                for n in 0..w4 * 2 {
                    self.above_mv_ctx[col * 2 + n] = [mv0, mv1];
                }
                for n in 0..h4 * 2 {
                    td.left_mv_ctx[row7 * 2 + n] = [mv0, mv1];
                }
            }

            for yy in 0..h4 {
                let o = (row + yy) * self.sb_cols * 8 + col;
                for xx in 0..w4 {
                    let m = &mut self.cur_mv[o + xx];
                    if b.intra != 0 {
                        m.ref_ = [-1, -1];
                    } else if b.comp != 0 {
                        m.ref_ = [b.ref_[0] as i8, b.ref_[1] as i8];
                        m.mv[0] = b.mv[3][0];
                        m.mv[1] = b.mv[3][1];
                    } else {
                        m.ref_[0] = b.ref_[0] as i8;
                        m.ref_[1] = -1;
                        m.mv[0] = b.mv[3][0];
                    }
                }
            }
        }

        td.b = b;
    }

    fn decode_coeffs(&mut self, c: &mut VpxRangeCoder, td: &mut TileData) -> i32 {
        let b = td.b;
        let row = td.row;
        let col = td.col;
        let mut w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
        let mut h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
        let mut end_x = (2 * (self.cols - col)).min(w4);
        let mut end_y = (2 * (self.rows - row)).min(h4);
        let qmul = self.h.segmentation.feat[b.seg_id as usize].qmul;
        let tx = 4 * usize::from(self.h.lossless) + b.tx;
        let y_band_counts = &BAND_COUNTS[b.tx];
        let uv_band_counts = &BAND_COUNTS[b.uvtx];
        let mut total_coeff = 0i32;

        // ---- luma tokens ----
        {
            let p = &self.prob.coef[b.tx][0][usize::from(b.intra == 0)];
            let a = &mut self.above_y_nnz_ctx[col * 2..];
            let l = &mut td.left_y_nnz_ctx[(row & 7) << 1..];
            let step = 1usize << b.tx;
            let n_step = step * step;

            if step >= 2 {
                merge_ctx(l, end_y, step);
                merge_ctx(a, end_x, step);
            }
            let mut n = 0usize;
            let mut y = 0usize;
            while y < end_y {
                let mut x = 0usize;
                while x < end_x {
                    let mode_index = if b.bs > BS_8x8 && b.tx == TX_4X4 { n } else { 0 };
                    let txtp = INTRA_TXFM_TYPE[b.mode[mode_index] as usize] as usize;
                    let (sc, nb) = scan(tx, txtp);
                    let ret = decode_coeffs_b_generic(
                        c,
                        &mut td.block[16 * n..],
                        16 * step * step,
                        b.tx == TX_32X32,
                        p,
                        usize::from(a[x] + l[y]),
                        sc,
                        nb,
                        y_band_counts,
                        &qmul[0],
                        &mut td.counts.coef[b.tx][0][usize::from(b.intra == 0)],
                        &mut td.counts.eob[b.tx][0][usize::from(b.intra == 0)],
                    );
                    a[x] = u8::from(ret != 0);
                    l[y] = u8::from(ret != 0);
                    total_coeff |= i32::from(ret != 0);
                    td.eob[n] = ret as u16;
                    x += step;
                    n += n_step;
                }
                y += step;
            }
            if step >= 2 {
                splat_ctx(a, end_x, step, end_x == w4);
                splat_ctx(l, end_y, step, end_y == h4);
            }
        }

        // ---- chroma tokens ----
        w4 >>= self.ss_h;
        end_x >>= self.ss_h;
        h4 >>= self.ss_v;
        end_y >>= self.ss_v;
        let step = 1usize << b.uvtx;
        let n_step = step * step;
        let p = &self.prob.coef[b.uvtx][1][usize::from(b.intra == 0)];
        let (uvscan, uvnb) = scan(b.uvtx, 0);
        for pl in 0..2 {
            let a = &mut self.above_uv_nnz_ctx[pl][col << (1 - self.ss_h)..];
            let l = &mut td.left_uv_nnz_ctx[pl][(row & 7) << (1 - self.ss_v)..];
            if step >= 2 {
                merge_ctx(l, end_y, step);
                merge_ctx(a, end_x, step);
            }
            let mut n = 0usize;
            let mut y = 0usize;
            while y < end_y {
                let mut x = 0usize;
                while x < end_x {
                    let ret = decode_coeffs_b_generic(
                        c,
                        &mut td.uvblock[pl][16 * n..],
                        16 * step * step,
                        b.uvtx == TX_32X32,
                        p,
                        usize::from(a[x] + l[y]),
                        uvscan,
                        uvnb,
                        uv_band_counts,
                        &qmul[1],
                        &mut td.counts.coef[b.uvtx][1][usize::from(b.intra == 0)],
                        &mut td.counts.eob[b.uvtx][1][usize::from(b.intra == 0)],
                    );
                    a[x] = u8::from(ret != 0);
                    l[y] = u8::from(ret != 0);
                    total_coeff |= i32::from(ret != 0);
                    td.uveob[pl][n] = ret as u16;
                    x += step;
                    n += n_step;
                }
                y += step;
            }
            if step >= 2 {
                splat_ctx(a, end_x, step, end_x == w4);
                splat_ctx(l, end_y, step, end_y == h4);
            }
        }

        total_coeff
    }
}


// ============================================================================
// Superblock decoding (vp9.c decode_sb) and block entry (vp9block.c)
// ============================================================================

impl DecCtx {
    fn decode_sb(
        &mut self,
        c: &mut VpxRangeCoder,
        td: &mut TileData,
        row: usize,
        col: usize,
        lflvl: &mut Vp9Filter,
        bl: usize,
    ) {
        let cc = usize::from((self.above_partition_ctx[col] >> (3 - bl)) & 1)
            | (usize::from((td.left_partition_ctx[row & 7] >> (3 - bl)) & 1) << 1);
        let p: [u8; 3] = if self.h.keyframe || self.h.intraonly {
            DEFAULT_KF_PARTITION_PROBS[bl][cc]
        } else {
            self.prob.p.partition[bl][cc]
        };
        let hbs = 4 >> bl;
        let bp: usize;

        if bl == BL_8X8 {
            bp = c.get_tree(&PARTITION_TREE, &p) as usize;
            self.decode_block(c, td, row, col, lflvl, bl, bp);
        } else if col + hbs < self.cols {
            if row + hbs < self.rows {
                bp = c.get_tree(&PARTITION_TREE, &p) as usize;
                match bp {
                    PARTITION_NONE => self.decode_block(c, td, row, col, lflvl, bl, bp),
                    PARTITION_H => {
                        self.decode_block(c, td, row, col, lflvl, bl, bp);
                        self.decode_block(c, td, row + hbs, col, lflvl, bl, bp);
                    }
                    PARTITION_V => {
                        self.decode_block(c, td, row, col, lflvl, bl, bp);
                        self.decode_block(c, td, row, col + hbs, lflvl, bl, bp);
                    }
                    _ => {
                        self.decode_sb(c, td, row, col, lflvl, bl + 1);
                        self.decode_sb(c, td, row, col + hbs, lflvl, bl + 1);
                        self.decode_sb(c, td, row + hbs, col, lflvl, bl + 1);
                        self.decode_sb(c, td, row + hbs, col + hbs, lflvl, bl + 1);
                    }
                }
            } else if c.get_prob_branchy(p[1]) != 0 {
                bp = PARTITION_SPLIT;
                self.decode_sb(c, td, row, col, lflvl, bl + 1);
                self.decode_sb(c, td, row, col + hbs, lflvl, bl + 1);
            } else {
                bp = PARTITION_H;
                self.decode_block(c, td, row, col, lflvl, bl, bp);
            }
        } else if row + hbs < self.rows {
            if c.get_prob_branchy(p[2]) != 0 {
                bp = PARTITION_SPLIT;
                self.decode_sb(c, td, row, col, lflvl, bl + 1);
                self.decode_sb(c, td, row + hbs, col, lflvl, bl + 1);
            } else {
                bp = PARTITION_V;
                self.decode_block(c, td, row, col, lflvl, bl, bp);
            }
        } else {
            bp = PARTITION_SPLIT;
            self.decode_sb(c, td, row, col, lflvl, bl + 1);
        }
        td.counts.partition[bl][cc][bp] += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        c: &mut VpxRangeCoder,
        td: &mut TileData,
        row: usize,
        col: usize,
        lflvl: &mut Vp9Filter,
        bl: usize,
        bp: usize,
    ) {
        let bs = bl * 3 + bp;
        td.row = row;
        td.row7 = row & 7;
        td.col = col;
        td.col7 = col & 7;

        td.b.bs = bs;
        td.b.bl = bl;
        td.b.bp = bp;
        let bw4 = usize::from(BWH_TAB[1][bs][0]);
        let bh4 = usize::from(BWH_TAB[1][bs][1]);
        td.min_mv = Mv {
            x: -(128 + (col as i32) * 64) as i16,
            y: -(128 + (row as i32) * 64) as i16,
        };
        td.max_mv = Mv {
            x: (128 + (self.cols as i32 - col as i32 - bw4 as i32) * 64) as i16,
            y: (128 + (self.rows as i32 - row as i32 - bh4 as i32) * 64) as i16,
        };
        self.decode_mode(c, td);
        if td.error_info != 0 {
            return;
        }
        let mut b = td.b;
        b.uvtx = b.tx
            - usize::from(
                (self.ss_h != 0 && usize::from(BWH_TAB[1][bs][0]) * 2 == (1 << b.tx))
                    || (self.ss_v != 0 && usize::from(BWH_TAB[1][bs][1]) * 2 == (1 << b.tx)),
            );
        td.b = b;

        if b.skip == 0 {
            let _has_coeffs = self.decode_coeffs(c, td);
        } else {
            let row7 = td.row7;
            let w4 = usize::from(BWH_TAB[1][b.bs][0]);
            let h4 = usize::from(BWH_TAB[1][b.bs][1]);
            self.above_y_nnz_ctx[col * 2..col * 2 + 2 * w4].fill(0);
            for pl in 0..2 {
                self.above_uv_nnz_ctx[pl][col..col + w4].fill(0);
            }
            td.left_y_nnz_ctx[row7 * 2..row7 * 2 + 2 * h4].fill(0);
            for pl in 0..2 {
                td.left_uv_nnz_ctx[pl][row7..row7 + h4].fill(0);
            }
        }

        if b.intra != 0 {
            self.intra_recon(td);
        } else {
            self.inter_recon(td);
            if td.error_info != 0 {
                return;
            }
        }

        // pick filter level and find edges to apply filter to
        if self.h.filter_level != 0 {
            let seg = self.h.segmentation.feat[b.seg_id as usize];
            let lvl = seg.lflvl[if b.intra != 0 {
                0
            } else {
                b.ref_[0] as usize + 1
            }][usize::from(b.mode[3] != ZEROMV)];
            if lvl > 0 {
                let w4 = usize::from(BWH_TAB[1][b.bs][0]);
                let h4 = usize::from(BWH_TAB[1][b.bs][1]);
                let x_end = (self.cols - col).min(w4);
                let y_end = (self.rows - row).min(h4);
                let skip_inter = b.intra == 0 && b.skip != 0;
                let row7 = td.row7;
                let col7 = td.col7;
                setctx_2d(&mut lflvl.level[row7 * 8 + col7..], 8, w4, h4, lvl);
                mask_edges(
                    &mut lflvl.mask[0],
                    0,
                    0,
                    row7,
                    col7,
                    x_end,
                    y_end,
                    0,
                    0,
                    b.tx,
                    skip_inter,
                );
                if self.ss_h != 0 || self.ss_v != 0 {
                    let col_end = if self.cols & 1 != 0 && col + w4 >= self.cols {
                        self.cols & 7
                    } else {
                        0
                    };
                    let row_end = if self.rows & 1 != 0 && row + h4 >= self.rows {
                        self.rows & 7
                    } else {
                        0
                    };
                    mask_edges(
                        &mut lflvl.mask[1],
                        self.ss_h,
                        self.ss_v,
                        row7,
                        col7,
                        x_end,
                        y_end,
                        col_end,
                        row_end,
                        b.uvtx,
                        skip_inter,
                    );
                }
            }
        }
    }
}

/// `mask_edges` from vp9block.c.
#[allow(clippy::too_many_arguments)]
fn mask_edges(
    mask: &mut [[[u8; 4]; 8]; 2],
    ss_h: usize,
    ss_v: usize,
    row_and_7: usize,
    col_and_7: usize,
    w: usize,
    h: usize,
    col_end: usize,
    row_end: usize,
    tx: usize,
    skip_inter: bool,
) {
    const WIDE_FILTER_COL_MASK: [usize; 2] = [0x11, 0x01];
    const WIDE_FILTER_ROW_MASK: [usize; 2] = [0x03, 0x07];
    let mut w = w;
    let mut h = h;

    if tx == TX_4X4 && (ss_v | ss_h) != 0 {
        if h == ss_v {
            if row_and_7 & 1 != 0 {
                return;
            }
            if row_end == 0 {
                h += 1;
            }
        }
        if w == ss_h {
            if col_and_7 & 1 != 0 {
                return;
            }
            if col_end == 0 {
                w += 1;
            }
        }
    }

    if tx == TX_4X4 && !skip_inter {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;
        let m_row_8 = m_col & WIDE_FILTER_COL_MASK[ss_h];
        let m_row_4 = m_col - m_row_8;

        for y in row_and_7..h + row_and_7 {
            let col_mask_id = 2 - usize::from(y & WIDE_FILTER_ROW_MASK[ss_v] == 0);

            mask[0][y][1] |= m_row_8 as u8;
            mask[0][y][2] |= m_row_4 as u8;
            if (ss_h & ss_v) != 0 && (col_end & 1) != 0 && (y & 1) != 0 {
                mask[1][y][col_mask_id] |= ((t << (w - 1)) - t) as u8;
            } else {
                mask[1][y][col_mask_id] |= m_col as u8;
            }
            if ss_h == 0 {
                mask[0][y][3] |= m_col as u8;
            }
            if ss_v == 0 {
                if ss_h != 0 && (col_end & 1) != 0 {
                    mask[1][y][3] |= ((t << (w - 1)) - t) as u8;
                } else {
                    mask[1][y][3] |= m_col as u8;
                }
            }
        }
    } else {
        let t = 1usize << col_and_7;
        let m_col = (t << w) - t;

        if !skip_inter {
            const MASKS: [usize; 4] = [0xff, 0x55, 0x11, 0x01];
            let mut mask_id = usize::from(tx == TX_8X8);
            let mut l2 = tx + ss_h - 1;
            let m_row = m_col & MASKS[l2];

            if ss_h != 0 && tx > TX_8X8 && (w ^ (w - 1)) == 1 {
                let m_row_16 = ((t << (w - 1)) - t) & MASKS[l2];
                let m_row_8 = m_row - m_row_16;
                for y in row_and_7..h + row_and_7 {
                    mask[0][y][0] |= m_row_16 as u8;
                    mask[0][y][1] |= m_row_8 as u8;
                }
            } else {
                for y in row_and_7..h + row_and_7 {
                    mask[0][y][mask_id] |= m_row as u8;
                }
            }

            l2 = tx + ss_v - 1;
            let step1d = 1usize << l2;
            if ss_v != 0 && tx > TX_8X8 && (h ^ (h - 1)) == 1 {
                let mut y = row_and_7;
                while y < h + row_and_7 - 1 {
                    mask[1][y][0] |= m_col as u8;
                    y += step1d;
                }
                if y - row_and_7 == h - 1 {
                    mask[1][y][1] |= m_col as u8;
                }
            } else {
                let mut y = row_and_7;
                while y < h + row_and_7 {
                    mask[1][y][mask_id] |= m_col as u8;
                    y += step1d;
                }
            }
        } else if tx != TX_4X4 {
            let mut mask_id = usize::from(tx == TX_8X8 || h == ss_v);
            mask[1][row_and_7][mask_id] |= m_col as u8;
            mask_id = usize::from(tx == TX_8X8 || w == ss_h);
            for y in row_and_7..h + row_and_7 {
                mask[0][y][mask_id] |= t as u8;
            }
        } else {
            let t8 = t & WIDE_FILTER_COL_MASK[ss_h];
            let t4 = t - t8;
            for y in row_and_7..h + row_and_7 {
                mask[0][y][2] |= t4 as u8;
                mask[0][y][1] |= t8 as u8;
            }
            mask[1][row_and_7][2 - usize::from(row_and_7 & WIDE_FILTER_ROW_MASK[ss_v] == 0)] |=
                m_col as u8;
        }
    }
}

// ============================================================================
// Intra reconstruction (vp9recon.c)
// ============================================================================

impl DecCtx {
    /// `check_intra_mode`: fills the top (`a`, offset 32) and left (`l`)
    /// reference arrays and returns the effective prediction mode.
    #[allow(clippy::too_many_arguments)]
    fn check_intra_mode(
        &self,
        td: &TileData,
        mode_in: u8,
        a: &mut [u8; 96],
        l: &mut [u8; 64],
        p: usize,
        bx: usize,
        by: usize,
        x: usize,
        w: usize,
        y: usize,
        tx: usize,
    ) -> u8 {
        let ss_h = if p > 0 { self.ss_h } else { 0 };
        let ss_v = if p > 0 { self.ss_v } else { 0 };
        let have_top = td.row > 0 || y > 0;
        let have_left = td.col > td.tile_col_start || x > 0;
        let have_right = x < w - 1;
        let mode = MODE_CONV[mode_in as usize][usize::from(have_left)][usize::from(have_top)];
        let edges = EDGES[mode as usize];
        let size = 4usize << tx;

        let frame = self.frame.as_ref().expect("frame");
        let plane = frame.plane(p);

        // top reference pixel k (0-based from the block's left column)
        let top_px = |k: usize| -> u8 {
            if td.row & 7 == 0 && y == 0 {
                let idx = self.ipd_off(p) + td.col * (8 >> ss_h) + x * 4 + k;
                self.intra_pred_data.get(idx).copied().unwrap_or(0)
            } else {
                plane.get_clamped(bx + k, by.wrapping_sub(1))
            }
        };
        let topleft_px = || -> u8 {
            if td.row & 7 == 0 && y == 0 {
                let idx = self.ipd_off(p) + td.col * (8 >> ss_h) + x * 4;
                if idx == 0 {
                    0
                } else {
                    self.intra_pred_data.get(idx - 1).copied().unwrap_or(0)
                }
            } else {
                plane.get_clamped(bx.wrapping_sub(1), by.wrapping_sub(1))
            }
        };

        if edges & EDGE_TOP != 0 {
            let n_px_need = size;
            let n_px_have = (((self.cols - td.col) << (1 - ss_h)) - x) * 4;
            let n_px_need_tr = if tx == TX_4X4 && edges & EDGE_TOPRIGHT != 0 && have_right {
                4
            } else {
                0
            };

            if have_top
                && (edges & EDGE_TOPLEFT == 0 || have_left)
                && (tx != TX_4X4 || edges & EDGE_TOPRIGHT == 0 || have_right)
                && n_px_need + n_px_need_tr <= n_px_have
            {
                // direct pointer into the reference: all reads are valid
                for k in 0..2 * size {
                    a[A_OFF + k] = top_px(k);
                }
            } else {
                if have_top {
                    if n_px_need <= n_px_have {
                        for k in 0..n_px_need {
                            a[A_OFF + k] = top_px(k);
                        }
                    } else {
                        for k in 0..n_px_have {
                            a[A_OFF + k] = top_px(k);
                        }
                        let v = a[A_OFF + n_px_have - 1];
                        a[A_OFF + n_px_have..A_OFF + n_px_need].fill(v);
                    }
                } else {
                    a[A_OFF..A_OFF + n_px_need].fill(127);
                }
                if tx == TX_4X4 && edges & EDGE_TOPRIGHT != 0 {
                    if have_top && have_right && n_px_need + n_px_need_tr <= n_px_have {
                        for k in 4..8 {
                            a[A_OFF + k] = top_px(k);
                        }
                    } else {
                        let v = a[A_OFF + 3];
                        a[A_OFF + 4..A_OFF + 8].fill(v);
                    }
                }
            }
            if edges & EDGE_TOPLEFT != 0 {
                a[A_OFF - 1] = if have_left && have_top {
                    topleft_px()
                } else if have_top {
                    129
                } else {
                    127
                };
            }
        }

        if edges & EDGE_LEFT != 0 {
            if have_left {
                let n_px_need = size;
                let n_px_have = (((self.rows - td.row) << (1 - ss_v)) - y) * 4;
                let invert = edges & EDGE_INVERT_LEFT != 0;
                let get = |k: usize| plane.get_clamped(bx - 1, by + k);
                if invert {
                    for k in 0..n_px_need.min(n_px_have) {
                        l[k] = get(k);
                    }
                    if n_px_need > n_px_have {
                        let v = l[n_px_have - 1];
                        l[n_px_have..n_px_need].fill(v);
                    }
                } else {
                    for k in 0..n_px_need.min(n_px_have) {
                        l[n_px_need - 1 - k] = get(k);
                    }
                    if n_px_need > n_px_have {
                        let v = l[n_px_need - n_px_have];
                        l[0..n_px_need - n_px_have].fill(v);
                    }
                }
            } else {
                l[0..size].fill(129);
            }
        }

        mode
    }

    fn intra_recon(&mut self, td: &mut TileData) {
        let b = td.b;
        let row = td.row;
        let col = td.col;
        let mut w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
        let mut h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
        let mut end_x = (2 * (self.cols - col)).min(w4);
        let mut end_y = (2 * (self.rows - row)).min(h4);
        let tx_abs = 4 * usize::from(self.h.lossless) + b.tx;
        let uvtx_abs = b.uvtx + 4 * usize::from(self.h.lossless);
        let mut n = 0usize;

        // luma
        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let mode = b.mode[if b.bs > BS_8x8 && b.tx == TX_4X4 {
                    y * 2 + x
                } else {
                    0
                }];
                let txtp = INTRA_TXFM_TYPE[mode as usize];
                let eob = if b.skip != 0 { 0 } else { usize::from(td.eob[n]) };
                let bx = col * 8 + x * 4;
                let by = row * 8 + y * 4;
                let mut a = [0u8; 96];
                let mut l = [0u8; 64];
                let mode2 =
                    self.check_intra_mode(td, mode, &mut a, &mut l, 0, bx, by, x, w4, y, b.tx);
                let f = self.frame.as_mut().expect("frame");
                let plane = &mut f.y;
                let idx = plane.idx(bx, by);
                intra_predict(mode2, 4 << b.tx, &mut plane.data[idx..], plane.stride, &l, &a);
                if eob != 0 {
                    itxfm_add_dispatch(
                        tx_abs,
                        txtp,
                        &mut plane.data[idx..],
                        plane.stride,
                        &mut td.block[16 * n..],
                        eob,
                    );
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        // chroma
        w4 >>= self.ss_h;
        end_x >>= self.ss_h;
        h4 >>= self.ss_v;
        end_y >>= self.ss_v;
        let uvstep1d = 1usize << b.uvtx;
        let uvstep = 1usize << (b.uvtx * 2);
        for p in 0..2 {
            n = 0;
            let mut yy = 0usize;
            while yy < end_y {
                let mut x = 0usize;
                while x < end_x {
                    let mode = b.uvmode;
                    let eob = if b.skip != 0 {
                        0
                    } else {
                        usize::from(td.uveob[p][n])
                    };
                    let bx = (col * 8 >> self.ss_h) + x * 4;
                    let by = (row * 8 >> self.ss_v) + yy * 4;
                    let mut a = [0u8; 96];
                    let mut l = [0u8; 64];
                    let mode2 = self.check_intra_mode(
                        td,
                        mode,
                        &mut a,
                        &mut l,
                        p + 1,
                        bx,
                        by,
                        x,
                        w4,
                        yy,
                        b.uvtx,
                    );
                    let f = self.frame.as_mut().expect("frame");
                    let plane = f.plane_mut(p + 1);
                    let idx = plane.idx(bx, by);
                    intra_predict(
                        mode2,
                        4 << b.uvtx,
                        &mut plane.data[idx..],
                        plane.stride,
                        &l,
                        &a,
                    );
                    if eob != 0 {
                        itxfm_add_dispatch(
                            uvtx_abs,
                            TxfmType::DCT_DCT,
                            &mut plane.data[idx..],
                            plane.stride,
                            &mut td.uvblock[p][16 * n..],
                            eob,
                        );
                    }
                    x += uvstep1d;
                    n += uvstep;
                }
                yy += uvstep1d;
            }
        }
    }
}


// ============================================================================
// Decoder context (VP9Context, single-threaded subset)
// ============================================================================

pub struct DecCtx {
    pub profile: i32,
    pub bpp: i32,
    pub bpp_index: usize,
    pub bytesperpixel: usize,
    pub ss_h: usize,
    pub ss_v: usize,
    pub width: i32,
    pub height: i32,
    pub sb_cols: usize,
    pub sb_rows: usize,
    pub cols: usize,
    pub rows: usize,
    pub last_bpp: i32,

    pub h: Header,
    pub prob_ctx: [ProbCtx; 4],
    pub prob: Prob,
    pub filter_lut: FilterLut,

    pub frame: Option<FrameBuf>,

    // contextual (above) cache
    pub above_partition_ctx: Vec<u8>,
    pub above_mode_ctx: Vec<u8>,
    pub above_y_nnz_ctx: Vec<u8>,
    pub above_uv_nnz_ctx: [Vec<u8>; 2],
    pub above_skip_ctx: Vec<u8>,
    pub above_txfm_ctx: Vec<u8>,
    pub above_segpred_ctx: Vec<u8>,
    pub above_intra_ctx: Vec<u8>,
    pub above_comp_ctx: Vec<u8>,
    pub above_ref_ctx: Vec<u8>,
    pub above_filter_ctx: Vec<u8>,
    pub above_mv_ctx: Vec<[Mv; 2]>,

    // whole-frame caches
    pub intra_pred_data: Vec<u8>,
    pub lflvl: Vec<Vp9Filter>,

    // inter-frame state (VP9Context frame references and MV memory)
    pub refs: [Option<std::sync::Arc<FrameBuf>>; 8],
    /// The last decoded frame (upstream `s->s.frames[CUR_FRAME]` before
    /// allocation, used for prev-frame MVs and segmentation map prediction).
    pub prev_frame: Option<std::sync::Arc<FrameBuf>>,
    pub prev_mv: Vec<MvrefPair>,
    pub cur_mv: Vec<MvrefPair>,
    pub segmap_ref: Option<Vec<u8>>,
    pub segmap: Vec<u8>,
    pub mvscale: [[u16; 2]; 3],
    pub mvstep: [[u8; 2]; 3],
    pub refidx_sizes: [[i32; 2]; 3],
    pub frame_no: usize,
    /// `VP9Context.last_keyframe` (previous frame was a keyframe).
    pub last_keyframe: bool,
}

impl DecCtx {
    fn new() -> Self {
        Self {
            profile: 0,
            bpp: 0,
            bpp_index: 0,
            bytesperpixel: 1,
            ss_h: 0,
            ss_v: 0,
            width: 0,
            height: 0,
            sb_cols: 0,
            sb_rows: 0,
            cols: 0,
            rows: 0,
            last_bpp: 0,
            h: Header::default(),
            prob_ctx: [ProbCtx::default(); 4],
            prob: Prob::default(),
            filter_lut: FilterLut::default(),
            frame: None,
            above_partition_ctx: Vec::new(),
            above_mode_ctx: Vec::new(),
            above_y_nnz_ctx: Vec::new(),
            above_uv_nnz_ctx: [Vec::new(), Vec::new()],
            above_skip_ctx: Vec::new(),
            above_txfm_ctx: Vec::new(),
            above_segpred_ctx: Vec::new(),
            above_intra_ctx: Vec::new(),
            above_comp_ctx: Vec::new(),
            above_ref_ctx: Vec::new(),
            above_filter_ctx: Vec::new(),
            above_mv_ctx: Vec::new(),
            intra_pred_data: Vec::new(),
            lflvl: Vec::new(),
            refs: [None, None, None, None, None, None, None, None],
            prev_frame: None,
            prev_mv: Vec::new(),
            cur_mv: Vec::new(),
            segmap_ref: None,
            segmap: Vec::new(),
            mvscale: [[0; 2]; 3],
            mvstep: [[0; 2]; 3],
            refidx_sizes: [[0; 2]; 3],
            frame_no: 0,
            last_keyframe: false,
        }
    }

    fn ipd_off(&self, p: usize) -> usize {
        p * 8 * self.cols
    }

    /// `update_size`: set up dimensions and per-column caches.
    fn update_size(&mut self, w: i32, h: i32) -> Result<bool, i32> {
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut changed = false;
        if w != self.width || h != self.height {
            changed = true;
            self.width = w;
            self.height = h;
        }
        let cols = (w as usize + 7) >> 3;
        let rows = (h as usize + 7) >> 3;
        let sb_cols = (w as usize + 63) >> 6;
        let sb_rows = (h as usize + 63) >> 6;
        if changed
            || cols != self.cols
            || rows != self.rows
            || self.above_partition_ctx.is_empty()
            || self.last_bpp != self.bpp
        {
            changed = true;
            self.last_bpp = self.bpp;
            self.sb_cols = sb_cols;
            self.sb_rows = sb_rows;
            self.cols = cols;
            self.rows = rows;
            self.above_partition_ctx = vec![0; cols];
            self.above_mode_ctx = vec![0; cols * 2];
            self.above_y_nnz_ctx = vec![0; sb_cols * 16];
            self.above_uv_nnz_ctx =
                [vec![0; sb_cols * 16 >> self.ss_h], vec![0; sb_cols * 16 >> self.ss_h]];
            self.above_skip_ctx = vec![0; cols];
            self.above_txfm_ctx = vec![0; cols];
            self.above_segpred_ctx = vec![0; cols];
            self.above_intra_ctx = vec![0; cols];
            self.above_comp_ctx = vec![0; cols];
            self.above_ref_ctx = vec![0; cols];
            self.above_filter_ctx = vec![0; cols];
            self.above_mv_ctx = vec![[Mv::default(); 2]; cols * 2];
            self.above_mv_ctx = vec![[Mv::default(); 2]; cols * 2];
            self.intra_pred_data = vec![0; 3 * 8 * cols];
            self.lflvl = vec![Vp9Filter::default(); sb_cols * sb_rows];
        }
        Ok(changed)
    }

    /// `read_colorspace_details`.
    fn read_colorspace_details(&mut self, gb: &mut BitReader) -> Result<(), i32> {
        let bits = if self.profile <= 1 { 0 } else { 1 + gb.get_bits1() as usize };
        self.bpp_index = bits;
        self.bpp = 8 + bits as i32 * 2;
        self.bytesperpixel = ((7 + self.bpp) >> 3) as usize;
        let colorspace = gb.get_bits(3) as usize; // 7 = RGB
        if colorspace == 7 {
            self.ss_h = 0;
            self.ss_v = 0;
            if self.profile & 1 != 0 {
                if gb.get_bits1() != 0 {
                    return Err(AVERROR_INVALIDDATA); // reserved bit set in RGB
                }
            } else {
                return Err(AVERROR_INVALIDDATA); // RGB not supported in profile 0/2
            }
        } else {
            let _fullrange = gb.get_bits1();
            if self.profile & 1 != 0 {
                self.ss_h = gb.get_bits1() as usize;
                self.ss_v = gb.get_bits1() as usize;
                if self.ss_h == 1 && self.ss_v == 1 && bits == 0 {
                    return Err(AVERROR_INVALIDDATA); // YUV 4:2:0 in profile 1/3
                }
                if gb.get_bits1() != 0 {
                    return Err(AVERROR_INVALIDDATA); // reserved bit
                }
            } else {
                self.ss_h = 1;
                self.ss_v = 1;
            }
        }
        if self.bpp != 8 || self.ss_h != 1 || self.ss_v != 1 {
            // This port only implements 8-bit 4:2:0 (profile 0).
            return Err(AVERROR_PATCHWELCOME);
        }
        Ok(())
    }

    /// `decode_frame_header`; returns the number of bytes consumed.
    fn decode_frame_header(&mut self, data: &[u8]) -> Result<usize, i32> {
        let size = data.len();
        let mut gb = BitReader::new(data);
        if gb.get_bits(2) != 2 {
            return Err(AVERROR_INVALIDDATA); // frame marker
        }
        self.profile = gb.get_bits1() as i32;
        self.profile |= (gb.get_bits1() as i32) << 1;
        if self.profile == 3 {
            self.profile += gb.get_bits1() as i32;
        }
        if self.profile > 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.h.profile = self.profile as u8;

        if gb.get_bits1() != 0 {
            // show_existing_frame: needs the reference frame machinery.
            return Err(AVERROR_PATCHWELCOME);
        }

        self.last_keyframe = self.h.keyframe;
        self.h.keyframe = gb.get_bits1() == 0;
        let last_invisible = self.h.invisible;
        self.h.invisible = gb.get_bits1() == 0;
        self.h.errorres = gb.get_bits1() != 0;
        self.h.use_last_frame_mvs = !self.h.errorres && !last_invisible;

        let mut w: i32;
        let mut h: i32;
        self.h.intraonly = false;
        if self.h.keyframe {
            if gb.get_bits(24) != VP9_SYNCCODE {
                return Err(AVERROR_INVALIDDATA);
            }
            self.read_colorspace_details(&mut gb)?;
            self.h.refreshrefmask = 0xff;
            w = gb.get_bits(16) as i32 + 1;
            h = gb.get_bits(16) as i32 + 1;
            if gb.get_bits1() != 0 {
                gb.skip_bits(32); // display size
            }
        } else {
            self.h.intraonly = self.h.invisible && gb.get_bits1() != 0;
            self.h.resetctx = if self.h.errorres { 0 } else { gb.get_bits(2) as u8 };
            if self.h.intraonly {
                if gb.get_bits(24) != VP9_SYNCCODE {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.profile >= 1 {
                    self.read_colorspace_details(&mut gb)?;
                } else {
                    self.ss_h = 1;
                    self.ss_v = 1;
                    self.h.bpp = 8;
                    self.bpp_index = 0;
                    self.bytesperpixel = 1;
                    self.profile = 0;
                }
                if self.bpp != 8 || self.ss_h != 1 || self.ss_v != 1 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                self.h.refreshrefmask = gb.get_bits(8) as u8;
                w = gb.get_bits(16) as i32 + 1;
                h = gb.get_bits(16) as i32 + 1;
                if gb.get_bits1() != 0 {
                    gb.skip_bits(32); // display size
                }
            } else {
                self.h.refreshrefmask = gb.get_bits(8) as u8;
                for i in 0..3 {
                    self.h.refidx[i] = gb.get_bits(3) as u8;
                    self.h.signbias[i] =
                        u8::from(gb.get_bits1() != 0 && !self.h.errorres);
                }
                for i in 0..3 {
                    match &self.refs[self.h.refidx[i] as usize] {
                        Some(r) => {
                            self.refidx_sizes[i] = [r.frame_w as i32, r.frame_h as i32];
                        }
                        None => return Err(AVERROR_INVALIDDATA),
                    }
                }
                if gb.get_bits1() != 0 {
                    w = self.refidx_sizes[0][0];
                    h = self.refidx_sizes[0][1];
                } else if gb.get_bits1() != 0 {
                    w = self.refidx_sizes[1][0];
                    h = self.refidx_sizes[1][1];
                } else if gb.get_bits1() != 0 {
                    w = self.refidx_sizes[2][0];
                    h = self.refidx_sizes[2][1];
                } else {
                    w = gb.get_bits(16) as i32 + 1;
                    h = gb.get_bits(16) as i32 + 1;
                }
                self.h.use_last_frame_mvs &= self
                    .prev_frame
                    .as_ref()
                    .is_some_and(|pf| pf.frame_w as i32 == w && pf.frame_h as i32 == h);
                if gb.get_bits1() != 0 {
                    gb.skip_bits(32); // display size
                }
                self.h.highprecisionmvs = gb.get_bits1() != 0;
                self.h.filtermode = if gb.get_bits1() != 0 {
                    FILTER_SWITCHABLE
                } else {
                    gb.get_bits(2) as usize
                };
                self.h.allowcompinter = self.h.signbias[0] != self.h.signbias[1]
                    || self.h.signbias[0] != self.h.signbias[2];
                if self.h.allowcompinter {
                    if self.h.signbias[0] == self.h.signbias[1] {
                        self.h.fixcompref = 2;
                        self.h.varcompref = [0, 1];
                    } else if self.h.signbias[0] == self.h.signbias[2] {
                        self.h.fixcompref = 1;
                        self.h.varcompref = [0, 2];
                    } else {
                        self.h.fixcompref = 0;
                        self.h.varcompref = [1, 2];
                    }
                }
            }
        }

        self.h.refreshctx = if self.h.errorres { false } else { gb.get_bits1() != 0 };
        self.h.parallelmode = if self.h.errorres { true } else { gb.get_bits1() != 0 };
        self.h.framectxid = gb.get_bits(2) as u8;
        if self.h.keyframe || self.h.intraonly {
            self.h.framectxid = 0; // libvpx ignores this field in keyframes
        }

        // loopfilter header data
        if self.h.keyframe || self.h.errorres || self.h.intraonly {
            self.h.lf_delta.ref_ = [1, 0, -1, -1];
            self.h.lf_delta.mode = [0, 0];
            self.h.segmentation.feat = [SegFeat::default(); 8];
        }
        self.h.filter_level = gb.get_bits(6) as u8;
        let sharp = gb.get_bits(3) as i8;
        if self.h.filter_sharpness != sharp {
            for i in 1..64usize {
                let mut limit = i as i32;
                if sharp > 0 {
                    limit >>= (sharp as i32 + 3) >> 2;
                    limit = limit.min(9 - sharp as i32);
                }
                limit = limit.max(1);
                self.filter_lut.lim_lut[i] = limit as u8;
                self.filter_lut.mblim_lut[i] = (2 * (i as i32 + 2) + limit) as u8;
            }
        }
        self.h.filter_sharpness = sharp;
        self.h.lf_delta.enabled = gb.get_bits1() != 0;
        if self.h.lf_delta.enabled {
            self.h.lf_delta.updated = gb.get_bits1() != 0;
            if self.h.lf_delta.updated {
                for i in 0..4 {
                    if gb.get_bits1() != 0 {
                        self.h.lf_delta.ref_[i] = get_sbits_inv(&mut gb, 6) as i8;
                    }
                }
                for i in 0..2 {
                    if gb.get_bits1() != 0 {
                        self.h.lf_delta.mode[i] = get_sbits_inv(&mut gb, 6) as i8;
                    }
                }
            }
        }

        // quantization header data
        self.h.yac_qi = gb.get_bits(8) as u8;
        self.h.ydc_qdelta = if gb.get_bits1() != 0 { get_sbits_inv(&mut gb, 4) as i8 } else { 0 };
        self.h.uvdc_qdelta = if gb.get_bits1() != 0 { get_sbits_inv(&mut gb, 4) as i8 } else { 0 };
        self.h.uvac_qdelta = if gb.get_bits1() != 0 { get_sbits_inv(&mut gb, 4) as i8 } else { 0 };
        self.h.lossless = self.h.yac_qi == 0
            && self.h.ydc_qdelta == 0
            && self.h.uvdc_qdelta == 0
            && self.h.uvac_qdelta == 0;

        // segmentation header info
        self.h.segmentation.enabled = gb.get_bits1() != 0;
        if self.h.segmentation.enabled {
            self.h.segmentation.update_map = gb.get_bits1() != 0;
            if self.h.segmentation.update_map {
                for i in 0..7 {
                    self.h.segmentation.prob[i] =
                        if gb.get_bits1() != 0 { gb.get_bits(8) as u8 } else { 255 };
                }
                self.h.segmentation.temporal = gb.get_bits1() != 0;
                if self.h.segmentation.temporal {
                    for i in 0..3 {
                        self.h.segmentation.pred_prob[i] =
                            if gb.get_bits1() != 0 { gb.get_bits(8) as u8 } else { 255 };
                    }
                }
            }
            if gb.get_bits1() != 0 {
                self.h.segmentation.absolute_vals = gb.get_bits1() != 0;
                for i in 0..8 {
                    let f = &mut self.h.segmentation.feat[i];
                    f.q_enabled = gb.get_bits1() != 0;
                    if f.q_enabled {
                        f.q_val = get_sbits_inv(&mut gb, 8) as i16;
                    }
                    f.lf_enabled = gb.get_bits1() != 0;
                    if f.lf_enabled {
                        f.lf_val = get_sbits_inv(&mut gb, 6) as i8;
                    }
                    f.ref_enabled = gb.get_bits1() != 0;
                    if f.ref_enabled {
                        f.ref_val = gb.get_bits(2) as u8;
                    }
                    f.skip_enabled = gb.get_bits1() != 0;
                }
            }
        } else {
            self.h.segmentation.temporal = false;
            self.h.segmentation.update_map = false;
        }

        // set qmul[] based on Y/UV, AC/DC and segmentation Q idx deltas
        let clip_u8 = |v: i32| v.clamp(0, 255) as usize;
        let clip_u6 = |v: i32| v.clamp(0, 63) as u8;
        let nseg = if self.h.segmentation.enabled { 8 } else { 1 };
        for i in 0..nseg {
            let qyac: i32 = if self.h.segmentation.enabled
                && self.h.segmentation.feat[i].q_enabled
            {
                if self.h.segmentation.absolute_vals {
                    i32::from(self.h.segmentation.feat[i].q_val)
                } else {
                    i32::from(self.h.yac_qi) + i32::from(self.h.segmentation.feat[i].q_val)
                }
            } else {
                i32::from(self.h.yac_qi)
            };
            let qydc = clip_u8(qyac + i32::from(self.h.ydc_qdelta));
            let quvdc = clip_u8(qyac + i32::from(self.h.uvdc_qdelta));
            let quvac = clip_u8(qyac + i32::from(self.h.uvac_qdelta));
            let qyac = clip_u8(qyac);

            let f = &mut self.h.segmentation.feat[i];
            f.qmul[0][0] = DC_QLOOKUP[self.bpp_index][qydc];
            f.qmul[0][1] = AC_QLOOKUP[self.bpp_index][qyac];
            f.qmul[1][0] = DC_QLOOKUP[self.bpp_index][quvdc];
            f.qmul[1][1] = AC_QLOOKUP[self.bpp_index][quvac];

            let sh = i32::from(self.h.filter_level >= 32);
            let lflvl: i32 = if self.h.segmentation.enabled && f.lf_enabled {
                if self.h.segmentation.absolute_vals {
                    i32::from(f.lf_val)
                } else {
                    i32::from(self.h.filter_level) + i32::from(f.lf_val)
                }
            } else {
                i32::from(self.h.filter_level)
            };
            if self.h.lf_delta.enabled {
                f.lflvl[0][0] = clip_u6(lflvl + i32::from(self.h.lf_delta.ref_[0]) * (1 << sh));
                f.lflvl[0][1] = f.lflvl[0][0];
                for j in 1..4 {
                    f.lflvl[j][0] = clip_u6(
                        lflvl + (i32::from(self.h.lf_delta.ref_[j]) + i32::from(self.h.lf_delta.mode[0]))
                            * (1 << sh),
                    );
                    f.lflvl[j][1] = clip_u6(
                        lflvl + (i32::from(self.h.lf_delta.ref_[j]) + i32::from(self.h.lf_delta.mode[1]))
                            * (1 << sh),
                    );
                }
            } else {
                f.lflvl = [[lflvl as u8; 2]; 4];
            }
        }

        // tiling info
        let _changed = self.update_size(w, h)?;
        self.h.tiling.log2_tile_cols = 0;
        while self.sb_cols > (64 << self.h.tiling.log2_tile_cols) {
            self.h.tiling.log2_tile_cols += 1;
        }
        let mut max = 0u32;
        while (self.sb_cols >> max) >= 4 {
            max += 1;
        }
        max = max.saturating_sub(1);
        while max > self.h.tiling.log2_tile_cols {
            if gb.get_bits1() != 0 {
                self.h.tiling.log2_tile_cols += 1;
            } else {
                break;
            }
        }
        self.h.tiling.log2_tile_rows = decode012(&mut gb);
        self.h.tiling.tile_rows = 1 << self.h.tiling.log2_tile_rows;
        self.h.tiling.tile_cols = 1 << self.h.tiling.log2_tile_cols;

        // check reference frames and set up MV scaling
        if !self.h.keyframe && !self.h.intraonly {
            let mut valid_ref_frame = 0;
            for i in 0..3 {
                let r = match &self.refs[self.h.refidx[i] as usize] {
                    Some(r) => r.clone(),
                    None => return Err(AVERROR_INVALIDDATA),
                };
                let (refw, refh) = (r.frame_w as i32, r.frame_h as i32);
                if refw == w && refh == h {
                    self.mvscale[i] = [0, 0];
                } else {
                    if w * 2 < refw || h * 2 < refh || w > 16 * refw || h > 16 * refh {
                        self.mvscale[i] = [0xFFFF, 0xFFFF];
                        continue;
                    }
                    self.mvscale[i][0] = ((refw << 14) / w) as u16;
                    self.mvscale[i][1] = ((refh << 14) / h) as u16;
                    self.mvstep[i][0] = ((16 * u32::from(self.mvscale[i][0])) >> 14) as u8;
                    self.mvstep[i][1] = ((16 * u32::from(self.mvscale[i][1])) >> 14) as u8;
                }
                valid_ref_frame += 1;
            }
            if valid_ref_frame == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        if self.h.keyframe || self.h.errorres || (self.h.intraonly && self.h.resetctx == 3) {
            self.prob_ctx = [ProbCtx::default(); 4];
        } else if self.h.intraonly && self.h.resetctx == 2 {
            self.prob_ctx[self.h.framectxid as usize] = ProbCtx::default();
        }

        // next 16 bits is the size of the rest of the header (arith-coded)
        self.h.compressed_header_size = gb.get_bits(16) as usize;
        self.h.uncompressed_header_size = (gb.bits_count() + 7) / 8;

        gb.align();
        let header_start = gb.bits_count() / 8;
        if self.h.compressed_header_size > size.saturating_sub(header_start) {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut c = VpxRangeCoder::new(data, header_start, self.h.compressed_header_size)?;
        if c.get_prob_branchy(128) != 0 {
            return Err(AVERROR_INVALIDDATA); // marker bit
        }

        let cidx = self.h.framectxid as usize;
        self.prob.p = self.prob_ctx[cidx].p;
        for i in 0..4 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..6 {
                        for m in 0..6 {
                            let r = self.prob_ctx[cidx].coef[i][j][k][l][m];
                            let p = &mut self.prob.coef[i][j][k][l][m];
                            p[..3].copy_from_slice(&r);
                            let par = MODEL_PARETO8[p[2] as usize];
                            p[3..].copy_from_slice(&par);
                        }
                    }
                }
            }
        }

        // txfm updates
        if self.h.lossless {
            self.h.txfmmode = TX_4X4;
        } else {
            self.h.txfmmode = c.get_uint(2) as usize;
            if self.h.txfmmode == 3 {
                self.h.txfmmode += c.get_bool() as usize;
            }
            if self.h.txfmmode == TX_SWITCHABLE {
                for i in 0..2 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.tx8p[i] = update_prob(&mut c, i32::from(self.prob.p.tx8p[i]));
                    }
                }
                for i in 0..2 {
                    for j in 0..2 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.tx16p[i][j] =
                                update_prob(&mut c, i32::from(self.prob.p.tx16p[i][j]));
                        }
                    }
                }
                for i in 0..2 {
                    for j in 0..3 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.tx32p[i][j] =
                                update_prob(&mut c, i32::from(self.prob.p.tx32p[i][j]));
                        }
                    }
                }
            }
        }

        // coef updates
        for i in 0..4 {
            let ref_coef = self.prob_ctx[cidx].coef[i];
            if c.get_bool() != 0 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..6 {
                            for m in 0..6 {
                                if m >= 3 && l == 0 {
                                    break;
                                }
                                let r = ref_coef[j][k][l][m];
                                let p = &mut self.prob.coef[i][j][k][l][m];
                                for n in 0..3 {
                                    if c.get_prob_branchy(252) != 0 {
                                        p[n] = update_prob(&mut c, i32::from(r[n]));
                                    } else {
                                        p[n] = r[n];
                                    }
                                }
                                let par = MODEL_PARETO8[p[2] as usize];
                                p[3..].copy_from_slice(&par);
                            }
                        }
                    }
                }
            } else {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..6 {
                            for m in 0..6 {
                                if m > 3 && l == 0 {
                                    break;
                                }
                                let r = ref_coef[j][k][l][m];
                                let p = &mut self.prob.coef[i][j][k][l][m];
                                p[..3].copy_from_slice(&r);
                                let par = MODEL_PARETO8[p[2] as usize];
                                p[3..].copy_from_slice(&par);
                            }
                        }
                    }
                }
            }
            if self.h.txfmmode == i {
                break;
            }
        }

        // mode updates
        for i in 0..3 {
            if c.get_prob_branchy(252) != 0 {
                self.prob.p.skip[i] = update_prob(&mut c, i32::from(self.prob.p.skip[i]));
            }
        }
        if !self.h.keyframe && !self.h.intraonly {
            for i in 0..7 {
                for j in 0..3 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_mode[i][j] =
                            update_prob(&mut c, i32::from(self.prob.p.mv_mode[i][j]));
                    }
                }
            }

            if self.h.filtermode == FILTER_SWITCHABLE {
                for i in 0..4 {
                    for j in 0..2 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.filter[i][j] =
                                update_prob(&mut c, i32::from(self.prob.p.filter[i][j]));
                        }
                    }
                }
            }

            for i in 0..4 {
                if c.get_prob_branchy(252) != 0 {
                    self.prob.p.intra[i] = update_prob(&mut c, i32::from(self.prob.p.intra[i]));
                }
            }

            if self.h.allowcompinter {
                self.h.comppredmode = c.get_bool() as usize;
                if self.h.comppredmode != 0 {
                    self.h.comppredmode += c.get_bool() as usize;
                }
                if self.h.comppredmode == PRED_SWITCHABLE {
                    for i in 0..5 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.comp[i] =
                                update_prob(&mut c, i32::from(self.prob.p.comp[i]));
                        }
                    }
                }
            } else {
                self.h.comppredmode = PRED_SINGLEREF;
            }

            if self.h.comppredmode != PRED_COMPREF {
                for i in 0..5 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.single_ref[i][0] =
                            update_prob(&mut c, i32::from(self.prob.p.single_ref[i][0]));
                    }
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.single_ref[i][1] =
                            update_prob(&mut c, i32::from(self.prob.p.single_ref[i][1]));
                    }
                }
            }

            if self.h.comppredmode != PRED_SINGLEREF {
                for i in 0..5 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.comp_ref[i] =
                            update_prob(&mut c, i32::from(self.prob.p.comp_ref[i]));
                    }
                }
            }

            for i in 0..4 {
                for j in 0..9 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.y_mode[i][j] =
                            update_prob(&mut c, i32::from(self.prob.p.y_mode[i][j]));
                    }
                }
            }

            for i in 0..4 {
                for j in 0..4 {
                    for k in 0..3 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.partition[3 - i][j][k] =
                                update_prob(&mut c, i32::from(self.prob.p.partition[3 - i][j][k]));
                        }
                    }
                }
            }

            // mv fields don't use the update_prob subexp model
            for i in 0..3 {
                if c.get_prob_branchy(252) != 0 {
                    self.prob.p.mv_joint[i] = ((c.get_uint(7) << 1) | 1) as u8;
                }
            }

            for i in 0..2 {
                if c.get_prob_branchy(252) != 0 {
                    self.prob.p.mv_comp[i].sign = ((c.get_uint(7) << 1) | 1) as u8;
                }
                for j in 0..10 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_comp[i].classes[j] = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
                if c.get_prob_branchy(252) != 0 {
                    self.prob.p.mv_comp[i].class0 = ((c.get_uint(7) << 1) | 1) as u8;
                }
                for j in 0..10 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_comp[i].bits[j] = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }

            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..3 {
                        if c.get_prob_branchy(252) != 0 {
                            self.prob.p.mv_comp[i].class0_fp[j][k] =
                                ((c.get_uint(7) << 1) | 1) as u8;
                        }
                    }
                }
                for j in 0..3 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_comp[i].fp[j] = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }

            if self.h.highprecisionmvs {
                for i in 0..2 {
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_comp[i].class0_hp = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                    if c.get_prob_branchy(252) != 0 {
                        self.prob.p.mv_comp[i].hp = ((c.get_uint(7) << 1) | 1) as u8;
                    }
                }
            }
        }

        Ok(header_start + self.h.compressed_header_size)
    }
}

fn tile_range(idx: usize, log2_n: u32, n: usize) -> (usize, usize) {
    let sb_start = (idx * n) >> log2_n;
    let sb_end = ((idx + 1) * n) >> log2_n;
    (sb_start.min(n) << 3, sb_end.min(n) << 3)
}

impl DecCtx {
    fn decode_tiles(&mut self, td: &mut TileData, data: &[u8]) -> Result<(), i32> {
        let size = data.len();
        let tiling = self.h.tiling;

        // vp9_decode_frame: reset the adaptation counts (for key/intra frames
        // only the coefficient counts, since only those are adapted).
        if self.h.keyframe || self.h.intraonly {
            td.counts.coef = [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4];
            td.counts.eob = [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4];
        } else {
            td.counts = Counts::default();
        }
        let mut coders: Vec<VpxRangeCoder> = Vec::with_capacity(tiling.tile_rows * tiling.tile_cols);
        let mut pos = 0usize;
        for tile_row in 0..tiling.tile_rows {
            for tile_col in 0..tiling.tile_cols {
                let tile_size = if tile_col == tiling.tile_cols - 1 && tile_row == tiling.tile_rows - 1
                {
                    size - pos
                } else {
                    if pos + 4 > size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ts = u32::from_be_bytes([
                        data[pos],
                        data[pos + 1],
                        data[pos + 2],
                        data[pos + 3],
                    ]) as usize;
                    pos += 4;
                    ts
                };
                if tile_size > size - pos {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut rc = VpxRangeCoder::new(data, pos, tile_size)?;
                if rc.get_prob_branchy(128) != 0 {
                    return Err(AVERROR_INVALIDDATA); // marker bit
                }
                coders.push(rc);
                pos += tile_size;
            }
        }

        // per-frame above context reset (vp9_decode_frame before decode_tiles)
        self.above_partition_ctx.fill(0);
        self.above_skip_ctx.fill(0);
        if self.h.keyframe || self.h.intraonly {
            self.above_mode_ctx.fill(DC_PRED);
        } else {
            // vp9.c memsets only the first `cols` entries to NEARESTMV; the
            // second half keeps values from previous frames.
            self.above_mode_ctx[..self.cols].fill(NEARESTMV);
        }
        self.above_y_nnz_ctx.fill(0);
        self.above_uv_nnz_ctx[0].fill(0);
        self.above_uv_nnz_ctx[1].fill(0);
        self.above_segpred_ctx.fill(0);

        for tile_row in 0..tiling.tile_rows {
            let (tile_row_start, tile_row_end) =
                tile_range(tile_row, tiling.log2_tile_rows, self.sb_rows);
            let mut row = tile_row_start;
            while row < tile_row_end {
                for tile_col in 0..tiling.tile_cols {
                    let (tile_col_start, tile_col_end) =
                        tile_range(tile_col, tiling.log2_tile_cols, self.sb_cols);
                    td.tile_col_start = tile_col_start;

                    td.left_partition_ctx = [0; 8];
                    td.left_skip_ctx = [0; 8];
                    if self.h.keyframe || self.h.intraonly {
                        td.left_mode_ctx = [DC_PRED; 16];
                    } else {
                        // vp9.c memsets only the first 8 entries to NEARESTMV.
                        td.left_mode_ctx[..8].fill(NEARESTMV);
                    }
                    td.left_y_nnz_ctx = [0; 16];
                    td.left_uv_nnz_ctx = [[0; 16]; 2];
                    td.left_segpred_ctx = [0; 8];

                    let c = &mut coders[tile_row * tiling.tile_cols + tile_col];
                    let mut col = tile_col_start;
                    while col < tile_col_end {
                        if c.is_end() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let idx = (row >> 3) * self.sb_cols + (col >> 3);
                        let mut lflvl = std::mem::take(&mut self.lflvl[idx]);
                        // vp9.c: memset(lflvl_ptr->mask, 0, sizeof(lflvl_ptr->mask))
                        // before decoding each sb (the level array is not cleared).
                        lflvl.mask = [[[[0u8; 4]; 8]; 2]; 2];
                        self.decode_sb(c, td, row, col, &mut lflvl, BL_64X64);
                        self.lflvl[idx] = lflvl;
                        if td.error_info != 0 {
                            return Err(td.error_info);
                        }
                        col += 8;
                    }
                }

                // backup pre-loopfilter reconstruction data for intra
                // prediction of the next row of sb64s
                if row + 8 < self.rows {
                    for p in 0..3 {
                        let len = if p == 0 {
                            8 * self.cols
                        } else {
                            (8 * self.cols) >> self.ss_h
                        };
                        let off = self.ipd_off(p);
                        // vp9.c: f->data[p] + uvoff + ((64 >> ss_v) - 1) * ls_uv
                        let src_y = if p == 0 {
                            row * 8 + 63
                        } else {
                            (row * 8 + 63) >> self.ss_v
                        };
                        let frame = self.frame.as_ref().expect("frame");
                        let plane = frame.plane(p);
                        for k in 0..len {
                            self.intra_pred_data[off + k] = plane.get(k, src_y);
                        }
                    }
                }

                // loopfilter one row
                if self.h.filter_level != 0 {
                    for col in (0..self.cols).step_by(8) {
                        let idx = (row >> 3) * self.sb_cols + (col >> 3);
                        let lflvl = self.lflvl[idx];
                        loopfilter_sb(
                            self.frame.as_mut().expect("frame"),
                            &lflvl,
                            row,
                            col,
                            &self.filter_lut,
                            self.ss_h,
                            self.ss_v,
                        );
                    }
                }

                row += 8;
            }
        }
        Ok(())
    }

    fn output_frame(&self, pts: i64, duration: i64, time_base: rustmpeg_util::AVRational) -> AVFrame {
        let width = self.width as usize;
        let height = self.height as usize;
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = width as i32;
        frame.height = height as i32;
        frame.pts = pts;
        frame.pkt_duration = duration;
        frame.time_base = time_base;
        let fb = self.frame.as_ref().expect("frame");
        let dims = [(width, height), (cw, ch), (cw, ch)];
        for (pi, (pw, ph)) in dims.iter().enumerate() {
            let src = fb.plane(pi);
            let mut out = Vec::with_capacity(pw * ph);
            for y in 0..*ph {
                let row = src.idx(0, y);
                out.extend_from_slice(&src.data[row..row + *pw]);
            }
            frame.buf[pi] = Some(AVBuffer::from_bytes(&out));
            frame.data_offset[pi] = 0;
            frame.linesize[pi] = *pw as i32;
        }
        frame
    }
}


// ============================================================================
// Packet / frame handling (vp9.c vp9_decode_frame) and the Decoder trait
// ============================================================================

/// Split a VP9 superframe packet (bsf/vp9_superframe_split.c).
fn split_superframe(data: &[u8]) -> Vec<&[u8]> {
    let size = data.len();
    if size >= 1 {
        let marker = data[size - 1];
        if (marker & 0xe0) == 0xc0 {
            let length_size = 1 + usize::from((marker >> 3) & 0x3);
            let nb_frames = 1 + usize::from(marker & 0x7);
            let idx_size = 2 + nb_frames * length_size;
            if size >= idx_size && data[size - idx_size] == marker {
                let mut sizes = Vec::with_capacity(nb_frames);
                let mut total_size = 0usize;
                let mut valid = true;
                for i in 0..nb_frames {
                    let mut frame_size = 0usize;
                    for j in 0..length_size {
                        frame_size |= usize::from(data[size + 1 - idx_size + i * length_size + j])
                            << (j * 8);
                    }
                    total_size += frame_size;
                    if frame_size == 0 || total_size > size - idx_size {
                        valid = false;
                        break;
                    }
                    sizes.push(frame_size);
                }
                if valid {
                    let mut out = Vec::with_capacity(sizes.len());
                    let mut off = 0usize;
                    for fs in sizes {
                        out.push(&data[off..off + fs]);
                        off += fs;
                    }
                    return out;
                }
            }
        }
    }
    vec![data]
}

/// VP9 decoder.
pub struct Vp9Decoder {
    ctx: DecCtx,
    td: TileData,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: DecCtx::new(),
            td: TileData::default(),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
        }
    }

    /// Visible dimensions of the last decoded frame `(width, height)`.
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.ctx.width.max(0) as usize, self.ctx.height.max(0) as usize)
    }

    fn decode_packet(&mut self, pkt: &AVPacket) -> Result<(), i32> {
        let frames = split_superframe(pkt.data());
        for f in frames {
            let consumed = self.ctx.decode_frame_header(f)?;
            self.ctx.begin_frame();
            let mut fb = FrameBuf::new(self.ctx.sb_cols, self.ctx.sb_rows);
            fb.frame_w = self.ctx.width as usize;
            fb.frame_h = self.ctx.height as usize;
            self.ctx.frame = Some(fb);
            self.ctx.decode_tiles(&mut self.td, &f[consumed..])?;
            self.ctx.frame_no += 1;
            // vp9.c: save the updated probability model for the next frame
            // using this context (or adapt it from the collected counts).
            if self.ctx.h.refreshctx && self.ctx.h.parallelmode {
                let cidx = self.ctx.h.framectxid as usize;
                for i in 0..4 {
                    for j in 0..2 {
                        for k in 0..2 {
                            for l in 0..6 {
                                for m in 0..6 {
                                    self.ctx.prob_ctx[cidx].coef[i][j][k][l][m]
                                        .copy_from_slice(&self.ctx.prob.coef[i][j][k][l][m][..3]);
                                }
                            }
                        }
                    }
                    if self.ctx.h.txfmmode == i {
                        break;
                    }
                }
                self.ctx.prob_ctx[cidx].p = self.ctx.prob.p;
            } else if self.ctx.h.refreshctx {
                self.ctx.adapt_probs(&self.td.counts);
            }
            if !self.ctx.h.invisible {
                let out = self.ctx.output_frame(pkt.pts, pkt.duration, pkt.time_base);
                self.queue.push_back(out);
            }
            self.ctx.end_frame();
        }
        Ok(())
    }
}

impl Decoder for Vp9Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        self.ctx = DecCtx::new();
        self.td = TileData::default();
        self.queue.clear();
        self.flushed = false;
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
                self.decode_packet(pkt)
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
        self.ctx.frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP9
    }

    fn name(&self) -> &'static str {
        "vp9"
    }
}

// ============================================================================

// ============================================================================
// Inter prediction (vp9mvs.c, inter parts of vp9recon.c / vp9_mc_template.c)
// ============================================================================

/// `size_group` (vp9block.c, for intra modes in inter frames).
const SIZE_GROUP: [usize; 10] = [3, 3, 3, 3, 2, 2, 2, 1, 1, 1];

/// `off[]` (vp9block.c, mode context offset for sub-8x8 blocks).
const MV_CTX_OFF: [usize; 10] = [3, 0, 0, 1, 0, 0, 0, 0, 0, 0];

/// `inter_mode_ctx_lut` (vp9block.c).
#[rustfmt::skip]
const INTER_MODE_CTX_LUT: [[u8; 14]; 14] = [
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 1, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 0, 3],
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 3, 3, 3, 4],
];

/// `ff_vp9_filter_lut`: filter_id -> FilterMode.
const FILTER_LUT: [usize; 3] = [FILTER_8TAP_REGULAR, FILTER_8TAP_SMOOTH, FILTER_8TAP_SHARP];

const INVALID_MV: u32 = 0x8000_8000;

/// `ROUNDED_DIV` (libavutil): (a / b) rounded to nearest, b > 0.
fn rounded_div(a: i32, b: i32) -> i32 {
    (a + (if a < 0 { -b } else { b }) / 2) / b
}

impl DecCtx {
    /// Reference / previous-frame bookkeeping done before decoding a frame
    /// (vp9_decode_frame in vp9.c).
    fn begin_frame(&mut self) {
        let retain_segmap_ref = self.segmap_ref.is_some()
            && (!self.h.segmentation.enabled || !self.h.segmentation.update_map);
        let src_is_prev = !self.h.keyframe && !self.h.intraonly && !self.h.errorres;
        if !retain_segmap_ref || self.h.keyframe || self.h.intraonly {
            self.segmap_ref = if src_is_prev {
                self.prev_frame.as_ref().map(|pf| pf.seg_map.clone())
            } else {
                None
            };
        }
        if !src_is_prev {
            self.prev_mv.clear();
        }
        self.cur_mv = vec![MvrefPair::default(); self.sb_cols * 8 * self.sb_rows * 8];
        self.segmap = vec![0; 64 * self.sb_cols * self.sb_rows];
    }

    /// Reference refresh after a frame is decoded.
    fn end_frame(&mut self) {
        if let Some(mut cur) = self.frame.take() {
            cur.seg_map = std::mem::take(&mut self.segmap);
            let cur = std::sync::Arc::new(cur);
            for i in 0..8 {
                if self.h.refreshrefmask & (1 << i) != 0 {
                    self.refs[i] = Some(cur.clone());
                }
            }
            self.prev_frame = Some(cur);
            self.prev_mv = std::mem::take(&mut self.cur_mv);
        }
    }

    fn clamp_mv(td: &TileData, mv: Mv) -> Mv {
        Mv {
            x: mv.x.clamp(td.min_mv.x, td.max_mv.x),
            y: mv.y.clamp(td.min_mv.y, td.max_mv.y),
        }
    }

    /// `find_ref_mvs` (vp9mvs.c).
    fn find_ref_mvs(&self, td: &TileData, ref_: usize, z: usize, idx: usize, sb: i32) -> Mv {
        let b = &td.b;
        let p = &MV_REF_BLK_OFF[b.bs];
        let (row, col, row7) = (td.row, td.col, td.row7);
        let mut mem = INVALID_MV;
        let mut mem_sub8x8 = INVALID_MV;

        fn ret_mv(mv: Mv, sb: i32, idx: usize, mem: &mut u32, mem_sub: &mut u32, td: &TileData) -> Option<Mv> {
            if sb > 0 {
                if *mem_sub == INVALID_MV {
                    let tmp = DecCtx::clamp_mv(td, mv);
                    if tmp.to_u32() != *mem {
                        return Some(tmp);
                    }
                    *mem_sub = mv.to_u32();
                } else if *mem_sub != mv.to_u32() {
                    let tmp = DecCtx::clamp_mv(td, mv);
                    return Some(if tmp.to_u32() != *mem { tmp } else { Mv::default() });
                }
                None
            } else {
                let m = mv.to_u32();
                if idx == 0 {
                    Some(DecCtx::clamp_mv(td, mv))
                } else if *mem == INVALID_MV {
                    *mem = m;
                    None
                } else if m != *mem {
                    Some(DecCtx::clamp_mv(td, mv))
                } else {
                    None
                }
            }
        }

        fn ret_direct(mv: Mv, idx: usize, mem: &mut u32) -> Option<Mv> {
            let m = mv.to_u32();
            if idx == 0 {
                Some(mv)
            } else if *mem == INVALID_MV {
                *mem = m;
                None
            } else if m != *mem {
                Some(mv)
            } else {
                None
            }
        }

        let ret_scale = |mv: Mv, scale: bool, mem: &mut u32, mem_sub: &mut u32| {
            let mv2 = if scale { Mv { x: -mv.x, y: -mv.y } } else { mv };
            ret_mv(mv2, sb, idx, mem, mem_sub, td)
        };

        let starts;
        if sb >= 0 {
            let sb_u = sb as usize;
            if sb == 2 || sb == 1 {
                if let Some(v) = ret_direct(b.mv[0][z], idx, &mut mem) {
                    return v;
                }
            } else if sb == 3 {
                for k in [2usize, 1, 0] {
                    if let Some(v) = ret_direct(b.mv[k][z], idx, &mut mem) {
                        return v;
                    }
                }
            }

            if row > 0 {
                let m = self.cur_mv[(row - 1) * self.sb_cols * 8 + col];
                for r in 0..2 {
                    if m.ref_[r] >= 0 && m.ref_[r] as usize == ref_ {
                        if let Some(v) = ret_mv(self.above_mv_ctx[2 * col + (sb_u & 1)][r], sb, idx, &mut mem, &mut mem_sub8x8, td) {
                            return v;
                        }
                    }
                }
            }
            if col > td.tile_col_start {
                let m = self.cur_mv[row * self.sb_cols * 8 + col - 1];
                for r in 0..2 {
                    if m.ref_[r] >= 0 && m.ref_[r] as usize == ref_ {
                        if let Some(v) = ret_mv(td.left_mv_ctx[2 * row7 + (sb_u >> 1)][r], sb, idx, &mut mem, &mut mem_sub8x8, td) {
                            return v;
                        }
                    }
                }
            }
            starts = 2;
        } else {
            starts = 0;
        }

        for k in starts..8 {
            let cc = isize::from(p[k][0]) + col as isize;
            let rr = isize::from(p[k][1]) + row as isize;
            if cc >= td.tile_col_start as isize && cc < self.cols as isize && rr >= 0 && rr < self.rows as isize {
                let m = self.cur_mv[rr as usize * self.sb_cols * 8 + cc as usize];
                for r in 0..2 {
                    if m.ref_[r] >= 0 && m.ref_[r] as usize == ref_ {
                        if let Some(v) = ret_mv(m.mv[r], sb, idx, &mut mem, &mut mem_sub8x8, td) {
                            return v;
                        }
                    }
                }
            }
        }

        let pmv_at = if self.h.use_last_frame_mvs {
            self.prev_mv.get(row * self.sb_cols * 8 + col).copied()
        } else {
            None
        };
        if let Some(m) = pmv_at {
            for r in 0..2 {
                if m.ref_[r] >= 0 && m.ref_[r] as usize == ref_ {
                    if let Some(v) = ret_mv(m.mv[r], sb, idx, &mut mem, &mut mem_sub8x8, td) {
                        return v;
                    }
                }
            }
        }

        for k in 0..8 {
            let cc = isize::from(p[k][0]) + col as isize;
            let rr = isize::from(p[k][1]) + row as isize;
            if cc >= td.tile_col_start as isize && cc < self.cols as isize && rr >= 0 && rr < self.rows as isize {
                let m = self.cur_mv[rr as usize * self.sb_cols * 8 + cc as usize];
                if m.ref_[0] >= 0 && m.ref_[0] as usize != ref_ {
                    let scale = self.h.signbias[m.ref_[0] as usize] != self.h.signbias[ref_];
                    if let Some(v) = ret_scale(m.mv[0], scale, &mut mem, &mut mem_sub8x8) {
                        return v;
                    }
                }
                if m.ref_[1] >= 0 && m.ref_[1] as usize != ref_ && m.mv[0] != m.mv[1] {
                    let scale = self.h.signbias[m.ref_[1] as usize] != self.h.signbias[ref_];
                    if let Some(v) = ret_scale(m.mv[1], scale, &mut mem, &mut mem_sub8x8) {
                        return v;
                    }
                }
            }
        }

        if let Some(m) = pmv_at {
            if m.ref_[0] >= 0 && m.ref_[0] as usize != ref_ {
                let scale = self.h.signbias[m.ref_[0] as usize] != self.h.signbias[ref_];
                if let Some(v) = ret_scale(m.mv[0], scale, &mut mem, &mut mem_sub8x8) {
                    return v;
                }
            }
            if m.ref_[1] >= 0 && m.ref_[1] as usize != ref_ && m.mv[0] != m.mv[1] {
                let scale = self.h.signbias[m.ref_[1] as usize] != self.h.signbias[ref_];
                if let Some(v) = ret_scale(m.mv[1], scale, &mut mem, &mut mem_sub8x8) {
                    return v;
                }
            }
        }

        DecCtx::clamp_mv(td, Mv::default())
    }

    /// `read_mv_component` (vp9mvs.c).
    fn read_mv_component(&mut self, c: &mut VpxRangeCoder, td: &mut TileData, idx: usize, hp: bool) -> i32 {
        let sign = c.get_prob(self.prob.p.mv_comp[idx].sign);
        let class = c.get_tree(&MV_CLASS_TREE, &self.prob.p.mv_comp[idx].classes);
        td.counts.mv_comp[idx].sign[sign as usize] += 1;
        td.counts.mv_comp[idx].classes[class as usize] += 1;
        let n: i32;
        if class != 0 {
            let mut m = 0i32;
            for k in 0..class as usize {
                let bit = c.get_prob(self.prob.p.mv_comp[idx].bits[k]);
                m |= bit << k;
                td.counts.mv_comp[idx].bits[k][bit as usize] += 1;
            }
            let mut v = m << 3;
            let bit = c.get_tree(&MV_FP_TREE, &self.prob.p.mv_comp[idx].fp);
            v |= bit << 1;
            td.counts.mv_comp[idx].fp[bit as usize] += 1;
            if hp {
                let bit = c.get_prob(self.prob.p.mv_comp[idx].hp);
                td.counts.mv_comp[idx].hp[bit as usize] += 1;
                v |= bit;
            } else {
                v |= 1;
                // bug in libvpx - counted even if the bit wasn't coded
                td.counts.mv_comp[idx].hp[1] += 1;
            }
            v += 8 << class;
            n = v;
        } else {
            let c0 = c.get_prob(self.prob.p.mv_comp[idx].class0);
            td.counts.mv_comp[idx].class0[c0 as usize] += 1;
            let bit = c.get_tree(&MV_FP_TREE, &self.prob.p.mv_comp[idx].class0_fp[c0 as usize]);
            td.counts.mv_comp[idx].class0_fp[c0 as usize][bit as usize] += 1;
            let mut v = (c0 << 3) | (bit << 1);
            if hp {
                let bit = c.get_prob(self.prob.p.mv_comp[idx].class0_hp);
                td.counts.mv_comp[idx].class0_hp[bit as usize] += 1;
                v |= bit;
            } else {
                v |= 1;
                // bug in libvpx - counted even if the bit wasn't coded
                td.counts.mv_comp[idx].class0_hp[1] += 1;
            }
            n = v;
        }
        if sign != 0 { -(n + 1) } else { n + 1 }
    }

    /// `ff_vp9_fill_mv` (vp9mvs.c).
    fn fill_mv(&mut self, c: &mut VpxRangeCoder, td: &mut TileData, b: &mut Vp9Block, sub: usize, mode: u8, sb: i32) {
        let comp = b.comp != 0;
        let mut mv = [Mv::default(); 2];
        if mode != ZEROMV {
            let refs = [b.ref_[0] as usize, b.ref_[1] as usize];
            for z in 0..2usize {
                if z == 1 && !comp {
                    break;
                }
                // find_ref_mvs reads the previously decoded sub-block MVs from
                // the frame MV memory; keep it in sync with `b` (in C `b` is
                // `td->b` itself).
                td.b.mv = b.mv;
                // vp9mvs.c: find_ref_mvs(..., mode == NEWMV ? -1 : sb)
                let sb_arg = if mode == NEWMV { -1 } else { sb };
                mv[z] = self.find_ref_mvs(td, refs[z], z, usize::from(mode == NEARMV), sb_arg);
                let hp = self.h.highprecisionmvs && mv[z].x.abs() < 64 && mv[z].y.abs() < 64;
                if mode == NEWMV || sb == -1 {
                    if !hp {
                        if mv[z].y & 1 != 0 {
                            if mv[z].y < 0 { mv[z].y += 1; } else { mv[z].y -= 1; }
                        }
                        if mv[z].x & 1 != 0 {
                            if mv[z].x < 0 { mv[z].x += 1; } else { mv[z].x -= 1; }
                        }
                    }
                }
                if mode == NEWMV {
                    let j = c.get_tree(&MV_JOINT_TREE, &self.prob.p.mv_joint);
                    td.counts.mv_joint[j as usize] += 1;
                    if j >= 2 {
                        mv[z].y += self.read_mv_component(c, td, 0, hp) as i16;
                    }
                    if j & 1 != 0 {
                        mv[z].x += self.read_mv_component(c, td, 1, hp) as i16;
                    }
                }
                // In C `mv` points into b->mv[sub], so component z is visible
                // to the z+1 candidate search.
                b.mv[sub][z] = mv[z];
            }
        }
        b.mv[sub] = mv;
    }
}

impl DecCtx {
    /// `do_8tap_1d_c`.
    #[allow(clippy::too_many_arguments)]
    fn mc_8tap_1d(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, ox: usize, oy: usize,
                  w: usize, h: usize, ds: isize, f: &[i16; 8], avg: bool) {
        for y in 0..h {
            for x in 0..w {
                let base = (oy + y) * sstride + ox + x;
                let mut v = 0i32;
                for k in 0..8 {
                    v += i32::from(f[k]) * i32::from(src[(base as isize + (k as isize - 3) * ds) as usize]);
                }
                let v = clip_pixel((v + 64) >> 7);
                let o = y * dstride + x;
                dst[o] = if avg { ((i32::from(dst[o]) + i32::from(v) + 1) >> 1) as u8 } else { v };
            }
        }
    }

    /// `do_8tap_2d_c`.
    #[allow(clippy::too_many_arguments)]
    fn mc_8tap_2d(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, ox: usize, oy: usize,
                  w: usize, h: usize, fx: &[i16; 8], fy: &[i16; 8], avg: bool) {
        let mut tmp = [0u8; 64 * 71];
        for y in 0..h + 7 {
            for x in 0..w {
                let base = (oy + y - 3) * sstride + ox + x;
                let mut v = 0i32;
                for k in 0..8 {
                    v += i32::from(fx[k]) * i32::from(src[base + k - 3]);
                }
                tmp[y * 64 + x] = clip_pixel((v + 64) >> 7);
            }
        }
        for y in 0..h {
            for x in 0..w {
                let mut v = 0i32;
                for k in 0..8 {
                    v += i32::from(fy[k]) * i32::from(tmp[(y + k) * 64 + x]);
                }
                let v = clip_pixel((v + 64) >> 7);
                let o = y * dstride + x;
                dst[o] = if avg { ((i32::from(dst[o]) + i32::from(v) + 1) >> 1) as u8 } else { v };
            }
        }
    }

    /// `do_bilin_1d_c`.
    #[allow(clippy::too_many_arguments)]
    fn mc_bilin_1d(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, ox: usize, oy: usize,
                   w: usize, h: usize, ds: isize, mxy: i32, avg: bool) {
        for y in 0..h {
            for x in 0..w {
                let base = (oy + y) * sstride + ox + x;
                let s = i32::from(src[base]);
                let t = i32::from(src[(base as isize + ds) as usize]);
                let v = (s + (((mxy * (t - s)) + 8) >> 4)) as u8;
                let o = y * dstride + x;
                dst[o] = if avg { ((i32::from(dst[o]) + i32::from(v) + 1) >> 1) as u8 } else { v };
            }
        }
    }

    /// `do_bilin_2d_c`.
    #[allow(clippy::too_many_arguments)]
    fn mc_bilin_2d(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, ox: usize, oy: usize,
                   w: usize, h: usize, mx: i32, my: i32, avg: bool) {
        let mut tmp = [0u8; 64 * 65];
        for y in 0..h + 1 {
            for x in 0..w {
                let base = (oy + y) * sstride + ox + x;
                let s = i32::from(src[base]);
                let t = i32::from(src[base + 1]);
                tmp[y * 64 + x] = (s + (((mx * (t - s)) + 8) >> 4)) as u8;
            }
        }
        for y in 0..h {
            for x in 0..w {
                let s = i32::from(tmp[y * 64 + x]);
                let t = i32::from(tmp[(y + 1) * 64 + x]);
                let v = (s + (((my * (t - s)) + 8) >> 4)) as u8;
                let o = y * dstride + x;
                dst[o] = if avg { ((i32::from(dst[o]) + i32::from(v) + 1) >> 1) as u8 } else { v };
            }
        }
    }

    /// `s->dsp.mc[hsize][filter][avg][!!mx][!!my]`.
    #[allow(clippy::too_many_arguments)]
    fn mc_block(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, ox: usize, oy: usize,
                w: usize, h: usize, filter: usize, mx: i32, my: i32, avg: bool) {
        if mx == 0 && my == 0 {
            for y in 0..h {
                for x in 0..w {
                    let v = src[(oy + y) * sstride + ox + x];
                    let o = y * dstride + x;
                    dst[o] = if avg { ((i32::from(dst[o]) + i32::from(v) + 1) >> 1) as u8 } else { v };
                }
            }
        } else if filter == FILTER_BILINEAR {
            if my == 0 {
                Self::mc_bilin_1d(dst, dstride, src, sstride, ox, oy, w, h, 1, mx, avg);
            } else if mx == 0 {
                Self::mc_bilin_1d(dst, dstride, src, sstride, ox, oy, w, h, sstride as isize, my, avg);
            } else {
                Self::mc_bilin_2d(dst, dstride, src, sstride, ox, oy, w, h, mx, my, avg);
            }
        } else if my == 0 {
            Self::mc_8tap_1d(dst, dstride, src, sstride, ox, oy, w, h, 1, &SUBPEL_FILTERS[filter][mx as usize], avg);
        } else if mx == 0 {
            Self::mc_8tap_1d(dst, dstride, src, sstride, ox, oy, w, h, sstride as isize, &SUBPEL_FILTERS[filter][my as usize], avg);
        } else {
            Self::mc_8tap_2d(dst, dstride, src, sstride, ox, oy, w, h,
                &SUBPEL_FILTERS[filter][mx as usize], &SUBPEL_FILTERS[filter][my as usize], avg);
        }
    }

    /// Copy the source region needed for MC into a margin-padded buffer,
    /// edge-clamping to the reference frame dimensions (`emulated_edge_mc`).
    fn mc_src(refp: &Plane, fw: usize, fh: usize, x: isize, y: isize, w: usize, h: usize,
              margin: usize) -> (Vec<u8>, usize) {
        let bw = w + 2 * margin;
        let bh = h + 2 * margin;
        let mut buf = vec![0u8; bw * bh];
        for yy in 0..bh {
            let sy = (y + yy as isize - margin as isize).clamp(0, fh as isize - 1) as usize;
            for xx in 0..bw {
                let sx = (x + xx as isize - margin as isize).clamp(0, fw as isize - 1) as usize;
                buf[yy * bw + xx] = refp.get(sx, sy);
            }
        }
        (buf, bw)
    }

    /// `mc_luma_unscaled` for one sub-block.
    #[allow(clippy::too_many_arguments)]
    fn mc_luma_dir(dst: &mut Plane, dx: usize, dy: usize, refp: &Plane, fw: usize, fh: usize,
                   bx: usize, by: usize, mv: Mv, bw: usize, bh: usize, filter: usize, avg: bool) {
        let mx = i32::from(mv.x);
        let my = i32::from(mv.y);
        let x = bx as isize + (mx >> 3) as isize;
        let y = by as isize + (my >> 3) as isize;
        let mx = mx & 7;
        let my = my & 7;
        let (buf, bstride) = Self::mc_src(refp, fw, fh, x, y, bw, bh, 4);
        let off = dst.idx(dx, dy);
        Self::mc_block(&mut dst.data[off..], dst.stride, &buf, bstride, 4, 4, bw, bh, filter,
                       mx << 1, my << 1, avg);
    }

    /// `mc_chroma_unscaled` for one sub-block (4:2:0 only).
    #[allow(clippy::too_many_arguments)]
    fn mc_chroma_dir(dst: &mut Plane, dx: usize, dy: usize, refp: &Plane, fw: usize, fh: usize,
                     cx: usize, cy: usize, mv: Mv, bw: usize, bh: usize, filter: usize, avg: bool) {
        // vp9recon.c: mx = mv->x * (1 << !ss_h); for 4:2:0 ss_h == 1.
        let mx = i32::from(mv.x);
        let my = i32::from(mv.y);
        let x = cx as isize + (mx >> 4) as isize;
        let y = cy as isize + (my >> 4) as isize;
        let mx = mx & 15;
        let my = my & 15;
        let (buf, bstride) = Self::mc_src(refp, fw, fh, x, y, bw, bh, 4);
        let off = dst.idx(dx, dy);
        Self::mc_block(&mut dst.data[off..], dst.stride, &buf, bstride, 4, 4, bw, bh, filter, mx, my, avg);
    }
}

impl DecCtx {
    /// `inter_pred_8bpp` (vp9_mc_template.c) for 4:2:0.
    fn inter_pred(&mut self, td: &mut TileData) {
        let b = td.b;
        let filter = b.filter;
        let (row, col) = (td.row, td.col);
        let r1 = self.refs[self.h.refidx[b.ref_[0] as usize] as usize].clone().expect("ref");
        let r2 = if b.comp != 0 {
            Some(self.refs[self.h.refidx[b.ref_[1] as usize] as usize].clone().expect("ref"))
        } else {
            None
        };
        let nrefs = if b.comp != 0 { 2 } else { 1 };
        for z in 0..nrefs {
            let rp = if z == 0 { &r1 } else { r2.as_ref().unwrap() };
            let avg = z == 1;
            let (rw, rh) = (rp.frame_w, rp.frame_h);
            let cw = (rw + self.ss_h) >> self.ss_h;
            let ch = (rh + self.ss_v) >> self.ss_v;
            let frame = self.frame.as_mut().expect("frame");
            let bx = col * 8;
            let by = row * 8;
            let cx = bx >> self.ss_h;
            let cy = by >> self.ss_v;
            let r2x = |a: Mv, bb: Mv| Mv {
                x: rounded_div(i32::from(a.x) + i32::from(bb.x), 2) as i16,
                y: rounded_div(i32::from(a.y) + i32::from(bb.y), 2) as i16,
            };
            if b.bs <= BS_8x8 {
                let bw = usize::from(BWH_TAB[0][b.bs][0]) * 4;
                let bh = usize::from(BWH_TAB[0][b.bs][1]) * 4;
                let uvbw = usize::from(BWH_TAB[self.ss_h][b.bs][0]) * 4;
                let uvbh = usize::from(BWH_TAB[self.ss_v][b.bs][1]) * 4;
                Self::mc_luma_dir(&mut frame.y, bx, by, &rp.y, rw, rh, bx, by, b.mv[0][z], bw, bh, filter, avg);
                Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, b.mv[0][z], uvbw, uvbh, filter, avg);
                Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, b.mv[0][z], uvbw, uvbh, filter, avg);
            } else if b.bs == BS_8x4 {
                Self::mc_luma_dir(&mut frame.y, bx, by, &rp.y, rw, rh, bx, by, b.mv[0][z], 8, 4, filter, avg);
                Self::mc_luma_dir(&mut frame.y, bx, by + 4, &rp.y, rw, rh, bx, by + 4, b.mv[2][z], 8, 4, filter, avg);
                if self.ss_v != 0 {
                    let uvmv = r2x(b.mv[0][z], b.mv[2][z]);
                    Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, uvmv, 8 >> self.ss_h, 4, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, uvmv, 8 >> self.ss_h, 4, filter, avg);
                } else {
                    Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, b.mv[0][z], 8 >> self.ss_h, 4, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, b.mv[0][z], 8 >> self.ss_h, 4, filter, avg);
                    let uvmv = if self.ss_h == 0 { b.mv[2][z] } else { r2x(b.mv[0][z], b.mv[2][z]) };
                    Self::mc_chroma_dir(&mut frame.u, cx, cy + 4, &rp.u, cw, ch, cx, cy + 4, uvmv, 8 >> self.ss_h, 4, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx, cy + 4, &rp.v, cw, ch, cx, cy + 4, uvmv, 8 >> self.ss_h, 4, filter, avg);
                }
            } else if b.bs == BS_4x8 {
                Self::mc_luma_dir(&mut frame.y, bx, by, &rp.y, rw, rh, bx, by, b.mv[0][z], 4, 8, filter, avg);
                Self::mc_luma_dir(&mut frame.y, bx + 4, by, &rp.y, rw, rh, bx + 4, by, b.mv[1][z], 4, 8, filter, avg);
                if self.ss_h != 0 {
                    let uvmv = r2x(b.mv[0][z], b.mv[1][z]);
                    Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, uvmv, 4, 8 >> self.ss_v, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, uvmv, 4, 8 >> self.ss_v, filter, avg);
                } else {
                    Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, b.mv[0][z], 4, 8 >> self.ss_v, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, b.mv[0][z], 4, 8 >> self.ss_v, filter, avg);
                    let uvmv = if self.ss_v == 0 { b.mv[1][z] } else { r2x(b.mv[0][z], b.mv[1][z]) };
                    Self::mc_chroma_dir(&mut frame.u, cx + 4, cy, &rp.u, cw, ch, cx + 4, cy, uvmv, 4, 8 >> self.ss_v, filter, avg);
                    Self::mc_chroma_dir(&mut frame.v, cx + 4, cy, &rp.v, cw, ch, cx + 4, cy, uvmv, 4, 8 >> self.ss_v, filter, avg);
                }
            } else {
                let uvmv = Mv {
                    x: rounded_div(
                        i32::from(b.mv[0][z].x) + i32::from(b.mv[1][z].x) + i32::from(b.mv[2][z].x) + i32::from(b.mv[3][z].x), 4) as i16,
                    y: rounded_div(
                        i32::from(b.mv[0][z].y) + i32::from(b.mv[1][z].y) + i32::from(b.mv[2][z].y) + i32::from(b.mv[3][z].y), 4) as i16,
                };
                for k in 0..4usize {
                    let xx = (k & 1) * 4;
                    let yy = (k >> 1) * 4;
                    Self::mc_luma_dir(&mut frame.y, bx + xx, by + yy, &rp.y, rw, rh, bx + xx, by + yy, b.mv[k][z], 4, 4, filter, avg);
                }
                Self::mc_chroma_dir(&mut frame.u, cx, cy, &rp.u, cw, ch, cx, cy, uvmv, 4, 4, filter, avg);
                Self::mc_chroma_dir(&mut frame.v, cx, cy, &rp.v, cw, ch, cx, cy, uvmv, 4, 4, filter, avg);
            }
        }
    }

    /// `inter_recon_8bpp` (vp9recon.c).
    fn inter_recon(&mut self, td: &mut TileData) {
        let b = td.b;
        for k in 0..(if b.comp != 0 { 2 } else { 1 }) {
            let sc = self.mvscale[b.ref_[k] as usize][0];
            if sc == 0xFFFF {
                td.error_info = AVERROR_INVALIDDATA;
                return;
            }
            if sc != 0 {
                // Scaled reference frames are not supported by this port.
                td.error_info = AVERROR_PATCHWELCOME;
                return;
            }
        }
        self.inter_pred(td);

        let b = td.b;
        if b.skip != 0 {
            return;
        }
        let row = td.row;
        let col = td.col;
        let mut w4 = usize::from(BWH_TAB[1][b.bs][0]) << 1;
        let mut h4 = usize::from(BWH_TAB[1][b.bs][1]) << 1;
        let mut end_x = (2 * (self.cols - col)).min(w4);
        let mut end_y = (2 * (self.rows - row)).min(h4);
        let tx_abs = 4 * usize::from(self.h.lossless) + b.tx;
        let uvtx_abs = b.uvtx + 4 * usize::from(self.h.lossless);
        let mut n = 0usize;

        let step1d = 1usize << b.tx;
        let step = 1usize << (b.tx * 2);
        let mut y = 0usize;
        while y < end_y {
            let mut x = 0usize;
            while x < end_x {
                let eob = usize::from(td.eob[n]);
                if eob != 0 {
                    let bx = col * 8 + x * 4;
                    let by = row * 8 + y * 4;
                    let frame = self.frame.as_mut().expect("frame");
                    let plane = &mut frame.y;
                    let idx = plane.idx(bx, by);
                    itxfm_add_dispatch(tx_abs, TxfmType::DCT_DCT, &mut plane.data[idx..], plane.stride,
                                       &mut td.block[16 * n..], eob);
                }
                x += step1d;
                n += step;
            }
            y += step1d;
        }

        w4 >>= self.ss_h;
        end_x >>= self.ss_h;
        h4 >>= self.ss_v;
        end_y >>= self.ss_v;
        let uvstep1d = 1usize << b.uvtx;
        let uvstep = 1usize << (b.uvtx * 2);
        for p in 0..2 {
            n = 0;
            let mut yy = 0usize;
            while yy < end_y {
                let mut x = 0usize;
                while x < end_x {
                    let eob = usize::from(td.uveob[p][n]);
                    if eob != 0 {
                        let bx = (col * 8 >> self.ss_h) + x * 4;
                        let by = (row * 8 >> self.ss_v) + yy * 4;
                        let frame = self.frame.as_mut().expect("frame");
                        let plane = if p == 0 { &mut frame.u } else { &mut frame.v };
                        let idx = plane.idx(bx, by);
                        itxfm_add_dispatch(uvtx_abs, TxfmType::DCT_DCT, &mut plane.data[idx..], plane.stride,
                                           &mut td.uvblock[p][16 * n..], eob);
                    }
                    x += uvstep1d;
                    n += uvstep;
                }
                yy += uvstep1d;
            }
        }
    }
}

/// `mv_ref_blk_off[N_BS_SIZES][8][2]` (vp9mvs.c).
static MV_REF_BLK_OFF: [[[i8; 2]; 8]; 13] = [
    [[3, -1], [-1, 3], [4, -1], [-1, 4], [-1, -1], [0, -1], [-1, 0], [6, -1]],
    [[0, -1], [-1, 0], [4, -1], [-1, 2], [-1, -1], [0, -3], [-3, 0], [2, -1]],
    [[-1, 0], [0, -1], [-1, 4], [2, -1], [-1, -1], [-3, 0], [0, -3], [-1, 2]],
    [[1, -1], [-1, 1], [2, -1], [-1, 2], [-1, -1], [0, -3], [-3, 0], [-3, -3]],
    [[0, -1], [-1, 0], [2, -1], [-1, -1], [-1, 1], [0, -3], [-3, 0], [-3, -3]],
    [[-1, 0], [0, -1], [-1, 2], [-1, -1], [1, -1], [-3, 0], [0, -3], [-3, -3]],
    [[0, -1], [-1, 0], [1, -1], [-1, 1], [-1, -1], [0, -3], [-3, 0], [-3, -3]],
    [[0, -1], [-1, 0], [1, -1], [-1, -1], [0, -2], [-2, 0], [-2, -1], [-1, -2]],
    [[-1, 0], [0, -1], [-1, 1], [-1, -1], [-2, 0], [0, -2], [-1, -2], [-2, -1]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
    [[0, -1], [-1, 0], [-1, -1], [0, -2], [-2, 0], [-1, -2], [-2, -1], [-2, -2]],
];
