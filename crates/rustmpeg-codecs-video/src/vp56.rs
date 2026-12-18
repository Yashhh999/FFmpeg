//! Shared VP5/VP6 decoder core - port of `libavcodec/vp56.c`,
//! `libavcodec/vp56.h`, `libavcodec/vpx_rac.c` and the reference DSP the
//! decoder calls (`h264chroma.c` 8-bit, `hpeldsp.c` put-pixels,
//! `videodsp_template.c` emulated_edge_mc, `vp5dsp.c`, `vp6dsp.c`).
//!
//! Codec-specific pieces live in [`crate::vp5`] and [`crate::vp6`].

#![allow(clippy::all)]

use crate::vp3dsp;
use crate::vp56data::*;
use rustmpeg_codec_core::traits::AVERROR_EAGAIN;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `RSHIFT` from libavutil/common.h: rounding shift (half away from zero
/// for positive, half toward zero for negative).
fn rshift(a: i32, b: i32) -> i32 {
    if a > 0 {
        (a + (1 << (b - 1))) >> b
    } else {
        (a + (1 << (b - 1)) - 1) >> b
    }
}

// --------------------------------------------------------------- range coder

const NORM_SHIFT: [u8; 256] = [
    8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// `VPXRangeCoder`.
#[derive(Debug, Clone, Default)]
pub struct VpxRangeCoder {
    pub high: i32,
    pub bits: i32,
    pub buf: Vec<u8>,
    pub pos: usize,
    pub code_word: u32,
    pub end_reached: i32,
}

impl VpxRangeCoder {
    pub(crate) fn byte(&self, i: usize) -> u32 {
        u32::from(self.buf.get(i).copied().unwrap_or(0))
    }

    /// `ff_vpx_init_range_decoder`.
    pub(crate) fn init(&mut self, buf: &[u8]) -> Result<(), i32> {
        self.high = 255;
        self.bits = -16;
        self.buf = buf.to_vec();
        self.pos = 0;
        self.end_reached = 0;
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.code_word = (self.byte(0) << 16) | (self.byte(1) << 8) | self.byte(2);
        self.pos = 3;
        Ok(())
    }

    /// `vpx_rac_is_end`.
    pub(crate) fn is_end(&mut self) -> bool {
        if self.buf.len() <= self.pos && self.bits >= 0 {
            self.end_reached += 1;
        }
        self.end_reached > 10
    }

    /// `vpx_rac_renorm`.
    pub(crate) fn renorm(&mut self) -> u32 {
        let shift = i32::from(NORM_SHIFT[(self.high as usize) & 0xFF]);
        let mut code_word = self.code_word;
        self.high <<= shift;
        code_word <<= shift;
        self.bits += shift;
        if self.bits >= 0 && self.pos < self.buf.len() {
            let b0 = self.byte(self.pos);
            let b1 = self.byte(self.pos + 1);
            code_word |= ((b0 << 8) | b1) << self.bits;
            self.pos += 2;
            self.bits -= 16;
        }
        self.code_word = code_word;
        code_word
    }

    /// `vpx_rac_get_prob`.
    pub(crate) fn get_prob(&mut self, prob: u8) -> i32 {
        let code_word = self.renorm();
        let low = (1 + ((self.high - 1) * i32::from(prob) >> 8)) as u32;
        let low_shift = low << 16;
        let bit = code_word >= low_shift;
        self.high = if bit { self.high - low as i32 } else { low as i32 };
        self.code_word = if bit { code_word - low_shift } else { code_word };
        i32::from(bit)
    }

    /// `vpx_rac_get_prob_branchy`.
    pub(crate) fn get_prob_branchy(&mut self, prob: i32) -> i32 {
        let code_word = self.renorm();
        let low = (1 + ((self.high - 1) * prob >> 8)) as u32;
        let low_shift = low << 16;
        if code_word >= low_shift {
            self.high -= low as i32;
            self.code_word = code_word - low_shift;
            1
        } else {
            self.high = low as i32;
            self.code_word = code_word;
            0
        }
    }

    /// `vpx_rac_get` (equiprobable).
    pub(crate) fn get(&mut self) -> i32 {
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
}

/// `vp56_rac_gets`.
pub(crate) fn rac_gets(c: &mut VpxRangeCoder, mut bits: i32) -> i32 {
    let mut value = 0;
    while bits > 0 {
        value = (value << 1) | c.get();
        bits -= 1;
    }
    value
}

/// `vp56_rac_gets_nn`: P(7) normalization.
pub(crate) fn rac_gets_nn(c: &mut VpxRangeCoder) -> u8 {
    let v = rac_gets(c, 7) << 1;
    (v + i32::from(v == 0)) as u8
}

/// `vp56_rac_get_tree`.
pub(crate) fn rac_get_tree(c: &mut VpxRangeCoder, tree: &[Vp56Tree], probs: &[u8]) -> i32 {
    let mut t = 0usize;
    while tree[t].val > 0 {
        if c.get_prob_branchy(i32::from(probs[tree[t].prob_idx as usize])) != 0 {
            t += tree[t].val as usize;
        } else {
            t += 1;
        }
    }
    -i32::from(tree[t].val)
}

// ------------------------------------------------------------------ data types

pub const SIZE_CHANGE: i32 = 1;

pub const MB_INTER_NOVEC_PF: i32 = 0;
pub const MB_INTRA: i32 = 1;
pub const MB_INTER_DELTA_PF: i32 = 2;
pub const MB_INTER_V1_PF: i32 = 3;
pub const MB_INTER_V2_PF: i32 = 4;
pub const MB_INTER_NOVEC_GF: i32 = 5;
pub const MB_INTER_DELTA_GF: i32 = 6;
pub const MB_INTER_4V: i32 = 7;
pub const MB_INTER_V1_GF: i32 = 8;
pub const MB_INTER_V2_GF: i32 = 9;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RefDc {
    pub not_null_dc: u8,
    pub ref_frame: i32,
    pub dc_coeff: i16,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Macroblock {
    pub mb_type: u8,
    pub mv: Mv,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub coeff_reorder: [u8; 64],
    pub coeff_index_to_pos: [u8; 64],
    pub coeff_index_to_idct_selector: [u8; 64],
    pub vector_sig: [u8; 2],
    pub vector_dct: [u8; 2],
    pub vector_pdi: [[u8; 2]; 2],
    pub vector_pdv: [[u8; 7]; 2],
    pub vector_fdv: [[u8; 8]; 2],
    pub coeff_dccv: [[u8; 11]; 2],
    pub coeff_ract: [[[[u8; 11]; 6]; 3]; 2],
    pub coeff_acct: [[[[[u8; 5]; 6]; 3]; 3]; 2],
    pub coeff_dcct: [[[u8; 5]; 36]; 2],
    pub coeff_runv: [[u8; 14]; 2],
    pub mb_type: [[[u8; 10]; 10]; 3],
    pub mb_types_stats: [[[u8; 2]; 10]; 3],
}

impl Default for Model {
    fn default() -> Self {
        Self {
            coeff_reorder: [0; 64],
            coeff_index_to_pos: [0; 64],
            coeff_index_to_idct_selector: [0; 64],
            vector_sig: [0; 2],
            vector_dct: [0; 2],
            vector_pdi: [[0; 2]; 2],
            vector_pdv: [[0; 7]; 2],
            vector_fdv: [[0; 8]; 2],
            coeff_dccv: [[0; 11]; 2],
            coeff_ract: [[[[0; 11]; 6]; 3]; 2],
            coeff_acct: [[[[[0; 5]; 6]; 3]; 3]; 2],
            coeff_dcct: [[[0; 5]; 36]; 2],
            coeff_runv: [[0; 14]; 2],
            mb_type: [[[0; 10]; 10]; 3],
            mb_types_stats: [[[0; 2]; 10]; 3],
        }
    }
}

/// One decoded/reference picture (4:2:0, optional alpha plane).
#[derive(Debug, Clone)]
pub struct Pic {
    pub planes: [Vec<u8>; 4],
    pub linesize: [usize; 4],
    pub width: i32,
    pub height: i32,
}

impl Pic {
    fn new(width: i32, height: i32, alpha: bool) -> Self {
        let w = width.max(0) as usize;
        let h = height.max(0) as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut planes = [
            vec![0u8; w * h],
            vec![0u8; cw * ch],
            vec![0u8; cw * ch],
            Vec::new(),
        ];
        if alpha {
            planes[3] = vec![0u8; w * h];
        }
        Self {
            planes,
            linesize: [w, cw, cw, w],
            width,
            height,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Vp5,
    Vp6,
    Vp6f,
}

/// Tiny MSB-first bit reader over a byte slice (VP6 Huffman mode).
#[derive(Debug, Clone, Default)]
pub struct BitRd {
    data: Vec<u8>,
    pos: usize,
}

impl BitRd {
    pub(crate) fn init(&mut self, data: &[u8]) {
        self.data = data.to_vec();
        self.pos = 0;
    }

    pub(crate) fn bits_left(&self) -> i64 {
        self.data.len() as i64 * 8 - self.pos as i64
    }

    pub(crate) fn get_bit(&mut self) -> u32 {
        let byte = self.pos >> 3;
        let bit = 7 - (self.pos & 7);
        self.pos += 1;
        u32::from((self.data.get(byte).copied().unwrap_or(0) >> bit) & 1)
    }

    pub(crate) fn get_bits(&mut self, n: i32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n.max(0) {
            v = (v << 1) | self.get_bit();
        }
        v
    }

    pub(crate) fn get_bits1(&mut self) -> u32 {
        self.get_bit()
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    /// Peek `n` bits without consuming (zero past the end).
    pub(crate) fn show_bits(&self, n: i32) -> u32 {
        let mut p = self.pos;
        let mut v = 0u32;
        for _ in 0..n.max(0) {
            let byte = p >> 3;
            let bit = 7 - (p & 7);
            v = (v << 1) | u32::from((self.data.get(byte).copied().unwrap_or(0) >> bit) & 1);
            p += 1;
        }
        v
    }

    pub(crate) fn skip_bits(&mut self, n: i32) {
        self.pos = (self.pos as i64 + i64::from(n)).max(0) as usize;
    }
}

// ------------------------------------------------------------------- decoder

pub struct Vp56Decoder {
    pub kind: Kind,
    pub frames: [Option<Pic>; 4],
    pub cur_key: bool,
    pub width: i32,
    pub height: i32,
    pub coded_width: i32,
    pub coded_height: i32,
    pub plane_width: [i32; 4],
    pub plane_height: [i32; 4],
    pub mb_width: i32,
    pub mb_height: i32,
    pub stride: [isize; 4],
    pub flip: i32,
    pub frbi: usize,
    pub srbi: usize,
    pub block_offset: [isize; 6],
    pub edge_emu_buffer: Vec<u8>,
    pub edge_emu_base: isize,
    pub c: VpxRangeCoder,
    pub cc: VpxRangeCoder,
    pub use_cc: bool,
    pub sub_version: i32,
    pub golden_frame: i32,
    pub quantizer: i32,
    pub dequant_dc: i32,
    pub dequant_ac: i32,
    pub above_blocks: Vec<RefDc>,
    pub left_block: [RefDc; 4],
    pub above_block_idx: [usize; 6],
    pub prev_dc: [[i16; 3]; 3],
    pub mb_type: i32,
    pub macroblocks: Vec<Macroblock>,
    pub block_coeff: [[i16; 64]; 6],
    pub idct_selector: [i32; 6],
    pub idct_scantable: [u8; 64],
    pub def_coeff_reorder: [u8; 64],
    pub mv: [Mv; 6],
    pub vector_candidate: [Mv; 2],
    pub vector_candidate_pos: i32,
    pub filter_header: i32,
    pub deblock_filtering: i32,
    pub filter_selection: i32,
    pub filter_mode: i32,
    pub max_vector_length: i32,
    pub sample_variance_threshold: i32,
    pub bounding_values_array: [i32; 256],
    pub coeff_ctx: [[u8; 64]; 4],
    pub coeff_ctx_last: [u8; 4],
    pub interlaced: i32,
    pub il_prob: i32,
    pub il_block: i32,
    pub model: Model,
    pub use_huffman: bool,
    pub gb: BitRd,
    pub nb_null: [[u32; 2]; 2],
    pub dccv_vlc: [Option<rustmpeg_bitstream::vlc::VlcTable>; 2],
    pub runv_vlc: [Option<rustmpeg_bitstream::vlc::VlcTable>; 2],
    pub ract_vlc: [[[Option<rustmpeg_bitstream::vlc::VlcTable>; 4]; 3]; 2],
    pub have_undamaged_frame: bool,
    pub discard_frame: bool,
    pub alpha: bool,
    pub extradata: Vec<u8>,
    pub queue: VecDeque<AVFrame>,
    pub flushed: bool,
    pub opened: bool,
}

impl Vp56Decoder {
    pub fn new(kind: Kind) -> Self {
        // `ff_vp56_init_context(avctx, s, flip, has_alpha)`: VP5 passes 1,
        // VP6 passes `codec_id == AV_CODEC_ID_VP6` (so only plain VP6 gets
        // the flipped layout; VP6F/VP6A do not).
        let flip = matches!(kind, Kind::Vp5 | Kind::Vp6);
        let alpha = false;
        Self {
            kind,
            frames: [None, None, None, None],
            cur_key: false,
            width: 0,
            height: 0,
            coded_width: 0,
            coded_height: 0,
            plane_width: [0; 4],
            plane_height: [0; 4],
            mb_width: 0,
            mb_height: 0,
            stride: [0; 4],
            flip: if flip { -1 } else { 1 },
            frbi: if flip { 2 } else { 0 },
            srbi: if flip { 0 } else { 2 },
            block_offset: [0; 6],
            edge_emu_buffer: Vec::new(),
            edge_emu_base: 0,
            c: VpxRangeCoder::default(),
            cc: VpxRangeCoder::default(),
            use_cc: false,
            sub_version: 0,
            golden_frame: 0,
            quantizer: -1,
            dequant_dc: 0,
            dequant_ac: 0,
            above_blocks: Vec::new(),
            left_block: [RefDc::default(); 4],
            above_block_idx: [0; 6],
            prev_dc: [[0; 3]; 3],
            mb_type: 0,
            macroblocks: Vec::new(),
            block_coeff: [[0; 64]; 6],
            idct_selector: [0; 6],
            idct_scantable: [0; 64],
            def_coeff_reorder: [0; 64],
            mv: [Mv::default(); 6],
            vector_candidate: [Mv::default(); 2],
            vector_candidate_pos: 0,
            filter_header: 0,
            deblock_filtering: if matches!(kind, Kind::Vp5) { 1 } else { 0 },
            filter_selection: 0,
            filter_mode: 0,
            max_vector_length: 0,
            sample_variance_threshold: 0,
            bounding_values_array: [0; 256],
            coeff_ctx: [[0; 64]; 4],
            coeff_ctx_last: [0; 4],
            interlaced: 0,
            il_prob: 0,
            il_block: 0,
            model: Model::default(),
            use_huffman: false,
            gb: BitRd::default(),
            nb_null: [[0; 2]; 2],
            dccv_vlc: [None, None],
            runv_vlc: [None, None],
            ract_vlc: [[[None, None, None, None], [None, None, None, None], [None, None, None, None]], [[None, None, None, None], [None, None, None, None], [None, None, None, None]]],
            have_undamaged_frame: false,
            discard_frame: false,
            alpha,
            extradata: Vec::new(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    // ------------------------------------------------------------ utilities

    pub fn init_dequant(&mut self, quantizer: i32) {
        let q = quantizer.clamp(0, 63) as usize;
        if self.quantizer != quantizer {
            vp3dsp::set_bounding_values(&mut self.bounding_values_array, i32::from(FILTER_THRESHOLD[q]));
        }
        self.quantizer = quantizer;
        self.dequant_dc = i32::from(DC_DEQUANT[q]) << 2;
        self.dequant_ac = i32::from(AC_DEQUANT[q]) << 2;
    }

    pub(crate) fn set_dimensions(&mut self, w: i32, h: i32) -> Result<(), i32> {
        if w <= 0 || h <= 0 || w > 16384 || h > 16384 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.coded_width = w;
        self.coded_height = h;
        self.width = w;
        self.height = h;
        Ok(())
    }

    fn alloc_picture(&self) -> Pic {
        Pic::new(self.coded_width, self.coded_height, self.alpha)
    }

    // --------------------------------------------------------- MB decoding

    fn get_vectors_predictors(&mut self, row: i32, col: i32, ref_frame: i32) -> i32 {
        let mut nb_pred = 0i32;
        let mut vect = [Mv::default(); 2];
        for pos in 0..12usize {
            let mvp = Mv {
                x: (col + i32::from(CANDIDATE_PREDICTOR_POS[pos][0])) as i16,
                y: (row + i32::from(CANDIDATE_PREDICTOR_POS[pos][1])) as i16,
            };
            if mvp.x < 0
                || mvp.x >= self.mb_width as i16
                || mvp.y < 0
                || mvp.y >= self.mb_height as i16
            {
                continue;
            }
            let offset = mvp.x as usize + self.mb_width as usize * mvp.y as usize;
            let mb = self.macroblocks[offset];
            if REFERENCE_FRAME[mb.mb_type as usize] != ref_frame {
                continue;
            }
            if (mb.mv.x == vect[0].x && mb.mv.y == vect[0].y)
                || (mb.mv.x == 0 && mb.mv.y == 0)
            {
                continue;
            }
            vect[nb_pred as usize] = mb.mv;
            nb_pred += 1;
            if nb_pred > 1 {
                nb_pred = -1;
                break;
            }
            self.vector_candidate_pos = pos as i32;
        }
        self.vector_candidate = vect;
        nb_pred + 1
    }

    fn parse_mb_type_models(&mut self) {
        for ctx in 0..3usize {
            if self.c.get_prob_branchy(174) != 0 {
                let idx = rac_gets(&mut self.c, 4) as usize;
                self.model.mb_types_stats[ctx] = PRE_DEF_MB_TYPE_STATS[idx & 15][ctx];
            }
            if self.c.get_prob_branchy(254) != 0 {
                for ty in 0..10usize {
                    for i in 0..2usize {
                        if self.c.get_prob_branchy(205) != 0 {
                            let sign = self.c.get();
                            let mut delta =
                                rac_get_tree(&mut self.c, &PMBTM_TREE, &MB_TYPE_MODEL_MODEL);
                            if delta == 0 {
                                delta = 4 * rac_gets(&mut self.c, 7);
                            }
                            let v = (delta ^ -sign) + sign;
                            self.model.mb_types_stats[ctx][ty][i] = self.model.mb_types_stats
                                [ctx][ty][i]
                                .wrapping_add(v as u8);
                        }
                    }
                }
            }
        }

        for ctx in 0..3usize {
            let mut p = [0i32; 10];
            for ty in 0..10usize {
                p[ty] = 100 * i32::from(self.model.mb_types_stats[ctx][ty][1]);
            }
            for ty in 0..10usize {
                let (s0, s1) = (
                    i32::from(self.model.mb_types_stats[ctx][ty][0]),
                    i32::from(self.model.mb_types_stats[ctx][ty][1]),
                );
                self.model.mb_type[ctx][ty][0] = (255 - (255 * s0) / (1 + s0 + s1)) as u8;
                p[ty] = 0;
                let p02 = p[0] + p[2];
                let p34 = p[3] + p[4];
                let p0234 = p02 + p34;
                let p17 = p[1] + p[7];
                let p56 = p[5] + p[6];
                let p89 = p[8] + p[9];
                let p5689 = p56 + p89;
                let p156789 = p17 + p5689;
                self.model.mb_type[ctx][ty][1] = (1 + 255 * p0234 / (1 + p0234 + p156789)) as u8;
                self.model.mb_type[ctx][ty][2] = (1 + 255 * p02 / (1 + p0234)) as u8;
                self.model.mb_type[ctx][ty][3] = (1 + 255 * p17 / (1 + p156789)) as u8;
                self.model.mb_type[ctx][ty][4] = (1 + 255 * p[0] / (1 + p02)) as u8;
                self.model.mb_type[ctx][ty][5] = (1 + 255 * p[3] / (1 + p34)) as u8;
                self.model.mb_type[ctx][ty][6] = (1 + 255 * p[1] / (1 + p17)) as u8;
                self.model.mb_type[ctx][ty][7] = (1 + 255 * p56 / (1 + p5689)) as u8;
                self.model.mb_type[ctx][ty][8] = (1 + 255 * p[5] / (1 + p56)) as u8;
                self.model.mb_type[ctx][ty][9] = (1 + 255 * p[8] / (1 + p89)) as u8;
                p[ty] = 100 * i32::from(self.model.mb_types_stats[ctx][ty][1]);
            }
        }
    }

    fn parse_mb_type(&mut self, prev_type: i32, ctx: i32) -> i32 {
        let model = self.model.mb_type[ctx as usize][prev_type as usize];
        if self.c.get_prob_branchy(i32::from(model[0])) != 0 {
            prev_type
        } else {
            rac_get_tree(&mut self.c, &PMBT_TREE, &model)
        }
    }

    fn decode_4mv(&mut self, row: i32, col: i32) {
        let mut mv = Mv::default();
        let mut ty = [0i32; 4];
        for b in 0..4 {
            ty[b] = rac_gets(&mut self.c, 2);
            if ty[b] != 0 {
                ty[b] += 1;
            }
        }
        for b in 0..4 {
            match ty[b] {
                MB_INTER_NOVEC_PF => self.mv[b] = Mv::default(),
                MB_INTER_DELTA_PF => {
                    let mut v = Mv::default();
                    self.parse_vector_adjustment(&mut v);
                    self.mv[b] = v;
                }
                MB_INTER_V1_PF => self.mv[b] = self.vector_candidate[0],
                MB_INTER_V2_PF => self.mv[b] = self.vector_candidate[1],
                _ => {}
            }
            mv.x = mv.x.wrapping_add(self.mv[b].x);
            mv.y = mv.y.wrapping_add(self.mv[b].y);
        }
        let off = row as usize * self.mb_width as usize + col as usize;
        if off < self.macroblocks.len() {
            self.macroblocks[off].mv = self.mv[3];
        }
        self.mv[4].x = rshift(i32::from(mv.x), 2) as i16;
        self.mv[4].y = rshift(i32::from(mv.y), 2) as i16;
        self.mv[5] = self.mv[4];
    }

    fn decode_mv(&mut self, row: i32, col: i32) -> i32 {
        let mut vect = Mv::default();
        let ctx = self.get_vectors_predictors(row, col, FRAME_PREVIOUS);
        self.mb_type = self.parse_mb_type(self.mb_type, ctx);
        let off = row as usize * self.mb_width as usize + col as usize;
        if off < self.macroblocks.len() {
            self.macroblocks[off].mb_type = self.mb_type as u8;
        }
        let mv: Mv = match self.mb_type {
            MB_INTER_V1_PF => self.vector_candidate[0],
            MB_INTER_V2_PF => self.vector_candidate[1],
            MB_INTER_V1_GF => {
                self.get_vectors_predictors(row, col, FRAME_GOLDEN);
                self.vector_candidate[0]
            }
            MB_INTER_V2_GF => {
                self.get_vectors_predictors(row, col, FRAME_GOLDEN);
                self.vector_candidate[1]
            }
            MB_INTER_DELTA_PF => {
                self.parse_vector_adjustment(&mut vect);
                vect
            }
            MB_INTER_DELTA_GF => {
                self.get_vectors_predictors(row, col, FRAME_GOLDEN);
                self.parse_vector_adjustment(&mut vect);
                vect
            }
            MB_INTER_4V => {
                self.decode_4mv(row, col);
                return self.mb_type;
            }
            _ => vect,
        };
        if off < self.macroblocks.len() {
            self.macroblocks[off].mv = mv;
        }
        for b in 0..6 {
            self.mv[b] = mv;
        }
        self.mb_type
    }

    fn conceal_mv(&mut self, row: i32, col: i32) -> i32 {
        self.mb_type = MB_INTER_NOVEC_PF;
        let off = row as usize * self.mb_width as usize + col as usize;
        if off < self.macroblocks.len() {
            self.macroblocks[off].mb_type = self.mb_type as u8;
            self.macroblocks[off].mv = Mv::default();
        }
        for b in 0..6 {
            self.mv[b] = Mv::default();
        }
        self.mb_type
    }

    fn add_predictors_dc(&mut self, ref_frame: i32) {
        let idx = self.idct_scantable[0] as usize;
        let rf = ref_frame as usize;
        for b in 0..6 {
            let abi = self.above_block_idx[b];
            let ab = self.above_blocks[abi];
            let lb = self.left_block[B6TO4[b] as usize];
            let mut count = 0i32;
            let mut dc = 0i32;
            if ref_frame == lb.ref_frame {
                dc += i32::from(lb.dc_coeff);
                count += 1;
            }
            if ref_frame == ab.ref_frame {
                dc += i32::from(ab.dc_coeff);
                count += 1;
            }
            if self.kind == Kind::Vp5 {
                for i in 0..2 {
                    if count < 2 {
                        let j = abi as isize + (-1 + 2 * i);
                        if j >= 0 {
                            if let Some(abx) = self.above_blocks.get(j as usize) {
                                if ref_frame == abx.ref_frame {
                                    dc += i32::from(abx.dc_coeff);
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
            if count == 0 {
                dc = i32::from(self.prev_dc[B2P[b] as usize][rf]);
            } else if count == 2 {
                dc /= 2;
            }
            self.block_coeff[b][idx] = self.block_coeff[b][idx].wrapping_add(dc as i16);
            self.prev_dc[B2P[b] as usize][rf] = self.block_coeff[b][idx];
            self.above_blocks[abi].dc_coeff = self.block_coeff[b][idx];
            self.above_blocks[abi].ref_frame = ref_frame;
            self.left_block[B6TO4[b] as usize].dc_coeff = self.block_coeff[b][idx];
            self.left_block[B6TO4[b] as usize].ref_frame = ref_frame;
            self.block_coeff[b][idx] = self.block_coeff[b][idx].wrapping_mul(self.dequant_dc as i16);
        }
    }

    // ------------------------------------------------------------- rendering

    fn render_mb(&mut self, row: i32, col: i32, is_alpha: bool, mb_type: i32) {
        let ref_frame = REFERENCE_FRAME[mb_type as usize];
        self.add_predictors_dc(ref_frame);

        let b_max = if is_alpha { 4 } else { 6 };
        let ab = if is_alpha { 6 } else { 0 };

        if mb_type != MB_INTRA && self.frames[ref_frame as usize].is_none() {
            return;
        }

        let interlaced = self.interlaced != 0 && self.il_block != 0;
        // `ref_stride` is the stride *before* the interlaced doubling below
        // (upstream memcpy's it at the top of vp56_render_mb).
        let ref_strides = self.stride;
        if interlaced {
            self.block_offset[2] -= self.stride[0] * 7;
            self.block_offset[3] -= self.stride[0] * 7;
            self.stride[0] *= 2;
        }

        let is_vp6 = self.kind != Kind::Vp5;
        let filter_mode = self.filter_mode;
        let filter_selection = self.filter_selection;
        let max_vector_length = self.max_vector_length;
        let sample_variance_threshold = self.sample_variance_threshold;
        let bounding_values = self.bounding_values_array;
        let quantizer = self.quantizer.clamp(0, 63) as usize;

        for b in 0..b_max {
            let plane = B2P[b + ab] as usize;
            let off = self.block_offset[b];
            let stride = self.stride[plane];
            let sel = self.idct_selector[b];
            match mb_type {
                MB_INTRA => {
                    let cur = self.frames[0].as_mut().unwrap();
                    let dst = &mut cur.planes[plane];
                    let block = &mut self.block_coeff[b];
                    idct_put_dispatch(dst, off, stride, block, sel);
                }
                MB_INTER_NOVEC_PF | MB_INTER_NOVEC_GF => {
                    let (head, tail) = self.frames.split_at_mut(1);
                    let cur = head[0].as_mut().unwrap();
                    let dst = &mut cur.planes[plane];
                    let src = &tail[(ref_frame - 1) as usize].as_ref().unwrap().planes[plane];
                    put_pixels(dst, off, src, off, stride, 8, 8);
                    let block = &mut self.block_coeff[b];
                    idct_add_dispatch(dst, off, stride, block, sel);
                }
                _ => {
                    let x_off = if b == 1 || b == 3 { 8 } else { 0 };
                    let y_off = if b == 2 || b == 3 {
                        if interlaced { 1 } else { 8 }
                    } else {
                        0
                    };
                    let mv = self.mv[b];
                    let coord_div = self.coord_div(b);
                    let emu_base = self.edge_emu_base;
                    let deblock = self.deblock_filtering != 0;
                    let (head, tail) = self.frames.split_at_mut(1);
                    let cur = head[0].as_mut().unwrap();
                    let dst = &mut cur.planes[plane];
                    let src = &mut tail[(ref_frame - 1) as usize].as_mut().unwrap().planes[plane];
                    let emu = &mut self.edge_emu_buffer;
                    mc_block(McArgs {
                        dst,
                        doff: off,
                        dst_stride: stride,
                        src,
                        src_stride: stride,
                        ref_stride: ref_strides[plane],
                        b,
                        mv,
                        coord_div,
                        x: 16 * col + x_off,
                        y: 16 * row + y_off,
                        plane_width: self.plane_width[plane],
                        plane_height: self.plane_height[plane],
                        interlaced,
                        deblock,
                        is_vp6,
                        filter_mode,
                        filter_selection,
                        max_vector_length,
                        sample_variance_threshold,
                        emu,
                        emu_base,
                        bounding_values: &bounding_values,
                        quantizer,
                        flip: self.flip,
                    });
                    let block = &mut self.block_coeff[b];
                    idct_add_dispatch(dst, off, stride, block, sel);
                }
            }
        }

        if is_alpha {
            self.block_coeff[4][0] = 0;
            self.block_coeff[5][0] = 0;
        }

        if interlaced {
            self.stride[0] /= 2;
            self.block_offset[2] += self.stride[0] * 7;
            self.block_offset[3] += self.stride[0] * 7;
        }
    }

    fn coord_div(&self, b: usize) -> i32 {
        if self.kind == Kind::Vp5 {
            i32::from(crate::vp5data::COORD_DIV[b])
        } else {
            i32::from(crate::vp6data::COORD_DIV[b])
        }
    }

    fn decode_mb(&mut self, row: i32, col: i32, is_alpha: bool) -> Result<(), i32> {
        if self.interlaced != 0 {
            let mut prob = self.il_prob;
            if col > 0 {
                if self.il_block != 0 {
                    prob -= prob >> 1;
                } else {
                    prob += (256 - prob) >> 1;
                }
            }
            self.il_block = self.c.get_prob(prob as u8);
        }
        let mb_type = if self.cur_key {
            MB_INTRA
        } else {
            self.decode_mv(row, col)
        };
        self.parse_coeff()?;
        self.render_mb(row, col, is_alpha, mb_type);
        Ok(())
    }

    fn conceal_mb(&mut self, row: i32, col: i32, is_alpha: bool) {
        let mb_type = if self.cur_key {
            MB_INTRA
        } else {
            self.conceal_mv(row, col)
        };
        self.render_mb(row, col, is_alpha, mb_type);
    }

    fn size_changed(&mut self) -> Result<(), i32> {
        let stride = self.frames[0].as_ref().map_or(0, |p| p.linesize[0]) as isize;
        self.plane_width = [
            self.coded_width,
            self.coded_width / 2,
            self.coded_width / 2,
            self.coded_width,
        ];
        self.plane_height = [
            self.coded_height,
            self.coded_height / 2,
            self.coded_height / 2,
            self.coded_height,
        ];

        self.have_undamaged_frame = false;

        for i in 0..4 {
            self.stride[i] = self.flip as isize
                * self.frames[0].as_ref().map_or(0, |p| p.linesize[i]) as isize;
        }

        self.mb_width = (self.coded_width + 15) / 16;
        self.mb_height = (self.coded_height + 15) / 16;

        if self.mb_width > 1000 || self.mb_height > 1000 {
            self.coded_width = 0;
            self.coded_height = 0;
            return Err(AVERROR_INVALIDDATA);
        }

        self.above_blocks = vec![RefDc::default(); 4 * self.mb_width as usize + 6];
        self.macroblocks =
            vec![Macroblock::default(); self.mb_width as usize * self.mb_height as usize];
        self.edge_emu_buffer = vec![0u8; (16 * stride.max(0) as usize * 2).max(1)];
        self.edge_emu_base = if self.flip < 0 { 15 * stride * 2 } else { 0 };
        Ok(())
    }

    // ------------------------------------------------------------ frame loop

    fn decode_frame(&mut self, data: &[u8]) -> Result<(), i32> {
        let res = self.parse_header(data)?;
        if res == SIZE_CHANGE {
            for f in self.frames.iter_mut() {
                *f = None;
            }
            self.cur_key = true;
        }
        self.frames[0] = Some(self.alloc_picture());
        if res == SIZE_CHANGE {
            self.size_changed()?;
        }
        self.discard_frame = false;
        self.decode_mbs()?;
        if self.discard_frame {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn decode_mbs(&mut self) -> Result<(), i32> {
        if self.cur_key {
            self.default_models_init();
            for mb in self.macroblocks.iter_mut() {
                mb.mb_type = MB_INTRA as u8;
            }
        } else {
            self.parse_mb_type_models();
            self.parse_vector_models();
            self.mb_type = MB_INTER_NOVEC_PF;
        }

        if self.parse_coeff_models().is_err() {
            self.finish_frame();
            return Ok(());
        }

        if self.interlaced != 0 {
            self.il_prob = rac_gets(&mut self.c, 8);
        }

        self.prev_dc = [[0; 3]; 3];
        self.prev_dc[1][FRAME_CURRENT as usize] = 128;
        self.prev_dc[2][FRAME_CURRENT as usize] = 128;

        for block in 0..4 * self.mb_width as usize + 6 {
            self.above_blocks[block].ref_frame = FRAME_NONE;
            self.above_blocks[block].dc_coeff = 0;
            self.above_blocks[block].not_null_dc = 0;
        }
        let mw = self.mb_width as usize;
        self.above_blocks[2 * mw + 2].ref_frame = FRAME_CURRENT;
        self.above_blocks[3 * mw + 4].ref_frame = FRAME_CURRENT;

        let mut damaged = false;
        for mb_row in 0..self.mb_height {
            let mb_row_flip = if self.flip < 0 {
                self.mb_height - mb_row - 1
            } else {
                mb_row
            };
            for block in 0..4 {
                self.left_block[block].ref_frame = FRAME_NONE;
                self.left_block[block].dc_coeff = 0;
                self.left_block[block].not_null_dc = 0;
            }
            self.coeff_ctx = [[0; 64]; 4];
            self.coeff_ctx_last = [24; 4];

            self.above_block_idx[0] = 1;
            self.above_block_idx[1] = 2;
            self.above_block_idx[2] = 1;
            self.above_block_idx[3] = 2;
            self.above_block_idx[4] = 2 * mw + 3;
            self.above_block_idx[5] = 3 * mw + 5;

            let mb_offset = if self.flip < 0 { 7 } else { 0 };
            let stride_y = self.frames[0].as_ref().map_or(0, |p| p.linesize[0]) as isize;
            let stride_uv = self.frames[0].as_ref().map_or(0, |p| p.linesize[1]) as isize;
            self.block_offset[self.frbi] = (mb_row_flip as isize * 16 + mb_offset) * stride_y;
            self.block_offset[self.srbi] = self.block_offset[self.frbi] + 8 * stride_y;
            self.block_offset[1] = self.block_offset[0] + 8;
            self.block_offset[3] = self.block_offset[2] + 8;
            self.block_offset[4] = (mb_row_flip as isize * 8 + mb_offset) * stride_uv;
            self.block_offset[5] = self.block_offset[4];

            for mb_col in 0..self.mb_width {
                if !damaged {
                    if self.decode_mb(mb_row, mb_col, false).is_err() {
                        damaged = true;
                        if !self.have_undamaged_frame {
                            self.discard_frame = true;
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
                if damaged {
                    self.conceal_mb(mb_row, mb_col, false);
                }
                for y in 0..4 {
                    self.above_block_idx[y] += 2;
                    self.block_offset[y] += 16;
                }
                for uv in 4..6 {
                    self.above_block_idx[uv] += 1;
                    self.block_offset[uv] += 8;
                }
            }
        }
        if !damaged {
            self.have_undamaged_frame = true;
        }
        self.finish_frame();
        Ok(())
    }

    fn finish_frame(&mut self) {
        if self.cur_key || self.golden_frame != 0 {
            if let Some(p) = self.frames[0].as_ref() {
                self.frames[2] = Some(p.clone());
            }
        }
        self.frames[1] = self.frames[0].take();
    }

    fn output_frame(&self) -> AVFrame {
        let pic = self.frames[1].as_ref().or(self.frames[0].as_ref()).unwrap();
        let mut f = AVFrame::new();
        f.width = self.width;
        f.height = self.height;
        f.format = if self.alpha {
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUVA420P
        } else {
            rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P
        };
        for p in 0..4 {
            if pic.planes[p].is_empty() {
                continue;
            }
            f.buf[p] = Some(AVBuffer::from_bytes(&pic.planes[p]));
            f.linesize[p] = pic.linesize[p] as i32;
        }
        f
    }

    // ------------------------------------------------------- dispatch hooks

    fn parse_header(&mut self, data: &[u8]) -> Result<i32, i32> {
        match self.kind {
            Kind::Vp5 => crate::vp5::parse_header(self, data),
            _ => crate::vp6::parse_header(self, data),
        }
    }

    fn parse_vector_adjustment(&mut self, vect: &mut Mv) {
        match self.kind {
            Kind::Vp5 => crate::vp5::parse_vector_adjustment(self, vect),
            _ => crate::vp6::parse_vector_adjustment(self, vect),
        }
    }

    fn parse_coeff(&mut self) -> Result<(), i32> {
        match self.kind {
            Kind::Vp5 => crate::vp5::parse_coeff(self),
            _ => {
                if self.use_huffman {
                    crate::vp6::parse_coeff_huffman(self)
                } else {
                    crate::vp6::parse_coeff(self)
                }
            }
        }
    }

    fn default_models_init(&mut self) {
        match self.kind {
            Kind::Vp5 => crate::vp5::default_models_init(self),
            _ => crate::vp6::default_models_init(self),
        }
    }

    fn parse_vector_models(&mut self) {
        match self.kind {
            Kind::Vp5 => crate::vp5::parse_vector_models(self),
            _ => crate::vp6::parse_vector_models(self),
        }
    }

    fn parse_coeff_models(&mut self) -> Result<(), i32> {
        match self.kind {
            Kind::Vp5 => crate::vp5::parse_coeff_models(self),
            _ => crate::vp6::parse_coeff_models(self),
        }
    }

    // ------------------------------------------------------ Decoder plumbing

    pub fn open(
        &mut self,
        par: &rustmpeg_codec_core::codec_par::AVCodecParameters,
    ) -> Result<(), i32> {
        self.extradata = par.extradata.clone();
        if self.coded_width == 0 && par.width > 0 {
            self.coded_width = par.width;
            self.coded_height = par.height;
            self.width = par.width;
            self.height = par.height;
        }
        for i in 0..64 {
            let x = crate::jpeg_tables::ZIGZAG[i] as usize;
            self.idct_scantable[i] = (((x >> 3) | ((x & 7) << 3)) & 0xFF) as u8;
        }
        self.opened = true;
        Ok(())
    }

    pub fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                self.decode_frame(pkt.data())?;
                let f = self.output_frame();
                self.queue.push_back(f);
                Ok(())
            }
        }
    }

    pub fn receive_frame(&mut self) -> Result<AVFrame, i32> {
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

    pub fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }
}

// --------------------------------------------------------------------- DSP

#[inline]
fn ld(buf: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    buf.get(i as usize).copied().unwrap_or(0)
}

#[inline]
fn st(buf: &mut [u8], i: isize, v: u8) {
    if i >= 0 {
        if let Some(p) = buf.get_mut(i as usize) {
            *p = v;
        }
    }
}

fn idct_put_dispatch(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64], sel: i32) {
    if sel > 10 || sel == 1 {
        vp3dsp::idct_put(dst, base, stride, block);
    } else {
        vp3dsp::idct10_put(dst, base, stride, block);
    }
}

fn idct_add_dispatch(dst: &mut [u8], base: isize, stride: isize, block: &mut [i16; 64], sel: i32) {
    if sel > 10 {
        vp3dsp::idct_add(dst, base, stride, block);
    } else if sel > 1 {
        vp3dsp::idct10_add(dst, base, stride, block);
    } else {
        vp3dsp::idct_dc_add(dst, base, stride, block);
    }
}

/// `put_pixels8` / `put_pixels16` C primitives.
fn put_pixels(
    dst: &mut [u8],
    doff: isize,
    src: &[u8],
    soff: isize,
    stride: isize,
    w: isize,
    h: isize,
) {
    for y in 0..h {
        for x in 0..w {
            st(dst, doff + y * stride + x, ld(src, soff + y * stride + x));
        }
    }
}

/// `put_h264_chroma_mc8_8_c` (`h264chroma_template.c`).
#[allow(clippy::too_many_arguments)]
fn put_h264_chroma_mc8(
    dst: &mut [u8],
    doff: isize,
    src: &[u8],
    soff: isize,
    stride: isize,
    h: isize,
    x: i32,
    y: i32,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    for i in 0..h {
        for j in 0..8isize {
            let v = a * i32::from(ld(src, soff + i * stride + j))
                + b * i32::from(ld(src, soff + i * stride + j + 1))
                + c * i32::from(ld(src, soff + (i + 1) * stride + j))
                + d * i32::from(ld(src, soff + (i + 1) * stride + j + 1));
            st(dst, doff + i * stride + j, ((v + 32) >> 6) as u8);
        }
    }
}

/// `emulated_edge_mc` from `videodsp_template.c`.
#[allow(clippy::too_many_arguments)]
fn emulated_edge_mc(
    buf: &mut [u8],
    mut buf_base: isize,
    buf_linesize: isize,
    src: &[u8],
    mut src_base: isize,
    src_linesize: isize,
    block_w: i32,
    block_h: i32,
    mut src_x: i32,
    mut src_y: i32,
    w: i32,
    h: i32,
) {
    if w == 0 || h == 0 {
        return;
    }
    if src_y >= h {
        src_base -= src_y as isize * src_linesize;
        src_base += (h - 1) as isize * src_linesize;
        src_y = h - 1;
    } else if src_y <= -block_h {
        src_base -= src_y as isize * src_linesize;
        src_base += (1 - block_h) as isize * src_linesize;
        src_y = 1 - block_h;
    }
    if src_x >= w {
        src_base -= (1 + src_x - w) as isize;
        src_x = w - 1;
    } else if src_x <= -block_w {
        src_base += (1 - block_w - src_x) as isize;
        src_x = 1 - block_w;
    }

    let start_y = (-src_y).max(0);
    let start_x = (-src_x).max(0);
    let end_y = block_h.min(h - src_y);
    let end_x = block_w.min(w - src_x);

    let width = end_x - start_x;
    src_base += start_y as isize * src_linesize + start_x as isize;
    buf_base += start_x as isize;

    let mut y = 0;
    while y < start_y {
        copy_row(buf, buf_base, src, src_base, width);
        buf_base += buf_linesize;
        y += 1;
    }
    while y < end_y {
        copy_row(buf, buf_base, src, src_base, width);
        src_base += src_linesize;
        buf_base += buf_linesize;
        y += 1;
    }
    src_base -= src_linesize;
    while y < block_h {
        copy_row(buf, buf_base, src, src_base, width);
        buf_base += buf_linesize;
        y += 1;
    }

    buf_base -= block_h as isize * buf_linesize + start_x as isize;
    for _ in 0..block_h {
        for x in 0..start_x {
            let v = ld(buf, buf_base + start_x as isize);
            st(buf, buf_base + x as isize, v);
        }
        for x in end_x..block_w {
            let v = ld(buf, buf_base + (end_x - 1) as isize);
            st(buf, buf_base + x as isize, v);
        }
        buf_base += buf_linesize;
    }
}

fn copy_row(dst: &mut [u8], doff: isize, src: &[u8], soff: isize, w: i32) {
    for i in 0..w as isize {
        st(dst, doff + i, ld(src, soff + i));
    }
}

/// `vp5_adjust` from vp5dsp.c.
fn vp5_adjust(v: i32, t: i32) -> i32 {
    let s1 = v >> 31;
    let mut v = v ^ s1;
    v -= s1;
    v *= i32::from(v < 2 * t);
    v -= t;
    let s2 = v >> 31;
    v ^= s2;
    v -= s2;
    v = t - v;
    v += s1;
    v ^= s1;
    v
}

fn vp5_edge_filter(yuv: &mut [u8], base: isize, stride: isize, t: i32, horiz: bool) {
    let (pix_inc, line_inc) = if horiz { (1isize, stride) } else { (stride, 1isize) };
    let pix2_inc = 2 * pix_inc;
    for i in 0..12isize {
        let o = base + i * line_inc;
        let v = (i32::from(ld(yuv, o - pix2_inc))
            + 3 * (i32::from(ld(yuv, o)) - i32::from(ld(yuv, o - pix_inc)))
            - i32::from(ld(yuv, o + pix_inc))
            + 4)
            >> 3;
        let v = vp5_adjust(v, t);
        st(
            yuv,
            o - pix_inc,
            (i32::from(ld(yuv, o - pix_inc)) + v).clamp(0, 255) as u8,
        );
        st(yuv, o, (i32::from(ld(yuv, o)) - v).clamp(0, 255) as u8);
    }
}

/// `vp6_block_variance`.
fn vp6_block_variance(src: &[u8], base: isize, stride: isize) -> i32 {
    let mut sum = 0i32;
    let mut square_sum = 0i32;
    let mut o = base;
    for _y in 0..4 {
        for x in 0..4 {
            let v = i32::from(ld(src, o + 2 * x));
            sum += v;
            square_sum += v * v;
        }
        o += 2 * stride;
    }
    (16 * square_sum - sum * sum) >> 8
}

fn vp6_filter_hv4(
    dst: &mut [u8],
    doff: isize,
    src: &[u8],
    soff: isize,
    stride: isize,
    delta: isize,
    weights: &[i16; 4],
) {
    for y in 0..8isize {
        for x in 0..8isize {
            let v = i32::from(ld(src, soff + y * stride + x - delta)) * i32::from(weights[0])
                + i32::from(ld(src, soff + y * stride + x)) * i32::from(weights[1])
                + i32::from(ld(src, soff + y * stride + x + delta)) * i32::from(weights[2])
                + i32::from(ld(src, soff + y * stride + x + 2 * delta)) * i32::from(weights[3])
                + 64;
            st(dst, doff + y * stride + x, (v >> 7).clamp(0, 255) as u8);
        }
    }
}

/// `vp6_filter_diag4_c`.
fn vp6_filter_diag4(
    dst: &mut [u8],
    doff: isize,
    src: &[u8],
    soff: isize,
    stride: isize,
    h_weights: &[i16; 4],
    v_weights: &[i16; 4],
) {
    let mut tmp = [0i32; 88];
    let mut s = soff - stride;
    for y in 0..11usize {
        for x in 0..8usize {
            let v = i32::from(ld(src, s + x as isize - 1)) * i32::from(h_weights[0])
                + i32::from(ld(src, s + x as isize)) * i32::from(h_weights[1])
                + i32::from(ld(src, s + x as isize + 1)) * i32::from(h_weights[2])
                + i32::from(ld(src, s + x as isize + 2)) * i32::from(h_weights[3])
                + 64;
            tmp[y * 8 + x] = (v >> 7).clamp(0, 255);
        }
        s += stride;
    }
    for y in 0..8usize {
        for x in 0..8usize {
            let t = y * 8 + x;
            let v = tmp[t] * i32::from(v_weights[0])
                + tmp[t + 8] * i32::from(v_weights[1])
                + tmp[t + 16] * i32::from(v_weights[2])
                + tmp[t + 24] * i32::from(v_weights[3])
                + 64;
            st(
                dst,
                doff + y as isize * stride + x as isize,
                (v >> 7).clamp(0, 255) as u8,
            );
        }
    }
}

struct McArgs<'a> {
    dst: &'a mut [u8],
    doff: isize,
    dst_stride: isize,
    src: &'a mut [u8],
    src_stride: isize,
    ref_stride: isize,
    b: usize,
    mv: Mv,
    coord_div: i32,
    x: i32,
    y: i32,
    plane_width: i32,
    plane_height: i32,
    interlaced: bool,
    deblock: bool,
    is_vp6: bool,
    filter_mode: i32,
    filter_selection: i32,
    max_vector_length: i32,
    sample_variance_threshold: i32,
    emu: &'a mut [u8],
    emu_base: isize,
    bounding_values: &'a [i32; 256],
    quantizer: usize,
    flip: i32,
}

fn mc_block(a: McArgs<'_>) {
    let McArgs {
        dst,
        doff,
        dst_stride,
        src,
        src_stride,
        ref_stride,
        b,
        mv,
        coord_div,
        mut x,
        mut y,
        plane_width,
        plane_height,
        interlaced,
        deblock,
        is_vp6,
        filter_mode,
        filter_selection,
        max_vector_length,
        sample_variance_threshold,
        emu,
        emu_base,
        bounding_values,
        quantizer,
        flip,
    } = a;

    let mask = coord_div - 1;
    let dx = i32::from(mv.x) / coord_div;
    let dy = i32::from(mv.y) / coord_div;

    if b >= 4 {
        x /= 2;
        y /= 2;
    }
    x += dx - 2;
    y += dy - 2;

    let mut use_emu = false;
    let src_offset;
    if interlaced {
        emulated_edge_mc(
            emu,
            emu_base,
            ref_stride,
            src,
            doff + (dy as isize - 4) * ref_stride + (dx as isize - 2),
            ref_stride,
            12,
            24,
            x,
            y - 2,
            plane_width,
            plane_height,
        );
        use_emu = true;
        src_offset = 2 + 4 * ref_stride;
    } else if x < 0 || x + 12 >= plane_width || y < 0 || y + 12 >= plane_height {
        emulated_edge_mc(
            emu,
            emu_base,
            src_stride,
            src,
            doff + (dy as isize - 2) * src_stride + (dx as isize - 2),
            src_stride,
            12,
            12,
            x,
            y,
            plane_width,
            plane_height,
        );
        use_emu = true;
        src_offset = 2 + 2 * src_stride;
    } else if deblock {
        // only need a 12x12 block, but there is no such dsp function, so a
        // 16x12 block is copied
        put_pixels(
            emu,
            emu_base,
            src,
            doff + (dy as isize - 2) * src_stride + (dx as isize - 2),
            src_stride,
            16,
            12,
        );
        use_emu = true;
        src_offset = 2 + 2 * src_stride;
    } else {
        src_offset = doff + dy as isize * src_stride + dx as isize;
    }
    let emu_off = if use_emu { emu_base } else { 0 };

    if deblock {
        let dxf = (dx & 7) as isize;
        let dyf = (dy & 7) as isize;
        if is_vp6 {
            if dxf != 0 {
                vp3dsp::h_loop_filter_12(
                    if use_emu { &mut emu[..] } else { &mut src[..] },
                    emu_off + 10 - dxf,
                    src_stride,
                    bounding_values,
                );
            }
            if dyf != 0 {
                vp3dsp::v_loop_filter_12(
                    if use_emu { &mut emu[..] } else { &mut src[..] },
                    emu_off + src_stride * (10 - dyf),
                    src_stride,
                    bounding_values,
                );
            }
        } else {
            let t = i32::from(FILTER_THRESHOLD[quantizer]);
            if dxf != 0 {
                vp5_edge_filter(
                    if use_emu { &mut emu[..] } else { &mut src[..] },
                    emu_off + 10 - dxf,
                    src_stride,
                    t,
                    true,
                );
            }
            if dyf != 0 {
                vp5_edge_filter(
                    if use_emu { &mut emu[..] } else { &mut src[..] },
                    emu_off + src_stride * (10 - dyf),
                    src_stride,
                    t,
                    false,
                );
            }
        }
    }

    let mut overlap_offset = 0isize;
    if i32::from(mv.x) & mask != 0 {
        overlap_offset += if mv.x > 0 { 1 } else { -1 };
    }
    if i32::from(mv.y) & mask != 0 {
        overlap_offset += if mv.y > 0 { src_stride } else { -src_stride };
    }

    let src_block: &[u8] = if use_emu { emu } else { src };
    let sbase = emu_off + src_offset;

    if is_vp6 {
        vp6_filter_mc(
            dst,
            doff,
            src_block,
            sbase,
            sbase + overlap_offset,
            dst_stride,
            mv,
            mask,
            filter_selection,
            b < 4,
            filter_mode,
            max_vector_length,
            sample_variance_threshold,
            flip,
        );
    } else if overlap_offset != 0 {
        vp3dsp::put_no_rnd_pixels_l2(
            dst,
            doff,
            src_block,
            sbase,
            src_block,
            sbase + overlap_offset,
            dst_stride,
            8,
        );
    } else {
        put_pixels(dst, doff, src_block, sbase, dst_stride, 8, 8);
    }
}

#[allow(clippy::too_many_arguments)]
fn vp6_filter_mc(
    dst: &mut [u8],
    doff: isize,
    src: &[u8],
    offset1: isize,
    offset2: isize,
    stride: isize,
    mv: Mv,
    mask: i32,
    select: i32,
    luma: bool,
    filter_mode: i32,
    max_vector_length: i32,
    sample_variance_threshold: i32,
    flip: i32,
) {
    let mut filter4 = 0;
    let mut x8 = i32::from(mv.x) & mask;
    let mut y8 = i32::from(mv.y) & mask;
    if luma {
        x8 *= 2;
        y8 *= 2;
        filter4 = filter_mode;
        if filter4 == 2 {
            if max_vector_length != 0
                && (i32::from(mv.x).abs() > max_vector_length
                    || i32::from(mv.y).abs() > max_vector_length)
            {
                filter4 = 0;
            } else if sample_variance_threshold != 0
                && vp6_block_variance(src, offset1, stride) < sample_variance_threshold
            {
                filter4 = 0;
            }
        }
    }

    let mut offset1 = offset1;
    if (y8 != 0 && (offset2 - offset1) * (flip as isize) < 0) || (y8 == 0 && offset1 > offset2) {
        offset1 = offset2;
    }

    let sel = (select as usize).min(16);
    if filter4 != 0 {
        if y8 == 0 {
            vp6_filter_hv4(
                dst,
                doff,
                src,
                offset1,
                stride,
                1,
                &crate::vp6data::BLOCK_COPY_FILTER[sel][x8 as usize],
            );
        } else if x8 == 0 {
            vp6_filter_hv4(
                dst,
                doff,
                src,
                offset1,
                stride,
                stride,
                &crate::vp6data::BLOCK_COPY_FILTER[sel][y8 as usize],
            );
        } else {
            vp6_filter_diag4(
                dst,
                doff,
                src,
                offset1 + ((i32::from(mv.x) ^ i32::from(mv.y)) >> 31) as isize,
                stride,
                &crate::vp6data::BLOCK_COPY_FILTER[sel][x8 as usize],
                &crate::vp6data::BLOCK_COPY_FILTER[sel][y8 as usize],
            );
        }
    } else if x8 == 0 || y8 == 0 {
        put_h264_chroma_mc8(dst, doff, src, offset1, stride, 8, x8, y8);
    } else {
        // vp6_filter_diag2: the same (possibly negative) stride is used for
        // the temporary, exactly like upstream (`tmp = edge_emu_buffer+16`).
        let abs = stride.unsigned_abs();
        let mut tmp = vec![0u8; 9 * abs + 32];
        let tmp_base = if stride < 0 { 8 * abs + 16 } else { 0 };
        let src_adj = offset1 + (((i32::from(mv.x) ^ i32::from(mv.y)) >> 31) as isize);
        put_h264_chroma_mc8(&mut tmp, tmp_base as isize, src, src_adj, stride, 9, x8, 0);
        put_h264_chroma_mc8(dst, doff, &tmp, tmp_base as isize, stride, 8, 0, y8);
    }
}













