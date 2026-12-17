//! HEVC / H.265 decoder.
//!
//! Clean-room 1:1 Rust port of FFmpeg release/9.1 `libavcodec/hevc/`:
//! `hevcdec.c`, `cabac.c`, `ps.c`, `refs.c`, `mvs.c`, `filter.c`,
//! `pred.c`/`pred_template.c`, `dsp.c`/`dsp_template.c`, `data.c`,
//! `parse.c`/`parse.h`, plus `h2645_parse.c` for NAL/RBSP handling.
//!
//! # Supported
//!
//! - Main / Main10 / Main12 profile depths: 8-, 9-, 10- and 12-bit 4:2:0,
//!   progressive, frame pictures, arbitrary picture sizes with
//!   conformance-window cropping, POC-ordered output. Pixel storage is
//!   `u16` throughout (C's `pixel` templating) and every stage -- prediction,
//!   residual/dequant/IDCT, SAO, deblocking, motion compensation, weighted
//!   prediction -- is parameterised by the SPS bit depth.
//! - I slices (keyframes): full CTU quadtree, all intra modes (planar, DC,
//!   all 33 angular), 4x4..32x32 transforms including 4x4 DST, deblocking,
//!   SAO, PCM rejected.
//! - P slices: multiple reference frames, AMVP and merge (spatial and
//!   temporal), weighted prediction, WPP, multiple CTB rows/columns.
//! - B slices: L0/L1 reference list construction with list modification,
//!   collocated reference and temporal MVP, AMVP for both lists,
//!   bi-prediction (averaged and weighted), merge with combined bi-pred
//!   and scaled candidates, `mvd_l1_zero_flag`.
//! - Multiple slices per picture (including dependent slice segments) and
//!   tiles: per-CTB reference picture list table (`rpl_tab`), tile scan
//!   order, CABAC substream re-initialization at tile boundaries, tile-aware
//!   neighbour availability and boundary strengths.
//! - Transform skip blocks.
//! - Annex B and length-prefixed (hvcC) input, arbitrary packetization.
//!
//! # Rejected (AVERROR_PATCHWELCOME, never a panic)
//!
//! - Chroma formats other than 4:2:0, separate colour planes,
//!   interlace/field coding, bit depths outside 8/9/10/12.
//! - PCM blocks, constrained intra prediction,
//!   range-extension tools (persistent rice, cross-component prediction),
//!   multilayer.

#[path = "hevc_tables.rs"]
mod tables;
use tables::*;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_HEVC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV420P10LE};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};

// AV_PIX_FMT_YUV420P9LE / AV_PIX_FMT_YUV420P12LE (not exported by
// rustmpeg-util yet).
const AV_PIX_FMT_YUV420P9LE: i32 = 60;
const AV_PIX_FMT_YUV420P12LE: i32 = 123;

use std::collections::VecDeque;

type HevcResult<T> = Result<T, i32>;

// ===========================================================================
// Constants
// ===========================================================================

const MAX_TB_SIZE: usize = 32;
const MAX_PB_SIZE: usize = 64;
const HEVC_CONTEXTS: usize = 199;
const MAX_REFS: usize = 16;

// NAL unit types (hevc.h)
const NAL_BLA_W_LP: u32 = 16;
const NAL_CRA: u32 = 21;
const NAL_IDR_W_RADL: u32 = 19;
const NAL_IDR_N_LP: u32 = 20;
const NAL_VPS: u32 = 32;
const NAL_SPS: u32 = 33;
const NAL_PPS: u32 = 34;
const NAL_AUD: u32 = 35;
const NAL_EOS: u32 = 36;
const NAL_EOB: u32 = 37;
const NAL_FD: u32 = 38;
const NAL_SEI_PREFIX: u32 = 39;
const NAL_SEI_SUFFIX: u32 = 40;

// Slice types
const HEVC_SLICE_B: i32 = 0;
const HEVC_SLICE_P: i32 = 1;
const HEVC_SLICE_I: i32 = 2;

// Prediction modes
const MODE_INTER: i32 = 0;
const MODE_INTRA: i32 = 1;
const MODE_SKIP: i32 = 2;

// Part modes
const PART_2Nx2N: i32 = 0;
const PART_2NxN: i32 = 1;
const PART_Nx2N: i32 = 2;
const PART_NxN: i32 = 3;
const PART_2NxnU: i32 = 4;
const PART_2NxnD: i32 = 5;
const PART_nLx2N: i32 = 6;
const PART_nRx2N: i32 = 7;

// Intra prediction modes
const INTRA_PLANAR: u8 = 0;
const INTRA_DC: u8 = 1;
const INTRA_ANGULAR_26: u8 = 26;

// Scan types
const SCAN_DIAG: usize = 0;
const SCAN_HORIZ: usize = 1;
const SCAN_VERT: usize = 2;

// Reference lists
const L0: usize = 0;
const L1: usize = 1;

// Pred flags
const PF_INTRA: u8 = 0;
const PF_L0: u8 = 1;
const PF_L1: u8 = 2;
const PF_BI: u8 = 3;

const PRED_L0: i32 = 0;
const PRED_L1: i32 = 1;
const PRED_BI: i32 = 2;

const SAO_NOT_APPLIED: u8 = 0;
const SAO_BAND: u8 = 1;
const SAO_EDGE: u8 = 2;

// Deblocking boundary flags (hevc/hevcdec.h).
const BOUNDARY_LEFT_SLICE: u32 = 1 << 0;
const BOUNDARY_LEFT_TILE: u32 = 1 << 1;
const BOUNDARY_UPPER_SLICE: u32 = 1 << 2;
const BOUNDARY_UPPER_TILE: u32 = 1 << 3;

// QPEL/EPEL margin (hevcdsp.h)
const QPEL_EXTRA_BEFORE: i32 = 3;
const QPEL_EXTRA_AFTER: i32 = 4;
const QPEL_EXTRA: i32 = QPEL_EXTRA_BEFORE + QPEL_EXTRA_AFTER;
const EPEL_EXTRA_BEFORE: i32 = 1;
const EPEL_EXTRA_AFTER: i32 = 2;
const EPEL_EXTRA: i32 = EPEL_EXTRA_BEFORE + EPEL_EXTRA_AFTER;
const EDGE_EMU_BUFFER_STRIDE: usize = 80;

// CABAC context offsets (enum in cabac.c, from the CABAC_ELEMS list).
const SAO_MERGE_FLAG_OFFSET: usize = 0;
const SAO_TYPE_IDX_OFFSET: usize = 1;
const SPLIT_CODING_UNIT_FLAG_OFFSET: usize = 2;
const CU_TRANSQUANT_BYPASS_FLAG_OFFSET: usize = 5;
const SKIP_FLAG_OFFSET: usize = 6;
const CU_QP_DELTA_OFFSET: usize = 9;
const PRED_MODE_FLAG_OFFSET: usize = 12;
const PART_MODE_OFFSET: usize = 13;
const PREV_INTRA_LUMA_PRED_FLAG_OFFSET: usize = 17;
const INTRA_CHROMA_PRED_MODE_OFFSET: usize = 18;
const MERGE_FLAG_OFFSET: usize = 20;
const MERGE_IDX_OFFSET: usize = 21;
const INTER_PRED_IDC_OFFSET: usize = 22;
const REF_IDX_L0_OFFSET: usize = 27;
const ABS_MVD_GREATER0_FLAG_OFFSET: usize = 31;
const ABS_MVD_GREATER1_FLAG_OFFSET: usize = 33;
const MVP_LX_FLAG_OFFSET: usize = 35;
const NO_RESIDUAL_DATA_FLAG_OFFSET: usize = 36;
const SPLIT_TRANSFORM_FLAG_OFFSET: usize = 37;
const CBF_LUMA_OFFSET: usize = 40;
const CBF_CB_CR_OFFSET: usize = 42;
const TRANSFORM_SKIP_FLAG_OFFSET: usize = 47;
const EXPLICIT_RDPCM_FLAG_OFFSET: usize = 49;
const EXPLICIT_RDPCM_DIR_FLAG_OFFSET: usize = 51;
const LAST_SIGNIFICANT_COEFF_X_PREFIX_OFFSET: usize = 53;
const LAST_SIGNIFICANT_COEFF_Y_PREFIX_OFFSET: usize = 71;
const SIGNIFICANT_COEFF_GROUP_FLAG_OFFSET: usize = 89;
const SIGNIFICANT_COEFF_FLAG_OFFSET: usize = 93;
const COEFF_ABS_LEVEL_GREATER1_FLAG_OFFSET: usize = 137;
const COEFF_ABS_LEVEL_GREATER2_FLAG_OFFSET: usize = 161;

// ===========================================================================
// Bit reader (libavcodec/get_bits.h, UNCHECKED_BITSTREAM_READER semantics)
// ===========================================================================

#[derive(Clone)]
struct BitReader {
    buf: Vec<u8>,
    index: usize,
    size_in_bits: usize,
}

impl BitReader {
    fn new(data: &[u8], size_in_bits: usize) -> Self {
        Self {
            buf: data.to_vec(),
            index: 0,
            size_in_bits,
        }
    }

    fn new_bytes(data: &[u8]) -> Self {
        Self::new(data, data.len() * 8)
    }

    #[inline]
    fn bits_left(&self) -> isize {
        self.size_in_bits as isize - self.index as isize
    }

    #[inline]
    fn get_bits1(&mut self) -> u32 {
        let byte = self.index >> 3;
        let shift = 7 - (self.index & 7);
        let v = if byte < self.buf.len() {
            (self.buf[byte] >> shift) & 1
        } else {
            0
        };
        self.index += 1;
        v as u32
    }

    #[inline]
    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v: u32 = 0;
        for _ in 0..n {
            v = (v << 1) | self.get_bits1();
        }
        v
    }

    #[inline]
    fn get_bits_long(&mut self, n: u32) -> u32 {
        if n <= 32 {
            self.get_bits(n)
        } else {
            0
        }
    }

    #[inline]
    fn skip_bits(&mut self, n: u32) {
        self.index = self.index.saturating_add(n as usize);
    }

    #[inline]
    fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }

    /// `get_ue_golomb_long`: codes longer than 32 bits return u32::MAX.
    fn ue(&mut self) -> u32 {
        let mut lz = 0u32;
        while lz < 32 && self.get_bits1() == 0 {
            lz += 1;
        }
        if lz >= 32 {
            return u32::MAX;
        }
        (1u32 << lz) - 1 + self.get_bits(lz)
    }

    /// `get_ue_golomb_31`: 9-bit lookahead, out-of-range marker 32.
    fn ue31(&mut self) -> u32 {
        let p = self.show_bits(9);
        let lz = (p << (32 - 9)).leading_zeros().min(9);
        if lz >= 5 {
            self.skip_bits(if lz >= 9 { 19 } else { 2 * lz + 1 });
            return 32;
        }
        self.skip_bits(lz + 1);
        let mut v = (1u32 << lz) - 1;
        if lz > 0 {
            v += self.get_bits(lz);
        }
        v
    }

    fn se(&mut self) -> i32 {
        let v = self.ue();
        if v == u32::MAX {
            return 0;
        }
        if v & 1 != 0 {
            ((v + 1) / 2) as i32
        } else {
            -((v / 2) as i32)
        }
    }

    #[inline]
    fn show_bits(&self, n: u32) -> u32 {
        let mut c = self.clone();
        c.get_bits(n)
    }

    #[inline]
    fn byte_pos(&self) -> usize {
        self.index >> 3
    }

    #[inline]
    fn align(&mut self) {
        self.index = (self.index + 7) & !7;
    }
}

// ===========================================================================
// NAL parsing / RBSP unescaping (h2645_parse.c)
// ===========================================================================

struct Nal {
    nal_unit_type: u32,
    nuh_layer_id: u32,
    nuh_temporal_id: u32,
    data: Vec<u8>, // RBSP payload after the 2-byte NAL header
    skipped_pos: Vec<usize>,
}

fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut start: Option<usize> = None;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(s) = start {
                let mut e = i;
                while e > s && data[e - 1] == 0 {
                    e -= 1;
                }
                out.push(&data[s..e]);
            }
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        let mut e = data.len();
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        out.push(&data[s..e]);
    }
    out
}

fn unescape_rbsp(src: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::with_capacity(src.len());
    let mut skipped = Vec::new();
    let mut zeros = 0;
    for &b in src {
        if zeros >= 2 && b == 3 {
            skipped.push(out.len() - 1);
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    (out, skipped)
}

fn parse_nals(data: &[u8]) -> Vec<Nal> {
    let mut nals = Vec::new();
    let raw: Vec<&[u8]> = if data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1]) {
        split_annexb(data)
    } else {
        let mut v = Vec::new();
        let mut i = 0;
        while i + 4 <= data.len() {
            let len = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
            i += 4;
            if i + len > data.len() {
                break;
            }
            v.push(&data[i..i + len]);
            i += len;
        }
        v
    };
    for r in raw {
        if r.len() < 2 {
            continue;
        }
        let nal_unit_type = ((r[0] >> 1) & 0x3f) as u32;
        let nuh_layer_id = (((r[0] & 1) as u32) << 5) | ((r[1] >> 3) as u32);
        let nuh_temporal_id = (r[1] & 7) as u32;
        let (data, skipped_pos) = unescape_rbsp(&r[2..]);
        nals.push(Nal {
            nal_unit_type,
            nuh_layer_id,
            nuh_temporal_id,
            data,
            skipped_pos,
        });
    }
    nals
}

// ===========================================================================
// Parameter sets
// ===========================================================================

#[derive(Clone, Default)]
struct ShortTermRps {
    num_delta_pocs: i32,
    num_negative_pics: i32,
    delta_poc: [i32; 32],
    used: u32,
}

#[derive(Clone)]
struct Sps {
    width: i32,
    height: i32,
    chroma_format_idc: u32,
    separate_colour_plane: bool,
    bit_depth: i32,
    bit_depth_chroma: i32,
    log2_max_poc_lsb: u32,
    log2_min_cb_size: i32,
    log2_ctb_size: i32,
    log2_min_tb_size: i32,
    log2_max_trafo_size: i32,
    max_transform_hierarchy_depth_inter: i32,
    max_transform_hierarchy_depth_intra: i32,
    sao_enabled: bool,
    pcm_enabled: bool,
    pcm: PcmParams,
    max_num_reorder_pics: i32,
    scaling_list_enabled: bool,
    scaling_list: ScalingList,
    amp_enabled: bool,
    temporal_mvp_enabled: bool,
    strong_intra_smoothing_enabled: bool,
    intra_smoothing_disabled: bool,
    nb_st_rps: usize,
    st_rps: Vec<ShortTermRps>,
    long_term_ref_pics_present: bool,
    num_long_term_ref_pics_sps: usize,
    lt_ref_pic_poc_lsb_sps: Vec<u32>,
    used_by_curr_pic_lt: u32,
    transform_skip_rotation_enabled: bool,
    transform_skip_context_enabled: bool,
    implicit_rdpcm_enabled: bool,
    explicit_rdpcm_enabled: bool,
    persistent_rice_adaptation_enabled: bool,
    motion_vector_resolution_control_idc: i32,
    // derived
    hshift: [i32; 3],
    vshift: [i32; 3],
    qp_bd_offset: i32,
    ctb_width: i32,
    ctb_height: i32,
    ctb_size: i32,
    min_cb_width: i32,
    min_cb_height: i32,
    min_tb_width: i32,
    min_tb_height: i32,
    min_pu_width: i32,
    min_pu_height: i32,
    tb_mask: i32,
    output_window: [i32; 4], // left, right, top, bottom
}

#[derive(Clone, Default)]
struct PcmParams {
    bit_depth: i32,
    bit_depth_chroma: i32,
    log2_min_pcm_cb_size: i32,
    log2_max_pcm_cb_size: i32,
    loop_filter_disabled: bool,
}

#[derive(Clone)]
struct ScalingList {
    sl: [[[u8; 64]; 6]; 4],
    sl_dc: [[u8; 6]; 2],
}

impl Default for ScalingList {
    fn default() -> Self {
        Self {
            sl: [[[16; 64]; 6]; 4],
            sl_dc: [[16; 6]; 2],
        }
    }
}

impl Default for Sps {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            chroma_format_idc: 1,
            separate_colour_plane: false,
            bit_depth: 8,
            bit_depth_chroma: 8,
            log2_max_poc_lsb: 8,
            log2_min_cb_size: 3,
            log2_ctb_size: 6,
            log2_min_tb_size: 2,
            log2_max_trafo_size: 5,
            max_transform_hierarchy_depth_inter: 0,
            max_transform_hierarchy_depth_intra: 0,
            sao_enabled: false,
            pcm_enabled: false,
            pcm: PcmParams::default(),
            max_num_reorder_pics: 0,
            scaling_list_enabled: false,
            scaling_list: ScalingList::default(),
            amp_enabled: false,
            temporal_mvp_enabled: false,
            strong_intra_smoothing_enabled: false,
            intra_smoothing_disabled: false,
            nb_st_rps: 0,
            st_rps: Vec::new(),
            long_term_ref_pics_present: false,
            num_long_term_ref_pics_sps: 0,
            lt_ref_pic_poc_lsb_sps: Vec::new(),
            used_by_curr_pic_lt: 0,
            transform_skip_rotation_enabled: false,
            transform_skip_context_enabled: false,
            implicit_rdpcm_enabled: false,
            explicit_rdpcm_enabled: false,
            persistent_rice_adaptation_enabled: false,
            motion_vector_resolution_control_idc: 0,
            hshift: [0; 3],
            vshift: [0; 3],
            qp_bd_offset: 0,
            ctb_width: 0,
            ctb_height: 0,
            ctb_size: 0,
            min_cb_width: 0,
            min_cb_height: 0,
            min_tb_width: 0,
            min_tb_height: 0,
            min_pu_width: 0,
            min_pu_height: 0,
            tb_mask: 0,
            output_window: [0; 4],
        }
    }
}

#[derive(Clone, Default)]
struct Pps {
    sps_id: u32,
    dependent_slice_segments_enabled_flag: bool,
    output_flag_present_flag: bool,
    num_extra_slice_header_bits: u32,
    sign_data_hiding_flag: bool,
    cabac_init_present_flag: bool,
    num_ref_idx_l0_default_active: i32,
    num_ref_idx_l1_default_active: i32,
    pic_init_qp_minus26: i32,
    constrained_intra_pred_flag: bool,
    transform_skip_enabled_flag: bool,
    cu_qp_delta_enabled_flag: bool,
    diff_cu_qp_delta_depth: i32,
    pps_cb_qp_offset: i32,
    pps_cr_qp_offset: i32,
    pps_slice_chroma_qp_offsets_present_flag: bool,
    weighted_pred_flag: bool,
    weighted_bipred_flag: bool,
    transquant_bypass_enable_flag: bool,
    tiles_enabled_flag: bool,
    entropy_coding_sync_enabled_flag: bool,
    loop_filter_across_tiles_enabled_flag: bool,
    pps_loop_filter_across_slices_enabled_flag: bool,
    deblocking_filter_control_present_flag: bool,
    deblocking_filter_override_enabled_flag: bool,
    pps_deblocking_filter_disabled_flag: bool,
    pps_beta_offset_div2: i32,
    pps_tc_offset_div2: i32,
    pps_scaling_list_data_present_flag: bool,
    scaling_list: ScalingList,
    lists_modification_present_flag: bool,
    log2_parallel_merge_level_minus2: i32,
    slice_segment_header_extension_present_flag: bool,
    pps_slice_act_qp_offsets_present_flag: bool,
    chroma_qp_offset_list_enabled_flag: bool,
    diff_cu_chroma_qp_offset_depth: i32,
    chroma_qp_offset_list_len_minus1: i32,
    cb_qp_offset_list: [i32; 6],
    cr_qp_offset_list: [i32; 6],
    cross_component_prediction_enabled_flag: bool,
    log2_max_transform_skip_block_size: i32,
    // derived
    col_bd: Vec<i32>,
    row_bd: Vec<i32>,
    column_width: Vec<i32>,
    row_height: Vec<i32>,
    col_idx_x: Vec<i32>,
    tile_id: Vec<i32>,
    ctb_addr_rs_to_ts: Vec<i32>,
    ctb_addr_ts_to_rs: Vec<i32>,
    min_tb_addr_zs_tab: Vec<i32>,
}

fn profile_tier_level(gb: &mut BitReader, max_sub_layers_minus1: u32) {
    gb.skip_bits(2 + 1 + 5);
    gb.skip_bits(32);
    gb.skip_bits(4);
    gb.skip_bits(44);
    gb.skip_bits(8);
    let mut sub_profile_present = [false; 8];
    let mut sub_level_present = [false; 8];
    for i in 0..max_sub_layers_minus1 {
        sub_profile_present[i as usize] = gb.get_bits1() != 0;
        sub_level_present[i as usize] = gb.get_bits1() != 0;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            gb.skip_bits(2);
        }
    }
    for i in 0..max_sub_layers_minus1 {
        if sub_profile_present[i as usize] {
            gb.skip_bits(2 + 1 + 5 + 32 + 4 + 44);
        }
        if sub_level_present[i as usize] {
            gb.skip_bits(8);
        }
    }
}

const DEFAULT_SCALING_LIST_INTRA: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 21, 24, 16, 16, 16, 16, 17, 19, 22, 25, 16, 16, 17, 18, 20, 22, 25, 29,
    16, 16, 18, 21, 24, 27, 31, 36, 17, 17, 20, 24, 30, 35, 41, 47, 18, 19, 22, 27, 35, 44, 54, 65,
    21, 22, 25, 31, 41, 54, 70, 88, 24, 25, 29, 36, 47, 65, 88, 115,
];

const DEFAULT_SCALING_LIST_INTER: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 20, 24, 16, 16, 16, 17, 18, 20, 24, 25, 16, 16, 17, 18, 20, 24, 25, 28,
    16, 17, 18, 20, 24, 25, 28, 33, 17, 18, 20, 24, 25, 28, 33, 41, 18, 20, 24, 25, 28, 33, 41, 54,
    20, 24, 25, 28, 33, 41, 54, 71, 24, 25, 28, 33, 41, 54, 71, 91,
];

/// `set_default_scaling_list_data` (hevc/ps.c).
fn set_default_scaling_list_data(sl: &mut ScalingList) {
    for matrix_id in 0..6 {
        // 4x4 default is 16
        sl.sl[0][matrix_id] = [16; 64];
        sl.sl_dc[0][matrix_id] = 16; // default for 16x16
        sl.sl_dc[1][matrix_id] = 16; // default for 32x32
    }
    for matrix_id in 0..6 {
        let table = if matrix_id < 3 {
            DEFAULT_SCALING_LIST_INTRA
        } else {
            DEFAULT_SCALING_LIST_INTER
        };
        sl.sl[1][matrix_id] = table;
        sl.sl[2][matrix_id] = table;
        sl.sl[3][matrix_id] = table;
    }
}

/// `scaling_list_data` (hevc/ps.c).
fn scaling_list_data(gb: &mut BitReader, sl: &mut ScalingList) -> HevcResult<()> {
    // Forward diagonal scan (hevc/data.c diag_scan*_x/y): scan index -> raster.
    let mut diag4 = [0usize; 16];
    for y in 0..4 {
        for x in 0..4 {
            diag4[DIAG_SCAN4X4_INV[y][x] as usize] = 4 * y + x;
        }
    }
    let mut diag8 = [0usize; 64];
    for y in 0..8 {
        for x in 0..8 {
            diag8[DIAG_SCAN8X8_INV[y][x] as usize] = 8 * y + x;
        }
    }

    for size_id in 0..4usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0usize;
        while matrix_id < 6 {
            let pred_mode_flag = gb.get_bits1();
            if pred_mode_flag == 0 {
                let mut delta = gb.ue() as usize;
                // Only need to handle non-zero delta. Zero means default,
                // which should already be in the arrays.
                if delta != 0 {
                    delta *= step;
                    if matrix_id < delta {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let n = if size_id > 0 { 64 } else { 16 };
                    for k in 0..n {
                        sl.sl[size_id][matrix_id][k] = sl.sl[size_id][matrix_id - delta][k];
                    }
                    if size_id > 1 {
                        sl.sl_dc[size_id - 2][matrix_id] =
                            sl.sl_dc[size_id - 2][matrix_id - delta];
                    }
                }
            } else {
                let mut next_coef = 8i32;
                let coef_num = 64usize.min(1usize << (4 + (size_id << 1)));
                if size_id > 1 {
                    let scaling_list_coeff_minus8 = gb.se();
                    if !(-7..=247).contains(&scaling_list_coeff_minus8) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let dc = scaling_list_coeff_minus8 + 8;
                    sl.sl_dc[size_id - 2][matrix_id] = dc as u8;
                    next_coef = dc;
                }
                for i in 0..coef_num {
                    let pos = if size_id == 0 { diag4[i] } else { diag8[i] };
                    let scaling_list_delta_coef = gb.se();
                    next_coef = (next_coef + 256 + scaling_list_delta_coef) & 0xff;
                    sl.sl[size_id][matrix_id][pos] = next_coef as u8;
                }
            }
            matrix_id += step;
        }
    }
    Ok(())
}

fn decode_vui(gb: &mut BitReader, sps: &mut Sps, max_sub_layers_minus1: u32) {
    if gb.get_bits1() != 0 {
        let aspect_ratio_idc = gb.get_bits(8);
        if aspect_ratio_idc == 255 {
            gb.skip_bits(16 + 16);
        }
    }
    if gb.get_bits1() != 0 {
        gb.skip_bits1(); // overscan_appropriate_flag
    }
    if gb.get_bits1() != 0 {
        gb.skip_bits(3); // video_format
        gb.skip_bits1(); // video_full_range_flag
        if gb.get_bits1() != 0 {
            gb.skip_bits(24);
        }
    }
    if gb.get_bits1() != 0 {
        gb.ue();
        gb.ue();
    }
    gb.skip_bits1(); // neutral_chroma_indication_flag
    gb.skip_bits1(); // field_seq_flag
    gb.skip_bits1(); // frame_field_info_present_flag
    if gb.get_bits1() != 0 {
        // default display window (chroma units)
        let l = gb.ue() as i32 * 2;
        let r = gb.ue() as i32 * 2;
        let t = gb.ue() as i32 * 2;
        let b = gb.ue() as i32 * 2;
        sps.output_window[0] += l;
        sps.output_window[1] += r;
        sps.output_window[2] += t;
        sps.output_window[3] += b;
    }
    if gb.get_bits1() != 0 {
        gb.skip_bits(32); // num_units_in_tick
        gb.skip_bits(32); // time_scale
        if gb.get_bits1() != 0 {
            gb.ue();
        }
        if gb.get_bits1() != 0 {
            hrd_parameters(gb, true, max_sub_layers_minus1);
        }
    }
    if gb.get_bits1() != 0 {
        gb.skip_bits1();
        gb.skip_bits1();
        gb.skip_bits1();
        gb.ue();
        gb.ue();
        gb.ue();
        gb.ue();
        gb.ue();
    }
}

fn hrd_parameters(gb: &mut BitReader, common_inf_present: bool, max_sub_layers_minus1: u32) {
    let mut nal_hrd = false;
    let mut vcl_hrd = false;
    let mut sub_pic = false;
    if common_inf_present {
        nal_hrd = gb.get_bits1() != 0;
        vcl_hrd = gb.get_bits1() != 0;
        if nal_hrd || vcl_hrd {
            sub_pic = gb.get_bits1() != 0;
        }
    }
    for i in 0..=max_sub_layers_minus1 {
        let mut fixed = false;
        let mut low_delay = false;
        if gb.get_bits1() != 0 {
            fixed = true;
            gb.skip_bits(32);
            if gb.get_bits1() != 0 {
                gb.skip_bits(4 + 4 + 4);
            }
        }
        low_delay = gb.get_bits1() != 0;
        if !low_delay {
            gb.ue();
            gb.ue();
            gb.ue();
        }
        if nal_hrd {
            sub_layer_hrd(gb, i);
        }
        if vcl_hrd {
            sub_layer_hrd(gb, i);
        }
        let _ = (fixed, sub_pic);
    }
}

fn sub_layer_hrd(gb: &mut BitReader, _sub: u32) {
    let _fixed = false;
    let cpb_cnt_minus1 = gb.ue();
    gb.skip_bits(4); // bit_rate_scale, cpb_size_scale
    for _ in 0..=cpb_cnt_minus1 {
        gb.ue();
        gb.ue();
        gb.skip_bits(1 + 1 + 1 + 5 + 5 + 5);
    }
    gb.skip_bits(4 + 4 + 4 + 4);
}

fn decode_short_term_rps(
    gb: &mut BitReader,
    sets: &[ShortTermRps],
    idx: usize,
    is_slice_header: bool,
    nb_st_rps: usize,
) -> HevcResult<ShortTermRps> {
    let mut rps = ShortTermRps::default();
    let mut used = [false; 32];
    let mut k0 = 0i32;
    let mut k = 0usize;

    let rps_predict = idx > 0 && gb.get_bits1() != 0;
    if rps_predict {
        let rps_ridx = if is_slice_header {
            let delta_idx = gb.ue() as usize + 1;
            if delta_idx > nb_st_rps {
                return Err(AVERROR_INVALIDDATA);
            }
            &sets[nb_st_rps - delta_idx]
        } else {
            &sets[idx - 1]
        };
        let delta_rps_sign = gb.get_bits1() as i32;
        let abs_delta_rps = gb.ue() as i32 + 1;
        if abs_delta_rps > 32768 {
            return Err(AVERROR_INVALIDDATA);
        }
        let delta_rps = (1 - (delta_rps_sign << 1)) * abs_delta_rps;
        for i in 0..=rps_ridx.num_delta_pocs as usize {
            used[k] = gb.get_bits1() != 0;
            let mut use_delta = false;
            if !used[k] {
                use_delta = gb.get_bits1() != 0;
            }
            if used[k] || use_delta {
                let delta_poc = if i < rps_ridx.num_delta_pocs as usize {
                    delta_rps + rps_ridx.delta_poc[i]
                } else {
                    delta_rps
                };
                rps.delta_poc[k] = delta_poc;
                if delta_poc < 0 {
                    k0 += 1;
                }
                k += 1;
            }
        }
        if k >= used.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        rps.num_delta_pocs = k as i32;
        rps.num_negative_pics = k0;
        if rps.num_delta_pocs != 0 {
            for i in 1..k {
                let delta_poc = rps.delta_poc[i];
                let u = used[i];
                let mut kk = i as i32 - 1;
                while kk >= 0 {
                    let tmp = rps.delta_poc[kk as usize];
                    if delta_poc < tmp {
                        rps.delta_poc[kk as usize + 1] = tmp;
                        used[kk as usize + 1] = used[kk as usize];
                        rps.delta_poc[kk as usize] = delta_poc;
                        used[kk as usize] = u;
                    }
                    kk -= 1;
                }
            }
        }
        if (rps.num_negative_pics >> 1) != 0 {
            let mut kk = rps.num_negative_pics - 1;
            for i in 0..(rps.num_negative_pics >> 1) as usize {
                let delta_poc = rps.delta_poc[i];
                let u = used[i];
                rps.delta_poc[i] = rps.delta_poc[kk as usize];
                used[i] = used[kk as usize];
                rps.delta_poc[kk as usize] = delta_poc;
                used[kk as usize] = u;
                kk -= 1;
            }
        }
        for (i, u) in used.iter().enumerate().take(32) {
            if *u {
                rps.used |= 1u32 << i;
            }
        }
    } else {
        let num_negative = gb.ue() as i32;
        let num_positive = gb.ue() as i32;
        if num_negative >= MAX_REFS as i32 || num_positive >= MAX_REFS as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        rps.num_negative_pics = num_negative;
        rps.num_delta_pocs = num_negative + num_positive;
        let mut prev = 0i32;
        for i in 0..num_negative as usize {
            let delta_poc = gb.ue() as i32 + 1;
            if !(1..=32768).contains(&delta_poc) {
                return Err(AVERROR_INVALIDDATA);
            }
            prev -= delta_poc;
            rps.delta_poc[i] = prev;
            rps.used |= gb.get_bits1() << i;
        }
        prev = 0;
        for i in 0..num_positive as usize {
            let delta_poc = gb.ue() as i32 + 1;
            if !(1..=32768).contains(&delta_poc) {
                return Err(AVERROR_INVALIDDATA);
            }
            prev += delta_poc;
            rps.delta_poc[num_negative as usize + i] = prev;
            rps.used |= gb.get_bits1() << (num_negative as usize + i);
        }
    }
    Ok(rps)
}

fn decode_sps(data: &[u8]) -> HevcResult<Sps> {
    let mut gb = BitReader::new_bytes(data);
    let mut sps = Sps::default();
    gb.skip_bits(4);
    let max_sub_layers_minus1 = gb.get_bits(3);
    gb.skip_bits1();
    profile_tier_level(&mut gb, max_sub_layers_minus1);
    gb.ue();
    sps.chroma_format_idc = gb.ue();
    if sps.chroma_format_idc == 3 {
        sps.separate_colour_plane = gb.get_bits1() != 0;
    }
    sps.width = gb.ue() as i32;
    sps.height = gb.ue() as i32;
    if gb.get_bits1() != 0 {
        // Conformance window offsets are in chroma units (read_window).
        let l = gb.ue() as i32 * 2;
        let r = gb.ue() as i32 * 2;
        let t = gb.ue() as i32 * 2;
        let b = gb.ue() as i32 * 2;
        sps.output_window = [l, r, t, b];
    }
    let bd_luma = gb.ue() as i32 + 8;
    let bd_chroma = gb.ue() as i32 + 8;
    if bd_luma > 16 || bd_chroma > 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    if sps.chroma_format_idc != 0 && bd_chroma != bd_luma {
        return Err(AVERROR_INVALIDDATA);
    }
    sps.bit_depth = bd_luma;
    sps.bit_depth_chroma = bd_chroma;
    sps.log2_max_poc_lsb = gb.ue().wrapping_add(4);
    if sps.log2_max_poc_lsb > 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    let sub_layer_info_present = gb.get_bits1() != 0;
    let start = if sub_layer_info_present {
        0
    } else {
        max_sub_layers_minus1
    };
    for i in start..=max_sub_layers_minus1 {
        gb.ue(); // sps_max_dec_pic_buffering_minus1
        let reorder_pics = gb.ue() as i32; // sps_max_num_reorder_pics
        gb.ue(); // sps_max_latency_increase_plus1
        if i == max_sub_layers_minus1 {
            sps.max_num_reorder_pics = reorder_pics;
        }
    }
    sps.log2_min_cb_size = gb.ue() as i32 + 3;
    let log2_diff_max_min_cb = gb.ue() as i32;
    sps.log2_min_tb_size = gb.ue() as i32 + 2;
    let log2_diff_max_min_tb = gb.ue() as i32;
    sps.max_transform_hierarchy_depth_inter = gb.ue() as i32;
    sps.max_transform_hierarchy_depth_intra = gb.ue() as i32;
    sps.scaling_list_enabled = gb.get_bits1() != 0;
    if sps.scaling_list_enabled {
        set_default_scaling_list_data(&mut sps.scaling_list);
        if gb.get_bits1() != 0 {
            scaling_list_data(&mut gb, &mut sps.scaling_list)?;
        }
    }
    sps.amp_enabled = gb.get_bits1() != 0;
    sps.sao_enabled = gb.get_bits1() != 0;
    sps.pcm_enabled = gb.get_bits1() != 0;
    if sps.pcm_enabled {
        sps.pcm.bit_depth = gb.get_bits(4) as i32 + 1;
        sps.pcm.bit_depth_chroma = gb.get_bits(4) as i32 + 1;
        sps.pcm.log2_min_pcm_cb_size = gb.ue() as i32 + 3;
        sps.pcm.log2_max_pcm_cb_size = sps.pcm.log2_min_pcm_cb_size + gb.ue() as i32;
        sps.pcm.loop_filter_disabled = gb.get_bits1() != 0;
    }
    let num_st_rps = gb.ue() as usize;
    if num_st_rps > 64 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 0..num_st_rps {
        let rps = decode_short_term_rps(&mut gb, &sps.st_rps, i, false, num_st_rps)?;
        sps.st_rps.push(rps);
    }
    sps.nb_st_rps = num_st_rps;
    sps.long_term_ref_pics_present = gb.get_bits1() != 0;
    if sps.long_term_ref_pics_present {
        sps.num_long_term_ref_pics_sps = gb.ue() as usize;
        for i in 0..sps.num_long_term_ref_pics_sps {
            sps.lt_ref_pic_poc_lsb_sps
                .push(gb.get_bits(sps.log2_max_poc_lsb));
            sps.used_by_curr_pic_lt |= gb.get_bits1() << i;
        }
    }
    sps.temporal_mvp_enabled = gb.get_bits1() != 0;
    sps.strong_intra_smoothing_enabled = gb.get_bits1() != 0;
    if gb.get_bits1() != 0 {
        decode_vui(&mut gb, &mut sps, max_sub_layers_minus1);
    }
    if gb.get_bits1() != 0 {
        let range_ext = gb.get_bits1() != 0;
        let multilayer = gb.get_bits1() != 0;
        let three_d = gb.get_bits1() != 0;
        let scc = gb.get_bits1() != 0;
        gb.skip_bits(4);
        if range_ext {
            sps.transform_skip_rotation_enabled = gb.get_bits1() != 0;
            sps.transform_skip_context_enabled = gb.get_bits1() != 0;
            sps.implicit_rdpcm_enabled = gb.get_bits1() != 0;
            sps.explicit_rdpcm_enabled = gb.get_bits1() != 0;
            gb.skip_bits1(); // extended_precision_processing
            sps.intra_smoothing_disabled = gb.get_bits1() != 0;
            gb.skip_bits1(); // high_precision_offsets
            sps.persistent_rice_adaptation_enabled = gb.get_bits1() != 0;
            gb.skip_bits1(); // cabac_bypass_alignment
        }
        if multilayer {
            gb.skip_bits1();
        }
        if three_d {
            return Err(AVERROR_PATCHWELCOME);
        }
        if scc {
            sps.motion_vector_resolution_control_idc = gb.get_bits(2) as i32;
        }
    }

    // Derived parameters (hevc_ps.c).
    sps.log2_ctb_size = sps.log2_min_cb_size + log2_diff_max_min_cb;
    sps.log2_max_trafo_size = sps.log2_min_tb_size + log2_diff_max_min_tb;
    let log2_min_pu_size = sps.log2_min_cb_size - 1;
    sps.hshift = [0, 1, 1];
    sps.vshift = [0, 1, 1];
    sps.qp_bd_offset = 6 * (sps.bit_depth - 8);
    sps.ctb_width = (sps.width + (1 << sps.log2_ctb_size) - 1) >> sps.log2_ctb_size;
    sps.ctb_height = (sps.height + (1 << sps.log2_ctb_size) - 1) >> sps.log2_ctb_size;
    sps.ctb_size = sps.ctb_width * sps.ctb_height;
    sps.min_cb_width = sps.width >> sps.log2_min_cb_size;
    sps.min_cb_height = sps.height >> sps.log2_min_cb_size;
    sps.min_tb_width = sps.width >> sps.log2_min_tb_size;
    sps.min_tb_height = sps.height >> sps.log2_min_tb_size;
    sps.min_pu_width = sps.width >> log2_min_pu_size;
    sps.min_pu_height = sps.height >> log2_min_pu_size;
    sps.tb_mask = (1 << (sps.log2_ctb_size - sps.log2_min_tb_size)) - 1;
    if sps.log2_ctb_size > 6 || sps.log2_ctb_size < 4 {
        return Err(AVERROR_PATCHWELCOME);
    }
    if sps.log2_max_trafo_size > sps.log2_ctb_size.min(5) {
        return Err(AVERROR_INVALIDDATA);
    }
    if sps.chroma_format_idc != 1 || sps.separate_colour_plane {
        return Err(AVERROR_PATCHWELCOME);
    }
    // Main10/Main12: 4:2:0 at 8, 9, 10 or 12 bits (map_pixel_format's set).
    // Other depths (11, 14, 16) stay PATCHWELCOME.
    if !matches!(sps.bit_depth, 8 | 9 | 10 | 12) {
        return Err(AVERROR_PATCHWELCOME);
    }
    Ok(sps)
}

fn decode_pps(data: &[u8], sps_list: &[Option<Sps>]) -> HevcResult<Pps> {
    let mut gb = BitReader::new_bytes(data);
    let mut pps = Pps::default();
    // hevc/ps.c initializes this before parsing; it stays 2 when the PPS
    // range extension is absent.
    pps.log2_max_transform_skip_block_size = 2;
    gb.ue(); // pps id
    pps.sps_id = gb.ue();
    let sps = sps_list
        .get(pps.sps_id as usize)
        .and_then(|s| s.as_ref())
        .ok_or(AVERROR_INVALIDDATA)?
        .clone();
    pps.dependent_slice_segments_enabled_flag = gb.get_bits1() != 0;
    pps.output_flag_present_flag = gb.get_bits1() != 0;
    pps.num_extra_slice_header_bits = gb.get_bits(3);
    pps.sign_data_hiding_flag = gb.get_bits1() != 0;
    pps.cabac_init_present_flag = gb.get_bits1() != 0;
    pps.num_ref_idx_l0_default_active = gb.ue() as i32 + 1;
    pps.num_ref_idx_l1_default_active = gb.ue() as i32 + 1;
    pps.pic_init_qp_minus26 = gb.se();
    pps.constrained_intra_pred_flag = gb.get_bits1() != 0;
    pps.transform_skip_enabled_flag = gb.get_bits1() != 0;
    pps.cu_qp_delta_enabled_flag = gb.get_bits1() != 0;
    if pps.cu_qp_delta_enabled_flag {
        pps.diff_cu_qp_delta_depth = gb.ue() as i32;
    }
    pps.pps_cb_qp_offset = gb.se();
    pps.pps_cr_qp_offset = gb.se();
    pps.pps_slice_chroma_qp_offsets_present_flag = gb.get_bits1() != 0;
    pps.weighted_pred_flag = gb.get_bits1() != 0;
    pps.weighted_bipred_flag = gb.get_bits1() != 0;
    pps.transquant_bypass_enable_flag = gb.get_bits1() != 0;
    pps.tiles_enabled_flag = gb.get_bits1() != 0;
    pps.entropy_coding_sync_enabled_flag = gb.get_bits1() != 0;
    if pps.tiles_enabled_flag {
        let num_tile_columns = gb.ue() as i32 + 1;
        let num_tile_rows = gb.ue() as i32 + 1;
        let uniform = gb.get_bits1() != 0;
        pps.column_width = vec![0; num_tile_columns as usize];
        pps.row_height = vec![0; num_tile_rows as usize];
        if uniform {
            for i in 0..num_tile_columns {
                pps.column_width[i as usize] = ((i + 1) * sps.ctb_width) / num_tile_columns
                    - (i * sps.ctb_width) / num_tile_columns;
            }
            for i in 0..num_tile_rows {
                pps.row_height[i as usize] = ((i + 1) * sps.ctb_height) / num_tile_rows
                    - (i * sps.ctb_height) / num_tile_rows;
            }
        } else {
            for i in 0..num_tile_columns - 1 {
                pps.column_width[i as usize] = gb.ue() as i32 + 1;
            }
            pps.column_width[(num_tile_columns - 1) as usize] = sps.ctb_width
                - pps
                    .column_width
                    .iter()
                    .take(num_tile_columns as usize - 1)
                    .sum::<i32>();
            for i in 0..num_tile_rows - 1 {
                pps.row_height[i as usize] = gb.ue() as i32 + 1;
            }
            pps.row_height[(num_tile_rows - 1) as usize] = sps.ctb_height
                - pps
                    .row_height
                    .iter()
                    .take(num_tile_rows as usize - 1)
                    .sum::<i32>();
        }
        pps.loop_filter_across_tiles_enabled_flag = gb.get_bits1() != 0;
    } else {
        pps.column_width = vec![sps.ctb_width];
        pps.row_height = vec![sps.ctb_height];
    }
    pps.pps_loop_filter_across_slices_enabled_flag = gb.get_bits1() != 0;
    pps.deblocking_filter_control_present_flag = gb.get_bits1() != 0;
    if pps.deblocking_filter_control_present_flag {
        pps.deblocking_filter_override_enabled_flag = gb.get_bits1() != 0;
        pps.pps_deblocking_filter_disabled_flag = gb.get_bits1() != 0;
        if !pps.pps_deblocking_filter_disabled_flag {
            pps.pps_beta_offset_div2 = gb.se();
            pps.pps_tc_offset_div2 = gb.se();
        }
    }
    pps.pps_scaling_list_data_present_flag = gb.get_bits1() != 0;
    if pps.pps_scaling_list_data_present_flag {
        set_default_scaling_list_data(&mut pps.scaling_list);
        scaling_list_data(&mut gb, &mut pps.scaling_list)?;
    }
    pps.lists_modification_present_flag = gb.get_bits1() != 0;
    pps.log2_parallel_merge_level_minus2 = gb.ue() as i32;
    pps.slice_segment_header_extension_present_flag = gb.get_bits1() != 0;
    if gb.get_bits1() != 0 {
        let range_ext = gb.get_bits1() != 0;
        let multilayer = gb.get_bits1() != 0;
        let three_d = gb.get_bits1() != 0;
        let scc = gb.get_bits1() != 0;
        gb.skip_bits(4);
        if range_ext {
            // pps_range_extension
            if gb.get_bits1() != 0 {
                pps.log2_max_transform_skip_block_size = gb.ue() as i32 + 2;
            }
            pps.cross_component_prediction_enabled_flag = gb.get_bits1() != 0;
            pps.pps_slice_act_qp_offsets_present_flag = gb.get_bits1() != 0;
            pps.chroma_qp_offset_list_enabled_flag = gb.get_bits1() != 0;
            if pps.chroma_qp_offset_list_enabled_flag {
                pps.diff_cu_chroma_qp_offset_depth = gb.ue() as i32;
                pps.chroma_qp_offset_list_len_minus1 = gb.ue() as i32;
                for i in 0..=pps.chroma_qp_offset_list_len_minus1 as usize {
                    if i < 6 {
                        pps.cb_qp_offset_list[i] = gb.se();
                        pps.cr_qp_offset_list[i] = gb.se();
                    } else {
                        gb.se();
                        gb.se();
                    }
                }
            }
            gb.skip_bits(2); // log2_sao_offset_scale_luma/chroma
        }
        if multilayer || three_d {
            return Err(AVERROR_PATCHWELCOME);
        }
        if scc {
            gb.skip_bits1(); // pps_curr_pic_ref_enabled_flag
            if gb.get_bits1() != 0 {
                // residual_adaptive_colour_transform_enabled_flag
                gb.skip_bits1();
                gb.skip_bits1();
                gb.se();
                gb.se();
                gb.se();
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(4);
            }
            gb.skip_bits1(); // pps_palette_predictor_initializers_present_flag
        }
    }

    // Derived tile maps (hevc_ps.c ff_hevc_decode_nal_pps).
    pps.col_bd = vec![0; pps.column_width.len() + 1];
    pps.row_bd = vec![0; pps.row_height.len() + 1];
    for i in 0..pps.column_width.len() {
        pps.col_bd[i + 1] = pps.col_bd[i] + pps.column_width[i];
    }
    for i in 0..pps.row_height.len() {
        pps.row_bd[i + 1] = pps.row_bd[i] + pps.row_height[i];
    }
    pps.col_idx_x = vec![0; sps.ctb_width as usize];
    let mut j = 0usize;
    for i in 0..sps.ctb_width as usize {
        if i > pps.col_bd[j] as usize {
            j += 1;
        }
        pps.col_idx_x[i] = j as i32;
    }
    let pic_area_in_ctbs = (sps.ctb_width * sps.ctb_height) as usize;
    pps.ctb_addr_rs_to_ts = vec![0; pic_area_in_ctbs];
    pps.ctb_addr_ts_to_rs = vec![0; pic_area_in_ctbs];
    pps.tile_id = vec![0; pic_area_in_ctbs];
    for ctb_addr_rs in 0..pic_area_in_ctbs {
        let tb_x = (ctb_addr_rs as i32) % sps.ctb_width;
        let tb_y = (ctb_addr_rs as i32) / sps.ctb_width;
        let mut tile_x = 0i32;
        let mut tile_y = 0i32;
        let mut val = 0i32;
        for i in 0..pps.column_width.len() {
            if tb_x < pps.col_bd[i + 1] {
                tile_x = i as i32;
                break;
            }
        }
        for i in 0..pps.row_height.len() {
            if tb_y < pps.row_bd[i + 1] {
                tile_y = i as i32;
                break;
            }
        }
        for i in 0..tile_x as usize {
            val += pps.row_height[tile_y as usize] * pps.column_width[i];
        }
        for i in 0..tile_y as usize {
            val += sps.ctb_width * pps.row_height[i];
        }
        val += (tb_y - pps.row_bd[tile_y as usize]) * pps.column_width[tile_x as usize] + tb_x
            - pps.col_bd[tile_x as usize];
        pps.ctb_addr_rs_to_ts[ctb_addr_rs] = val;
        pps.ctb_addr_ts_to_rs[val as usize] = ctb_addr_rs as i32;
    }
    let mut tile_id = 0i32;
    for jj in 0..pps.row_height.len() {
        for ii in 0..pps.column_width.len() {
            for y in pps.row_bd[jj]..pps.row_bd[jj + 1] {
                for x in pps.col_bd[ii]..pps.col_bd[ii + 1] {
                    let rs = (y * sps.ctb_width + x) as usize;
                    let ts = pps.ctb_addr_rs_to_ts[rs] as usize;
                    pps.tile_id[ts] = tile_id;
                }
            }
            tile_id += 1;
        }
    }
    let tb_dim = (sps.tb_mask + 2) as usize;
    pps.min_tb_addr_zs_tab = vec![0i32; tb_dim * tb_dim];
    let log2_diff = sps.log2_ctb_size - sps.log2_min_tb_size;
    for y in 0..tb_dim {
        pps.min_tb_addr_zs_tab[y * tb_dim] = -1;
        pps.min_tb_addr_zs_tab[y] = -1;
    }
    for y in 0..sps.tb_mask as usize + 1 {
        for x in 0..sps.tb_mask as usize + 1 {
            let tb_x = (x as i32) >> log2_diff;
            let tb_y = (y as i32) >> log2_diff;
            let rs = (sps.ctb_width * tb_y + tb_x) as usize;
            let mut val = pps.ctb_addr_rs_to_ts[rs] << (log2_diff * 2);
            for i in 0..log2_diff {
                let m = 1i32 << i;
                val += if m & x as i32 != 0 { m * m } else { 0 };
                val += if m & y as i32 != 0 { 2 * m * m } else { 0 };
            }
            pps.min_tb_addr_zs_tab[(y + 1) * tb_dim + (x + 1)] = val;
        }
    }
    Ok(pps)
}

fn min_tb_addr_zs(pps: &Pps, x: i32, y: i32, tb_mask: i32) -> i32 {
    let dim = (tb_mask + 2) as usize;
    let idx = (y + 1) as usize * dim + (x + 1) as usize;
    pps.min_tb_addr_zs_tab.get(idx).copied().unwrap_or(-1)
}

// ===========================================================================
// CABAC (libavcodec/cabac.c + cabac_functions.h)
// ===========================================================================

#[derive(Clone)]
struct Cabac {
    low: i32,
    range: i32,
    buf: Vec<u8>,
    pos: usize,
    start: usize,
    end: usize,
}

impl Cabac {
    fn init(data: &[u8]) -> HevcResult<Self> {
        let mut buf = data.to_vec();
        buf.resize(buf.len() + 64, 0);
        let mut c = Self {
            low: 0,
            range: 0,
            buf,
            pos: 0,
            start: 0,
            end: data.len(),
        };
        c.init_at(0)?;
        Ok(c)
    }

    /// `ff_init_cabac_decoder` at an arbitrary bytestream position.
    fn init_at(&mut self, ptr: usize) -> HevcResult<()> {
        if ptr > self.end {
            return Err(AVERROR_INVALIDDATA);
        }
        self.pos = ptr + 2;
        self.low = (self.b(ptr) << 18) + (self.b(ptr + 1) << 10);
        if ptr % 2 == 0 {
            self.low += 1 << 9;
        } else {
            self.low += (self.b(ptr + 2) << 2) + 2;
            self.pos = ptr + 3;
        }
        self.range = 0x1FE;
        if (self.range << 17) < self.low {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    /// `skip_bytes(&cc, 0)` / `cabac_reinit`.
    fn reinit(&mut self) -> HevcResult<()> {
        let mut ptr = self.pos as isize;
        if self.low & 1 != 0 {
            ptr -= 1;
        }
        if self.low & 0x1FF != 0 {
            ptr -= 1;
        }
        if ptr < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.init_at(ptr as usize)
    }

    #[inline]
    fn b(&self, i: usize) -> i32 {
        self.buf.get(i).copied().unwrap_or(0) as i32
    }

    #[inline]
    fn refill(&mut self) {
        self.low = self
            .low
            .wrapping_add((self.b(self.pos) << 9) + (self.b(self.pos + 1) << 1));
        self.low = self.low.wrapping_sub(0xFFFF);
        self.pos += 2;
    }

    #[inline]
    fn refill2(&mut self) {
        let low_u = self.low as u32;
        let tz = if low_u == 0 {
            32
        } else {
            low_u.trailing_zeros()
        };
        let i = tz as i32 - 16;
        let x = -0xFFFF + (self.b(self.pos) << 9) + (self.b(self.pos + 1) << 1);
        self.low = self.low.wrapping_add(x.wrapping_shl(i as u32));
        self.pos += 2;
    }

    #[inline]
    fn get(&mut self, state: &mut u8) -> u8 {
        let s = *state as i32;
        let lps_idx = (2 * (self.range & 0xC0) + s) as usize;
        let range_lps = CABAC_TABLES[H264_LPS_RANGE_OFFSET + lps_idx] as i32;
        self.range -= range_lps;
        let lps_mask = self.range.wrapping_shl(17).wrapping_sub(self.low) >> 31;
        self.low = self
            .low
            .wrapping_sub(self.range.wrapping_shl(17) & lps_mask);
        self.range = self.range.wrapping_add((range_lps - self.range) & lps_mask);
        let s2 = s ^ lps_mask;
        *state = CABAC_TABLES[H264_MLPS_STATE_OFFSET + (128 + s2) as usize];
        let bit = (s2 & 1) as u8;
        let shift = CABAC_TABLES[H264_NORM_SHIFT_OFFSET + self.range as usize] as u32;
        self.range = self.range.wrapping_shl(shift);
        self.low = self.low.wrapping_shl(shift);
        if self.low & 0xFFFF == 0 {
            self.refill2();
        }
        bit
    }

    #[inline]
    fn bypass(&mut self) -> u32 {
        self.low = self.low.wrapping_add(self.low);
        if self.low & 0xFFFF == 0 {
            self.refill();
        }
        let range = self.range.wrapping_shl(17);
        if self.low < range {
            0
        } else {
            self.low = self.low.wrapping_sub(range);
            1
        }
    }

    #[inline]
    fn bypass_sign(&mut self, val: i32) -> i32 {
        self.low = self.low.wrapping_add(self.low);
        if self.low & 0xFFFF == 0 {
            self.refill();
        }
        let mut range = self.range.wrapping_shl(17);
        self.low = self.low.wrapping_sub(range);
        let mask = self.low >> 31;
        range &= mask;
        self.low = self.low.wrapping_add(range);
        (val ^ mask) - mask
    }

    #[inline]
    fn terminate(&mut self) -> i32 {
        self.range -= 2;
        if self.low < self.range.wrapping_shl(17) {
            let shift = ((self.range - 0x100) as u32 >> 31) as i32;
            self.range = self.range.wrapping_shl(shift as u32);
            self.low = self.low.wrapping_shl(shift as u32);
            if self.low & 0xFFFF == 0 {
                self.refill();
            }
            0
        } else {
            (self.pos - self.start) as i32
        }
    }
}

// ===========================================================================
// Motion vector / MV field types
// ===========================================================================

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Mv {
    x: i32,
    y: i32,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct MvField {
    mv: [Mv; 2],
    ref_idx: [i8; 2],
    pred_flag: u8,
}

#[derive(Clone, Copy, Default)]
struct SaoParams {
    type_idx: [u8; 3],
    offset_val: [[i32; 5]; 3],
    band_position: [i32; 3],
    eo_class: [i32; 3],
    offset_abs: [[i32; 4]; 3],
    offset_sign: [[i32; 4]; 3],
}

#[derive(Clone, Copy, Default)]
struct DeblockParams {
    beta_offset: i32,
    tc_offset: i32,
}

// ===========================================================================
// Slice header
// ===========================================================================

#[derive(Clone)]
struct SliceHeader {
    first_slice_in_pic_flag: bool,
    no_output_of_prior_pics_flag: bool,
    pps_id: u32,
    dependent_slice_segment_flag: bool,
    slice_segment_addr: u32,
    slice_addr: u32,
    slice_type: i32,
    pic_output_flag: bool,
    colour_plane_id: u32,
    pic_order_cnt_lsb: i32,
    poc: i32,
    short_term_ref_pic_set_sps_flag: bool,
    short_term_rps: ShortTermRps,
    lt_rps: LongTermRps,
    slice_temporal_mvp_enabled_flag: bool,
    sao_flag: [bool; 3],
    nb_refs: [usize; 2],
    rpl_modification_flag: [bool; 2],
    list_entry_lx: [[u8; MAX_REFS]; 2],
    mvd_l1_zero_flag: bool,
    cabac_init_flag: bool,
    collocated_ref_idx: i32,
    collocated_list: usize,
    luma_log2_weight_denom: i32,
    chroma_log2_weight_denom: i32,
    luma_weight_l0: [i32; MAX_REFS],
    luma_offset_l0: [i32; MAX_REFS],
    chroma_weight_l0: [[i32; 2]; MAX_REFS],
    chroma_offset_l0: [[i32; 2]; MAX_REFS],
    luma_weight_l1: [i32; MAX_REFS],
    luma_offset_l1: [i32; MAX_REFS],
    chroma_weight_l1: [[i32; 2]; MAX_REFS],
    chroma_offset_l1: [[i32; 2]; MAX_REFS],
    max_num_merge_cand: i32,
    use_integer_mv_flag: bool,
    slice_qp_delta: i32,
    slice_qp: i32,
    slice_cb_qp_offset: i32,
    slice_cr_qp_offset: i32,
    slice_act_y_qp_offset: i32,
    slice_act_cb_qp_offset: i32,
    slice_act_cr_qp_offset: i32,
    cu_chroma_qp_offset_enabled_flag: bool,
    disable_deblocking_filter_flag: bool,
    beta_offset: i32,
    tc_offset: i32,
    slice_loop_filter_across_slices_enabled_flag: bool,
    num_entry_point_offsets: usize,
    entry_point_offset: Vec<u32>,
    data_offset: usize,
    slice_ctb_addr_rs: i32,
}

impl Default for SliceHeader {
    fn default() -> Self {
        Self {
            first_slice_in_pic_flag: false,
            no_output_of_prior_pics_flag: false,
            pps_id: 0,
            dependent_slice_segment_flag: false,
            slice_segment_addr: 0,
            slice_addr: 0,
            slice_type: 0,
            pic_output_flag: true,
            colour_plane_id: 0,
            pic_order_cnt_lsb: 0,
            poc: 0,
            short_term_ref_pic_set_sps_flag: false,
            short_term_rps: ShortTermRps::default(),
            lt_rps: LongTermRps::default(),
            slice_temporal_mvp_enabled_flag: false,
            sao_flag: [false; 3],
            nb_refs: [0; 2],
            rpl_modification_flag: [false; 2],
            list_entry_lx: [[0; MAX_REFS]; 2],
            mvd_l1_zero_flag: false,
            cabac_init_flag: false,
            collocated_ref_idx: 0,
            collocated_list: 0,
            luma_log2_weight_denom: 0,
            chroma_log2_weight_denom: 0,
            luma_weight_l0: [1; MAX_REFS],
            luma_offset_l0: [0; MAX_REFS],
            chroma_weight_l0: [[1; 2]; MAX_REFS],
            chroma_offset_l0: [[0; 2]; MAX_REFS],
            luma_weight_l1: [1; MAX_REFS],
            luma_offset_l1: [0; MAX_REFS],
            chroma_weight_l1: [[1; 2]; MAX_REFS],
            chroma_offset_l1: [[0; 2]; MAX_REFS],
            max_num_merge_cand: 5,
            use_integer_mv_flag: false,
            slice_qp_delta: 0,
            slice_qp: 26,
            slice_cb_qp_offset: 0,
            slice_cr_qp_offset: 0,
            slice_act_y_qp_offset: 0,
            slice_act_cb_qp_offset: 0,
            slice_act_cr_qp_offset: 0,
            cu_chroma_qp_offset_enabled_flag: false,
            disable_deblocking_filter_flag: false,
            beta_offset: 0,
            tc_offset: 0,
            slice_loop_filter_across_slices_enabled_flag: false,
            num_entry_point_offsets: 0,
            entry_point_offset: Vec::new(),
            data_offset: 0,
            slice_ctb_addr_rs: 0,
        }
    }
}

fn is_irap(nal_type: u32) -> bool {
    (16..=23).contains(&nal_type)
}

fn is_idr(nal_type: u32) -> bool {
    nal_type == NAL_IDR_W_RADL || nal_type == NAL_IDR_N_LP
}

fn compute_poc(log2_max_poc_lsb: u32, poc_tid0: i32, poc_lsb: i32, nal_type: u32) -> i32 {
    let max_poc_lsb = 1 << log2_max_poc_lsb;
    let prev_poc_lsb = poc_tid0 % max_poc_lsb;
    let prev_poc_msb = poc_tid0 - prev_poc_lsb;
    let mut poc_msb;
    if poc_lsb < prev_poc_lsb && prev_poc_lsb - poc_lsb >= max_poc_lsb / 2 {
        poc_msb = prev_poc_msb + max_poc_lsb;
    } else if poc_lsb > prev_poc_lsb && poc_lsb - prev_poc_lsb > max_poc_lsb / 2 {
        poc_msb = prev_poc_msb - max_poc_lsb;
    } else {
        poc_msb = prev_poc_msb;
    }
    if nal_type == NAL_BLA_W_LP {
        poc_msb = 0;
    }
    poc_msb + poc_lsb
}

// ===========================================================================
// Frame buffers and decode state
// ===========================================================================

#[derive(Clone)]
struct Frame {
    data: [Vec<Pixel>; 3],
    linesize: [usize; 3],
    width: i32,
    height: i32,
    poc: i32,
    tab_mvf: Vec<MvField>,
    /// Per-slice reference picture lists (`HEVCFrame.rpl`).
    rpl: Vec<[RefPicList; 2]>,
    /// CTB (in tile-scan order) -> index into `rpl` (`HEVCFrame.rpl_tab`).
    rpl_tab: Vec<u32>,
    /// CTB raster address -> tile-scan address of the picture's PPS.
    ctb_rs_to_ts: Vec<i32>,
    long_term: bool,
    output: bool,
}

impl Frame {
    fn new(width: i32, height: i32, min_pu_width: i32, min_pu_height: i32) -> Self {
        let cw = ((width + 1) >> 1) as usize;
        let ch = ((height + 1) >> 1) as usize;
        let w = width as usize;
        let h = height as usize;
        let ys = (w + 63) & !63;
        let cs = (cw + 63) & !63;
        Self {
            data: [vec![0; ys * h], vec![0; cs * ch], vec![0; cs * ch]],
            linesize: [ys, cs, cs],
            width,
            height,
            poc: 0,
            tab_mvf: vec![MvField::default(); (min_pu_width * min_pu_height) as usize],
            rpl: vec![[RefPicList::default(), RefPicList::default()]],
            rpl_tab: Vec::new(),
            ctb_rs_to_ts: Vec::new(),
            long_term: false,
            output: true,
        }
    }

    /// `ff_hevc_get_ref_list`: reference picture lists of the CTB containing
    /// (x, y), used for temporal MV prediction and deblocking across slices.
    fn get_ref_list(&self, x: i32, y: i32, log2_ctb_size: i32, ctb_width: i32) -> &[RefPicList; 2] {
        let x_cb = x >> log2_ctb_size;
        let y_cb = y >> log2_ctb_size;
        let rs = (y_cb * ctb_width + x_cb).max(0) as usize;
        let ts = self
            .ctb_rs_to_ts
            .get(rs)
            .copied()
            .unwrap_or(rs as i32)
            .max(0) as usize;
        let idx = self.rpl_tab.get(ts).copied().unwrap_or(0) as usize;
        &self.rpl[idx.min(self.rpl.len().saturating_sub(1))]
    }

    fn plane(&self, c: usize) -> &[Pixel] {
        &self.data[c]
    }

    fn plane_mut(&mut self, c: usize) -> &mut [Pixel] {
        &mut self.data[c]
    }

    fn to_avframe(&self, window: [i32; 4], sps: &Sps) -> AVFrame {
        let [l, r, t, b] = window;
        let w = (self.width - l - r).max(0);
        let h = (self.height - t - b).max(0);
        let bit_depth = sps.bit_depth;
        let bytes_per_sample = if bit_depth > 8 { 2usize } else { 1 };
        let mut frame = AVFrame::new();
        frame.width = w;
        frame.height = h;
        frame.format = match bit_depth {
            8 => AV_PIX_FMT_YUV420P,
            9 => AV_PIX_FMT_YUV420P9LE,
            10 => AV_PIX_FMT_YUV420P10LE,
            _ => AV_PIX_FMT_YUV420P12LE,
        };
        frame.pts = rustmpeg_util::AV_NOPTS_VALUE;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let sizes = [w * h, cw * ch, cw * ch];
        for c in 0..3 {
            let hs = if c == 0 { 0 } else { 1 };
            let vs = if c == 0 { 0 } else { 1 };
            let pw = (w >> hs) as usize;
            let ph = (h >> vs) as usize;
            let mut out = vec![0u8; sizes[c] as usize * bytes_per_sample];
            let ls = self.linesize[c];
            let src = &self.data[c];
            for y in 0..ph {
                let sy = ((t >> vs) as usize) + y;
                let sx = (l >> hs) as usize;
                if sy * ls + sx + pw <= src.len() {
                    for x in 0..pw {
                        let v = src[sy * ls + sx + x];
                        if bytes_per_sample == 1 {
                            out[y * pw + x] = v as u8;
                        } else {
                            out[(y * pw + x) * 2] = v as u8;
                            out[(y * pw + x) * 2 + 1] = (v >> 8) as u8;
                        }
                    }
                }
            }
            frame.linesize[c] = (pw * bytes_per_sample) as i32;
            frame.buf[c] = Some(AVBuffer::from_bytes(&out));
        }
        frame
    }
}

#[derive(Clone, Default)]
struct RefPicList {
    refs: Vec<usize>, // indices into the DPB
    pocs: Vec<i32>,
    is_long_term: Vec<bool>,
}

struct CurPic {
    frame: Frame,
    skip_flag: Vec<u8>,
    tab_ct_depth: Vec<u8>,
    tab_ipm: Vec<u8>,
    cbf_luma: Vec<u8>,
    is_pcm: Vec<u8>,
    qp_y_tab: Vec<i8>,
    tab_slice_address: Vec<i32>,
    filter_slice_edges: Vec<u8>,
    horizontal_bs: Vec<u8>,
    vertical_bs: Vec<u8>,
    sao: Vec<SaoParams>,
    deblock: Vec<DeblockParams>,
    ref_pic_list: [RefPicList; 2],
    /// Per-slice reference picture lists of the current picture.
    rpl: Vec<[RefPicList; 2]>,
    /// CTB (tile-scan order) -> index into `rpl`.
    rpl_tab: Vec<u32>,
    slice_start: bool,
    skip_width: i32,
    collocated_ref: Option<usize>,
    sh_collocated_list_is_l1: bool,
}

impl CurPic {
    fn new(sps: &Sps) -> Self {
        let w = sps.width as usize;
        let h = sps.height as usize;
        let ctb_count = sps.ctb_size.max(1) as usize;
        let min_cb = (sps.min_cb_width * sps.min_cb_height).max(1) as usize;
        let min_pu = (sps.min_pu_width * sps.min_pu_height).max(1) as usize;
        let min_tb = (sps.min_tb_width * sps.min_tb_height).max(1) as usize;
        Self {
            frame: Frame::new(
                sps.width.max(1),
                sps.height.max(1),
                sps.min_pu_width.max(1),
                sps.min_pu_height.max(1),
            ),
            skip_flag: vec![0; min_cb],
            tab_ct_depth: vec![0; min_cb],
            tab_ipm: vec![0; min_pu],
            cbf_luma: vec![0; min_tb],
            is_pcm: vec![0; min_pu],
            qp_y_tab: vec![0; ((sps.min_cb_width + 1) * (sps.min_cb_height + 1)).max(1) as usize],
            tab_slice_address: vec![-1; ctb_count],
            filter_slice_edges: vec![0; ctb_count],
            horizontal_bs: vec![0; ((w >> 2) + 1) * ((h >> 2) + 1)],
            vertical_bs: vec![0; ((w >> 2) + 1) * ((h >> 2) + 1)],
            sao: vec![SaoParams::default(); ctb_count],
            deblock: vec![DeblockParams::default(); ctb_count],
            ref_pic_list: [RefPicList::default(), RefPicList::default()],
            rpl: vec![[RefPicList::default(), RefPicList::default()]],
            rpl_tab: vec![0; ctb_count],
            slice_start: true,
            skip_width: sps.min_cb_width.max(1),
            collocated_ref: None,
            sh_collocated_list_is_l1: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Cu {
    x: i32,
    y: i32,
    pred_mode: i32,
    part_mode: i32,
    intra_split_flag: bool,
    max_trafo_depth: i32,
    cu_transquant_bypass_flag: bool,
}

#[derive(Clone, Copy)]
struct Pu {
    intra_pred_mode: [u8; 4],
    intra_pred_mode_c: [u8; 4],
    chroma_mode_c: [u8; 4],
    mpm_idx: u32,
    rem_intra_luma_pred_mode: u32,
    mvd: Mv,
    merge_flag: bool,
}

impl Default for Pu {
    fn default() -> Self {
        Self {
            intra_pred_mode: [1; 4],
            intra_pred_mode_c: [0; 4],
            chroma_mode_c: [0; 4],
            mpm_idx: 0,
            rem_intra_luma_pred_mode: 0,
            mvd: Mv::default(),
            merge_flag: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Tu {
    intra_pred_mode: u8,
    intra_pred_mode_c: u8,
    chroma_mode_c: u8,
    cu_qp_delta: i32,
    is_cu_qp_delta_coded: bool,
    cu_qp_offset_cb: i32,
    cu_qp_offset_cr: i32,
    is_cu_chroma_qp_offset_coded: bool,
    res_scale_val: i32,
    cross_pf: bool,
}

#[derive(Clone, Copy, Default)]
struct Na {
    cand_up: bool,
    cand_left: bool,
    cand_up_left: bool,
    cand_up_right: bool,
    cand_up_right_sap: bool,
    cand_bottom_left: bool,
}

struct DecodeState {
    sh: SliceHeader,
    cur: Option<CurPic>,
    cabac: Option<Cabac>,
    cabac_state: [u8; HEVC_CONTEXTS],
    cu: Cu,
    pu: Pu,
    tu: Tu,
    na: Na,
    qp_y: i32,
    qpy_pred: i32,
    first_qp_group: bool,
    ct_depth: i32,
    ctb_left_flag: bool,
    ctb_up_flag: bool,
    ctb_up_right_flag: bool,
    ctb_up_left_flag: bool,
    end_of_tiles_x: i32,
    end_of_tiles_y: i32,
    boundary_flags: u32,
    slice_initialized: bool,
    coeff_buf: [i16; MAX_TB_SIZE * MAX_TB_SIZE],
    coeff_buf2: [i16; MAX_TB_SIZE * MAX_TB_SIZE],
    tmp_buf: [i16; MAX_PB_SIZE * MAX_PB_SIZE],
    edge_emu_buffer: Vec<u8>,
    edge_emu_buffer2: Vec<u8>,
    wpp_saved_state: [u8; HEVC_CONTEXTS],
    more_data: bool,
}

impl Default for DecodeState {
    fn default() -> Self {
        Self {
            sh: SliceHeader::default(),
            cur: None,
            cabac: None,
            cabac_state: [0; HEVC_CONTEXTS],
            cu: Cu::default(),
            pu: Pu::default(),
            tu: Tu::default(),
            na: Na::default(),
            qp_y: 0,
            qpy_pred: 0,
            first_qp_group: false,
            ct_depth: 0,
            ctb_left_flag: false,
            ctb_up_flag: false,
            ctb_up_right_flag: false,
            ctb_up_left_flag: false,
            end_of_tiles_x: 0,
            end_of_tiles_y: 0,
            boundary_flags: 0,
            slice_initialized: false,
            coeff_buf: [0; MAX_TB_SIZE * MAX_TB_SIZE],
            coeff_buf2: [0; MAX_TB_SIZE * MAX_TB_SIZE],
            tmp_buf: [0; MAX_PB_SIZE * MAX_PB_SIZE],
            edge_emu_buffer: vec![0; (MAX_PB_SIZE + 7) * EDGE_EMU_BUFFER_STRIDE * 2],
            edge_emu_buffer2: vec![0; (MAX_PB_SIZE + 7) * EDGE_EMU_BUFFER_STRIDE * 2],
            wpp_saved_state: [0; HEVC_CONTEXTS],
            more_data: true,
        }
    }
}

// ===========================================================================
// Small helpers
// ===========================================================================

#[inline]
fn clip3(a: i32, b: i32, c: i32) -> i32 {
    if c < a {
        a
    } else if c > b {
        b
    } else {
        c
    }
}

/// Bit-depth-generic sample storage (C's `pixel` type templating: uint8_t for
/// 8-bit, uint16_t otherwise; the H.265 arithmetic only uses the low bits).
type Pixel = u16;

#[inline]
fn pixel_max(bit_depth: i32) -> i32 {
    (1 << bit_depth) - 1
}

/// `av_clip_pixel` from bit_depth_template.c.
#[inline]
fn clip_pixel_bd(x: i32, bit_depth: i32) -> Pixel {
    x.clamp(0, pixel_max(bit_depth)) as Pixel
}

/// Assignment of a prediction value to a `pixel` without clipping -- C relies
/// on the implicit conversion to uint8_t/uint16_t (truncation, not clamping).
#[inline]
fn pixel_trunc(v: i32, bit_depth: i32) -> Pixel {
    if bit_depth <= 8 {
        (v as u8) as Pixel
    } else {
        v as Pixel
    }
}

#[inline]
fn ffumod(a: i32, b: i32) -> i32 {
    let r = a % b;
    if r < 0 {
        r + b
    } else {
        r
    }
}

#[inline]
fn av_zero_extend(x: i32, bits: i32) -> i32 {
    x & ((1 << bits) - 1)
}

#[inline]
fn ceil_log2(x: u32) -> u32 {
    if x <= 1 {
        0
    } else {
        32 - (x - 1).leading_zeros()
    }
}

// ===========================================================================
// QP derivation (hevc/filter.c)
// ===========================================================================

fn get_qpy_pred(
    lc: &mut DecodeState,
    cur: &CurPic,
    pps: &Pps,
    sps: &Sps,
    x_base: i32,
    y_base: i32,
) -> i32 {
    let ctb_size_mask = (1 << sps.log2_ctb_size) - 1;
    let min_cu_qp_delta_size_mask = (1 << (sps.log2_ctb_size - pps.diff_cu_qp_delta_depth)) - 1;
    let x_qg_base = x_base - (x_base & min_cu_qp_delta_size_mask);
    let y_qg_base = y_base - (y_base & min_cu_qp_delta_size_mask);
    let min_cb_width = sps.min_cb_width;
    let x_cb = x_qg_base >> sps.log2_min_cb_size;
    let y_cb = y_qg_base >> sps.log2_min_cb_size;
    let available_a = (x_base & ctb_size_mask) != 0 && (x_qg_base & ctb_size_mask) != 0;
    let available_b = (y_base & ctb_size_mask) != 0 && (y_qg_base & ctb_size_mask) != 0;

    let qpy_pred = if lc.first_qp_group || (x_qg_base == 0 && y_qg_base == 0) {
        lc.first_qp_group = !lc.tu.is_cu_qp_delta_coded;
        lc.sh.slice_qp
    } else {
        lc.qpy_pred
    };
    let qpy_a = if !available_a {
        qpy_pred
    } else {
        cur.qp_y_tab[(x_cb - 1 + y_cb * min_cb_width) as usize] as i32
    };
    let qpy_b = if !available_b {
        qpy_pred
    } else {
        cur.qp_y_tab[(x_cb + (y_cb - 1) * min_cb_width) as usize] as i32
    };
    (qpy_a + qpy_b + 1) >> 1
}

fn set_qpy(lc: &mut DecodeState, cur: &CurPic, pps: &Pps, sps: &Sps, x_base: i32, y_base: i32) {
    let qp_y = get_qpy_pred(lc, cur, pps, sps, x_base, y_base);
    if lc.tu.cu_qp_delta != 0 {
        let off = sps.qp_bd_offset;
        lc.qp_y = ffumod(qp_y + lc.tu.cu_qp_delta + 52 + 2 * off, 52 + off) - off;
    } else {
        lc.qp_y = qp_y;
    }
}

fn get_qpy(sps: &Sps, qp_y_tab: &[i8], xc: i32, yc: i32) -> i32 {
    let x = xc >> sps.log2_min_cb_size;
    let y = yc >> sps.log2_min_cb_size;
    qp_y_tab[(x + y * sps.min_cb_width) as usize] as i32
}

// ===========================================================================
// Neighbour availability (hevc/mvs.c)
// ===========================================================================

fn set_neighbour_available(
    lc: &mut DecodeState,
    sps: &Sps,
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
) {
    let x0b = av_zero_extend(x0, sps.log2_ctb_size);
    let y0b = av_zero_extend(y0, sps.log2_ctb_size);
    lc.na.cand_up = lc.ctb_up_flag || y0b != 0;
    lc.na.cand_left = lc.ctb_left_flag || x0b != 0;
    lc.na.cand_up_left = if x0b != 0 || y0b != 0 {
        lc.na.cand_left && lc.na.cand_up
    } else {
        lc.ctb_up_left_flag
    };
    lc.na.cand_up_right_sap = if x0b + npb_w == 1 << sps.log2_ctb_size {
        lc.ctb_up_right_flag && y0b == 0
    } else {
        lc.na.cand_up
    };
    lc.na.cand_up_right = lc.na.cand_up_right_sap && (x0 + npb_w) < lc.end_of_tiles_x;
    lc.na.cand_bottom_left = if y0 + npb_h >= lc.end_of_tiles_y {
        false
    } else {
        lc.na.cand_left
    };
}

// ===========================================================================
// CABAC syntax element decoding (hevc/cabac.c)
// ===========================================================================

impl DecodeState {
    #[inline]
    fn get_cabac(&mut self, ctx: usize) -> u32 {
        let cabac = self.cabac.as_mut().unwrap();
        let bit = cabac.get(&mut self.cabac_state[ctx]) as u32;
        bit
    }

    #[inline]
    fn bypass(&mut self) -> u32 {
        self.cabac.as_mut().unwrap().bypass()
    }

    #[inline]
    fn bypass_sign(&mut self, val: i32) -> i32 {
        self.cabac.as_mut().unwrap().bypass_sign(val)
    }

    #[inline]
    fn terminate(&mut self) -> i32 {
        self.cabac.as_mut().unwrap().terminate()
    }

    fn cabac_init_state(&mut self) {
        let init_type_base = 2 - self.sh.slice_type;
        let mut init_type = init_type_base;
        if self.sh.cabac_init_flag && self.sh.slice_type != HEVC_SLICE_I {
            init_type ^= 3;
        }
        for i in 0..HEVC_CONTEXTS {
            let init_value = INIT_VALUES[init_type as usize][i] as i32;
            let m = (init_value >> 4) * 5 - 45;
            let n = ((init_value & 15) << 3) - 16;
            let mut pre = 2 * (((m * clip3(0, 51, self.sh.slice_qp)) >> 4) + n) - 127;
            pre ^= pre >> 31;
            if pre > 124 {
                pre = 124 + (pre & 1);
            }
            self.cabac_state[i] = pre as u8;
        }
    }

    fn cabac_init(&mut self, data: &[u8]) -> HevcResult<()> {
        let cabac = Cabac::init(data)?;
        self.cabac = Some(cabac);
        Ok(())
    }

    fn sao_merge_flag_decode(&mut self) -> u32 {
        self.get_cabac(SAO_MERGE_FLAG_OFFSET)
    }

    fn sao_type_idx_decode(&mut self) -> u8 {
        if self.get_cabac(SAO_TYPE_IDX_OFFSET) == 0 {
            return 0;
        }
        if self.bypass() == 0 {
            SAO_BAND
        } else {
            SAO_EDGE
        }
    }

    fn sao_band_position_decode(&mut self) -> i32 {
        let mut value = self.bypass() as i32;
        for _ in 0..4 {
            value = (value << 1) | self.bypass() as i32;
        }
        value
    }

    fn sao_offset_abs_decode(&mut self, bit_depth: i32) -> i32 {
        let mut i = 0;
        let length = (1 << (bit_depth.min(10) - 5)) - 1;
        while i < length && self.bypass() != 0 {
            i += 1;
        }
        i
    }

    fn sao_offset_sign_decode(&mut self) -> i32 {
        self.bypass() as i32
    }

    fn sao_eo_class_decode(&mut self) -> i32 {
        let mut ret = (self.bypass() as i32) << 1;
        ret |= self.bypass() as i32;
        ret
    }

    fn end_of_slice_flag_decode(&mut self) -> i32 {
        self.terminate()
    }

    fn cu_transquant_bypass_flag_decode(&mut self) -> bool {
        self.get_cabac(CU_TRANSQUANT_BYPASS_FLAG_OFFSET) != 0
    }

    fn skip_flag_decode(&mut self, cur: &CurPic, x0: i32, y0: i32, x_cb: i32, y_cb: i32) -> u8 {
        let min_cb_width = cur.skip_width;
        let mut inc = 0usize;
        if self.ctb_left_flag || x0 != 0 {
            let idx = ((y_cb) * min_cb_width + x_cb - 1) as usize;
            inc = (cur.skip_flag[idx] != 0) as usize;
        }
        if self.ctb_up_flag || y0 != 0 {
            let idx = ((y_cb - 1) * min_cb_width + x_cb) as usize;
            inc += (cur.skip_flag[idx] != 0) as usize;
        }
        self.get_cabac(SKIP_FLAG_OFFSET + inc) as u8
    }

    fn cu_qp_delta_abs(&mut self) -> HevcResult<i32> {
        let mut prefix_val = 0;
        let mut suffix_val = 0;
        let mut inc = 0usize;
        while prefix_val < 5 && self.get_cabac(CU_QP_DELTA_OFFSET + inc) != 0 {
            prefix_val += 1;
            inc = 1;
        }
        if prefix_val >= 5 {
            let mut k = 0;
            while k < 7 && self.bypass() != 0 {
                suffix_val += 1 << k;
                k += 1;
            }
            if k == 7 {
                return Err(AVERROR_INVALIDDATA);
            }
            while k > 0 {
                k -= 1;
                suffix_val += (self.bypass() as i32) << k;
            }
        }
        Ok(prefix_val + suffix_val)
    }

    fn cu_qp_delta_sign_flag(&mut self) -> i32 {
        self.bypass() as i32
    }

    fn pred_mode_decode(&mut self) -> i32 {
        self.get_cabac(PRED_MODE_FLAG_OFFSET) as i32
    }

    fn split_coding_unit_flag_decode(
        &mut self,
        cur: &CurPic,
        ct_depth: i32,
        x0: i32,
        y0: i32,
        sps: &Sps,
    ) -> u32 {
        let mut inc = 0usize;
        let x0b = av_zero_extend(x0, sps.log2_ctb_size);
        let y0b = av_zero_extend(y0, sps.log2_ctb_size);
        let x_cb = x0 >> sps.log2_min_cb_size;
        let y_cb = y0 >> sps.log2_min_cb_size;
        let mut depth_left = 0i32;
        let mut depth_top = 0i32;
        if self.ctb_left_flag || x0b != 0 {
            depth_left = cur.tab_ct_depth[((y_cb) * sps.min_cb_width + x_cb - 1) as usize] as i32;
        }
        if self.ctb_up_flag || y0b != 0 {
            depth_top = cur.tab_ct_depth[((y_cb - 1) * sps.min_cb_width + x_cb) as usize] as i32;
        }
        inc += (depth_left > ct_depth) as usize;
        inc += (depth_top > ct_depth) as usize;
        self.get_cabac(SPLIT_CODING_UNIT_FLAG_OFFSET + inc)
    }

    fn part_mode_decode(&mut self, sps: &Sps, log2_cb_size: i32) -> i32 {
        if self.get_cabac(PART_MODE_OFFSET) != 0 {
            return PART_2Nx2N;
        }
        if log2_cb_size == sps.log2_min_cb_size {
            if self.cu.pred_mode == MODE_INTRA {
                return PART_NxN;
            }
            if self.get_cabac(PART_MODE_OFFSET + 1) != 0 {
                return PART_2NxN;
            }
            if log2_cb_size == 3 {
                return PART_Nx2N;
            }
            if self.get_cabac(PART_MODE_OFFSET + 2) != 0 {
                return PART_Nx2N;
            }
            return PART_NxN;
        }
        if !sps.amp_enabled {
            if self.get_cabac(PART_MODE_OFFSET + 1) != 0 {
                return PART_2NxN;
            }
            return PART_Nx2N;
        }
        if self.get_cabac(PART_MODE_OFFSET + 1) != 0 {
            if self.get_cabac(PART_MODE_OFFSET + 3) != 0 {
                return PART_2NxN;
            }
            if self.bypass() != 0 {
                return PART_2NxnD;
            }
            return PART_2NxnU;
        }
        if self.get_cabac(PART_MODE_OFFSET + 3) != 0 {
            return PART_Nx2N;
        }
        if self.bypass() != 0 {
            return PART_nRx2N;
        }
        PART_nLx2N
    }

    fn pcm_flag_decode(&mut self) -> bool {
        self.terminate() != 0
    }

    fn prev_intra_luma_pred_flag_decode(&mut self) -> bool {
        self.get_cabac(PREV_INTRA_LUMA_PRED_FLAG_OFFSET) != 0
    }

    fn mpm_idx_decode(&mut self) -> u32 {
        let mut i = 0;
        while i < 2 && self.bypass() != 0 {
            i += 1;
        }
        i
    }

    fn rem_intra_luma_pred_mode_decode(&mut self) -> u32 {
        let mut value = self.bypass();
        for _ in 0..4 {
            value = (value << 1) | self.bypass();
        }
        value
    }

    fn intra_chroma_pred_mode_decode(&mut self) -> u32 {
        if self.get_cabac(INTRA_CHROMA_PRED_MODE_OFFSET) == 0 {
            return 4;
        }
        let mut ret = self.bypass() << 1;
        ret |= self.bypass();
        ret
    }

    fn merge_idx_decode(&mut self) -> i32 {
        let mut i = self.get_cabac(MERGE_IDX_OFFSET) as i32;
        if i != 0 {
            while i < self.sh.max_num_merge_cand - 1 && self.bypass() != 0 {
                i += 1;
            }
        }
        i
    }

    fn merge_flag_decode(&mut self) -> bool {
        self.get_cabac(MERGE_FLAG_OFFSET) != 0
    }

    fn mvp_lx_flag_decode(&mut self) -> u32 {
        self.get_cabac(MVP_LX_FLAG_OFFSET)
    }

    fn no_residual_syntax_flag_decode(&mut self) -> bool {
        self.get_cabac(NO_RESIDUAL_DATA_FLAG_OFFSET) != 0
    }

    fn split_transform_flag_decode(&mut self, log2_trafo_size: i32) -> bool {
        self.get_cabac(SPLIT_TRANSFORM_FLAG_OFFSET + (5 - log2_trafo_size) as usize) != 0
    }

    fn cbf_cb_cr_decode(&mut self, trafo_depth: i32) -> bool {
        self.get_cabac(CBF_CB_CR_OFFSET + trafo_depth as usize) != 0
    }

    fn cbf_luma_decode(&mut self, trafo_depth: i32) -> bool {
        let inc = if trafo_depth == 0 { 1 } else { 0 };
        self.get_cabac(CBF_LUMA_OFFSET + inc) != 0
    }

    fn inter_pred_idc_decode(&mut self, npb_w: i32, npb_h: i32) -> i32 {
        if npb_w + npb_h == 12 {
            return self.get_cabac(INTER_PRED_IDC_OFFSET + 4) as i32;
        }
        if self.get_cabac(INTER_PRED_IDC_OFFSET + self.ct_depth as usize) != 0 {
            return PRED_BI;
        }
        self.get_cabac(INTER_PRED_IDC_OFFSET + 4) as i32
    }

    fn ref_idx_lx_decode(&mut self, num_ref_idx_lx: usize) -> i32 {
        let mut i = 0usize;
        let max = num_ref_idx_lx - 1;
        let max_ctx = max.min(2);
        while i < max_ctx && self.get_cabac(REF_IDX_L0_OFFSET + i) != 0 {
            i += 1;
        }
        if i == 2 {
            while i < max && self.bypass() != 0 {
                i += 1;
            }
        }
        i as i32
    }

    fn abs_mvd_greater0_flag_decode(&mut self) -> i32 {
        self.get_cabac(ABS_MVD_GREATER0_FLAG_OFFSET) as i32
    }

    fn abs_mvd_greater1_flag_decode(&mut self) -> i32 {
        self.get_cabac(ABS_MVD_GREATER1_FLAG_OFFSET + 1) as i32
    }

    fn mvd_decode(&mut self) -> i32 {
        let mut ret = 2i32;
        let mut k = 1i32;
        while k < 31 && self.bypass() != 0 {
            ret += 1 << k;
            k += 1;
        }
        if k == 31 {
            return 0;
        }
        while k > 0 {
            k -= 1;
            ret += (self.bypass() as i32) << k;
        }
        self.bypass_sign(-ret)
    }

    fn mvd_sign_flag_decode(&mut self) -> i32 {
        self.bypass_sign(-1)
    }

    fn hls_mvd_coding(&mut self) {
        let x = self.abs_mvd_greater0_flag_decode();
        let y = self.abs_mvd_greater0_flag_decode();
        let x = if x != 0 {
            x + self.abs_mvd_greater1_flag_decode()
        } else {
            x
        };
        let y = if y != 0 {
            y + self.abs_mvd_greater1_flag_decode()
        } else {
            y
        };
        self.pu.mvd.x = match x {
            2 => self.mvd_decode(),
            1 => self.mvd_sign_flag_decode(),
            _ => 0,
        };
        self.pu.mvd.y = match y {
            2 => self.mvd_decode(),
            1 => self.mvd_sign_flag_decode(),
            _ => 0,
        };
    }

    fn transform_skip_flag_decode(&mut self, c_idx: usize) -> bool {
        self.get_cabac(TRANSFORM_SKIP_FLAG_OFFSET + (c_idx != 0) as usize) != 0
    }

    fn explicit_rdpcm_flag_decode(&mut self, c_idx: usize) -> bool {
        self.get_cabac(EXPLICIT_RDPCM_FLAG_OFFSET + (c_idx != 0) as usize) != 0
    }

    fn explicit_rdpcm_dir_flag_decode(&mut self, c_idx: usize) -> i32 {
        self.get_cabac(EXPLICIT_RDPCM_DIR_FLAG_OFFSET + (c_idx != 0) as usize) as i32
    }
}

// ===========================================================================
// Residual coding (hevc/cabac.c ff_hevc_hls_residual_coding)
// ===========================================================================

const SCAN_1X1: [u8; 1] = [0];
const HORIZ_SCAN2X2_X: [u8; 4] = [0, 1, 0, 1];
const HORIZ_SCAN2X2_Y: [u8; 4] = [0, 0, 1, 1];
const HORIZ_SCAN4X4_X: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
const HORIZ_SCAN4X4_Y: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
const HORIZ_SCAN8X8_INV: [[u8; 8]; 8] = [
    [0, 1, 2, 3, 16, 17, 18, 19],
    [4, 5, 6, 7, 20, 21, 22, 23],
    [8, 9, 10, 11, 24, 25, 26, 27],
    [12, 13, 14, 15, 28, 29, 30, 31],
    [32, 33, 34, 35, 48, 49, 50, 51],
    [36, 37, 38, 39, 52, 53, 54, 55],
    [40, 41, 42, 43, 56, 57, 58, 59],
    [44, 45, 46, 47, 60, 61, 62, 63],
];
const DIAG_SCAN2X2_X: [u8; 4] = [0, 0, 1, 1];
const DIAG_SCAN2X2_Y: [u8; 4] = [0, 1, 0, 1];
const DIAG_SCAN2X2_INV: [[u8; 2]; 2] = [[0, 2], [1, 3]];
const DIAG_SCAN4X4_INV: [[u8; 4]; 4] =
    [[0, 2, 5, 9], [1, 4, 8, 12], [3, 7, 11, 14], [6, 10, 13, 15]];
const DIAG_SCAN8X8_INV: [[u8; 8]; 8] = [
    [0, 2, 5, 9, 14, 20, 27, 35],
    [1, 4, 8, 13, 19, 26, 34, 42],
    [3, 7, 12, 18, 25, 33, 41, 48],
    [6, 11, 17, 24, 32, 40, 47, 53],
    [10, 16, 23, 31, 39, 46, 52, 57],
    [15, 22, 30, 38, 45, 51, 56, 60],
    [21, 29, 37, 44, 50, 55, 59, 62],
    [28, 36, 43, 49, 54, 58, 61, 63],
];

const LEVEL_SCALE: [u8; 6] = [40, 45, 51, 57, 64, 72];
const QP_C: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

fn rem6(qp: i32) -> usize {
    (((qp % 6) + 6) % 6) as usize
}

impl Cabac {
    fn bypass_bits(&mut self, n: i32) -> i32 {
        let low_u = self.low as u32;
        let avail = 16
            - (if low_u == 0 {
                32
            } else {
                low_u.trailing_zeros()
            }) as i32;
        let r = (self.range as u64) << 17;
        let (x, advanced);
        if n < avail {
            x = (self.low as u64) << n;
            advanced = false;
        } else {
            let fill = (self.b(self.pos) << 9) + (self.b(self.pos + 1) << 1) - 0xFFFF;
            let v = ((self.low as i64) << avail) + fill as i64;
            x = (v as u64) << (n - avail);
            advanced = true;
        }
        if x < (r << n) {
            self.low = (x % r) as i32;
            if advanced {
                self.pos += 2;
            }
            (x / r) as i32
        } else {
            let mut ret = 0i32;
            for _ in 0..n {
                ret = (ret << 1) | self.bypass() as i32;
            }
            ret
        }
    }

    fn unary_prefix(&mut self, max: i32) -> i32 {
        let mut prefix = 0i32;
        while prefix < max {
            let low_u = self.low as u32;
            let avail = 16
                - (if low_u == 0 {
                    32
                } else {
                    low_u.trailing_zeros()
                }) as i32;
            let n = (avail - 1).min(max - prefix);
            let r = (self.range as u64) << 17;
            let x = (self.low as u64) << n;
            if n < 1 || x >= (r << n) {
                if self.bypass() == 0 {
                    return prefix;
                }
                prefix += 1;
                continue;
            }
            let q = x / r;
            let t = !q & ((1u64 << n) - 1);
            if t != 0 {
                let p = n - 1 - (63 - t.leading_zeros() as i32);
                let k = n - (p + 1);
                self.low = ((x >> k) - ((q >> k) * r)) as i32;
                return prefix + p;
            }
            self.low = (x - q * r) as i32;
            prefix += n;
        }
        prefix
    }
}

#[allow(clippy::too_many_arguments)]
fn hls_residual_coding(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x0: i32,
    y0: i32,
    log2_trafo_size: i32,
    scan_idx: usize,
    c_idx: usize,
) -> HevcResult<()> {
    let mut transform_skip_flag = false;
    let mut explicit_rdpcm_flag = false;
    let mut explicit_rdpcm_dir_flag = 0i32;

    let mut last_significant_coeff_x: i32;
    let mut last_significant_coeff_y: i32;
    let mut n_end: i32;
    let mut num_coeff: i32;
    let mut greater1_ctx = 1i32;
    let mut num_last_subset: i32;
    let max_xy: i32;
    let mut col_limit: i32;
    let mut clear_rows: i32;
    let mut x_cg_last_sig: i32;
    let mut y_cg_last_sig: i32;

    let scan_x_cg: &[u8];
    let scan_y_cg: &[u8];
    let scan_x_off: &[u8];
    let scan_y_off: &[u8];

    let stride = cur.frame.linesize[c_idx];
    let hshift = sps.hshift[c_idx];
    let vshift = sps.vshift[c_idx];
    let dst_off = ((y0 >> vshift) as usize) * stride + ((x0 >> hshift) as usize);

    let mut coeffs = [0i16; MAX_TB_SIZE * MAX_TB_SIZE];
    let mut significant_coeff_group_flag = [[0u8; 8]; 8];

    let trafo_size = 1usize << log2_trafo_size;
    let pred_mode_intra = if c_idx == 0 {
        lc.tu.intra_pred_mode
    } else {
        lc.tu.intra_pred_mode_c
    };

    let mut qp;
    let mut shift = 0i32;
    let mut add = 0i32;
    let mut scale = 0i32;
    let mut scale_m = 16i32;
    let mut dc_scale = 16i32;
    let mut scale_matrix: Option<&[u8; 64]> = None;


    if !lc.cu.cu_transquant_bypass_flag {
        let qp_y = lc.qp_y;
        if pps.transform_skip_enabled_flag
            && log2_trafo_size <= pps.log2_max_transform_skip_block_size
        {
            transform_skip_flag = lc.transform_skip_flag_decode(c_idx);
        }
        if c_idx == 0 {
            qp = qp_y + sps.qp_bd_offset;
        } else {
            let offset = if c_idx == 1 {
                pps.pps_cb_qp_offset + lc.sh.slice_cb_qp_offset + lc.tu.cu_qp_offset_cb
            } else {
                pps.pps_cr_qp_offset + lc.sh.slice_cr_qp_offset + lc.tu.cu_qp_offset_cr
            };
            let qp_i = clip3(-sps.qp_bd_offset, 57, qp_y + offset);
            if sps.chroma_format_idc == 1 {
                if qp_i < 30 {
                    qp = qp_i;
                } else if qp_i > 43 {
                    qp = qp_i - 6;
                } else {
                    qp = QP_C[(qp_i - 30) as usize];
                }
            } else if qp_i > 51 {
                qp = 51;
            } else {
                qp = qp_i;
            }
            qp += sps.qp_bd_offset;
        }
        shift = sps.bit_depth + log2_trafo_size - 5;
        add = 1 << (shift - 1);
        scale = (LEVEL_SCALE[rem6(qp)] as i32) << (qp / 6);
        if sps.scaling_list_enabled && !(transform_skip_flag && log2_trafo_size > 2) {
            let sl = if pps.pps_scaling_list_data_present_flag {
                &pps.scaling_list
            } else {
                &sps.scaling_list
            };
            let mut matrix_id = if lc.cu.pred_mode != MODE_INTRA { 1 } else { 0 };
            matrix_id = 3 * matrix_id + c_idx;
            scale_matrix = Some(&sl.sl[(log2_trafo_size - 2) as usize][matrix_id]);
            if log2_trafo_size >= 4 {
                dc_scale = sl.sl_dc[(log2_trafo_size - 4) as usize][matrix_id] as i32;
            }
        }
    } else {
        qp = 0;
        let _ = qp;
        shift = 0;
        add = 0;
        scale = 0;
        dc_scale = 0;
    }

    if lc.cu.pred_mode == MODE_INTER
        && sps.explicit_rdpcm_enabled
        && (transform_skip_flag || lc.cu.cu_transquant_bypass_flag)
    {
        explicit_rdpcm_flag = lc.explicit_rdpcm_flag_decode(c_idx);
        if explicit_rdpcm_flag {
            explicit_rdpcm_dir_flag = lc.explicit_rdpcm_dir_flag_decode(c_idx);
        }
    }

    {
        let log2_size = log2_trafo_size;
        let max = (log2_size << 1) - 1;
        let (ctx_offset, ctx_shift) = if c_idx == 0 {
            (
                3 * (log2_size - 2) + ((log2_size - 1) >> 2),
                (log2_size + 1) >> 2,
            )
        } else {
            (15, log2_size - 2)
        };
        let mut i = 0;
        while i < max
            && lc.get_cabac(
                LAST_SIGNIFICANT_COEFF_X_PREFIX_OFFSET
                    + (i >> ctx_shift) as usize
                    + ctx_offset as usize,
            ) != 0
        {
            i += 1;
        }
        last_significant_coeff_x = i;
        i = 0;
        while i < max
            && lc.get_cabac(
                LAST_SIGNIFICANT_COEFF_Y_PREFIX_OFFSET
                    + (i >> ctx_shift) as usize
                    + ctx_offset as usize,
            ) != 0
        {
            i += 1;
        }
        last_significant_coeff_y = i;
    }

    if last_significant_coeff_x > 3 {
        let prefix = last_significant_coeff_x;
        let length = (prefix >> 1) - 1;
        let mut value = lc.bypass() as i32;
        for _ in 1..length {
            value = (value << 1) | lc.bypass() as i32;
        }
        last_significant_coeff_x = (1 << ((prefix >> 1) - 1)) * (2 + (prefix & 1)) + value;
    }
    if last_significant_coeff_y > 3 {
        let prefix = last_significant_coeff_y;
        let length = (prefix >> 1) - 1;
        let mut value = lc.bypass() as i32;
        for _ in 1..length {
            value = (value << 1) | lc.bypass() as i32;
        }
        last_significant_coeff_y = (1 << ((prefix >> 1) - 1)) * (2 + (prefix & 1)) + value;
    }

    if scan_idx == SCAN_VERT {
        std::mem::swap(&mut last_significant_coeff_x, &mut last_significant_coeff_y);
    }
    x_cg_last_sig = last_significant_coeff_x >> 2;
    y_cg_last_sig = last_significant_coeff_y >> 2;

    match scan_idx {
        SCAN_DIAG => {
            let last_x_c = (last_significant_coeff_x & 3) as usize;
            let last_y_c = (last_significant_coeff_y & 3) as usize;
            scan_x_off = &DIAG_SCAN4X4_X;
            scan_y_off = &DIAG_SCAN4X4_Y;
            num_coeff = DIAG_SCAN4X4_INV[last_y_c][last_x_c] as i32;
            if trafo_size == 4 {
                scan_x_cg = &SCAN_1X1;
                scan_y_cg = &SCAN_1X1;
            } else if trafo_size == 8 {
                num_coeff +=
                    (DIAG_SCAN2X2_INV[y_cg_last_sig as usize][x_cg_last_sig as usize] as i32) << 4;
                scan_x_cg = &DIAG_SCAN2X2_X;
                scan_y_cg = &DIAG_SCAN2X2_Y;
            } else if trafo_size == 16 {
                num_coeff +=
                    (DIAG_SCAN4X4_INV[y_cg_last_sig as usize][x_cg_last_sig as usize] as i32) << 4;
                scan_x_cg = &DIAG_SCAN4X4_X;
                scan_y_cg = &DIAG_SCAN4X4_Y;
            } else {
                num_coeff +=
                    (DIAG_SCAN8X8_INV[y_cg_last_sig as usize][x_cg_last_sig as usize] as i32) << 4;
                scan_x_cg = &DIAG_SCAN8X8_X;
                scan_y_cg = &DIAG_SCAN8X8_Y;
            }
        }
        SCAN_HORIZ => {
            scan_x_cg = &HORIZ_SCAN2X2_X;
            scan_y_cg = &HORIZ_SCAN2X2_Y;
            scan_x_off = &HORIZ_SCAN4X4_X;
            scan_y_off = &HORIZ_SCAN4X4_Y;
            num_coeff = HORIZ_SCAN8X8_INV[last_significant_coeff_y as usize]
                [last_significant_coeff_x as usize] as i32;
        }
        _ => {
            scan_x_cg = &HORIZ_SCAN2X2_Y;
            scan_y_cg = &HORIZ_SCAN2X2_X;
            scan_x_off = &HORIZ_SCAN4X4_Y;
            scan_y_off = &HORIZ_SCAN4X4_X;
            num_coeff = HORIZ_SCAN8X8_INV[last_significant_coeff_x as usize]
                [last_significant_coeff_y as usize] as i32;
        }
    }
    num_coeff += 1;
    num_last_subset = (num_coeff - 1) >> 4;

    let max_xy_tmp = last_significant_coeff_x.max(last_significant_coeff_y);
    max_xy = max_xy_tmp;
    col_limit = last_significant_coeff_x + last_significant_coeff_y + 4;
    if max_xy_tmp < 4 {
        col_limit = col_limit.min(4);
    } else if max_xy_tmp < 8 {
        col_limit = col_limit.min(8);
    } else if max_xy_tmp < 12 {
        col_limit = col_limit.min(24);
    }

    clear_rows = trafo_size as i32;
    if !lc.cu.cu_transquant_bypass_flag
        && !transform_skip_flag
        && !(lc.cu.pred_mode == MODE_INTRA && c_idx == 0 && log2_trafo_size == 2)
        && max_xy == 0
    {
        clear_rows = 0;
    }
    if clear_rows != 0 {
        for v in coeffs.iter_mut().take((clear_rows as usize) * trafo_size) {
            *v = 0;
        }
    }

    let mut i = num_last_subset;
    while i >= 0 {
        let mut implicit_non_zero_coeff = false;
        let mut prev_sig = 0i32;
        let offset = i << 4;
        let mut significant_coeff_flag_idx = [0u8; 16];
        let mut nb_significant_coeff_flag = 0usize;

        let x_cg = scan_x_cg[i as usize] as i32;
        let y_cg = scan_y_cg[i as usize] as i32;

        if i < num_last_subset && i > 0 {
            let mut ctx_cg = 0i32;
            if x_cg < (1 << (log2_trafo_size - 2)) - 1 {
                ctx_cg += significant_coeff_group_flag[(x_cg + 1) as usize][y_cg as usize] as i32;
            }
            if y_cg < (1 << (log2_trafo_size - 2)) - 1 {
                ctx_cg += significant_coeff_group_flag[x_cg as usize][(y_cg + 1) as usize] as i32;
            }
            let inc = ctx_cg.min(1) + if c_idx > 0 { 2 } else { 0 };
            significant_coeff_group_flag[x_cg as usize][y_cg as usize] =
                (lc.get_cabac(SIGNIFICANT_COEFF_GROUP_FLAG_OFFSET + inc as usize) != 0) as u8;
            implicit_non_zero_coeff = true;
        } else {
            significant_coeff_group_flag[x_cg as usize][y_cg as usize] =
                ((x_cg == x_cg_last_sig && y_cg == y_cg_last_sig) || (x_cg == 0 && y_cg == 0))
                    as u8;
        }

        let last_scan_pos = num_coeff - offset - 1;

        if i == num_last_subset {
            n_end = last_scan_pos - 1;
            significant_coeff_flag_idx[0] = last_scan_pos as u8;
            nb_significant_coeff_flag = 1;
        } else {
            n_end = 15;
        }

        if x_cg < ((1 << log2_trafo_size) - 1) >> 2 {
            prev_sig = significant_coeff_group_flag[(x_cg + 1) as usize][y_cg as usize] as i32;
        }
        if y_cg < ((1 << log2_trafo_size) - 1) >> 2 {
            prev_sig +=
                (significant_coeff_group_flag[x_cg as usize][(y_cg + 1) as usize] as i32) << 1;
        }

        if significant_coeff_group_flag[x_cg as usize][y_cg as usize] != 0 && n_end >= 0 {
            const CTX_IDX_MAP: [[u8; 5 * 16]; 3] = [
                [
                    0, 2, 1, 6, 3, 4, 7, 6, 4, 5, 7, 8, 5, 8, 8, 8, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 2, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 0, 0, 0, 2, 2, 1, 2,
                    1, 0, 2, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                    2, 2,
                ],
                [
                    0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0,
                    0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0,
                    2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                    2, 2,
                ],
                [
                    0, 2, 6, 7, 1, 3, 6, 7, 4, 4, 8, 8, 5, 5, 8, 8, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0,
                    0, 0, 0, 0, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 2, 2, 2,
                    1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                    2, 2,
                ],
            ];
            let ctx_idx_map_p: &[u8];
            let mut scf_offset = 0i32;
            let nb0;
            if sps.transform_skip_context_enabled
                && (transform_skip_flag || lc.cu.cu_transquant_bypass_flag)
            {
                ctx_idx_map_p = &CTX_IDX_MAP[scan_idx][4 * 16..];
                scf_offset = if c_idx == 0 { 40 } else { 14 + 27 };
            } else {
                if c_idx != 0 {
                    scf_offset = 27;
                }
                if log2_trafo_size == 2 {
                    ctx_idx_map_p = &CTX_IDX_MAP[scan_idx][0..];
                } else {
                    ctx_idx_map_p = &CTX_IDX_MAP[scan_idx][((prev_sig + 1) << 4) as usize..];
                    if c_idx == 0 {
                        if x_cg > 0 || y_cg > 0 {
                            scf_offset += 3;
                        }
                        if log2_trafo_size == 3 {
                            scf_offset += if scan_idx == SCAN_DIAG { 9 } else { 15 };
                        } else {
                            scf_offset += 21;
                        }
                    } else if log2_trafo_size == 3 {
                        scf_offset += 9;
                    } else {
                        scf_offset += 12;
                    }
                }
            }
            nb0 = nb_significant_coeff_flag;
            let mut n = n_end;
            while n > 0 {
                let inc = ctx_idx_map_p[n as usize] as i32 + scf_offset;
                let sig = lc.get_cabac(SIGNIFICANT_COEFF_FLAG_OFFSET + inc as usize) != 0;
                significant_coeff_flag_idx[nb_significant_coeff_flag] = n as u8;
                nb_significant_coeff_flag += sig as usize;
                n -= 1;
            }
            if nb_significant_coeff_flag != nb0 {
                implicit_non_zero_coeff = false;
            }
            if !implicit_non_zero_coeff {
                if sps.transform_skip_context_enabled
                    && (transform_skip_flag || lc.cu.cu_transquant_bypass_flag)
                {
                    scf_offset = if c_idx == 0 { 42 } else { 16 + 27 };
                } else if i == 0 {
                    scf_offset = if c_idx == 0 { 0 } else { 27 };
                } else {
                    scf_offset = 2 + scf_offset;
                }
                significant_coeff_flag_idx[nb_significant_coeff_flag] = 0;
                nb_significant_coeff_flag += (lc
                    .get_cabac(SIGNIFICANT_COEFF_FLAG_OFFSET + scf_offset as usize)
                    != 0) as usize;
            } else {
                significant_coeff_flag_idx[nb_significant_coeff_flag] = 0;
                nb_significant_coeff_flag += 1;
            }
        }

        n_end = nb_significant_coeff_flag as i32;

        if n_end != 0 {
            let mut c_rice_param = 0i32;
            let mut first_greater1_coeff_idx: i32 = -1;
            let mut coeff_abs_level_greater1_flag = [0u8; 8];
            let mut coeff_sign_flag: u16;
            let mut sum_abs = 0i32;
            let sign_hidden;
            let mut gt1_mask = 0u32;
            let mut ctx_set = if i > 0 && c_idx == 0 { 2 } else { 0 };

            if i != num_last_subset && greater1_ctx == 0 {
                ctx_set += 1;
            }
            greater1_ctx = 1;
            let last_nz_pos_in_cg = significant_coeff_flag_idx[0];

            let m_end = if n_end > 8 { 8 } else { n_end };
            for m in 0..m_end as usize {
                let mut inc = (ctx_set << 2) + greater1_ctx;
                if c_idx > 0 {
                    inc += 16;
                }
                let flag = lc.get_cabac(COEFF_ABS_LEVEL_GREATER1_FLAG_OFFSET + inc as usize) as u8;
                coeff_abs_level_greater1_flag[m] = flag;
                gt1_mask |= (flag as u32) << m;
                let inc2 = if (greater1_ctx as u32).wrapping_sub(1) < 2 {
                    1
                } else {
                    0
                };
                greater1_ctx = (greater1_ctx + inc2) & (flag as i32 - 1);
            }
            if gt1_mask != 0 {
                first_greater1_coeff_idx = gt1_mask.trailing_zeros() as i32;
            }
            let first_nz_pos_in_cg = significant_coeff_flag_idx[n_end as usize - 1];

            if lc.cu.cu_transquant_bypass_flag
                || (lc.cu.pred_mode == MODE_INTRA
                    && sps.implicit_rdpcm_enabled
                    && transform_skip_flag
                    && (pred_mode_intra == 10 || pred_mode_intra == 26))
                || explicit_rdpcm_flag
            {
                sign_hidden = false;
            } else {
                sign_hidden = last_nz_pos_in_cg as i32 - first_nz_pos_in_cg as i32 >= 4;
            }

            if first_greater1_coeff_idx != -1 {
                let mut inc = ctx_set;
                if c_idx > 0 {
                    inc += 4;
                }
                coeff_abs_level_greater1_flag[first_greater1_coeff_idx as usize] +=
                    lc.get_cabac(COEFF_ABS_LEVEL_GREATER2_FLAG_OFFSET + inc as usize) as u8;
            }
            let nb_sign = nb_significant_coeff_flag;
            let sign_bits = if !pps.sign_data_hiding_flag || !sign_hidden {
                nb_sign
            } else {
                nb_sign - 1
            };
            let raw = if sign_bits > 2 {
                lc.cabac.as_mut().unwrap().bypass_bits(sign_bits as i32) as u16
            } else {
                let mut ret = 0u16;
                for _ in 0..sign_bits {
                    ret = (ret << 1) | lc.bypass() as u16;
                }
                ret
            };
            coeff_sign_flag = raw << (16 - sign_bits);

            for m in 0..n_end as usize {
                let n = significant_coeff_flag_idx[m];
                let x_c = (x_cg << 2) + scan_x_off[n as usize] as i32;
                let y_c = (y_cg << 2) + scan_y_off[n as usize] as i32;
                let mut trans_coeff_level: i64;
                if m < 8 {
                    trans_coeff_level = 1 + coeff_abs_level_greater1_flag[m] as i64;
                    if trans_coeff_level
                        == if m as i32 == first_greater1_coeff_idx {
                            3
                        } else {
                            2
                        }
                    {
                        let last_coeff_abs_level_remaining =
                            coeff_abs_level_remaining_decode(lc, c_rice_param);
                        trans_coeff_level += last_coeff_abs_level_remaining as i64;
                        if trans_coeff_level > (3i64 << c_rice_param) {
                            c_rice_param = if sps.persistent_rice_adaptation_enabled {
                                c_rice_param + 1
                            } else {
                                (c_rice_param + 1).min(4)
                            };
                        }
                    }
                } else {
                    let last_coeff_abs_level_remaining =
                        coeff_abs_level_remaining_decode(lc, c_rice_param);
                    trans_coeff_level = 1 + last_coeff_abs_level_remaining as i64;
                    if trans_coeff_level > (3i64 << c_rice_param) {
                        c_rice_param = if sps.persistent_rice_adaptation_enabled {
                            c_rice_param + 1
                        } else {
                            (c_rice_param + 1).min(4)
                        };
                    }
                }
                if pps.sign_data_hiding_flag && sign_hidden {
                    sum_abs += trans_coeff_level as i32;
                    if n == first_nz_pos_in_cg && (sum_abs & 1) != 0 {
                        trans_coeff_level = -trans_coeff_level;
                    }
                }
                let sign = -((coeff_sign_flag >> 15) as i64);
                trans_coeff_level = (trans_coeff_level ^ sign) - sign;
                coeff_sign_flag <<= 1;
                if !lc.cu.cu_transquant_bypass_flag {
                    if sps.scaling_list_enabled && !(transform_skip_flag && log2_trafo_size > 2) {
                        if y_c != 0 || x_c != 0 || log2_trafo_size < 4 {
                            let pos = match log2_trafo_size {
                                3 => (y_c << 3) + x_c,
                                4 => ((y_c >> 1) << 3) + (x_c >> 1),
                                5 => ((y_c >> 2) << 3) + (x_c >> 2),
                                _ => (y_c << 2) + x_c,
                            } as usize;
                            scale_m = scale_matrix.map(|s| s[pos] as i32).unwrap_or(16);
                        } else {
                            scale_m = dc_scale;
                        }
                    }
                    let v =
                        (trans_coeff_level * scale as i64 * scale_m as i64 + add as i64) >> shift;
                    trans_coeff_level = v.clamp(-32768, 32767);
                }
                coeffs[(y_c * trafo_size as i32 + x_c) as usize] = trans_coeff_level as i16;
            }
        }
        i -= 1;
    }

    if lc.cu.cu_transquant_bypass_flag {
        if explicit_rdpcm_flag
            || (sps.implicit_rdpcm_enabled && (pred_mode_intra == 10 || pred_mode_intra == 26))
        {
            let mode = if sps.implicit_rdpcm_enabled {
                (pred_mode_intra == 26) as i32
            } else {
                explicit_rdpcm_dir_flag
            };
            transform_rdpcm(&mut coeffs, log2_trafo_size, mode);
        }
    } else if transform_skip_flag {
        if sps.transform_skip_rotation_enabled
            && log2_trafo_size == 2
            && lc.cu.pred_mode == MODE_INTRA
        {
            for i in 0..8 {
                coeffs.swap(i, 16 - i - 1);
            }
        }
        dequant(&mut coeffs, log2_trafo_size, sps.bit_depth);
        if explicit_rdpcm_flag
            || (sps.implicit_rdpcm_enabled
                && lc.cu.pred_mode == MODE_INTRA
                && (pred_mode_intra == 10 || pred_mode_intra == 26))
        {
            let mode = if explicit_rdpcm_flag {
                explicit_rdpcm_dir_flag
            } else {
                (pred_mode_intra == 26) as i32
            };
            transform_rdpcm(&mut coeffs, log2_trafo_size, mode);
        }
    } else if lc.cu.pred_mode == MODE_INTRA && c_idx == 0 && log2_trafo_size == 2 {
        transform_4x4_luma(&mut coeffs, sps.bit_depth);
    } else if max_xy == 0 {
        idct_dc(&mut coeffs, log2_trafo_size, sps.bit_depth);
    } else {
        idct(&mut coeffs, log2_trafo_size, col_limit, sps.bit_depth);
    }

    add_residual(
        &mut cur.frame.data[c_idx],
        dst_off,
        stride,
        &coeffs,
        trafo_size,
        sps.bit_depth,
    );
    Ok(())
}

fn coeff_abs_level_remaining_decode(lc: &mut DecodeState, rc_rice_param: i32) -> i32 {
    let cabac = lc.cabac.as_mut().unwrap();
    let prefix = cabac.unary_prefix(31);
    let mut suffix = 0i32;
    if prefix < 3 {
        if rc_rice_param > 2 {
            suffix = cabac.bypass_bits(rc_rice_param);
        } else {
            for _ in 0..rc_rice_param {
                suffix = (suffix << 1) | cabac.bypass() as i32;
            }
        }
        (prefix << rc_rice_param) + suffix
    } else {
        let prefix_minus3 = prefix - 3;
        if prefix == 31 || prefix_minus3 + rc_rice_param > 22 {
            return 0;
        }
        let k = prefix_minus3 + rc_rice_param;
        if k > 16 {
            suffix = cabac.bypass_bits(16) << (k - 16);
            suffix |= cabac.bypass_bits(k - 16);
        } else if k > 2 {
            suffix = cabac.bypass_bits(k);
        } else {
            for _ in 0..k {
                suffix = (suffix << 1) | cabac.bypass() as i32;
            }
        }
        (((1 << prefix_minus3) + 3 - 1) << rc_rice_param) + suffix
    }
}

// ===========================================================================
// Inverse transforms (hevc/dsp_template.c)
// ===========================================================================

#[inline]
fn clip_int16(x: i32) -> i16 {
    x.clamp(-32768, 32767) as i16
}

#[inline]
fn scale_coeff(x: i32, add: i32, shift: u32) -> i16 {
    clip_int16((x + add) >> shift)
}

fn tr4_raw(src: &[i16], base: usize, sstep: usize) -> [i32; 4] {
    let s = |i: usize| src[base + i * sstep] as i32;
    let e0 = 64 * s(0) + 64 * s(2);
    let e1 = 64 * s(0) - 64 * s(2);
    let o0 = 83 * s(1) + 36 * s(3);
    let o1 = 36 * s(1) - 83 * s(3);
    [e0 + o0, e1 + o1, e1 - o1, e0 - o0]
}

fn tr8_raw(src: &[i16], base: usize, sstep: usize, end: usize) -> [i32; 8] {
    let mut o = [0i32; 4];
    for (i, oi) in o.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 1;
        while j < end {
            acc += TRANSFORM[4 * j][i] as i32 * src[base + j * sstep] as i32;
            j += 2;
        }
        *oi = acc;
    }
    let e = tr4_raw(src, base, 2 * sstep);
    let mut out = [0i32; 8];
    for i in 0..4 {
        out[i] = e[i] + o[i];
        out[7 - i] = e[i] - o[i];
    }
    out
}

fn tr16_raw(src: &[i16], base: usize, sstep: usize, end: usize) -> [i32; 16] {
    let mut o = [0i32; 8];
    for (i, oi) in o.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 1;
        while j < end {
            acc += TRANSFORM[2 * j][i] as i32 * src[base + j * sstep] as i32;
            j += 2;
        }
        *oi = acc;
    }
    let e = tr8_raw(src, base, 2 * sstep, 8);
    let mut out = [0i32; 16];
    for i in 0..8 {
        out[i] = e[i] + o[i];
        out[15 - i] = e[i] - o[i];
    }
    out
}

fn tr32_raw(src: &[i16], base: usize, sstep: usize, end: usize) -> [i32; 32] {
    let mut o = [0i32; 16];
    for (i, oi) in o.iter_mut().enumerate() {
        let mut acc = 0i32;
        let mut j = 1;
        while j < end {
            acc += TRANSFORM[j][i] as i32 * src[base + j * sstep] as i32;
            j += 2;
        }
        *oi = acc;
    }
    let e = tr16_raw(src, base, 2 * sstep, end / 2);
    let mut out = [0i32; 32];
    for i in 0..16 {
        out[i] = e[i] + o[i];
        out[31 - i] = e[i] - o[i];
    }
    out
}

fn idct(
    coeffs: &mut [i16; MAX_TB_SIZE * MAX_TB_SIZE],
    log2_size: i32,
    col_limit: i32,
    bit_depth: i32,
) {
    let h = 1usize << log2_size;
    let mut shift: u32 = 7;
    let mut add: i32 = 1 << (shift - 1);
    let limit = col_limit.min(h as i32);
    let mut limit2 = (col_limit + 4).min(h as i32);
    for i in 0..h {
        let out = match h {
            4 => {
                let a = tr4_raw(coeffs, i, h);
                a.to_vec()
            }
            8 => tr8_raw(coeffs, i, h, limit2.max(0) as usize).to_vec(),
            16 => tr16_raw(coeffs, i, h, limit2.max(0) as usize).to_vec(),
            _ => tr32_raw(coeffs, i, h, limit2.max(0) as usize).to_vec(),
        };
        for k in 0..h {
            coeffs[i + k * h] = scale_coeff(out[k], add, shift);
        }
        if limit2 < h as i32 && i % 4 == 0 && i != 0 {
            limit2 -= 4;
        }
    }
    shift = (20 - bit_depth) as u32;
    add = 1 << (shift - 1);
    for i in 0..h {
        let base = i * h;
        let out = match h {
            4 => tr4_raw(coeffs, base, 1).to_vec(),
            8 => tr8_raw(coeffs, base, 1, limit.max(0) as usize).to_vec(),
            16 => tr16_raw(coeffs, base, 1, limit.max(0) as usize).to_vec(),
            _ => tr32_raw(coeffs, base, 1, limit.max(0) as usize).to_vec(),
        };
        for k in 0..h {
            coeffs[base + k] = scale_coeff(out[k], add, shift);
        }
    }
}

fn idct_dc(coeffs: &mut [i16; MAX_TB_SIZE * MAX_TB_SIZE], log2_size: i32, bit_depth: i32) {
    let h = 1usize << log2_size;
    let shift: u32 = (14 - bit_depth) as u32;
    let add = 1 << (shift - 1);
    let coeff = ((((coeffs[0] as i32) + 1) >> 1) + add) >> shift;
    for j in 0..h {
        for i in 0..h {
            coeffs[i + j * h] = coeff as i16;
        }
    }
}

fn transform_4x4_luma(coeffs: &mut [i16; MAX_TB_SIZE * MAX_TB_SIZE], bit_depth: i32) {
    let mut shift: u32 = 7;
    let mut add = 1 << (shift - 1);
    for i in 0..4 {
        let s = [coeffs[i], coeffs[i + 4], coeffs[i + 8], coeffs[i + 12]];
        let d = tr4x4_luma_raw(&s);
        for k in 0..4 {
            coeffs[i + k * 4] = scale_coeff(d[k], add, shift);
        }
    }
    shift = (20 - bit_depth) as u32;
    add = 1 << (shift - 1);
    for i in 0..4 {
        let s = [
            coeffs[i * 4],
            coeffs[i * 4 + 1],
            coeffs[i * 4 + 2],
            coeffs[i * 4 + 3],
        ];
        let d = tr4x4_luma_raw(&s);
        for k in 0..4 {
            coeffs[i * 4 + k] = scale_coeff(d[k], add, shift);
        }
    }
}

fn tr4x4_luma_raw(s: &[i16; 4]) -> [i32; 4] {
    let s0 = s[0] as i32;
    let s1 = s[1] as i32;
    let s2 = s[2] as i32;
    let s3 = s[3] as i32;
    let c0 = s0 + s2;
    let c1 = s2 + s3;
    let c2 = s0 - s3;
    let c3 = 74 * s1;
    [
        29 * c0 + 55 * c1 + c3,
        55 * c2 - 29 * c1 + c3,
        74 * (s0 - s2 + s3),
        55 * c0 + 29 * c2 - c3,
    ]
}

fn dequant(coeffs: &mut [i16; MAX_TB_SIZE * MAX_TB_SIZE], log2_size: i32, bit_depth: i32) {
    let shift = 15 - bit_depth - log2_size;
    let size = 1usize << log2_size;
    if bit_depth <= 9 || shift > 0 {
        let offset = 1 << (shift - 1);
        for y in 0..size {
            for x in 0..size {
                let idx = y * size + x;
                coeffs[idx] = (((coeffs[idx] as i32) + offset) >> shift) as i16;
            }
        }
    } else if bit_depth > 10 && shift < 0 {
        for y in 0..size {
            for x in 0..size {
                let idx = y * size + x;
                coeffs[idx] = (((coeffs[idx] as u16) as i32) << (-shift)) as i16;
            }
        }
    }
}

/// `transform_rdpcm` (hevc/dsp_template.c): residual DPCM, in place.
fn transform_rdpcm(
    coeffs: &mut [i16; MAX_TB_SIZE * MAX_TB_SIZE],
    log2_size: i32,
    mode: i32,
) {
    let size = 1usize << log2_size;
    if mode != 0 {
        // Vertical: each row accumulates the row above it.
        for y in 1..size {
            for x in 0..size {
                let v = coeffs[y * size + x].wrapping_add(coeffs[(y - 1) * size + x]);
                coeffs[y * size + x] = v;
            }
        }
    } else {
        // Horizontal: each row accumulates left to right.
        for y in 0..size {
            for x in 1..size {
                let v = coeffs[y * size + x].wrapping_add(coeffs[y * size + x - 1]);
                coeffs[y * size + x] = v;
            }
        }
    }
}

fn add_residual(
    plane: &mut [Pixel],
    off: usize,
    stride: usize,
    coeffs: &[i16; MAX_TB_SIZE * MAX_TB_SIZE],
    size: usize,
    bit_depth: i32,
) {
    for y in 0..size {
        for x in 0..size {
            let p = off + y * stride + x;
            if p < plane.len() {
                plane[p] = clip_pixel_bd(
                    plane[p] as i32 + coeffs[y * size + x] as i32,
                    bit_depth,
                );
            }
        }
    }
}

/// Test hook: run the inverse transform on a coefficient block.
#[doc(hidden)]
pub fn debug_idct(coeffs: &[i16], log2_size: i32, col_limit: i32) -> Vec<i16> {
    let mut c = [0i16; MAX_TB_SIZE * MAX_TB_SIZE];
    c[..coeffs.len()].copy_from_slice(coeffs);
    idct(&mut c, log2_size, col_limit, 8);
    c[..(1usize << log2_size) * (1usize << log2_size)].to_vec()
}

/// Test hook: 4x4 luma DST.
#[doc(hidden)]
pub fn debug_dst4(coeffs: &[i16; 16]) -> [i16; 16] {
    let mut c = [0i16; MAX_TB_SIZE * MAX_TB_SIZE];
    c[..16].copy_from_slice(coeffs);
    transform_4x4_luma(&mut c, 8);
    let mut out = [0i16; 16];
    out.copy_from_slice(&c[..16]);
    out
}

/// Test hook: one intra angular prediction block.
#[doc(hidden)]
pub fn debug_angular(size: usize, mode: u8, c_idx: usize, top: &[i32], left: &[i32]) -> Vec<u8> {
    let mut plane = vec![0u16; size * size];
    pred_angular(&mut plane, c_idx, 0, size, size, top, left, mode, 8);
    plane.iter().map(|&p| p as u8).collect()
}

/// Test hook: list parsed NAL units.
#[doc(hidden)]
pub fn debug_nals(data: &[u8]) -> Vec<(u32, u32, usize)> {
    parse_nals(data)
        .iter()
        .map(|n| (n.nal_unit_type, n.nuh_layer_id, n.data.len()))
        .collect()
}
#[doc(hidden)]
pub fn debug_cabac(data: &[u8], states: &mut [u8; 199], n: usize) -> Vec<u8> {
    let mut c = Cabac::init(data).unwrap();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(c.get(&mut states[i % 199]));
    }
    out
}

/// Test hook: CABAC bypass/unary decoding modes.
#[doc(hidden)]
pub fn debug_cabac_mode(data: &[u8], states: &mut [u8; 199], n: usize, mode: u32) -> Vec<i32> {
    let mut c = Cabac::init(data).unwrap();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let v = match mode {
            0 => c.get(&mut states[i % 199]) as i32,
            1 => c.bypass() as i32,
            2 => c.bypass_sign(-1),
            3 => c.bypass_bits((i % 7) as i32 + 1),
            _ => c.unary_prefix(31),
        };
        out.push(v);
    }
    out
}

// ===========================================================================
// Deblocking (hevc/filter.c + h26x/h2656_deblock_template.c)
// ===========================================================================

const DEFAULT_INTRA_TC_OFFSET: i32 = 2;
const MAX_QP: i32 = 51;

const TC_TABLE: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];
const BETA_TABLE: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];

fn chroma_tc(pps: &Pps, sps: &Sps, qp_y: i32, c_idx: usize, tc_offset: i32) -> i32 {
    let offset = if c_idx == 1 {
        pps.pps_cb_qp_offset
    } else {
        pps.pps_cr_qp_offset
    };
    let qp_i = clip3(0, 57, qp_y + offset);
    let qp = if sps.chroma_format_idc == 1 {
        if qp_i < 30 {
            qp_i
        } else if qp_i > 43 {
            qp_i - 6
        } else {
            QP_C[(qp_i - 30) as usize]
        }
    } else {
        clip3(0, 51, qp_i)
    };
    let idxt = clip3(0, 53, qp + DEFAULT_INTRA_TC_OFFSET + tc_offset);
    TC_TABLE[idxt as usize] as i32
}

#[inline]
fn tc_calc(qp: i32, bs: i32, tc_offset: i32) -> i32 {
    let idx = clip3(
        0,
        MAX_QP + DEFAULT_INTRA_TC_OFFSET,
        qp + DEFAULT_INTRA_TC_OFFSET * (bs - 1) + (tc_offset & -2),
    );
    TC_TABLE[idx as usize] as i32
}

#[allow(clippy::too_many_arguments)]
fn lf_luma_strong(
    plane: &mut [Pixel],
    pos: isize,
    xs: isize,
    ys: isize,
    tc: i32,
    tc2: i32,
    tc3: i32,
    no_p: bool,
    no_q: bool,
    bit_depth: i32,
) {
    for d in 0..4isize {
        let idx = |k: isize| (pos + k * xs + d * ys) as usize;
        let p3 = plane[idx(-4)] as i32;
        let p2 = plane[idx(-3)] as i32;
        let p1 = plane[idx(-2)] as i32;
        let p0 = plane[idx(-1)] as i32;
        let q0 = plane[idx(0)] as i32;
        let q1 = plane[idx(1)] as i32;
        let q2 = plane[idx(2)] as i32;
        let q3 = plane[idx(3)] as i32;
        if !no_p {
            plane[idx(-1)] = clip_pixel_bd(
                p0 + clip3(
                    -tc3,
                    tc3,
                    ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0,
                ),
                bit_depth,
            );
            plane[idx(-2)] = clip_pixel_bd(
                p1 + clip3(-tc2, tc2, ((p2 + p1 + p0 + q0 + 2) >> 2) - p1),
                bit_depth,
            );
            plane[idx(-3)] = clip_pixel_bd(
                p2 + clip3(-tc, tc, ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2),
                bit_depth,
            );
        }
        if !no_q {
            plane[idx(0)] = clip_pixel_bd(
                q0 + clip3(
                    -tc3,
                    tc3,
                    ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0,
                ),
                bit_depth,
            );
            plane[idx(1)] = clip_pixel_bd(
                q1 + clip3(-tc2, tc2, ((p0 + q0 + q1 + q2 + 2) >> 2) - q1),
                bit_depth,
            );
            plane[idx(2)] = clip_pixel_bd(
                q2 + clip3(-tc, tc, ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) - q2),
                bit_depth,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lf_luma_weak(
    plane: &mut [Pixel],
    pos: isize,
    xs: isize,
    ys: isize,
    tc: i32,
    _beta: i32,
    no_p: bool,
    no_q: bool,
    nd_p: i32,
    nd_q: i32,
    bit_depth: i32,
) {
    let tc_2 = tc >> 1;
    for d in 0..4isize {
        let idx = |k: isize| (pos + k * xs + d * ys) as usize;
        let p2 = plane[idx(-3)] as i32;
        let p1 = plane[idx(-2)] as i32;
        let p0 = plane[idx(-1)] as i32;
        let q0 = plane[idx(0)] as i32;
        let q1 = plane[idx(1)] as i32;
        let q2 = plane[idx(2)] as i32;
        let mut delta0 = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
        if delta0.abs() < 10 * tc {
            delta0 = clip3(-tc, tc, delta0);
            if !no_p {
                plane[idx(-1)] = clip_pixel_bd(p0 + delta0, bit_depth);
            }
            if !no_q {
                plane[idx(0)] = clip_pixel_bd(q0 - delta0, bit_depth);
            }
            if !no_p && nd_p > 1 {
                let deltap1 = clip3(-tc_2, tc_2, (((p2 + p0 + 1) >> 1) - p1 + delta0) >> 1);
                plane[idx(-2)] = clip_pixel_bd(p1 + deltap1, bit_depth);
            }
            if !no_q && nd_q > 1 {
                let deltaq1 = clip3(-tc_2, tc_2, (((q2 + q0 + 1) >> 1) - q1 - delta0) >> 1);
                plane[idx(1)] = clip_pixel_bd(q1 + deltaq1, bit_depth);
            }
        }
    }
}

fn lf_chroma_weak(
    plane: &mut [Pixel],
    pos: isize,
    xs: isize,
    ys: isize,
    size: i32,
    tc: i32,
    no_p: bool,
    no_q: bool,
    bit_depth: i32,
) {
    for d in 0..size as isize {
        let idx = |k: isize| (pos + k * xs + d * ys) as usize;
        let p1 = plane[idx(-2)] as i32;
        let p0 = plane[idx(-1)] as i32;
        let q0 = plane[idx(0)] as i32;
        let q1 = plane[idx(1)] as i32;
        let delta0 = clip3(-tc, tc, (((q0 - p0) * 4) + p1 - q1 + 4) >> 3);
        if !no_p {
            plane[idx(-1)] = clip_pixel_bd(p0 + delta0, bit_depth);
        }
        if !no_q {
            plane[idx(0)] = clip_pixel_bd(q0 - delta0, bit_depth);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hevc_loop_filter_luma(
    plane: &mut [Pixel],
    pos: isize,
    xs: isize,
    ys: isize,
    beta_in: i32,
    tc_in: [i32; 2],
    no_p: [bool; 2],
    no_q: [bool; 2],
    bit_depth: i32,
) {
    let beta = beta_in << (bit_depth - 8);
    for j in 0..2isize {
        let off = j * 4 * ys;
        let g = |k: isize, d: isize| plane[(pos + off + k * xs + d * ys) as usize] as i32;
        let dp0 = (g(-3, 0) - 2 * g(-2, 0) + g(-1, 0)).abs();
        let dq0 = (g(2, 0) - 2 * g(1, 0) + g(0, 0)).abs();
        let dp3 = (g(-3, 3) - 2 * g(-2, 3) + g(-1, 3)).abs();
        let dq3 = (g(2, 3) - 2 * g(1, 3) + g(0, 3)).abs();
        let d0 = dp0 + dq0;
        let d3 = dp3 + dq3;
        let tc = tc_in[j as usize] << (bit_depth - 8);
        if d0 + d3 < beta {
            let beta_3 = beta >> 3;
            let beta_2 = beta >> 2;
            let tc25 = (tc * 5 + 1) >> 1;
            if (g(-4, 0) - g(-1, 0)).abs() + (g(3, 0) - g(0, 0)).abs() < beta_3
                && (g(-1, 0) - g(0, 0)).abs() < tc25
                && (g(-4, 3) - g(-1, 3)).abs() + (g(3, 3) - g(0, 3)).abs() < beta_3
                && (g(-1, 3) - g(0, 3)).abs() < tc25
                && (d0 << 1) < beta_2
                && (d3 << 1) < beta_2
            {
                let tc2 = tc << 1;
                lf_luma_strong(
                    plane,
                    pos + off,
                    xs,
                    ys,
                    tc2,
                    tc2,
                    tc2,
                    no_p[j as usize],
                    no_q[j as usize],
                    bit_depth,
                );
            } else {
                let mut nd_p = 1;
                let mut nd_q = 1;
                if dp0 + dp3 < ((beta + (beta >> 1)) >> 3) {
                    nd_p = 2;
                }
                if dq0 + dq3 < ((beta + (beta >> 1)) >> 3) {
                    nd_q = 2;
                }
                lf_luma_weak(
                    plane,
                    pos + off,
                    xs,
                    ys,
                    tc,
                    beta,
                    no_p[j as usize],
                    no_q[j as usize],
                    nd_p,
                    nd_q,
                    bit_depth,
                );
            }
        }
    }
}

fn hevc_loop_filter_chroma(
    plane: &mut [Pixel],
    pos: isize,
    xs: isize,
    ys: isize,
    tc_in: [i32; 2],
    no_p: [bool; 2],
    no_q: [bool; 2],
    bit_depth: i32,
) {
    for j in 0..2isize {
        let tc = tc_in[j as usize] << (bit_depth - 8);
        if tc > 0 {
            lf_chroma_weak(
                plane,
                pos + j * 4 * ys,
                xs,
                ys,
                4,
                tc,
                no_p[j as usize],
                no_q[j as usize],
                bit_depth,
            );
        }
    }
}

fn get_pcm(sps: &Sps, is_pcm: &[u8], x: i32, y: i32) -> u8 {
    if x < 0 || y < 0 {
        return 2;
    }
    let log2_min_pu_size = sps.log2_min_cb_size - 1;
    let x_pu = x >> log2_min_pu_size;
    let y_pu = y >> log2_min_pu_size;
    if x_pu >= sps.min_pu_width || y_pu >= sps.min_pu_height {
        return 2;
    }
    is_pcm[(y_pu * sps.min_pu_width + x_pu) as usize]
}

fn deblocking_filter_ctb(cur: &mut CurPic, pps: &Pps, sps: &Sps, x0: i32, y0: i32) {
    let log2_ctb_size = sps.log2_ctb_size;
    let ctb_size = 1 << log2_ctb_size;
    let ctb = (x0 >> log2_ctb_size) + (y0 >> log2_ctb_size) * sps.ctb_width;
    let cur_tc_offset = cur.deblock[ctb as usize].tc_offset;
    let cur_beta_offset = cur.deblock[ctb as usize].beta_offset;
    let (left_tc_offset, left_beta_offset) = if x0 != 0 {
        (
            cur.deblock[ctb as usize - 1].tc_offset,
            cur.deblock[ctb as usize - 1].beta_offset,
        )
    } else {
        (0, 0)
    };
    let mut x_end = (x0 + ctb_size).min(sps.width);
    let y_end = (y0 + ctb_size).min(sps.height);
    let x_end2 = if x_end != sps.width { x_end - 8 } else { x_end };
    let bs_width = ((sps.width >> 2) + 1) as usize;
    let pcmf =
        (sps.pcm_enabled && sps.pcm.loop_filter_disabled) || pps.transquant_bypass_enable_flag;

    for y in (y0..y_end).step_by(8) {
        let mut tc_offset = cur_tc_offset;
        let mut beta_offset = cur_beta_offset;
        let mut x = if x0 != 0 { x0 } else { 8 };
        while x < x_end {
            let bs0 = cur.vertical_bs[((x + y * bs_width as i32) >> 2) as usize] as i32;
            let bs1 = cur.vertical_bs[((x + (y + 4) * bs_width as i32) >> 2) as usize] as i32;
            if bs0 != 0 || bs1 != 0 {
                let qp =
                    (get_qpy(sps, &cur.qp_y_tab, x - 1, y) + get_qpy(sps, &cur.qp_y_tab, x, y) + 1)
                        >> 1;
                let beta = BETA_TABLE[clip3(0, MAX_QP, qp + beta_offset) as usize] as i32;
                let tc = [
                    if bs0 != 0 {
                        tc_calc(qp, bs0, tc_offset)
                    } else {
                        0
                    },
                    if bs1 != 0 {
                        tc_calc(qp, bs1, tc_offset)
                    } else {
                        0
                    },
                ];
                let mut no_p = [false; 2];
                let mut no_q = [false; 2];
                if pcmf {
                    no_p[0] = get_pcm(sps, &cur.is_pcm, x - 1, y) != 0;
                    no_p[1] = get_pcm(sps, &cur.is_pcm, x - 1, y + 4) != 0;
                    no_q[0] = get_pcm(sps, &cur.is_pcm, x, y) != 0;
                    no_q[1] = get_pcm(sps, &cur.is_pcm, x, y + 4) != 0;
                }
                let stride = cur.frame.linesize[0];
                let pos = (y as usize * stride + x as usize) as isize;
                hevc_loop_filter_luma(
                    &mut cur.frame.data[0],
                    pos,
                    1,
                    stride as isize,
                    beta,
                    tc,
                    no_p,
                    no_q,
                    sps.bit_depth,
                );
            }
            x += 8;
        }

        if y == 0 {
            continue;
        }

        let mut x = if x0 != 0 { x0 - 8 } else { 0 };
        while x < x_end2 {
            let bs0 = cur.horizontal_bs[((x + y * bs_width as i32) >> 2) as usize] as i32;
            let bs1 = cur.horizontal_bs[(((x + 4) + y * bs_width as i32) >> 2) as usize] as i32;
            if bs0 != 0 || bs1 != 0 {
                let qp =
                    (get_qpy(sps, &cur.qp_y_tab, x, y - 1) + get_qpy(sps, &cur.qp_y_tab, x, y) + 1)
                        >> 1;
                if x >= x0 {
                    tc_offset = cur_tc_offset;
                    beta_offset = cur_beta_offset;
                } else {
                    tc_offset = left_tc_offset;
                    beta_offset = left_beta_offset;
                }
                let beta = BETA_TABLE[clip3(0, MAX_QP, qp + beta_offset) as usize] as i32;
                let tc = [
                    if bs0 != 0 {
                        tc_calc(qp, bs0, tc_offset)
                    } else {
                        0
                    },
                    if bs1 != 0 {
                        tc_calc(qp, bs1, tc_offset)
                    } else {
                        0
                    },
                ];
                let mut no_p = [false; 2];
                let mut no_q = [false; 2];
                if pcmf {
                    no_p[0] = get_pcm(sps, &cur.is_pcm, x, y - 1) != 0;
                    no_p[1] = get_pcm(sps, &cur.is_pcm, x + 4, y - 1) != 0;
                    no_q[0] = get_pcm(sps, &cur.is_pcm, x, y) != 0;
                    no_q[1] = get_pcm(sps, &cur.is_pcm, x + 4, y) != 0;
                }
                let stride = cur.frame.linesize[0];
                let pos = (y as usize * stride + x as usize) as isize;
                hevc_loop_filter_luma(
                    &mut cur.frame.data[0],
                    pos,
                    stride as isize,
                    1,
                    beta,
                    tc,
                    no_p,
                    no_q,
                    sps.bit_depth,
                );
            }
            x += 8;
        }
    }

    if sps.chroma_format_idc != 0 {
        for chroma in 1..=2usize {
            let h = 1 << sps.hshift[chroma];
            let v = 1 << sps.vshift[chroma];
            let stride = cur.frame.linesize[chroma];
            for y in (y0..y_end).step_by((8 * v) as usize) {
                let mut x = if x0 != 0 { x0 } else { 8 * h };
                while x < x_end {
                    let bs0 = cur.vertical_bs[((x + y * bs_width as i32) >> 2) as usize] as i32;
                    let bs1 =
                        cur.vertical_bs[((x + (y + 4 * v) * bs_width as i32) >> 2) as usize] as i32;
                    if bs0 == 2 || bs1 == 2 {
                        let qp0 = (get_qpy(sps, &cur.qp_y_tab, x - 1, y)
                            + get_qpy(sps, &cur.qp_y_tab, x, y)
                            + 1)
                            >> 1;
                        let qp1 = (get_qpy(sps, &cur.qp_y_tab, x - 1, y + 4 * v)
                            + get_qpy(sps, &cur.qp_y_tab, x, y + 4 * v)
                            + 1)
                            >> 1;
                        let c_tc = [
                            if bs0 == 2 {
                                chroma_tc(pps, sps, qp0, chroma, cur_tc_offset)
                            } else {
                                0
                            },
                            if bs1 == 2 {
                                chroma_tc(pps, sps, qp1, chroma, cur_tc_offset)
                            } else {
                                0
                            },
                        ];
                        let mut no_p = [false; 2];
                        let mut no_q = [false; 2];
                        if pcmf {
                            no_p[0] = get_pcm(sps, &cur.is_pcm, x - 1, y) != 0;
                            no_p[1] = get_pcm(sps, &cur.is_pcm, x - 1, y + 4 * v) != 0;
                            no_q[0] = get_pcm(sps, &cur.is_pcm, x, y) != 0;
                            no_q[1] = get_pcm(sps, &cur.is_pcm, x, y + 4 * v) != 0;
                        }
                        let pos = ((y >> sps.vshift[chroma]) as usize * stride
                            + (x >> sps.hshift[chroma]) as usize)
                            as isize;
                        hevc_loop_filter_chroma(
                            &mut cur.frame.data[chroma],
                            pos,
                            1,
                            stride as isize,
                            c_tc,
                            no_p,
                            no_q,
                            sps.bit_depth,
                        );
                    }
                    x += 8 * h;
                }

                if y == 0 {
                    continue;
                }
                let mut x_end2c = x_end;
                if x_end != sps.width {
                    x_end2c = x_end - 8 * h;
                }
                let mut x = if x0 != 0 { x0 - 8 * h } else { 0 };
                while x < x_end2c {
                    let bs0 = cur.horizontal_bs[((x + y * bs_width as i32) >> 2) as usize] as i32;
                    let bs1 = cur.horizontal_bs[(((x + 4 * h) + y * bs_width as i32) >> 2) as usize]
                        as i32;
                    if bs0 == 2 || bs1 == 2 {
                        let off = if x >= x0 {
                            cur_tc_offset
                        } else {
                            left_tc_offset
                        };
                        let qp0 = if bs0 == 2 {
                            (get_qpy(sps, &cur.qp_y_tab, x, y - 1)
                                + get_qpy(sps, &cur.qp_y_tab, x, y)
                                + 1)
                                >> 1
                        } else {
                            0
                        };
                        let qp1 = if bs1 == 2 {
                            (get_qpy(sps, &cur.qp_y_tab, x + 4 * h, y - 1)
                                + get_qpy(sps, &cur.qp_y_tab, x + 4 * h, y)
                                + 1)
                                >> 1
                        } else {
                            0
                        };
                        let c_tc = [
                            if bs0 == 2 {
                                chroma_tc(pps, sps, qp0, chroma, off)
                            } else {
                                0
                            },
                            if bs1 == 2 {
                                chroma_tc(pps, sps, qp1, chroma, off)
                            } else {
                                0
                            },
                        ];
                        let mut no_p = [false; 2];
                        let mut no_q = [false; 2];
                        if pcmf {
                            no_p[0] = get_pcm(sps, &cur.is_pcm, x, y - 1) != 0;
                            no_p[1] = get_pcm(sps, &cur.is_pcm, x + 4 * h, y - 1) != 0;
                            no_q[0] = get_pcm(sps, &cur.is_pcm, x, y) != 0;
                            no_q[1] = get_pcm(sps, &cur.is_pcm, x + 4 * h, y) != 0;
                        }
                        let pos = ((y >> sps.vshift[chroma]) as usize * stride
                            + (x >> sps.hshift[chroma]) as usize)
                            as isize;
                        hevc_loop_filter_chroma(
                            &mut cur.frame.data[chroma],
                            pos,
                            stride as isize,
                            1,
                            c_tc,
                            no_p,
                            no_q,
                            sps.bit_depth,
                        );
                    }
                    x += 8 * h;
                }
            }
        }
    }
    let _ = &mut x_end;
}

// ===========================================================================
// Deblocking boundary strengths and filter scheduling
// ===========================================================================

fn mvf_equal(a: &MvField, b: &MvField) -> bool {
    a == b
}

fn boundary_strength(
    curr: &MvField,
    neigh: &MvField,
    cur_rpl: &[RefPicList; 2],
    neigh_rpl: &[RefPicList; 2],
) -> u8 {
    let pic = |rpl: &[RefPicList; 2], list: usize, idx: i8| -> Option<i32> {
        if idx < 0 {
            None
        } else {
            rpl[list].pocs.get(idx as usize).copied()
        }
    };
    if curr.pred_flag == PF_BI && neigh.pred_flag == PF_BI {
        // same L0 and L1
        if pic(cur_rpl, 0, curr.ref_idx[0]) == pic(neigh_rpl, 0, neigh.ref_idx[0])
            && pic(cur_rpl, 0, curr.ref_idx[0]) == pic(cur_rpl, 1, curr.ref_idx[1])
            && pic(neigh_rpl, 0, neigh.ref_idx[0]) == pic(neigh_rpl, 1, neigh.ref_idx[1])
        {
            if ((neigh.mv[0].x - curr.mv[0].x).abs() >= 4
                || (neigh.mv[0].y - curr.mv[0].y).abs() >= 4
                || (neigh.mv[1].x - curr.mv[1].x).abs() >= 4
                || (neigh.mv[1].y - curr.mv[1].y).abs() >= 4)
                && ((neigh.mv[1].x - curr.mv[0].x).abs() >= 4
                    || (neigh.mv[1].y - curr.mv[0].y).abs() >= 4
                    || (neigh.mv[0].x - curr.mv[1].x).abs() >= 4
                    || (neigh.mv[0].y - curr.mv[1].y).abs() >= 4)
            {
                return 1;
            }
            return 0;
        } else if pic(neigh_rpl, 0, neigh.ref_idx[0]) == pic(cur_rpl, 0, curr.ref_idx[0])
            && pic(neigh_rpl, 1, neigh.ref_idx[1]) == pic(cur_rpl, 1, curr.ref_idx[1])
        {
            if (neigh.mv[0].x - curr.mv[0].x).abs() >= 4
                || (neigh.mv[0].y - curr.mv[0].y).abs() >= 4
                || (neigh.mv[1].x - curr.mv[1].x).abs() >= 4
                || (neigh.mv[1].y - curr.mv[1].y).abs() >= 4
            {
                return 1;
            }
            return 0;
        } else if pic(neigh_rpl, 1, neigh.ref_idx[1]) == pic(cur_rpl, 0, curr.ref_idx[0])
            && pic(neigh_rpl, 0, neigh.ref_idx[0]) == pic(cur_rpl, 1, curr.ref_idx[1])
        {
            if (neigh.mv[1].x - curr.mv[0].x).abs() >= 4
                || (neigh.mv[1].y - curr.mv[0].y).abs() >= 4
                || (neigh.mv[0].x - curr.mv[1].x).abs() >= 4
                || (neigh.mv[0].y - curr.mv[1].y).abs() >= 4
            {
                return 1;
            }
            return 0;
        } else {
            return 1;
        }
    } else if curr.pred_flag != PF_BI && neigh.pred_flag != PF_BI {
        // 1 MV
        let (a, ref_a) = if curr.pred_flag & 1 != 0 {
            (curr.mv[0], pic(cur_rpl, 0, curr.ref_idx[0]))
        } else {
            (curr.mv[1], pic(cur_rpl, 1, curr.ref_idx[1]))
        };
        let (b, ref_b) = if neigh.pred_flag & 1 != 0 {
            (neigh.mv[0], pic(neigh_rpl, 0, neigh.ref_idx[0]))
        } else {
            (neigh.mv[1], pic(neigh_rpl, 1, neigh.ref_idx[1]))
        };
        if ref_a == ref_b {
            if (a.x - b.x).abs() >= 4 || (a.y - b.y).abs() >= 4 {
                return 1;
            }
            return 0;
        }
        return 1;
    }
    1
}

fn deblocking_boundary_strengths(
    lc: &DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x0: i32,
    y0: i32,
    log2_trafo_size: i32,
) {
    let log2_min_pu_size = sps.log2_min_cb_size - 1;
    let log2_min_tu_size = sps.log2_min_tb_size;
    let min_pu_width = sps.min_pu_width;
    let min_tu_width = sps.min_tb_width;
    let bs_width = ((sps.width >> 2) + 1) as usize;
    let ctb_rs = (y0 >> sps.log2_ctb_size) * sps.ctb_width + (x0 >> sps.log2_ctb_size);
    let ctb_ts = pps
        .ctb_addr_rs_to_ts
        .get(ctb_rs.max(0) as usize)
        .copied()
        .unwrap_or(ctb_rs)
        .max(0) as usize;
    let mvf_idx = ((y0 >> log2_min_pu_size) * min_pu_width + (x0 >> log2_min_pu_size)) as usize;
    let is_intra = cur
        .frame
        .tab_mvf
        .get(mvf_idx)
        .map(|m| m.pred_flag == PF_INTRA)
        .unwrap_or(true);

    let mut boundary_upper = y0 > 0 && (y0 & 7) == 0;
    if boundary_upper
        && ((!lc.sh.slice_loop_filter_across_slices_enabled_flag
            && lc.boundary_flags & BOUNDARY_UPPER_SLICE != 0
            && (y0 % (1 << sps.log2_ctb_size)) == 0)
            || (!pps.loop_filter_across_tiles_enabled_flag
                && lc.boundary_flags & BOUNDARY_UPPER_TILE != 0
                && (y0 % (1 << sps.log2_ctb_size)) == 0))
    {
        boundary_upper = false;
    }
    if boundary_upper {
        let cur_rpl_idx = cur.rpl_tab.get(ctb_ts).copied().unwrap_or(0) as usize;
        let neigh_rpl_idx = if lc.boundary_flags & BOUNDARY_UPPER_SLICE != 0 {
            let x_cb = x0 >> sps.log2_ctb_size;
            let y_cb = (y0 - 1) >> sps.log2_ctb_size;
            let rs = (y_cb * sps.ctb_width + x_cb).max(0) as usize;
            let ts = pps.ctb_addr_rs_to_ts.get(rs).copied().unwrap_or(rs as i32);
            cur.rpl_tab.get(ts.max(0) as usize).copied().unwrap_or(0) as usize
        } else {
            cur_rpl_idx
        };
        let same_rpl = neigh_rpl_idx == cur_rpl_idx;
        let yp_pu = (y0 - 1) >> log2_min_pu_size;
        let yq_pu = y0 >> log2_min_pu_size;
        let yp_tu = (y0 - 1) >> log2_min_tu_size;
        let yq_tu = y0 >> log2_min_tu_size;
        let mut i = 0;
        while i < (1 << log2_trafo_size) {
            let x_pu = (x0 + i) >> log2_min_pu_size;
            let x_tu = (x0 + i) >> log2_min_tu_size;
            let top = cur.frame.tab_mvf[(yp_pu * min_pu_width + x_pu) as usize];
            let curr = cur.frame.tab_mvf[(yq_pu * min_pu_width + x_pu) as usize];
            let top_cbf = cur.cbf_luma[(yp_tu * min_tu_width + x_tu) as usize];
            let curr_cbf = cur.cbf_luma[(yq_tu * min_tu_width + x_tu) as usize];
            let bs = if curr.pred_flag == PF_INTRA || top.pred_flag == PF_INTRA {
                2
            } else if curr_cbf != 0 || top_cbf != 0 {
                1
            } else if same_rpl && mvf_equal(&curr, &top) {
                0
            } else {
                boundary_strength(
                    &curr,
                    &top,
                    &cur.rpl[cur_rpl_idx.min(cur.rpl.len() - 1)],
                    &cur.rpl[neigh_rpl_idx.min(cur.rpl.len() - 1)],
                )
            };
            cur.horizontal_bs[(((x0 + i) + y0 * bs_width as i32) >> 2) as usize] = bs;
            i += 4;
        }
    }

    let mut boundary_left = x0 > 0 && (x0 & 7) == 0;
    if boundary_left
        && ((!lc.sh.slice_loop_filter_across_slices_enabled_flag
            && lc.boundary_flags & BOUNDARY_LEFT_SLICE != 0
            && (x0 % (1 << sps.log2_ctb_size)) == 0)
            || (!pps.loop_filter_across_tiles_enabled_flag
                && lc.boundary_flags & BOUNDARY_LEFT_TILE != 0
                && (x0 % (1 << sps.log2_ctb_size)) == 0))
    {
        boundary_left = false;
    }
    if boundary_left {
        let cur_rpl_idx = cur.rpl_tab.get(ctb_ts).copied().unwrap_or(0) as usize;
        let neigh_rpl_idx = if lc.boundary_flags & BOUNDARY_LEFT_SLICE != 0 {
            let x_cb = (x0 - 1) >> sps.log2_ctb_size;
            let y_cb = y0 >> sps.log2_ctb_size;
            let rs = (y_cb * sps.ctb_width + x_cb).max(0) as usize;
            let ts = pps.ctb_addr_rs_to_ts.get(rs).copied().unwrap_or(rs as i32);
            cur.rpl_tab.get(ts.max(0) as usize).copied().unwrap_or(0) as usize
        } else {
            cur_rpl_idx
        };
        let same_rpl = neigh_rpl_idx == cur_rpl_idx;
        let xp_pu = (x0 - 1) >> log2_min_pu_size;
        let xq_pu = x0 >> log2_min_pu_size;
        let xp_tu = (x0 - 1) >> log2_min_tu_size;
        let xq_tu = x0 >> log2_min_tu_size;
        let mut i = 0;
        while i < (1 << log2_trafo_size) {
            let y_pu = (y0 + i) >> log2_min_pu_size;
            let y_tu = (y0 + i) >> log2_min_tu_size;
            let left = cur.frame.tab_mvf[(y_pu * min_pu_width + xp_pu) as usize];
            let curr = cur.frame.tab_mvf[(y_pu * min_pu_width + xq_pu) as usize];
            let left_cbf = cur.cbf_luma[(y_tu * min_tu_width + xp_tu) as usize];
            let curr_cbf = cur.cbf_luma[(y_tu * min_tu_width + xq_tu) as usize];
            let bs = if curr.pred_flag == PF_INTRA || left.pred_flag == PF_INTRA {
                2
            } else if curr_cbf != 0 || left_cbf != 0 {
                1
            } else if same_rpl && mvf_equal(&curr, &left) {
                0
            } else {
                boundary_strength(
                    &curr,
                    &left,
                    &cur.rpl[cur_rpl_idx.min(cur.rpl.len() - 1)],
                    &cur.rpl[neigh_rpl_idx.min(cur.rpl.len() - 1)],
                )
            };
            cur.vertical_bs[((x0 + (y0 + i) * bs_width as i32) >> 2) as usize] = bs;
            i += 4;
        }
    }

    // TU-internal PU boundaries (inter only; intra blocks have no internal
    // prediction boundaries).
    if log2_trafo_size > log2_min_pu_size && !is_intra {
        let mut j = 8;
        while j < (1 << log2_trafo_size) {
            let yp_pu = (y0 + j - 1) >> log2_min_pu_size;
            let yq_pu = (y0 + j) >> log2_min_pu_size;
            let mut i = 0;
            while i < (1 << log2_trafo_size) {
                let x_pu = (x0 + i) >> log2_min_pu_size;
                let top = cur.frame.tab_mvf[(yp_pu * min_pu_width + x_pu) as usize];
                let curr = cur.frame.tab_mvf[(yq_pu * min_pu_width + x_pu) as usize];
                let bs = if mvf_equal(&curr, &top) {
                    0
                } else {
                    boundary_strength(&curr, &top, &cur.ref_pic_list, &cur.ref_pic_list)
                };
                cur.horizontal_bs[(((x0 + i) + (y0 + j) * bs_width as i32) >> 2) as usize] = bs;
                i += 4;
            }
            j += 8;
        }
        let mut j = 0;
        while j < (1 << log2_trafo_size) {
            let y_pu = (y0 + j) >> log2_min_pu_size;
            let mut i = 8;
            while i < (1 << log2_trafo_size) {
                let xp_pu = (x0 + i - 1) >> log2_min_pu_size;
                let xq_pu = (x0 + i) >> log2_min_pu_size;
                let left = cur.frame.tab_mvf[(y_pu * min_pu_width + xp_pu) as usize];
                let curr = cur.frame.tab_mvf[(y_pu * min_pu_width + xq_pu) as usize];
                let bs = if mvf_equal(&curr, &left) {
                    0
                } else {
                    boundary_strength(&curr, &left, &cur.ref_pic_list, &cur.ref_pic_list)
                };
                cur.vertical_bs[(((x0 + i) + (y0 + j) * bs_width as i32) >> 2) as usize] = bs;
                i += 8;
            }
            j += 4;
        }
    }
}

fn hls_filter(
    lc: &DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x: i32,
    y: i32,
    ctb_size: i32,
) {
    deblocking_filter_ctb(cur, pps, sps, x, y);
    let _ = ctb_size;
}

fn hls_filters(
    cur: &mut CurPic,
    lc: &DecodeState,
    pps: &Pps,
    sps: &Sps,
    x_ctb: i32,
    y_ctb: i32,
    ctb_size: i32,
) {
    let x_end = x_ctb >= sps.width - ctb_size;
    let y_end = y_ctb >= sps.height - ctb_size;
    if y_ctb != 0 && x_ctb != 0 {
        hls_filter(
            lc,
            cur,
            pps,
            sps,
            x_ctb - ctb_size,
            y_ctb - ctb_size,
            ctb_size,
        );
    }
    if y_ctb != 0 && x_end {
        hls_filter(lc, cur, pps, sps, x_ctb, y_ctb - ctb_size, ctb_size);
    }
    if x_ctb != 0 && y_end {
        hls_filter(lc, cur, pps, sps, x_ctb - ctb_size, y_ctb, ctb_size);
    }
}

// ===========================================================================
// SAO (hevc/filter.c sao_filter_CTB + h26x/h2656_sao_template.c)
// ===========================================================================

fn sao_filter_frame(cur: &mut CurPic, sps: &Sps, pps: Option<&Pps>) {
    if !sps.sao_enabled {
        return;
    }
    let src = cur.frame.data.clone();
    let ctb_size = 1usize << sps.log2_ctb_size;
    let shift = sps.bit_depth - 5;
    for ctb_rs in 0..(sps.ctb_width * sps.ctb_height) as usize {
        let x_ctb = ctb_rs % sps.ctb_width as usize;
        let y_ctb = ctb_rs / sps.ctb_width as usize;
        let sao = cur.sao[ctb_rs];
        for c_idx in 0..3usize {
            match sao.type_idx[c_idx] {
                SAO_BAND => {
                    let mut offset_table = [0i32; 32];
                    for k in 0..4 {
                        offset_table[((k as i32 + sao.band_position[c_idx]) & 31) as usize] =
                            sao.offset_val[c_idx][k + 1];
                    }
                    let stride = cur.frame.linesize[c_idx];
                    let ph = (sps.height >> sps.vshift[c_idx]) as usize;
                    let pw = (sps.width >> sps.hshift[c_idx]) as usize;
                    let x0 = x_ctb * (ctb_size >> sps.hshift[c_idx]);
                    let y0 = y_ctb * (ctb_size >> sps.vshift[c_idx]);
                    let width = ((ctb_size >> sps.hshift[c_idx]).min(pw - x0 as usize)) as usize;
                    let height = ((ctb_size >> sps.vshift[c_idx]).min(ph - y0 as usize)) as usize;
                    for yy in 0..height {
                        for xx in 0..width {
                            let p = (y0 as usize + yy) * stride + x0 as usize + xx;
                            let v = src[c_idx][p] as i32;
                            let band = ((v >> shift) & 31) as usize;
                            cur.frame.data[c_idx][p] =
                                clip_pixel_bd(v + offset_table[band], sps.bit_depth);
                        }
                    }
                }
                SAO_EDGE => {
                    const EDGE_IDX: [usize; 5] = [1, 2, 0, 3, 4];
                    const POS: [[[i32; 2]; 2]; 4] = [
                        [[-1, 0], [1, 0]],
                        [[0, -1], [0, 1]],
                        [[-1, -1], [1, 1]],
                        [[1, -1], [-1, 1]],
                    ];
                    let eo = sao.eo_class[c_idx] as usize;
                    let stride = cur.frame.linesize[c_idx];
                    let ph = (sps.height >> sps.vshift[c_idx]) as usize;
                    let pw = (sps.width >> sps.hshift[c_idx]) as usize;
                    let x0 = x_ctb * (ctb_size >> sps.hshift[c_idx]);
                    let y0 = y_ctb * (ctb_size >> sps.vshift[c_idx]);
                    let width = ((ctb_size >> sps.hshift[c_idx]).min(pw - x0 as usize)) as usize;
                    let height = ((ctb_size >> sps.vshift[c_idx]).min(ph - y0 as usize)) as usize;
                    for yy in 0..height {
                        for xx in 0..width {
                            let px = x0 + xx;
                            let py = y0 + yy;
                            if (eo != 1 && (px == 0 || px + 1 >= pw))
                                || (eo != 0 && (py == 0 || py + 1 >= ph))
                            {
                                continue;
                            }
                            let p = py * stride + px;
                            let a = (py as i32 + POS[eo][0][1]) as usize * stride
                                + (px as i32 + POS[eo][0][0]) as usize;
                            let b = (py as i32 + POS[eo][1][1]) as usize * stride
                                + (px as i32 + POS[eo][1][0]) as usize;
                            let v = src[c_idx][p] as i32;
                            let va = src[c_idx][a] as i32;
                            let vb = src[c_idx][b] as i32;
                            let diff0 = (v > va) as i32 - (v < va) as i32;
                            let diff1 = (v > vb) as i32 - (v < vb) as i32;
                            let offset = EDGE_IDX[(2 + diff0 + diff1) as usize];
                            cur.frame.data[c_idx][p] =
                                clip_pixel_bd(v + sao.offset_val[c_idx][offset], sps.bit_depth);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(pps) = pps {
        sao_restore_boundaries(cur, sps, pps, &src);
    }
}

/// Port of `sao_edge_restore_1` (h26x/h2656_sao_template.c) for the
/// whole-frame SAO: pixels on the frame side of a slice or tile edge that is
/// not filtered across are restored to their pre-SAO values.
fn sao_restore_boundaries(cur: &mut CurPic, sps: &Sps, pps: &Pps, src: &[Vec<Pixel>; 3]) {
    let ctb_size = 1usize << sps.log2_ctb_size;
    let ctb_w = sps.ctb_width as usize;
    let ctb_h = sps.ctb_height as usize;
    let no_tile_filter = pps.tiles_enabled_flag && !pps.loop_filter_across_tiles_enabled_flag;
    for ctb_rs in 0..(ctb_w * ctb_h) {
        let lfase = cur.filter_slice_edges[ctb_rs] != 0;
        if !(no_tile_filter || !lfase) {
            continue;
        }
        let x_ctb = ctb_rs % ctb_w;
        let y_ctb = ctb_rs / ctb_w;
        let ctb_ts = pps.ctb_addr_rs_to_ts.get(ctb_rs).copied().unwrap_or(0).max(0) as usize;
        let sao = cur.sao[ctb_rs];

        // Flags indicating unfilterable edges.
        let edges = [
            x_ctb == 0,
            y_ctb == 0,
            x_ctb == ctb_w - 1,
            y_ctb == ctb_h - 1,
        ];
        let mut vert_edge = [false; 2];
        let mut horiz_edge = [false; 2];
        let mut diag_edge = [false; 4];
        let mut left_tile_edge = false;
        let mut right_tile_edge = false;
        let mut up_tile_edge = false;
        let mut bottom_tile_edge = false;
        let tile_id = |rs: usize| -> i32 {
            let ts = pps.ctb_addr_rs_to_ts.get(rs).copied().unwrap_or(0).max(0) as usize;
            pps.tile_id.get(ts).copied().unwrap_or(0)
        };
        let cur_tile = pps.tile_id.get(ctb_ts).copied().unwrap_or(0);
        let slice_addr = |rs: usize| cur.tab_slice_address.get(rs).copied().unwrap_or(-1);
        if !edges[0] {
            left_tile_edge = no_tile_filter && cur_tile != tile_id(ctb_rs - 1);
            vert_edge[0] =
                (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs - 1)) || left_tile_edge;
        }
        if !edges[2] {
            right_tile_edge = no_tile_filter && cur_tile != tile_id(ctb_rs + 1);
            vert_edge[1] =
                (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs + 1)) || right_tile_edge;
        }
        if !edges[1] {
            up_tile_edge = no_tile_filter && cur_tile != tile_id(ctb_rs - ctb_w);
            horiz_edge[0] =
                (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs - ctb_w)) || up_tile_edge;
        }
        if !edges[3] {
            bottom_tile_edge = no_tile_filter && cur_tile != tile_id(ctb_rs + ctb_w);
            horiz_edge[1] =
                (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs + ctb_w)) || bottom_tile_edge;
        }
        if !edges[0] && !edges[1] {
            diag_edge[0] = (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs - 1 - ctb_w))
                || left_tile_edge
                || up_tile_edge;
        }
        if !edges[1] && !edges[2] {
            diag_edge[1] = (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs + 1 - ctb_w))
                || right_tile_edge
                || up_tile_edge;
        }
        if !edges[2] && !edges[3] {
            diag_edge[2] = (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs + 1 + ctb_w))
                || right_tile_edge
                || bottom_tile_edge;
        }
        if !edges[0] && !edges[3] {
            diag_edge[3] = (!lfase && slice_addr(ctb_rs) != slice_addr(ctb_rs - 1 + ctb_w))
                || left_tile_edge
                || bottom_tile_edge;
        }

        for c_idx in 0..3usize {
            if sao.type_idx[c_idx] != SAO_EDGE {
                continue;
            }
            let eo = sao.eo_class[c_idx] as usize;
            let x0 = (x_ctb * (ctb_size >> sps.hshift[c_idx])) as i32;
            let y0 = (y_ctb * (ctb_size >> sps.vshift[c_idx])) as i32;
            let pw = (sps.width >> sps.hshift[c_idx]) as i32;
            let ph = (sps.height >> sps.vshift[c_idx]) as i32;
            let mut width = ((ctb_size >> sps.hshift[c_idx]) as i32).min(pw - x0);
            let mut height = ((ctb_size >> sps.vshift[c_idx]) as i32).min(ph - y0);
            let mut init_x = 0;
            let mut init_y = 0;
            if eo != 1 {
                // SAO_EO_VERT
                if edges[0] {
                    init_x = 1;
                }
                if edges[2] {
                    width -= 1;
                }
            }
            if eo != 0 {
                // SAO_EO_HORIZ
                if edges[1] {
                    init_y = 1;
                }
                if edges[3] {
                    height -= 1;
                }
            }
            let save_upper_left = !diag_edge[0] && eo == 2 && !edges[0] && !edges[1];
            let save_upper_right = !diag_edge[1] && eo == 3 && !edges[1] && !edges[2];
            let save_lower_right = !diag_edge[2] && eo == 2 && !edges[2] && !edges[3];
            let save_lower_left = !diag_edge[3] && eo == 3 && !edges[0] && !edges[3];
            let stride = cur.frame.linesize[c_idx];
            let mut restore = |cur: &mut CurPic, px: i32, py: i32| {
                if px >= 0 && py >= 0 && px < pw && py < ph {
                    let p = py as usize * stride + px as usize;
                    cur.frame.data[c_idx][p] = src[c_idx][p];
                }
            };
            if vert_edge[0] && eo != 1 {
                for y in (init_y + save_upper_left as i32)..(height - save_lower_left as i32) {
                    restore(cur, x0, y0 + y);
                }
            }
            if vert_edge[1] && eo != 1 {
                for y in (init_y + save_upper_right as i32)..(height - save_lower_right as i32) {
                    restore(cur, x0 + width - 1, y0 + y);
                }
            }
            if horiz_edge[0] && eo != 0 {
                for x in (init_x + save_upper_left as i32)..(width - save_upper_right as i32) {
                    restore(cur, x0 + x, y0);
                }
            }
            if horiz_edge[1] && eo != 0 {
                for x in (init_x + save_lower_left as i32)..(width - save_lower_right as i32) {
                    restore(cur, x0 + x, y0 + height - 1);
                }
            }
            if diag_edge[0] && eo == 2 {
                restore(cur, x0, y0);
            }
            if diag_edge[1] && eo == 3 {
                restore(cur, x0 + width - 1, y0);
            }
            if diag_edge[2] && eo == 2 {
                restore(cur, x0 + width - 1, y0 + height - 1);
            }
            if diag_edge[3] && eo == 3 {
                restore(cur, x0, y0 + height - 1);
            }
        }
    }
}

// ===========================================================================
// Intra prediction (hevc/pred_template.c)
// ===========================================================================

#[inline]
fn rd(a: &[i32], i: isize) -> i32 {
    a[(i + 1) as usize]
}

#[inline]
fn wr(a: &mut [i32], i: isize, v: i32) {
    a[(i + 1) as usize] = v;
}

fn extend_ref(a: &mut [i32], start: isize, len: isize, val: i32) {
    for i in 0..len {
        wr(a, start + i, val);
    }
}

#[allow(clippy::too_many_arguments)]
fn intra_pred(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x0: i32,
    y0: i32,
    log2_size: i32,
    c_idx: usize,
) {
    let hshift = sps.hshift[c_idx];
    let vshift = sps.vshift[c_idx];
    let size = 1usize << log2_size;
    let size_in_luma_h = (size as i32) << hshift;
    let size_in_tbs_h = size_in_luma_h >> sps.log2_min_tb_size;
    let size_in_luma_v = (size as i32) << vshift;
    let size_in_tbs_v = size_in_luma_v >> sps.log2_min_tb_size;
    let x = x0 >> hshift;
    let y = y0 >> vshift;
    let x_tb = (x0 >> sps.log2_min_tb_size) & sps.tb_mask;
    let y_tb = (y0 >> sps.log2_min_tb_size) & sps.tb_mask;
    let spin = c_idx != 0 && size_in_tbs_v == 0 && ((2 * y0) & (1 << sps.log2_min_tb_size)) != 0;

    let cur_tb_addr = min_tb_addr_zs(pps, x_tb, y_tb, sps.tb_mask);

    let stride = cur.frame.linesize[c_idx];
    let src_off = (x as usize) + (y as usize) * stride;
    let plane = &cur.frame.data[c_idx];

    let mode = if c_idx != 0 {
        lc.tu.intra_pred_mode_c
    } else {
        lc.tu.intra_pred_mode
    };

    let cand_bottom_left = lc.na.cand_bottom_left
        && cur_tb_addr
            > min_tb_addr_zs(
                pps,
                x_tb - 1,
                (y_tb + size_in_tbs_v + spin as i32) & sps.tb_mask,
                sps.tb_mask,
            );
    let mut cand_left = lc.na.cand_left;
    let cand_up_left = lc.na.cand_up_left;
    let mut cand_up = lc.na.cand_up;
    let cand_up_right = lc.na.cand_up_right
        && !spin
        && cur_tb_addr
            > min_tb_addr_zs(
                pps,
                (x_tb + size_in_tbs_h) & sps.tb_mask,
                y_tb - 1,
                sps.tb_mask,
            );

    let bottom_left_size =
        ((y0 + 2 * size_in_luma_v).min(sps.height) - (y0 + size_in_luma_v)) >> vshift;
    let top_right_size =
        ((x0 + 2 * size_in_luma_h).min(sps.width) - (x0 + size_in_luma_h)) >> hshift;

    let mut left = [0i32; 2 * MAX_TB_SIZE + 16];
    let mut top = [0i32; 2 * MAX_TB_SIZE + 16];
    let mut filtered_left = [0i32; 2 * MAX_TB_SIZE + 16];
    let mut filtered_top = [0i32; 2 * MAX_TB_SIZE + 16];

    let pos = |dx: i32, dy: i32| -> i32 {
        let idx = src_off as isize + dx as isize + dy as isize * stride as isize;
        if idx >= 0 && (idx as usize) < plane.len() {
            plane[idx as usize] as i32
        } else {
            0
        }
    };

    if lc.na.cand_up_left {
        wr(&mut left, -1, pos(-1, -1));
        wr(&mut top, -1, pos(-1, -1));
    }
    if cand_up {
        for i in 0..size as isize {
            wr(&mut top, i, pos(i as i32, -1));
        }
    }
    if cand_up_right {
        for i in 0..size as isize {
            wr(
                &mut top,
                size as isize + i,
                pos((size as isize + i) as i32, -1),
            );
        }
        let val = rd(&top, size as isize + top_right_size as isize - 1);
        extend_ref(
            &mut top,
            size as isize + top_right_size as isize,
            size as isize - top_right_size as isize,
            val,
        );
    }
    if cand_left {
        for i in 0..size as isize {
            wr(&mut left, i, pos(-1, i as i32));
        }
    }
    if cand_bottom_left {
        for i in size as isize..(size as isize + bottom_left_size as isize) {
            wr(&mut left, i, pos(-1, i as i32));
        }
        let val = rd(&left, size as isize + bottom_left_size as isize - 1);
        extend_ref(
            &mut left,
            size as isize + bottom_left_size as isize,
            size as isize - bottom_left_size as isize,
            val,
        );
    }

    // Infer unavailable samples.
    if !cand_bottom_left {
        if cand_left {
            let v = rd(&left, size as isize - 1);
            extend_ref(&mut left, size as isize, size as isize, v);
        } else if cand_up_left {
            let v = rd(&left, -1);
            extend_ref(&mut left, 0, 2 * size as isize, v);
            cand_left = true;
        } else if cand_up {
            let v = rd(&top, 0);
            wr(&mut left, -1, v);
            extend_ref(&mut left, 0, 2 * size as isize, v);
            cand_up = true;
            cand_left = true;
        } else if cand_up_right {
            let v = rd(&top, size as isize);
            extend_ref(&mut top, 0, size as isize, v);
            wr(&mut left, -1, v);
            extend_ref(&mut left, 0, 2 * size as isize, v);
            cand_up = true;
            cand_left = true;
        } else {
            let v = 1 << (sps.bit_depth - 1);
            wr(&mut left, -1, v);
            extend_ref(&mut top, 0, 2 * size as isize, v);
            extend_ref(&mut left, 0, 2 * size as isize, v);
        }
    }
    if !cand_left {
        let v = rd(&left, size as isize);
        extend_ref(&mut left, 0, size as isize, v);
    }
    if !cand_up_left {
        let v = rd(&left, 0);
        wr(&mut left, -1, v);
    }
    if !cand_up {
        let v = rd(&left, -1);
        extend_ref(&mut top, 0, size as isize, v);
    }
    if !cand_up_right {
        let v = rd(&top, size as isize - 1);
        extend_ref(&mut top, size as isize, size as isize, v);
    }
    wr(&mut top, -1, rd(&left, -1));

    // Filtering process (skipped for 4x4, DC).
    let mut use_filtered_top = false;
    let mut use_filtered_left = false;
    if !sps.intra_smoothing_disabled && (c_idx == 0 || sps.chroma_format_idc == 3) {
        if mode != INTRA_DC && size != 4 {
            let thresh = [7, 1, 0][(log2_size - 3) as usize];
            let min_dist = (mode as i32 - 26).abs().min((mode as i32 - 10).abs());
            if min_dist > thresh {
                let threshold = 1 << (sps.bit_depth - 5);
                if sps.strong_intra_smoothing_enabled
                    && c_idx == 0
                    && log2_size == 5
                    && (rd(&top, -1) + rd(&top, 63) - 2 * rd(&top, 31)).abs() < threshold
                    && (rd(&left, -1) + rd(&left, 63) - 2 * rd(&left, 31)).abs() < threshold
                {
                    // Strong filter: top -> filtered_top, left modified in place.
                    let t0 = rd(&top, -1);
                    let t63 = rd(&top, 63);
                    wr(&mut filtered_top, -1, t0);
                    wr(&mut filtered_top, 63, t63);
                    for i in 0..63 {
                        wr(
                            &mut filtered_top,
                            i as isize,
                            ((64 - (i + 1)) as i32 * t0 + (i + 1) as i32 * t63 + 32) >> 6,
                        );
                    }
                    let l0 = rd(&left, -1);
                    let l63 = rd(&left, 63);
                    for i in 0..63 {
                        wr(
                            &mut left,
                            i as isize,
                            ((64 - (i + 1)) as i32 * l0 + (i + 1) as i32 * l63 + 32) >> 6,
                        );
                    }
                    use_filtered_top = true;
                } else {
                    ref_filter_3tap(
                        &mut filtered_left,
                        &mut filtered_top,
                        &left,
                        &top,
                        size as isize,
                    );
                    use_filtered_top = true;
                    use_filtered_left = true;
                }
            }
        }
    }
    let mut final_top = top;
    let mut final_left = left;
    if use_filtered_top {
        final_top = filtered_top;
    }
    if use_filtered_left {
        final_left = filtered_left;
    }
    let use_top: &[i32] = &final_top;
    let use_left: &[i32] = &final_left;

    let width = size;
    let bit_depth = sps.bit_depth;
    let mut dst = src_off;
    match mode {
        INTRA_PLANAR => {
            for yy in 0..size {
                for xx in 0..size {
                    let v = ((size as i32 - 1 - xx as i32) * rd(use_left, yy as isize)
                        + (xx as i32 + 1) * rd(use_top, size as isize)
                        + (size as i32 - 1 - yy as i32) * rd(use_top, xx as isize)
                        + (yy as i32 + 1) * rd(use_left, size as isize)
                        + size as i32)
                        >> (log2_size + 1);
                    cur.frame.data[c_idx][dst + xx] = pixel_trunc(v, bit_depth);
                }
                dst += stride;
            }
        }
        INTRA_DC => {
            let mut dc = size as i32;
            for i in 0..size {
                dc += rd(use_left, i as isize) + rd(use_top, i as isize);
            }
            dc >>= log2_size + 1;
            for yy in 0..size {
                for xx in 0..size {
                    cur.frame.data[c_idx][dst + xx] = pixel_trunc(dc, bit_depth);
                }
                dst += stride;
            }
            if c_idx == 0 && size < 32 {
                let p00 = (rd(use_left, 0) + 2 * dc + rd(use_top, 0) + 2) >> 2;
                cur.frame.data[c_idx][src_off] = pixel_trunc(p00, bit_depth);
                for xx in 1..size {
                    let v = (rd(use_top, xx as isize) + 3 * dc + 2) >> 2;
                    cur.frame.data[c_idx][src_off + xx] = pixel_trunc(v, bit_depth);
                }
                for yy in 1..size {
                    let v = (rd(use_left, yy as isize) + 3 * dc + 2) >> 2;
                    cur.frame.data[c_idx][src_off + yy * stride] = pixel_trunc(v, bit_depth);
                }
            }
        }
        _ => {
            pred_angular(
                &mut cur.frame.data[c_idx],
                c_idx,
                dst,
                stride,
                width,
                use_top,
                use_left,
                mode,
                bit_depth,
            );
        }
    }
}

fn ref_filter_3tap(
    filtered_left: &mut [i32],
    filtered_top: &mut [i32],
    left: &[i32],
    top: &[i32],
    size: isize,
) {
    let n = 2 * size;
    wr(filtered_left, n - 1, rd(left, n - 1));
    wr(filtered_top, n - 1, rd(top, n - 1));
    let mut i = n - 2;
    while i >= 0 {
        wr(
            filtered_left,
            i,
            (rd(left, i + 1) + 2 * rd(left, i) + rd(left, i - 1) + 2) >> 2,
        );
        i -= 1;
    }
    let v = (rd(left, 0) + 2 * rd(left, -1) + rd(top, 0) + 2) >> 2;
    wr(filtered_top, -1, v);
    wr(filtered_left, -1, v);
    let mut i = n - 2;
    while i >= 0 {
        wr(
            filtered_top,
            i,
            (rd(top, i + 1) + 2 * rd(top, i) + rd(top, i - 1) + 2) >> 2,
        );
        i -= 1;
    }
}

const INTRA_PRED_ANGLE: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9,
    -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];
const INV_ANGLE: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096,
];

#[allow(clippy::too_many_arguments)]
fn pred_angular(
    plane: &mut [Pixel],
    c_idx: usize,
    dst: usize,
    stride: usize,
    size: usize,
    top: &[i32],
    left: &[i32],
    mode: u8,
    bit_depth: i32,
) {
    let angle = INTRA_PRED_ANGLE[(mode - 2) as usize];
    let mut ref_tmp = [0i32; 3 * MAX_TB_SIZE + 8];
    let rt_base = size as isize;
    let rt_rd = |a: &[i32], i: isize| a[(rt_base + i) as usize];
    let mut rt_wr = |a: &mut [i32], i: isize, v: i32| a[(rt_base + i) as usize] = v;
    let last = (size as i32 * angle) >> 5;

    if mode >= 18 {
        let mut use_tmp = false;
        if angle < 0 && last < -1 {
            for x in (0..=size as isize).step_by(4) {
                for k in 0..4 {
                    let v = rd(top, x - 1 + k);
                    rt_wr(&mut ref_tmp, x + k, v);
                }
            }
            let inv = INV_ANGLE[(mode - 11) as usize];
            for x in last..=-1 {
                let idx = -1 + ((x * inv + 128) >> 8);
                let v = rd(left, idx as isize);
                rt_wr(&mut ref_tmp, x as isize, v);
            }
            use_tmp = true;
        }
        for yy in 0..size {
            let idx = ((yy as i32 + 1) * angle) >> 5;
            let fact = ((yy as i32 + 1) * angle) & 31;
            if fact != 0 {
                for xx in 0..size {
                    let a = if use_tmp {
                        rt_rd(&ref_tmp, (xx as i32 + idx + 1) as isize)
                    } else {
                        rd(top, (xx as i32 + idx) as isize)
                    };
                    let b = if use_tmp {
                        rt_rd(&ref_tmp, (xx as i32 + idx + 2) as isize)
                    } else {
                        rd(top, (xx as i32 + idx + 1) as isize)
                    };
                    let v = ((32 - fact) * a + fact * b + 16) >> 5;
                    plane[dst + yy * stride + xx] = pixel_trunc(v, bit_depth);
                }
            } else {
                for xx in 0..size {
                    let v = if use_tmp {
                        rt_rd(&ref_tmp, (xx as i32 + idx + 1) as isize)
                    } else {
                        rd(top, (xx as i32 + idx) as isize)
                    };
                    plane[dst + yy * stride + xx] = pixel_trunc(v, bit_depth);
                }
            }
        }
        if mode == 26 && c_idx == 0 && size < 32 {
            let t0 = rd(top, 0);
            let lmin1 = rd(left, -1);
            for yy in 0..size {
                let v = clip_pixel_bd(t0 + ((rd(left, yy as isize) - lmin1) >> 1), bit_depth);
                plane[dst + yy * stride] = v;
            }
        }
    } else {
        let mut use_tmp = false;
        if angle < 0 && last < -1 {
            for x in (0..=size as isize).step_by(4) {
                for k in 0..4 {
                    let v = rd(left, x - 1 + k);
                    rt_wr(&mut ref_tmp, x + k, v);
                }
            }
            let inv = INV_ANGLE[(mode - 11) as usize];
            for x in last..=-1 {
                let idx = -1 + ((x * inv + 128) >> 8);
                let v = rd(top, idx as isize);
                rt_wr(&mut ref_tmp, x as isize, v);
            }
            use_tmp = true;
        }
        for xx in 0..size {
            let idx = ((xx as i32 + 1) * angle) >> 5;
            let fact = ((xx as i32 + 1) * angle) & 31;
            if fact != 0 {
                for yy in 0..size {
                    let a = if use_tmp {
                        rt_rd(&ref_tmp, (yy as i32 + idx + 1) as isize)
                    } else {
                        rd(left, (yy as i32 + idx) as isize)
                    };
                    let b = if use_tmp {
                        rt_rd(&ref_tmp, (yy as i32 + idx + 2) as isize)
                    } else {
                        rd(left, (yy as i32 + idx + 1) as isize)
                    };
                    let v = ((32 - fact) * a + fact * b + 16) >> 5;
                    plane[dst + yy * stride + xx] = pixel_trunc(v, bit_depth);
                }
            } else {
                for yy in 0..size {
                    let v = if use_tmp {
                        rt_rd(&ref_tmp, (yy as i32 + idx + 1) as isize)
                    } else {
                        rd(left, (yy as i32 + idx) as isize)
                    };
                    plane[dst + yy * stride + xx] = pixel_trunc(v, bit_depth);
                }
            }
        }
        if mode == 10 && c_idx == 0 && size < 32 {
            let l0 = rd(left, 0);
            let tmin1 = rd(top, -1);
            for xx in 0..size {
                let v = clip_pixel_bd(l0 + ((rd(top, xx as isize) - tmin1) >> 1), bit_depth);
                plane[dst + xx] = v;
            }
        }
    }
}

// ===========================================================================
// CTU decoding (hevc/hevcdec.c)
// ===========================================================================

fn sample_ctb(tab: &[u8], stride: i32, x: i32, y: i32) -> u8 {
    let idx = (y * stride + x) as usize;
    tab.get(idx).copied().unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn hls_transform_unit(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x0: i32,
    y0: i32,
    x_base: i32,
    y_base: i32,
    cb_x_base: i32,
    cb_y_base: i32,
    log2_cb_size: i32,
    log2_trafo_size: i32,
    blk_idx: i32,
    cbf_luma: bool,
    cbf_cb: &[bool; 2],
    cbf_cr: &[bool; 2],
) -> HevcResult<()> {
    let log2_trafo_size_c = log2_trafo_size - sps.hshift[1];

    if lc.cu.pred_mode == MODE_INTRA {
        let trafo_size = 1 << log2_trafo_size;
        set_neighbour_available(lc, sps, x0, y0, trafo_size, trafo_size);
        intra_pred(lc, cur, pps, sps, x0, y0, log2_trafo_size, 0);
    }

    if cbf_luma || cbf_cb[0] || cbf_cr[0] {
        let mut scan_idx = SCAN_DIAG;
        let mut scan_idx_c = SCAN_DIAG;

        if pps.cu_qp_delta_enabled_flag && !lc.tu.is_cu_qp_delta_coded {
            lc.tu.cu_qp_delta = lc.cu_qp_delta_abs()?;
            if lc.tu.cu_qp_delta != 0 && lc.cu_qp_delta_sign_flag() == 1 {
                lc.tu.cu_qp_delta = -lc.tu.cu_qp_delta;
            }
            lc.tu.is_cu_qp_delta_coded = true;
            if lc.tu.cu_qp_delta < -(26 + sps.qp_bd_offset / 2)
                || lc.tu.cu_qp_delta > (25 + sps.qp_bd_offset / 2)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            set_qpy(lc, cur, pps, sps, cb_x_base, cb_y_base);
        }

        if lc.cu.pred_mode == MODE_INTRA && log2_trafo_size < 4 {
            if (6..=14).contains(&lc.tu.intra_pred_mode) {
                scan_idx = SCAN_VERT;
            } else if (22..=30).contains(&lc.tu.intra_pred_mode) {
                scan_idx = SCAN_HORIZ;
            }
            if (6..=14).contains(&lc.tu.intra_pred_mode_c) {
                scan_idx_c = SCAN_VERT;
            } else if (22..=30).contains(&lc.tu.intra_pred_mode_c) {
                scan_idx_c = SCAN_HORIZ;
            }
        }

        lc.tu.cross_pf = false;

        if cbf_luma {
            hls_residual_coding(lc, cur, pps, sps, x0, y0, log2_trafo_size, scan_idx, 0)?;
        }
        if sps.chroma_format_idc != 0 && (log2_trafo_size > 2 || sps.chroma_format_idc == 3) {
            if lc.cu.pred_mode == MODE_INTRA {
                let th = 1 << (log2_trafo_size_c + sps.hshift[1]);
                let tv = 1 << (log2_trafo_size_c + sps.vshift[1]);
                set_neighbour_available(lc, sps, x0, y0, th, tv);
                intra_pred(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, 1);
            }
            if cbf_cb[0] {
                hls_residual_coding(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, scan_idx_c, 1)?;
            }
            if lc.cu.pred_mode == MODE_INTRA {
                let th = 1 << (log2_trafo_size_c + sps.hshift[1]);
                let tv = 1 << (log2_trafo_size_c + sps.vshift[1]);
                set_neighbour_available(lc, sps, x0, y0, th, tv);
                intra_pred(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, 2);
            }
            if cbf_cr[0] {
                hls_residual_coding(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, scan_idx_c, 2)?;
            }
        } else if sps.chroma_format_idc != 0 && blk_idx == 3 {
            if lc.cu.pred_mode == MODE_INTRA {
                let th = 1 << (log2_trafo_size + 1);
                let tv = 1 << (log2_trafo_size + sps.vshift[1]);
                set_neighbour_available(lc, sps, x_base, y_base, th, tv);
                intra_pred(lc, cur, pps, sps, x_base, y_base, log2_trafo_size, 1);
            }
            if cbf_cb[0] {
                hls_residual_coding(
                    lc,
                    cur,
                    pps,
                    sps,
                    x_base,
                    y_base,
                    log2_trafo_size,
                    scan_idx_c,
                    1,
                )?;
            }
            if lc.cu.pred_mode == MODE_INTRA {
                let th = 1 << (log2_trafo_size + 1);
                let tv = 1 << (log2_trafo_size + sps.vshift[1]);
                set_neighbour_available(lc, sps, x_base, y_base, th, tv);
                intra_pred(lc, cur, pps, sps, x_base, y_base, log2_trafo_size, 2);
            }
            if cbf_cr[0] {
                hls_residual_coding(
                    lc,
                    cur,
                    pps,
                    sps,
                    x_base,
                    y_base,
                    log2_trafo_size,
                    scan_idx_c,
                    2,
                )?;
            }
        }
    } else if sps.chroma_format_idc != 0 && lc.cu.pred_mode == MODE_INTRA {
        if log2_trafo_size > 2 || sps.chroma_format_idc == 3 {
            let th = 1 << (log2_trafo_size_c + sps.hshift[1]);
            let tv = 1 << (log2_trafo_size_c + sps.vshift[1]);
            set_neighbour_available(lc, sps, x0, y0, th, tv);
            intra_pred(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, 1);
            intra_pred(lc, cur, pps, sps, x0, y0, log2_trafo_size_c, 2);
        } else if blk_idx == 3 {
            let th = 1 << (log2_trafo_size + 1);
            let tv = 1 << (log2_trafo_size + sps.vshift[1]);
            set_neighbour_available(lc, sps, x_base, y_base, th, tv);
            intra_pred(lc, cur, pps, sps, x_base, y_base, log2_trafo_size, 1);
            intra_pred(lc, cur, pps, sps, x_base, y_base, log2_trafo_size, 2);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hls_transform_tree(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x0: i32,
    y0: i32,
    x_base: i32,
    y_base: i32,
    cb_x_base: i32,
    cb_y_base: i32,
    log2_cb_size: i32,
    log2_trafo_size: i32,
    trafo_depth: i32,
    blk_idx: i32,
    base_cbf_cb: &[bool; 2],
    base_cbf_cr: &[bool; 2],
) -> HevcResult<()> {
    let mut cbf_cb = *base_cbf_cb;
    let mut cbf_cr = *base_cbf_cr;
    let mut cbf_luma = true;

    if lc.cu.intra_split_flag {
        if trafo_depth == 1 {
            lc.tu.intra_pred_mode = lc.pu.intra_pred_mode[blk_idx as usize];
            lc.tu.intra_pred_mode_c = lc.pu.intra_pred_mode_c[0];
            lc.tu.chroma_mode_c = lc.pu.chroma_mode_c[0];
        }
    } else {
        lc.tu.intra_pred_mode = lc.pu.intra_pred_mode[0];
        lc.tu.intra_pred_mode_c = lc.pu.intra_pred_mode_c[0];
        lc.tu.chroma_mode_c = lc.pu.chroma_mode_c[0];
    }

    let split_transform_flag;
    if log2_trafo_size <= sps.log2_max_trafo_size
        && log2_trafo_size > sps.log2_min_tb_size
        && trafo_depth < lc.cu.max_trafo_depth
        && !(lc.cu.intra_split_flag && trafo_depth == 0)
    {
        split_transform_flag = lc.split_transform_flag_decode(log2_trafo_size);
    } else {
        let inter_split = sps.max_transform_hierarchy_depth_inter == 0
            && lc.cu.pred_mode == MODE_INTER
            && lc.cu.part_mode != PART_2Nx2N
            && trafo_depth == 0;
        split_transform_flag = log2_trafo_size > sps.log2_max_trafo_size
            || (lc.cu.intra_split_flag && trafo_depth == 0)
            || inter_split;
    }

    if sps.chroma_format_idc != 0 && (log2_trafo_size > 2 || sps.chroma_format_idc == 3) {
        if trafo_depth == 0 || cbf_cb[0] {
            cbf_cb[0] = lc.cbf_cb_cr_decode(trafo_depth);
        }
        if trafo_depth == 0 || cbf_cr[0] {
            cbf_cr[0] = lc.cbf_cb_cr_decode(trafo_depth);
        }
    }

    if split_transform_flag {
        let trafo_size_split = 1 << (log2_trafo_size - 1);
        let x1 = x0 + trafo_size_split;
        let y1 = y0 + trafo_size_split;
        for (x, y, idx) in [(x0, y0, 0), (x1, y0, 1), (x0, y1, 2), (x1, y1, 3)] {
            hls_transform_tree(
                lc,
                cur,
                pps,
                sps,
                x,
                y,
                x0,
                y0,
                cb_x_base,
                cb_y_base,
                log2_cb_size,
                log2_trafo_size - 1,
                trafo_depth + 1,
                idx,
                &cbf_cb,
                &cbf_cr,
            )?;
        }
        return Ok(());
    }

    let min_tu_size = 1 << sps.log2_min_tb_size;
    let log2_min_tu_size = sps.log2_min_tb_size;
    let min_tu_width = sps.min_tb_width;

    if lc.cu.pred_mode == MODE_INTRA || trafo_depth != 0 || cbf_cb[0] || cbf_cr[0] {
        cbf_luma = lc.cbf_luma_decode(trafo_depth);
    }

    hls_transform_unit(
        lc,
        cur,
        pps,
        sps,
        x0,
        y0,
        x_base,
        y_base,
        cb_x_base,
        cb_y_base,
        log2_cb_size,
        log2_trafo_size,
        blk_idx,
        cbf_luma,
        &cbf_cb,
        &cbf_cr,
    )?;

    if cbf_luma {
        let mut i = 0;
        while i < (1 << log2_trafo_size) {
            let mut j = 0;
            while j < (1 << log2_trafo_size) {
                let x_tu = (x0 + j) >> log2_min_tu_size;
                let y_tu = (y0 + i) >> log2_min_tu_size;
                let idx = (y_tu * min_tu_width + x_tu) as usize;
                if idx < cur.cbf_luma.len() {
                    cur.cbf_luma[idx] = 1;
                }
                j += min_tu_size;
            }
            i += min_tu_size;
        }
    }
    if !lc.sh.disable_deblocking_filter_flag {
        deblocking_boundary_strengths(lc, cur, pps, sps, x0, y0, log2_trafo_size);
    }
    Ok(())
}

fn luma_intra_pred_mode(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    sps: &Sps,
    x0: i32,
    y0: i32,
    pu_size: i32,
    prev_intra_luma_pred_flag: bool,
) -> u8 {
    let x_pu = x0 >> (sps.log2_min_cb_size - 1);
    let y_pu = y0 >> (sps.log2_min_cb_size - 1);
    let min_pu_width = sps.min_pu_width;
    let size_in_pus = pu_size >> (sps.log2_min_cb_size - 1);
    let x0b = av_zero_extend(x0, sps.log2_ctb_size);
    let y0b = av_zero_extend(y0, sps.log2_ctb_size);

    let mut cand_up = if lc.ctb_up_flag || y0b != 0 {
        cur.tab_ipm[((y_pu - 1) * min_pu_width + x_pu) as usize]
    } else {
        INTRA_DC
    };
    let cand_left = if lc.ctb_left_flag || x0b != 0 {
        cur.tab_ipm[(y_pu * min_pu_width + x_pu - 1) as usize]
    } else {
        INTRA_DC
    };
    let y_ctb = (y0 >> sps.log2_ctb_size) << sps.log2_ctb_size;
    if (y0 - 1) < y_ctb {
        cand_up = INTRA_DC;
    }

    let candidate: [u8; 3];
    if cand_left == cand_up {
        if cand_left < 2 {
            candidate = [INTRA_PLANAR, INTRA_DC, INTRA_ANGULAR_26];
        } else {
            candidate = [
                cand_left,
                (2 + ((cand_left as i32 - 2 - 1 + 32) & 31)) as u8,
                (2 + ((cand_left as i32 - 2 + 1) & 31)) as u8,
            ];
        }
    } else {
        let c0 = cand_left;
        let c1 = cand_up;
        let c2 = if c0 != INTRA_PLANAR && c1 != INTRA_PLANAR {
            INTRA_PLANAR
        } else if c0 != INTRA_DC && c1 != INTRA_DC {
            INTRA_DC
        } else {
            INTRA_ANGULAR_26
        };
        candidate = [c0, c1, c2];
    }

    let intra_pred_mode = if prev_intra_luma_pred_flag {
        candidate[lc.pu.mpm_idx as usize]
    } else {
        let mut c = candidate;
        if c[0] > c[1] {
            c.swap(0, 1);
        }
        if c[0] > c[2] {
            c.swap(0, 2);
        }
        if c[1] > c[2] {
            c.swap(1, 2);
        }
        let mut m = lc.pu.rem_intra_luma_pred_mode as u8;
        for cand in c {
            if m >= cand {
                m += 1;
            }
        }
        m
    };

    let size_in_pus = size_in_pus.max(1);
    for i in 0..size_in_pus {
        for j in 0..size_in_pus {
            let idx = ((y_pu + j) * min_pu_width + x_pu + i) as usize;
            if idx < cur.tab_ipm.len() {
                cur.tab_ipm[idx] = intra_pred_mode;
            }
            if idx < cur.frame.tab_mvf.len() {
                cur.frame.tab_mvf[idx].pred_flag = PF_INTRA;
            }
        }
    }
    intra_pred_mode
}

fn intra_prediction_unit(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    sps: &Sps,
    x0: i32,
    y0: i32,
    log2_cb_size: i32,
) {
    const INTRA_CHROMA_TABLE: [u8; 4] = [0, 26, 10, 1];
    let split = lc.cu.part_mode == PART_NxN;
    let pb_size = (1 << log2_cb_size) >> (split as i32);
    let side = split as i32 + 1;
    let mut prev_flags = [false; 4];
    for i in 0..side {
        for j in 0..side {
            prev_flags[(2 * i + j) as usize] = lc.prev_intra_luma_pred_flag_decode();
        }
    }
    for i in 0..side {
        for j in 0..side {
            let idx = (2 * i + j) as usize;
            if prev_flags[idx] {
                lc.pu.mpm_idx = lc.mpm_idx_decode();
            } else {
                lc.pu.rem_intra_luma_pred_mode = lc.rem_intra_luma_pred_mode_decode();
            }
            lc.pu.intra_pred_mode[idx] = luma_intra_pred_mode(
                lc,
                cur,
                sps,
                x0 + pb_size * j,
                y0 + pb_size * i,
                pb_size,
                prev_flags[idx],
            );
        }
    }
    if sps.chroma_format_idc != 0 {
        let chroma_mode = lc.intra_chroma_pred_mode_decode();
        lc.pu.chroma_mode_c[0] = chroma_mode as u8;
        if chroma_mode != 4 {
            if lc.pu.intra_pred_mode[0] == INTRA_CHROMA_TABLE[chroma_mode as usize] {
                lc.pu.intra_pred_mode_c[0] = 34;
            } else {
                lc.pu.intra_pred_mode_c[0] = INTRA_CHROMA_TABLE[chroma_mode as usize];
            }
        } else {
            lc.pu.intra_pred_mode_c[0] = lc.pu.intra_pred_mode[0];
        }
    }
}

fn intra_prediction_unit_default_value(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    sps: &Sps,
    x0: i32,
    y0: i32,
    log2_cb_size: i32,
) {
    let pb_size = 1 << log2_cb_size;
    let size_in_pus = (pb_size >> (sps.log2_min_cb_size - 1)).max(1);
    let min_pu_width = sps.min_pu_width;
    let x_pu = x0 >> (sps.log2_min_cb_size - 1);
    let y_pu = y0 >> (sps.log2_min_cb_size - 1);
    for j in 0..size_in_pus {
        for k in 0..size_in_pus {
            let idx = ((y_pu + j) * min_pu_width + x_pu + k) as usize;
            if idx < cur.tab_ipm.len() {
                cur.tab_ipm[idx] = INTRA_DC;
            }
            if lc.cu.pred_mode == MODE_INTRA && idx < cur.frame.tab_mvf.len() {
                cur.frame.tab_mvf[idx].pred_flag = PF_INTRA;
            }
        }
    }
}

fn set_ct_depth(sps: &Sps, tab: &mut [u8], x0: i32, y0: i32, log2_cb_size: i32, ct_depth: i32) {
    let length = (1 << log2_cb_size) >> sps.log2_min_cb_size;
    let x_cb = x0 >> sps.log2_min_cb_size;
    let y_cb = y0 >> sps.log2_min_cb_size;
    for y in 0..length {
        for x in 0..length {
            let idx = ((y_cb + y) * sps.min_cb_width + x_cb + x) as usize;
            if idx < tab.len() {
                tab[idx] = ct_depth as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hls_coding_unit(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    log2_cb_size: i32,
) -> HevcResult<()> {
    let cb_size = 1 << log2_cb_size;
    let log2_min_cb_size = sps.log2_min_cb_size;
    let length = cb_size >> log2_min_cb_size;
    let min_cb_width = sps.min_cb_width;
    let x_cb = x0 >> log2_min_cb_size;
    let y_cb = y0 >> log2_min_cb_size;
    let idx = log2_cb_size - 2;
    let qp_block_mask = (1 << (sps.log2_ctb_size - pps.diff_cu_qp_delta_depth)) - 1;

    lc.cu.x = x0;
    lc.cu.y = y0;
    lc.cu.pred_mode = MODE_INTRA;
    lc.cu.part_mode = PART_2Nx2N;
    lc.cu.intra_split_flag = false;
    lc.pu.intra_pred_mode = [1; 4];

    if pps.transquant_bypass_enable_flag {
        lc.cu.cu_transquant_bypass_flag = lc.cu_transquant_bypass_flag_decode();
    } else {
        lc.cu.cu_transquant_bypass_flag = false;
    }

    if lc.sh.slice_type != HEVC_SLICE_I {
        let x0b = av_zero_extend(x0, sps.log2_ctb_size);
        let y0b = av_zero_extend(y0, sps.log2_ctb_size);
        let skip = lc.skip_flag_decode(cur, x0b, y0b, x_cb, y_cb);
        for yy in 0..length {
            for xx in 0..length {
                let i = ((y_cb + yy) * min_cb_width + x_cb + xx) as usize;
                if i < cur.skip_flag.len() {
                    cur.skip_flag[i] = skip;
                }
            }
        }
        lc.cu.pred_mode = if skip != 0 { MODE_SKIP } else { MODE_INTER };
    } else {
        for yy in 0..length {
            for xx in 0..length {
                let i = ((y_cb + yy) * min_cb_width + x_cb + xx) as usize;
                if i < cur.skip_flag.len() {
                    cur.skip_flag[i] = 0;
                }
            }
        }
    }

    if sample_ctb(&cur.skip_flag, min_cb_width, x_cb, y_cb) != 0 {
        hls_prediction_unit(
            lc,
            cur,
            pps,
            sps,
            dpb,
            x0,
            y0,
            cb_size,
            cb_size,
            log2_cb_size,
            0,
            idx,
        )?;
        intra_prediction_unit_default_value(lc, cur, sps, x0, y0, log2_cb_size);
        if !lc.sh.disable_deblocking_filter_flag {
            deblocking_boundary_strengths(lc, cur, pps, sps, x0, y0, log2_cb_size);
        }
    } else {
        let mut pcm_flag = false;
        if lc.sh.slice_type != HEVC_SLICE_I {
            lc.cu.pred_mode = lc.pred_mode_decode();
        }
        if lc.cu.pred_mode != MODE_INTRA || log2_cb_size == sps.log2_min_cb_size {
            lc.cu.part_mode = lc.part_mode_decode(sps, log2_cb_size);
            lc.cu.intra_split_flag = lc.cu.part_mode == PART_NxN && lc.cu.pred_mode == MODE_INTRA;
        }

        if lc.cu.pred_mode == MODE_INTRA {
            if lc.cu.part_mode == PART_2Nx2N
                && sps.pcm_enabled
                && log2_cb_size >= sps.pcm.log2_min_pcm_cb_size
                && log2_cb_size <= sps.pcm.log2_max_pcm_cb_size
            {
                pcm_flag = lc.pcm_flag_decode();
            }
            if pcm_flag {
                return Err(AVERROR_PATCHWELCOME);
            } else {
                intra_prediction_unit(lc, cur, sps, x0, y0, log2_cb_size);
            }
        } else {
            intra_prediction_unit_default_value(lc, cur, sps, x0, y0, log2_cb_size);
            match lc.cu.part_mode {
                PART_2Nx2N => hls_prediction_unit(
                    lc,
                    cur,
                    pps,
                    sps,
                    dpb,
                    x0,
                    y0,
                    cb_size,
                    cb_size,
                    log2_cb_size,
                    0,
                    idx,
                )?,
                PART_2NxN => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size,
                        cb_size / 2,
                        log2_cb_size,
                        0,
                        idx,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0 + cb_size / 2,
                        cb_size,
                        cb_size / 2,
                        log2_cb_size,
                        1,
                        idx,
                    )?;
                }
                PART_Nx2N => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size / 2,
                        cb_size,
                        log2_cb_size,
                        0,
                        idx - 1,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0 + cb_size / 2,
                        y0,
                        cb_size / 2,
                        cb_size,
                        log2_cb_size,
                        1,
                        idx - 1,
                    )?;
                }
                PART_2NxnU => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size,
                        cb_size / 4,
                        log2_cb_size,
                        0,
                        idx,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0 + cb_size / 4,
                        cb_size,
                        cb_size * 3 / 4,
                        log2_cb_size,
                        1,
                        idx,
                    )?;
                }
                PART_2NxnD => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size,
                        cb_size * 3 / 4,
                        log2_cb_size,
                        0,
                        idx,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0 + cb_size * 3 / 4,
                        cb_size,
                        cb_size / 4,
                        log2_cb_size,
                        1,
                        idx,
                    )?;
                }
                PART_nLx2N => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size / 4,
                        cb_size,
                        log2_cb_size,
                        0,
                        idx - 2,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0 + cb_size / 4,
                        y0,
                        cb_size * 3 / 4,
                        cb_size,
                        log2_cb_size,
                        1,
                        idx - 2,
                    )?;
                }
                PART_nRx2N => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size * 3 / 4,
                        cb_size,
                        log2_cb_size,
                        0,
                        idx - 2,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0 + cb_size * 3 / 4,
                        y0,
                        cb_size / 4,
                        cb_size,
                        log2_cb_size,
                        1,
                        idx - 2,
                    )?;
                }
                PART_NxN => {
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0,
                        cb_size / 2,
                        cb_size / 2,
                        log2_cb_size,
                        0,
                        idx - 1,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0 + cb_size / 2,
                        y0,
                        cb_size / 2,
                        cb_size / 2,
                        log2_cb_size,
                        1,
                        idx - 1,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0,
                        y0 + cb_size / 2,
                        cb_size / 2,
                        cb_size / 2,
                        log2_cb_size,
                        2,
                        idx - 1,
                    )?;
                    hls_prediction_unit(
                        lc,
                        cur,
                        pps,
                        sps,
                        dpb,
                        x0 + cb_size / 2,
                        y0 + cb_size / 2,
                        cb_size / 2,
                        cb_size / 2,
                        log2_cb_size,
                        3,
                        idx - 1,
                    )?;
                }
                _ => {}
            }
        }

        if !pcm_flag {
            let mut rqt_root_cbf = true;
            if lc.cu.pred_mode != MODE_INTRA && !(lc.cu.part_mode == PART_2Nx2N && lc.pu.merge_flag)
            {
                rqt_root_cbf = lc.no_residual_syntax_flag_decode();
            }
            if rqt_root_cbf {
                let cbf = [false; 2];
                lc.cu.max_trafo_depth = if lc.cu.pred_mode == MODE_INTRA {
                    sps.max_transform_hierarchy_depth_intra + lc.cu.intra_split_flag as i32
                } else {
                    sps.max_transform_hierarchy_depth_inter
                };
                hls_transform_tree(
                    lc,
                    cur,
                    pps,
                    sps,
                    x0,
                    y0,
                    x0,
                    y0,
                    x0,
                    y0,
                    log2_cb_size,
                    log2_cb_size,
                    0,
                    0,
                    &cbf,
                    &cbf,
                )?;
            } else if !lc.sh.disable_deblocking_filter_flag {
                deblocking_boundary_strengths(lc, cur, pps, sps, x0, y0, log2_cb_size);
            }
        }
    }

    if pps.cu_qp_delta_enabled_flag && !lc.tu.is_cu_qp_delta_coded {
        set_qpy(lc, cur, pps, sps, x0, y0);
    }

    for yy in 0..length {
        for xx in 0..length {
            let i = ((y_cb + yy) * min_cb_width + x_cb + xx) as usize;
            if i < cur.qp_y_tab.len() {
                cur.qp_y_tab[i] = lc.qp_y as i8;
            }
        }
    }

    if ((x0 + (1 << log2_cb_size)) & qp_block_mask) == 0
        && ((y0 + (1 << log2_cb_size)) & qp_block_mask) == 0
    {
        lc.qpy_pred = lc.qp_y;
    }

    set_ct_depth(
        sps,
        &mut cur.tab_ct_depth,
        x0,
        y0,
        log2_cb_size,
        lc.ct_depth,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hls_coding_quadtree(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    log2_cb_size: i32,
    cb_depth: i32,
) -> HevcResult<bool> {
    let cb_size = 1 << log2_cb_size;
    lc.ct_depth = cb_depth;
    let split_cu = if x0 + cb_size <= sps.width
        && y0 + cb_size <= sps.height
        && log2_cb_size > sps.log2_min_cb_size
    {
        lc.split_coding_unit_flag_decode(cur, cb_depth, x0, y0, sps) != 0
    } else {
        log2_cb_size > sps.log2_min_cb_size
    };

    if pps.cu_qp_delta_enabled_flag
        && log2_cb_size >= sps.log2_ctb_size - pps.diff_cu_qp_delta_depth
    {
        lc.tu.is_cu_qp_delta_coded = false;
        lc.tu.cu_qp_delta = 0;
    }

    if split_cu {
        let qp_block_mask = (1 << (sps.log2_ctb_size - pps.diff_cu_qp_delta_depth)) - 1;
        let cb_size_split = cb_size >> 1;
        let x1 = x0 + cb_size_split;
        let y1 = y0 + cb_size_split;

        let mut more_data = hls_coding_quadtree(
            lc,
            cur,
            pps,
            sps,
            dpb,
            x0,
            y0,
            log2_cb_size - 1,
            cb_depth + 1,
        )?;
        if more_data && x1 < sps.width {
            more_data = hls_coding_quadtree(
                lc,
                cur,
                pps,
                sps,
                dpb,
                x1,
                y0,
                log2_cb_size - 1,
                cb_depth + 1,
            )?;
        }
        if more_data && y1 < sps.height {
            more_data = hls_coding_quadtree(
                lc,
                cur,
                pps,
                sps,
                dpb,
                x0,
                y1,
                log2_cb_size - 1,
                cb_depth + 1,
            )?;
        }
        if more_data && x1 < sps.width && y1 < sps.height {
            more_data = hls_coding_quadtree(
                lc,
                cur,
                pps,
                sps,
                dpb,
                x1,
                y1,
                log2_cb_size - 1,
                cb_depth + 1,
            )?;
        }
        if ((x0 + (1 << log2_cb_size)) & qp_block_mask) == 0
            && ((y0 + (1 << log2_cb_size)) & qp_block_mask) == 0
        {
            lc.qpy_pred = lc.qp_y;
        }
        if more_data {
            Ok((x1 + cb_size_split) < sps.width || (y1 + cb_size_split) < sps.height)
        } else {
            Ok(false)
        }
    } else {
        hls_coding_unit(lc, cur, pps, sps, dpb, x0, y0, log2_cb_size)?;
        if ((x0 + cb_size) % (1 << sps.log2_ctb_size) == 0 || x0 + cb_size >= sps.width)
            && ((y0 + cb_size) % (1 << sps.log2_ctb_size) == 0 || y0 + cb_size >= sps.height)
        {
            let end_of_slice_flag = lc.end_of_slice_flag_decode();
            Ok(end_of_slice_flag == 0)
        } else {
            Ok(true)
        }
    }
}

fn hls_sao_param(lc: &mut DecodeState, cur: &mut CurPic, pps: &Pps, sps: &Sps, rx: i32, ry: i32) {
    let mut sao_merge_left = false;
    let mut sao_merge_up = false;
    if lc.sh.sao_flag[0] || lc.sh.sao_flag[1] {
        if rx > 0 && lc.ctb_left_flag {
            sao_merge_left = lc.sao_merge_flag_decode() != 0;
        }
        if ry > 0 && !sao_merge_left && lc.ctb_up_flag {
            sao_merge_up = lc.sao_merge_flag_decode() != 0;
        }
    }
    let ctb_idx = (ry * sps.ctb_width + rx) as usize;
    let merged = sao_merge_left || sao_merge_up;
    let mut sao = if sao_merge_left {
        cur.sao[ctb_idx - 1]
    } else if sao_merge_up {
        cur.sao[ctb_idx - sps.ctb_width as usize]
    } else {
        SaoParams::default()
    };
    for c_idx in 0..3usize {
        let log2_sao_offset_scale = 0;
        if !lc.sh.sao_flag[c_idx] {
            sao.type_idx[c_idx] = SAO_NOT_APPLIED;
            continue;
        }
        if merged {
            // SET_SAO copies the neighbour's fields without reading CABAC.
            if c_idx == 2 {
                sao.type_idx[2] = sao.type_idx[1];
                sao.eo_class[2] = sao.eo_class[1];
            }
            continue;
        }
        if c_idx == 2 {
            sao.type_idx[2] = sao.type_idx[1];
            sao.eo_class[2] = sao.eo_class[1];
        } else {
            sao.type_idx[c_idx] = lc.sao_type_idx_decode();
        }
        if sao.type_idx[c_idx] == SAO_NOT_APPLIED {
            continue;
        }
        for i in 0..4 {
            sao.offset_abs[c_idx][i] = lc.sao_offset_abs_decode(sps.bit_depth);
        }
        if sao.type_idx[c_idx] == SAO_BAND {
            for i in 0..4 {
                if sao.offset_abs[c_idx][i] != 0 {
                    sao.offset_sign[c_idx][i] = lc.sao_offset_sign_decode();
                } else {
                    sao.offset_sign[c_idx][i] = 0;
                }
            }
            sao.band_position[c_idx] = lc.sao_band_position_decode();
        } else if c_idx != 2 {
            sao.eo_class[c_idx] = lc.sao_eo_class_decode();
        }
        sao.offset_val[c_idx][0] = 0;
        for i in 0..4 {
            let mut v = sao.offset_abs[c_idx][i];
            if sao.type_idx[c_idx] == SAO_EDGE {
                if i > 1 {
                    v = -v;
                }
            } else if sao.offset_sign[c_idx][i] != 0 {
                v = -v;
            }
            sao.offset_val[c_idx][i + 1] = v << log2_sao_offset_scale;
        }
    }
    cur.sao[ctb_idx] = sao;
    let _ = pps;
}

fn hls_decode_neighbour(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    x_ctb: i32,
    y_ctb: i32,
    ctb_addr_ts: i32,
) {
    let ctb_size = 1 << sps.log2_ctb_size;
    let ctb_addr_rs = pps.ctb_addr_ts_to_rs[ctb_addr_ts as usize];
    let ctb_addr_in_slice = ctb_addr_rs - lc.sh.slice_addr as i32;

    cur.tab_slice_address[ctb_addr_rs as usize] = lc.sh.slice_addr as i32;

    if pps.entropy_coding_sync_enabled_flag {
        if x_ctb == 0 && (y_ctb & (ctb_size - 1)) == 0 {
            lc.first_qp_group = true;
        }
        lc.end_of_tiles_x = sps.width;
    } else if pps.tiles_enabled_flag {
        if ctb_addr_ts != 0 && pps.tile_id[ctb_addr_ts as usize] != pps.tile_id[ctb_addr_ts as usize - 1]
        {
            let idx_x = pps.col_idx_x[(x_ctb >> sps.log2_ctb_size) as usize];
            lc.end_of_tiles_x =
                x_ctb + (pps.column_width[idx_x as usize] << sps.log2_ctb_size);
            lc.first_qp_group = true;
        }
    } else {
        lc.end_of_tiles_x = sps.width;
    }
    lc.end_of_tiles_y = (y_ctb + ctb_size).min(sps.height);

    lc.boundary_flags = 0;
    let rs = ctb_addr_rs as usize;
    let tile_ts = |rs: usize| pps.ctb_addr_rs_to_ts[rs] as usize;
    if pps.tiles_enabled_flag {
        if x_ctb > 0 && pps.tile_id[ctb_addr_ts as usize] != pps.tile_id[tile_ts(rs - 1)] {
            lc.boundary_flags |= BOUNDARY_LEFT_TILE;
        }
        if x_ctb > 0 && cur.tab_slice_address[rs] != cur.tab_slice_address[rs - 1] {
            lc.boundary_flags |= BOUNDARY_LEFT_SLICE;
        }
        if y_ctb > 0
            && pps.tile_id[ctb_addr_ts as usize]
                != pps.tile_id[tile_ts(rs - sps.ctb_width as usize)]
        {
            lc.boundary_flags |= BOUNDARY_UPPER_TILE;
        }
        if y_ctb > 0
            && cur.tab_slice_address[rs] != cur.tab_slice_address[rs - sps.ctb_width as usize]
        {
            lc.boundary_flags |= BOUNDARY_UPPER_SLICE;
        }
    } else {
        if ctb_addr_in_slice <= 0 {
            lc.boundary_flags |= BOUNDARY_LEFT_SLICE;
        }
        if ctb_addr_in_slice < sps.ctb_width {
            lc.boundary_flags |= BOUNDARY_UPPER_SLICE;
        }
    }

    lc.ctb_left_flag = x_ctb > 0
        && ctb_addr_in_slice > 0
        && lc.boundary_flags & BOUNDARY_LEFT_TILE == 0;
    lc.ctb_up_flag = y_ctb > 0
        && ctb_addr_in_slice >= sps.ctb_width
        && lc.boundary_flags & BOUNDARY_UPPER_TILE == 0;
    let row = (ctb_addr_rs + 1 - sps.ctb_width).max(0) as usize;
    lc.ctb_up_right_flag = y_ctb > 0
        && ctb_addr_in_slice + 1 >= sps.ctb_width
        && pps.tile_id[ctb_addr_ts as usize] == pps.tile_id[tile_ts(row)];
    let row2 = (ctb_addr_rs - 1 - sps.ctb_width).max(0) as usize;
    lc.ctb_up_left_flag = x_ctb > 0
        && y_ctb > 0
        && ctb_addr_in_slice - 1 >= sps.ctb_width
        && pps.tile_id[ctb_addr_ts as usize] == pps.tile_id[tile_ts(row2)];
}

fn hls_prediction_unit(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
    log2_cb_size: i32,
    part_idx: i32,
    _idx: i32,
) -> HevcResult<()> {
    let mut merge_idx = 0;
    let mut current_mv = MvField::default();
    let min_pu_width = sps.min_pu_width;

    let skip_flag = sample_ctb(
        &cur.skip_flag,
        sps.min_cb_width,
        x0 >> sps.log2_min_cb_size,
        y0 >> sps.log2_min_cb_size,
    );
    if skip_flag == 0 {
        lc.pu.merge_flag = lc.merge_flag_decode();
    }
    if skip_flag != 0 || lc.pu.merge_flag {
        merge_idx = if lc.sh.max_num_merge_cand > 1 {
            lc.merge_idx_decode()
        } else {
            0
        };
        current_mv = luma_mv_merge_mode(
            lc,
            cur,
            sps,
            pps,
            dpb,
            x0,
            y0,
            npb_w,
            npb_h,
            log2_cb_size,
            part_idx,
            merge_idx,
        );
    } else {
        hevc_luma_mv_mvp_mode(
            lc,
            cur,
            pps,
            sps,
            dpb,
            x0,
            y0,
            npb_w,
            npb_h,
            log2_cb_size,
            part_idx,
            &mut current_mv,
        );
    }

    let x_pu = x0 >> (sps.log2_min_cb_size - 1);
    let y_pu = y0 >> (sps.log2_min_cb_size - 1);
    let log2_min_pu = sps.log2_min_cb_size - 1;
    for j in 0..(npb_h >> log2_min_pu) {
        for i in 0..(npb_w >> log2_min_pu) {
            let idx = ((y_pu + j) * min_pu_width + x_pu + i) as usize;
            if idx < cur.frame.tab_mvf.len() {
                cur.frame.tab_mvf[idx] = current_mv;
            }
        }
    }

    let weight_flag = (lc.sh.slice_type == HEVC_SLICE_P && pps.weighted_pred_flag)
        || (lc.sh.slice_type == HEVC_SLICE_B && pps.weighted_bipred_flag);
    let ref0 = if current_mv.pred_flag & PF_L0 != 0 {
        cur.ref_pic_list[0]
            .refs
            .get(current_mv.ref_idx[0] as usize)
            .copied()
    } else {
        None
    };
    let ref1 = if current_mv.pred_flag & PF_L1 != 0 {
        cur.ref_pic_list[1]
            .refs
            .get(current_mv.ref_idx[1] as usize)
            .copied()
    } else {
        None
    };
    if (current_mv.pred_flag & PF_L0 != 0 && ref0.is_none())
        || (current_mv.pred_flag & PF_L1 != 0 && ref1.is_none())
    {
        return Ok(());
    }

    let x0_c = x0 >> sps.hshift[1];
    let y0_c = y0 >> sps.vshift[1];
    let w_c = npb_w >> sps.hshift[1];
    let h_c = npb_h >> sps.vshift[1];

    if current_mv.pred_flag == PF_L0 {
        let ref_idx = current_mv.ref_idx[0] as usize;
        let ref_frame = &dpb[ref0.unwrap()];
        let lw = weight_flag.then(|| {
            (
                lc.sh.luma_log2_weight_denom,
                lc.sh.luma_weight_l0[ref_idx],
                lc.sh.luma_offset_l0[ref_idx],
            )
        });
        luma_mc_uni(
            cur,
            sps,
            ref_frame,
            &current_mv.mv[0],
            x0,
            y0,
            npb_w,
            npb_h,
            lw,
        );
        for plane in 1..=2usize {
            let cw = weight_flag.then(|| {
                (
                    lc.sh.chroma_log2_weight_denom,
                    lc.sh.chroma_weight_l0[ref_idx][plane - 1],
                    lc.sh.chroma_offset_l0[ref_idx][plane - 1],
                )
            });
            chroma_mc_uni(
                cur, sps, ref_frame, &current_mv, 0, x0_c, y0_c, w_c, h_c, cw, plane,
            );
        }
    } else if current_mv.pred_flag == PF_L1 {
        let ref_idx = current_mv.ref_idx[1] as usize;
        let ref_frame = &dpb[ref1.unwrap()];
        let lw = weight_flag.then(|| {
            (
                lc.sh.luma_log2_weight_denom,
                lc.sh.luma_weight_l1[ref_idx],
                lc.sh.luma_offset_l1[ref_idx],
            )
        });
        luma_mc_uni(
            cur,
            sps,
            ref_frame,
            &current_mv.mv[1],
            x0,
            y0,
            npb_w,
            npb_h,
            lw,
        );
        for plane in 1..=2usize {
            let cw = weight_flag.then(|| {
                (
                    lc.sh.chroma_log2_weight_denom,
                    lc.sh.chroma_weight_l1[ref_idx][plane - 1],
                    lc.sh.chroma_offset_l1[ref_idx][plane - 1],
                )
            });
            chroma_mc_uni(
                cur, sps, ref_frame, &current_mv, 1, x0_c, y0_c, w_c, h_c, cw, plane,
            );
        }
    } else if current_mv.pred_flag == PF_BI {
        let ref_frame0 = &dpb[ref0.unwrap()];
        let ref_frame1 = &dpb[ref1.unwrap()];
        let i0 = current_mv.ref_idx[0] as usize;
        let i1 = current_mv.ref_idx[1] as usize;
        let lw = weight_flag.then(|| {
            (
                lc.sh.luma_log2_weight_denom,
                lc.sh.luma_weight_l0[i0],
                lc.sh.luma_weight_l1[i1],
                lc.sh.luma_offset_l0[i0] + lc.sh.luma_offset_l1[i1],
            )
        });
        luma_mc_bi(
            cur,
            sps,
            ref_frame0,
            &current_mv.mv[0],
            ref_frame1,
            &current_mv.mv[1],
            x0,
            y0,
            npb_w,
            npb_h,
            lw,
        );
        for plane in 1..=2usize {
            let cw = weight_flag.then(|| {
                (
                    lc.sh.chroma_log2_weight_denom,
                    lc.sh.chroma_weight_l0[i0][plane - 1],
                    lc.sh.chroma_weight_l1[i1][plane - 1],
                    lc.sh.chroma_offset_l0[i0][plane - 1]
                        + lc.sh.chroma_offset_l1[i1][plane - 1],
                )
            });
            chroma_mc_bi(
                cur,
                sps,
                ref_frame0,
                ref_frame1,
                &current_mv,
                x0_c,
                y0_c,
                w_c,
                h_c,
                cw,
                plane,
            );
        }
    }
    Ok(())
}

// ===========================================================================
// Slice header (hevc/hevcdec.c hls_slice_header)
// ===========================================================================

impl HevcDecoder {
    fn hls_slice_header(
        &mut self,
        gb: &mut BitReader,
        nal_unit_type: u32,
    ) -> HevcResult<SliceHeader> {
        let first_slice_in_pic_flag = gb.get_bits1() != 0;
        let mut no_output_of_prior_pics_flag = false;
        if is_irap(nal_unit_type) {
            no_output_of_prior_pics_flag = gb.get_bits1() != 0;
        }
        let pps_id = gb.ue();
        if pps_id as usize >= self.pps_list.len() || self.pps_list[pps_id as usize].is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        if !first_slice_in_pic_flag && self.cur_pps_id != Some(pps_id) {
            return Err(AVERROR_INVALIDDATA);
        }
        let pps = self.pps_list[pps_id as usize]
            .clone()
            .ok_or(AVERROR_INVALIDDATA)?;
        let sps = self
            .sps_list
            .get(pps.sps_id as usize)
            .and_then(|s| s.clone())
            .ok_or(AVERROR_INVALIDDATA)?;

        if nal_unit_type == NAL_CRA && self.last_eos {
            no_output_of_prior_pics_flag = true;
        }

        // A dependent slice segment inherits all header fields that are not
        // present from the previous slice segment (hevcdec.c keeps `s->sh`).
        let dependent_slice_segment_flag = !first_slice_in_pic_flag
            && pps.dependent_slice_segments_enabled_flag
            && gb.get_bits1() != 0;
        if dependent_slice_segment_flag && !self.dec.slice_initialized {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut sh = if dependent_slice_segment_flag {
            self.dec.sh.clone()
        } else {
            SliceHeader::default()
        };
        sh.first_slice_in_pic_flag = first_slice_in_pic_flag;
        sh.no_output_of_prior_pics_flag = no_output_of_prior_pics_flag;
        sh.pps_id = pps_id;
        sh.dependent_slice_segment_flag = dependent_slice_segment_flag;
        if !first_slice_in_pic_flag {
            let slice_address_length = ceil_log2((sps.ctb_width * sps.ctb_height) as u32);
            sh.slice_segment_addr = gb.get_bits(slice_address_length);
            if sh.slice_segment_addr >= (sps.ctb_width * sps.ctb_height) as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            if !dependent_slice_segment_flag {
                sh.slice_addr = sh.slice_segment_addr;
            }
        } else {
            sh.slice_segment_addr = 0;
            sh.slice_addr = 0;
        }

        if !sh.dependent_slice_segment_flag {
            for _ in 0..pps.num_extra_slice_header_bits {
                gb.skip_bits1();
            }
            sh.slice_type = gb.ue() as i32;
            if !(sh.slice_type == HEVC_SLICE_I
                || sh.slice_type == HEVC_SLICE_P
                || sh.slice_type == HEVC_SLICE_B)
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if is_irap(nal_unit_type) && sh.slice_type != HEVC_SLICE_I {
                return Err(AVERROR_INVALIDDATA);
            }
            sh.pic_output_flag = true;
            if pps.output_flag_present_flag {
                sh.pic_output_flag = gb.get_bits1() != 0;
            }
            if sps.separate_colour_plane {
                sh.colour_plane_id = gb.get_bits(2);
            }
            if !is_idr(nal_unit_type) {
                sh.pic_order_cnt_lsb = gb.get_bits(sps.log2_max_poc_lsb) as i32;
                sh.poc = compute_poc(
                    sps.log2_max_poc_lsb,
                    self.poc_tid0,
                    sh.pic_order_cnt_lsb,
                    nal_unit_type,
                );
            }
            if !is_idr(nal_unit_type) {
                sh.short_term_ref_pic_set_sps_flag = gb.get_bits1() != 0;
                if !sh.short_term_ref_pic_set_sps_flag {
                    sh.short_term_rps =
                        decode_short_term_rps(gb, &sps.st_rps, sps.nb_st_rps, true, sps.nb_st_rps)?;
                } else {
                    if sps.nb_st_rps == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let numbits = ceil_log2(sps.nb_st_rps as u32);
                    let rps_idx = if numbits > 0 {
                        gb.get_bits(numbits) as usize
                    } else {
                        0
                    };
                    sh.short_term_rps = sps
                        .st_rps
                        .get(rps_idx)
                        .cloned()
                        .ok_or(AVERROR_INVALIDDATA)?;
                }
                // Long-term RPS parsing.
                if sps.long_term_ref_pics_present {
                    decode_lt_rps(gb, &sps, sh.poc, sh.pic_order_cnt_lsb, &mut sh.lt_rps)?;
                }
                sh.slice_temporal_mvp_enabled_flag =
                    sps.temporal_mvp_enabled && gb.get_bits1() != 0;
            } else {
                sh.poc = 0;
                sh.pic_order_cnt_lsb = 0;
                sh.short_term_ref_pic_set_sps_flag = false;
                sh.short_term_rps = ShortTermRps::default();
                sh.slice_temporal_mvp_enabled_flag = false;
            }

            if sps.sao_enabled {
                sh.sao_flag[0] = gb.get_bits1() != 0;
                if sps.chroma_format_idc != 0 {
                    sh.sao_flag[1] = gb.get_bits1() != 0;
                    sh.sao_flag[2] = sh.sao_flag[1];
                }
            }

            sh.nb_refs[0] = 0;
            sh.nb_refs[1] = 0;
            if sh.slice_type == HEVC_SLICE_P || sh.slice_type == HEVC_SLICE_B {
                sh.nb_refs[0] = pps.num_ref_idx_l0_default_active as usize;
                if sh.slice_type == HEVC_SLICE_B {
                    sh.nb_refs[1] = pps.num_ref_idx_l1_default_active as usize;
                }
                if gb.get_bits1() != 0 {
                    sh.nb_refs[0] = gb.ue31() as usize + 1;
                    if sh.slice_type == HEVC_SLICE_B {
                        sh.nb_refs[1] = gb.ue31() as usize + 1;
                    }
                }
                if sh.nb_refs[0] >= MAX_REFS || sh.nb_refs[1] >= MAX_REFS {
                    return Err(AVERROR_INVALIDDATA);
                }
                let nb_refs = frame_nb_refs(&sh, &sps);
                if nb_refs == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if pps.lists_modification_present_flag && nb_refs > 1 {
                    sh.rpl_modification_flag[0] = gb.get_bits1() != 0;
                    if sh.rpl_modification_flag[0] {
                        for i in 0..sh.nb_refs[0] {
                            sh.list_entry_lx[0][i] = gb.get_bits(ceil_log2(nb_refs as u32)) as u8;
                        }
                    }
                    if sh.slice_type == HEVC_SLICE_B {
                        sh.rpl_modification_flag[1] = gb.get_bits1() != 0;
                        if sh.rpl_modification_flag[1] {
                            for i in 0..sh.nb_refs[1] {
                                sh.list_entry_lx[1][i] =
                                    gb.get_bits(ceil_log2(nb_refs as u32)) as u8;
                            }
                        }
                    }
                }
                if sh.slice_type == HEVC_SLICE_B {
                    sh.mvd_l1_zero_flag = gb.get_bits1() != 0;
                }
                if pps.cabac_init_present_flag {
                    sh.cabac_init_flag = gb.get_bits1() != 0;
                }
                sh.collocated_ref_idx = 0;
                if sh.slice_temporal_mvp_enabled_flag {
                    sh.collocated_list = L0;
                    if sh.slice_type == HEVC_SLICE_B {
                        sh.collocated_list = if gb.get_bits1() != 0 { L0 } else { L1 };
                    }
                    if sh.nb_refs[sh.collocated_list] > 1 {
                        sh.collocated_ref_idx = gb.ue() as i32;
                        if sh.collocated_ref_idx as usize >= sh.nb_refs[sh.collocated_list] {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
                if (pps.weighted_pred_flag && sh.slice_type == HEVC_SLICE_P)
                    || (pps.weighted_bipred_flag && sh.slice_type == HEVC_SLICE_B)
                {
                    pred_weight_table(&mut sh, &sps, gb)?;
                }
                sh.max_num_merge_cand = 5 - gb.ue() as i32;
                if !(1..=5).contains(&sh.max_num_merge_cand) {
                    return Err(AVERROR_INVALIDDATA);
                }
                if sps.motion_vector_resolution_control_idc == 2 {
                    sh.use_integer_mv_flag = gb.get_bits1() != 0;
                } else {
                    sh.use_integer_mv_flag = sps.motion_vector_resolution_control_idc != 0;
                }
            }

            sh.slice_qp_delta = gb.se();
            if pps.pps_slice_chroma_qp_offsets_present_flag {
                sh.slice_cb_qp_offset = gb.se();
                sh.slice_cr_qp_offset = gb.se();
                if !(-12..=12).contains(&sh.slice_cb_qp_offset)
                    || !(-12..=12).contains(&sh.slice_cr_qp_offset)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if pps.pps_slice_act_qp_offsets_present_flag {
                sh.slice_act_y_qp_offset = gb.se();
                sh.slice_act_cb_qp_offset = gb.se();
                sh.slice_act_cr_qp_offset = gb.se();
            }
            if pps.chroma_qp_offset_list_enabled_flag {
                sh.cu_chroma_qp_offset_enabled_flag = gb.get_bits1() != 0;
            }
            if pps.deblocking_filter_control_present_flag {
                let mut deblocking_filter_override_flag = false;
                if pps.deblocking_filter_override_enabled_flag {
                    deblocking_filter_override_flag = gb.get_bits1() != 0;
                }
                if deblocking_filter_override_flag {
                    sh.disable_deblocking_filter_flag = gb.get_bits1() != 0;
                    if !sh.disable_deblocking_filter_flag {
                        let beta_offset_div2 = gb.se();
                        let tc_offset_div2 = gb.se();
                        if !(-6..=6).contains(&beta_offset_div2)
                            || !(-6..=6).contains(&tc_offset_div2)
                        {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        sh.beta_offset = beta_offset_div2 * 2;
                        sh.tc_offset = tc_offset_div2 * 2;
                    }
                } else {
                    sh.disable_deblocking_filter_flag = pps.pps_deblocking_filter_disabled_flag;
                    sh.beta_offset = pps.pps_beta_offset_div2 * 2;
                    sh.tc_offset = pps.pps_tc_offset_div2 * 2;
                }
            }
            if pps.pps_loop_filter_across_slices_enabled_flag
                && (sh.sao_flag[0] || sh.sao_flag[1] || !sh.disable_deblocking_filter_flag)
            {
                sh.slice_loop_filter_across_slices_enabled_flag = gb.get_bits1() != 0;
            } else {
                sh.slice_loop_filter_across_slices_enabled_flag =
                    pps.pps_loop_filter_across_slices_enabled_flag;
            }
        }

        sh.num_entry_point_offsets = 0;
        if pps.tiles_enabled_flag || pps.entropy_coding_sync_enabled_flag {
            let n = gb.ue();
            if n as isize > gb.bits_left() || n > u16::MAX as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
            sh.num_entry_point_offsets = n as usize;
            if sh.num_entry_point_offsets > 0 {
                let offset_len = gb.ue() as i32 + 1;
                if !(1..=32).contains(&offset_len) {
                    return Err(AVERROR_INVALIDDATA);
                }
                sh.entry_point_offset = Vec::with_capacity(sh.num_entry_point_offsets);
                for _ in 0..sh.num_entry_point_offsets {
                    sh.entry_point_offset
                        .push(gb.get_bits_long(offset_len as u32) + 1);
                }
            }
        }
        if pps.slice_segment_header_extension_present_flag {
            let length = gb.ue();
            if length as isize > gb.bits_left() {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip_bits(8 * length);
        }
        let align_bit = gb.get_bits1();
        if align_bit == 0 && gb.bits_left() >= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.align();
        sh.data_offset = gb.byte_pos();

        sh.slice_qp = 26 + pps.pic_init_qp_minus26 + sh.slice_qp_delta;
        if sh.slice_qp > 51 || sh.slice_qp < -sps.qp_bd_offset {
            return Err(AVERROR_INVALIDDATA);
        }
        sh.slice_ctb_addr_rs = sh.slice_segment_addr as i32;
        if sh.dependent_slice_segment_flag
            && (sh.slice_ctb_addr_rs == 0
                || pps.ctb_addr_rs_to_ts[sh.slice_ctb_addr_rs as usize] == 0)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        self.cur_pps_id = Some(pps_id);
        Ok(sh)
    }
}

fn frame_nb_refs(sh: &SliceHeader, sps: &Sps) -> usize {
    let mut nb = 0usize;
    for i in 0..sh.short_term_rps.num_delta_pocs.max(0) as usize {
        if (sh.short_term_rps.used >> i) & 1 != 0 {
            nb += 1;
        }
    }
    for i in 0..sh.lt_rps.nb_refs {
        if sh.lt_rps.used[i] {
            nb += 1;
        }
    }
    let _ = sps;
    nb
}

fn pred_weight_table(sh: &mut SliceHeader, sps: &Sps, gb: &mut BitReader) -> HevcResult<()> {
    let luma_log2_weight_denom = gb.ue();
    if luma_log2_weight_denom > 7 {
        return Err(AVERROR_INVALIDDATA);
    }
    sh.luma_log2_weight_denom = luma_log2_weight_denom as i32;
    if sps.chroma_format_idc != 0 {
        let chroma = luma_log2_weight_denom as i64 + gb.se() as i64;
        if !(0..=7).contains(&chroma) {
            return Err(AVERROR_INVALIDDATA);
        }
        sh.chroma_log2_weight_denom = chroma as i32;
    }
    let luma_weight_flags = gb.get_bits(sh.nb_refs[0] as u32);
    let chroma_weight_flags = if sps.chroma_format_idc != 0 {
        gb.get_bits(sh.nb_refs[0] as u32)
    } else {
        0
    };
    for i in 0..sh.nb_refs[0] {
        let flag_bit = 1u32 << (sh.nb_refs[0] - 1 - i);
        if luma_weight_flags & flag_bit != 0 {
            let delta = gb.se();
            if delta < -128 || delta > 127 {
                return Err(AVERROR_INVALIDDATA);
            }
            sh.luma_weight_l0[i] = (1 << sh.luma_log2_weight_denom) + delta;
            sh.luma_offset_l0[i] = gb.se();
        } else {
            sh.luma_weight_l0[i] = 1 << sh.luma_log2_weight_denom;
            sh.luma_offset_l0[i] = 0;
        }
        if chroma_weight_flags & flag_bit != 0 {
            for j in 0..2 {
                let dw = gb.se();
                let doff = gb.se();
                if dw < -128 || dw > 127 || doff < -(1 << 17) || doff > (1 << 17) {
                    return Err(AVERROR_INVALIDDATA);
                }
                sh.chroma_weight_l0[i][j] = (1 << sh.chroma_log2_weight_denom) + dw;
                sh.chroma_offset_l0[i][j] = clip3(
                    -128,
                    127,
                    doff - ((128 * sh.chroma_weight_l0[i][j]) >> sh.chroma_log2_weight_denom) + 128,
                );
            }
        } else {
            sh.chroma_weight_l0[i] = [1 << sh.chroma_log2_weight_denom; 2];
            sh.chroma_offset_l0[i] = [0; 2];
        }
    }
    if sh.slice_type == HEVC_SLICE_B {
        let luma_weight_flags = gb.get_bits(sh.nb_refs[1] as u32);
        let chroma_weight_flags = if sps.chroma_format_idc != 0 {
            gb.get_bits(sh.nb_refs[1] as u32)
        } else {
            0
        };
        for i in 0..sh.nb_refs[1] {
            let flag_bit = 1u32 << (sh.nb_refs[1] - 1 - i);
            if luma_weight_flags & flag_bit != 0 {
                let delta = gb.se();
                if delta < -128 || delta > 127 {
                    return Err(AVERROR_INVALIDDATA);
                }
                sh.luma_weight_l1[i] = (1 << sh.luma_log2_weight_denom) + delta;
                sh.luma_offset_l1[i] = gb.se();
            } else {
                sh.luma_weight_l1[i] = 1 << sh.luma_log2_weight_denom;
                sh.luma_offset_l1[i] = 0;
            }
            if chroma_weight_flags & flag_bit != 0 {
                for j in 0..2 {
                    let dw = gb.se();
                    let doff = gb.se();
                    if dw < -128 || dw > 127 || doff < -(1 << 17) || doff > (1 << 17) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sh.chroma_weight_l1[i][j] = (1 << sh.chroma_log2_weight_denom) + dw;
                    sh.chroma_offset_l1[i][j] = clip3(
                        -128,
                        127,
                        doff - ((128 * sh.chroma_weight_l1[i][j]) >> sh.chroma_log2_weight_denom)
                            + 128,
                    );
                }
            } else {
                sh.chroma_weight_l1[i] = [1 << sh.chroma_log2_weight_denom; 2];
                sh.chroma_offset_l1[i] = [0; 2];
            }
        }
    }
    Ok(())
}

// ===========================================================================
// Long-term reference picture set (hevcdec.c decode_lt_rps)
// ===========================================================================

#[derive(Clone)]
struct LongTermRps {
    nb_refs: usize,
    poc: [i32; 32],
    used: [bool; 32],
    poc_msb_present: [bool; 32],
}

impl Default for LongTermRps {
    fn default() -> Self {
        Self {
            nb_refs: 0,
            poc: [0; 32],
            used: [false; 32],
            poc_msb_present: [false; 32],
        }
    }
}

fn decode_lt_rps(
    gb: &mut BitReader,
    sps: &Sps,
    cur_poc: i32,
    poc_lsb: i32,
    rps: &mut LongTermRps,
) -> HevcResult<()> {
    rps.nb_refs = 0;
    if !sps.long_term_ref_pics_present {
        return Ok(());
    }
    let max_poc_lsb = 1i64 << sps.log2_max_poc_lsb;
    let mut prev_delta_msb = 0i64;
    let mut nb_sps = 0usize;
    if sps.num_long_term_ref_pics_sps > 0 {
        nb_sps = gb.ue() as usize;
    }
    let nb_sh = gb.ue() as usize;
    if nb_sps > sps.num_long_term_ref_pics_sps || nb_sh + nb_sps > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    rps.nb_refs = nb_sh + nb_sps;
    for i in 0..rps.nb_refs {
        if i < nb_sps {
            let lt_idx_sps = if sps.num_long_term_ref_pics_sps > 1 {
                gb.get_bits(ceil_log2(sps.num_long_term_ref_pics_sps as u32)) as usize
            } else {
                0
            };
            rps.poc[i] = sps.lt_ref_pic_poc_lsb_sps[lt_idx_sps] as i32;
            rps.used[i] = (sps.used_by_curr_pic_lt >> lt_idx_sps) & 1 != 0;
        } else {
            rps.poc[i] = gb.get_bits(sps.log2_max_poc_lsb) as i32;
            rps.used[i] = gb.get_bits1() != 0;
        }
        rps.poc_msb_present[i] = gb.get_bits1() != 0;
        if rps.poc_msb_present[i] {
            let mut delta = gb.ue() as i64;
            if i != 0 && i != nb_sps {
                delta += prev_delta_msb;
            }
            let poc = rps.poc[i] as i64 + cur_poc as i64 - delta * max_poc_lsb - poc_lsb as i64;
            if poc != poc as i32 as i64 {
                return Err(AVERROR_INVALIDDATA);
            }
            rps.poc[i] = poc as i32;
            prev_delta_msb = delta;
        }
    }
    Ok(())
}

// ===========================================================================
// Decoder driver
// ===========================================================================

pub struct HevcDecoder {
    sps_list: Vec<Option<Sps>>,
    pps_list: Vec<Option<Pps>>,
    sps: Option<Sps>,
    pps: Option<Pps>,
    cur_pps_id: Option<u32>,
    dec: DecodeState,
    dpb: Vec<Frame>,
    queue: VecDeque<AVFrame>,
    pending_output: Vec<(i32, AVFrame)>,
    poc_tid0: i32,
    last_eos: bool,
    flushed: bool,
    eof_done: bool,
    cur_params: Option<AVCodecParameters>,
    nal_type: u32,
    slice_finished: bool,
    /// Number of the current (non-dependent) slice inside the picture.
    slice_idx: usize,
}

impl HevcDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sps_list: vec![None; 16],
            pps_list: vec![None; 64],
            sps: None,
            pps: None,
            cur_pps_id: None,
            dec: DecodeState::default(),
            dpb: Vec::new(),
            queue: VecDeque::new(),
            pending_output: Vec::new(),
            poc_tid0: 0,
            last_eos: false,
            flushed: false,
            eof_done: false,
            cur_params: None,
            nal_type: 0,
            slice_finished: false,
            slice_idx: 0,
        }
    }

    fn decode_nal(&mut self, nal: &Nal) -> HevcResult<()> {
        match nal.nal_unit_type {
            NAL_VPS | NAL_AUD | NAL_SEI_PREFIX | NAL_SEI_SUFFIX | NAL_FD => Ok(()),
            NAL_SPS => {
                let sps = decode_sps(&nal.data)?;
                self.sps_list[0] = Some(sps.clone());
                self.sps = Some(sps);
                Ok(())
            }
            NAL_PPS => {
                let pps = decode_pps(&nal.data, &self.sps_list)?;
                self.pps_list[pps_id_of(&nal.data) as usize] = Some(pps.clone());
                self.pps = Some(pps);
                Ok(())
            }
            NAL_EOS | NAL_EOB => {
                self.last_eos = true;
                self.flush_pictures();
                Ok(())
            }
            t if t <= 21 => self.decode_slice_nal(nal),
            _ => Ok(()),
        }
    }

    fn start_picture(&mut self, sh: &SliceHeader, sps: &Sps) -> HevcResult<()> {
        let mut cur = CurPic::new(sps);
        cur.frame.poc = sh.poc;
        cur.frame.output = sh.pic_output_flag;
        if is_idr(self.nal_type) {
            self.drain_output(true, sh.no_output_of_prior_pics_flag);
            self.dpb.clear();
        }
        self.dec.cur = Some(cur);
        self.dec.slice_initialized = false;
        self.slice_idx = 0;
        Ok(())
    }

    /// `ff_hevc_slice_rpl` (hevc/refs.c): build the reference picture lists of
    /// one slice and point every CTB from the slice start onwards at them.
    fn slice_rpl(
        &mut self,
        cur: &mut CurPic,
        sh: &SliceHeader,
        sps: &Sps,
        pps: &Pps,
    ) -> HevcResult<()> {
        // init_slice_rpl: the whole tail of the picture uses this slice's RPL
        // until a later slice overwrites it.
        let idx = self.slice_idx;
        while cur.rpl.len() <= idx {
            cur.rpl.push([RefPicList::default(), RefPicList::default()]);
        }
        let start_ts = pps.ctb_addr_rs_to_ts[sh.slice_segment_addr as usize].max(0) as usize;
        for e in cur.rpl_tab.iter_mut().skip(start_ts) {
            *e = idx as u32;
        }

        // Split the RPS into the candidate lists used by refs.c.
        let mut st_bef: Vec<(i32, bool, bool)> = Vec::new(); // poc, is_lt, use_msb
        let mut st_aft: Vec<(i32, bool, bool)> = Vec::new();
        let mut lt_curr: Vec<(i32, bool, bool)> = Vec::new();
        for i in 0..sh.short_term_rps.num_delta_pocs.max(0) as usize {
            if (sh.short_term_rps.used >> i) & 1 == 0 {
                continue;
            }
            let poc = sh.poc + sh.short_term_rps.delta_poc[i];
            if (i as i32) < sh.short_term_rps.num_negative_pics {
                st_bef.push((poc, false, true));
            } else {
                st_aft.push((poc, false, true));
            }
        }
        for i in 0..sh.lt_rps.nb_refs {
            if sh.lt_rps.used[i] {
                lt_curr.push((sh.lt_rps.poc[i], true, sh.lt_rps.poc_msb_present[i]));
            }
        }
        let nb_lists = if sh.slice_type == HEVC_SLICE_B { 2 } else { 1 };
        let mut new_rpl = [RefPicList::default(), RefPicList::default()];
        for list_idx in 0..nb_lists {
            // The order of the elements is
            // ST_CURR_BEF - ST_CURR_AFT - LT_CURR for L0 and
            // ST_CURR_AFT - ST_CURR_BEF - LT_CURR for L1.
            let cand_lists: [&Vec<(i32, bool, bool)>; 3] = if list_idx == 0 {
                [&st_bef, &st_aft, &lt_curr]
            } else {
                [&st_aft, &st_bef, &lt_curr]
            };
            let mask = (1i32 << sps.log2_max_poc_lsb) - 1;
            let find_ref = |dpb: &[Frame], poc: i32, use_msb: bool| -> Option<usize> {
                dpb.iter().position(|f| {
                    let poc_match = if use_msb {
                        f.poc == poc
                    } else {
                        (f.poc & mask) == poc
                    };
                    poc_match && (use_msb || f.poc != sh.poc)
                })
            };
            let mut tmp: Vec<(usize, i32, bool)> = Vec::new();
            while tmp.len() < sh.nb_refs[list_idx] {
                let before = tmp.len();
                for cand in cand_lists.iter() {
                    for &(poc, is_lt, use_msb) in cand.iter() {
                        if tmp.len() >= MAX_REFS {
                            break;
                        }
                        if let Some(dpb_idx) = find_ref(&self.dpb, poc, use_msb) {
                            tmp.push((dpb_idx, self.dpb[dpb_idx].poc, is_lt));
                        }
                    }
                }
                if tmp.len() == before {
                    break;
                }
            }
            let mut list = RefPicList::default();
            if sh.rpl_modification_flag[list_idx] {
                for i in 0..sh.nb_refs[list_idx] {
                    let e = sh.list_entry_lx[list_idx][i] as usize;
                    if e >= tmp.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    list.refs.push(tmp[e].0);
                    list.pocs.push(tmp[e].1);
                    list.is_long_term.push(tmp[e].2);
                }
            } else {
                let n = tmp.len().min(sh.nb_refs[list_idx]);
                for &(dpb_idx, poc, is_lt) in tmp.iter().take(n) {
                    list.refs.push(dpb_idx);
                    list.pocs.push(poc);
                    list.is_long_term.push(is_lt);
                }
            }
            new_rpl[list_idx] = list;
        }
        cur.rpl[idx] = new_rpl.clone();
        cur.ref_pic_list = new_rpl;
        cur.sh_collocated_list_is_l1 = sh.collocated_list == L1;
        cur.collocated_ref = None;
        if sh.collocated_list < 2 {
            let list = &cur.ref_pic_list[sh.collocated_list];
            if (sh.collocated_ref_idx as usize) < list.refs.len() {
                cur.collocated_ref = Some(list.refs[sh.collocated_ref_idx as usize]);
            }
        }
        Ok(())
    }

    fn flush_pictures(&mut self) {
        if self.dec.cur.is_some() {
            self.finish_picture();
        }
        self.drain_output(true, false);
        self.dpb.clear();
    }

    fn finish_picture(&mut self) {
        if let Some(mut cur) = self.dec.cur.take() {
            if let Some(sps) = self.sps.as_ref() {
                let pps = self.pps.clone();
                sao_filter_frame(&mut cur, sps, pps.as_ref());
                let av = cur.frame.to_avframe(sps.output_window, sps);
                if cur.frame.output {
                    self.pending_output.push((cur.frame.poc, av));
                }
            }
            cur.frame.rpl = std::mem::take(&mut cur.rpl);
            cur.frame.rpl_tab = std::mem::take(&mut cur.rpl_tab);
            if let Some(pps) = self.pps.as_ref() {
                cur.frame.ctb_rs_to_ts = pps.ctb_addr_rs_to_ts.clone();
            }
            self.dpb.push(cur.frame);
            if self.dpb.len() > 16 {
                self.dpb.remove(0);
            }
            self.drain_output(false, false);
        }
    }

    /// Move pending output frames to the FIFO in POC (display) order
    /// (hevcdec.c ff_hevc_output_frames). `all` drains everything, otherwise
    /// at most `sps_max_num_reorder_pics` frames are kept buffered.
    fn drain_output(&mut self, all: bool, discard: bool) {
        let reorder = if all {
            0
        } else {
            self.sps
                .as_ref()
                .map_or(0, |s| s.max_num_reorder_pics.max(0)) as usize
        };
        while self.pending_output.len() > reorder {
            let mut best = 0;
            for i in 1..self.pending_output.len() {
                if self.pending_output[i].0 < self.pending_output[best].0 {
                    best = i;
                }
            }
            let (_, f) = self.pending_output.remove(best);
            if !discard {
                self.queue.push_back(f);
            }
        }
    }

    fn decode_slice_nal(&mut self, nal: &Nal) -> HevcResult<()> {
        self.nal_type = nal.nal_unit_type;
        let mut gb = BitReader::new_bytes(&nal.data);
        let sh = self.hls_slice_header(&mut gb, nal.nal_unit_type)?;
        let sps = self.sps.clone().ok_or(AVERROR_INVALIDDATA)?;
        let pps = self.pps.clone().ok_or(AVERROR_INVALIDDATA)?;
        if sh.first_slice_in_pic_flag {
            self.finish_picture();
        } else if self.dec.cur.is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        if sh.first_slice_in_pic_flag {
            self.start_picture(&sh, &sps)?;
            // hls_slice_header seeds the first tile column's end.
            if pps.tiles_enabled_flag && !pps.column_width.is_empty() {
                self.dec.end_of_tiles_x = pps.column_width[0] << sps.log2_ctb_size;
            }
            // 8.3.1: poc_tid0 tracks temporal sub-layer access pictures only.
            if nal.nuh_temporal_id == 0
                && !matches!(nal.nal_unit_type, 0 | 2 | 4 | 6 | 8)
            {
                self.poc_tid0 = sh.poc;
            }
        } else if !sh.dependent_slice_segment_flag {
            self.slice_idx += 1;
        }
        self.dec.slice_initialized = true;

        if pps.constrained_intra_pred_flag {
            return Err(AVERROR_PATCHWELCOME);
        }

        // ff_hevc_slice_rpl: only separate slices with inter content build a
        // new reference list; dependent segments inherit the previous one.
        if !sh.dependent_slice_segment_flag && sh.slice_type != HEVC_SLICE_I {
            let mut cur = self.dec.cur.take().ok_or(AVERROR_INVALIDDATA)?;
            let res = self.slice_rpl(&mut cur, &sh, &sps, &pps);
            self.dec.cur = Some(cur);
            res?;
        }
        if sh.dependent_slice_segment_flag {
            let ctb_addr_ts = pps.ctb_addr_rs_to_ts[sh.slice_ctb_addr_rs as usize];
            if ctb_addr_ts <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let prev_rs = pps.ctb_addr_ts_to_rs[(ctb_addr_ts - 1) as usize];
            let cur = self.dec.cur.as_ref().ok_or(AVERROR_INVALIDDATA)?;
            if cur.tab_slice_address[prev_rs as usize] != sh.slice_addr as i32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.dec.sh = sh;

        self.dec.first_qp_group = !self.dec.sh.dependent_slice_segment_flag;
        if !pps.cu_qp_delta_enabled_flag {
            self.dec.qp_y = self.dec.sh.slice_qp;
        }
        self.dec.tu.cu_qp_offset_cb = 0;
        self.dec.tu.cu_qp_offset_cr = 0;

        let data = &nal.data[self.dec.sh.data_offset.min(nal.data.len())..];
        self.decode_slice_data(&sps, &pps, data)
    }

    fn decode_slice_data(&mut self, sps: &Sps, pps: &Pps, data: &[u8]) -> HevcResult<()> {
        let mut cur = self.dec.cur.take().ok_or(AVERROR_INVALIDDATA)?;
        let dpb = std::mem::take(&mut self.dpb);
        let res = self.decode_slice_data_inner(&mut cur, sps, pps, data, &dpb);
        self.dpb = dpb;
        self.dec.cur = Some(cur);
        if self.slice_finished {
            self.finish_picture();
        }
        res
    }

    fn decode_slice_data_inner(
        &mut self,
        cur: &mut CurPic,
        sps: &Sps,
        pps: &Pps,
        data: &[u8],
        dpb: &[Frame],
    ) -> HevcResult<()> {
        let mut ctb_addr_ts = pps.ctb_addr_rs_to_ts[self.dec.sh.slice_ctb_addr_rs as usize];
        let start_ts = ctb_addr_ts;
        let ctb_size = 1 << sps.log2_ctb_size;
        let ctb_width = (sps.width + ctb_size - 1) >> sps.log2_ctb_size;
        let wpp = pps.entropy_coding_sync_enabled_flag;
        // ff_hevc_cabac_init for the first CTB of the slice.
        self.dec.cabac_init(data)?;
        if !self.dec.sh.dependent_slice_segment_flag
            || (pps.tiles_enabled_flag
                && pps.tile_id[ctb_addr_ts as usize] != pps.tile_id[ctb_addr_ts as usize - 1])
        {
            self.dec.cabac_init_state();
        }
        if !self.dec.sh.first_slice_in_pic_flag && wpp && ctb_addr_ts % ctb_width == 0 {
            if ctb_width == 1 {
                self.dec.cabac_init_state();
            } else if self.dec.sh.dependent_slice_segment_flag {
                self.dec.cabac_state = self.dec.wpp_saved_state;
            }
        }
        let mut more_data = true;
        let mut x_ctb = 0;
        let mut y_ctb = 0;
        while more_data && ctb_addr_ts < sps.ctb_size {
            if ctb_addr_ts != start_ts
                && pps.tiles_enabled_flag
                && pps.tile_id[ctb_addr_ts as usize] != pps.tile_id[ctb_addr_ts as usize - 1]
            {
                self.dec.cabac.as_mut().unwrap().reinit()?;
                self.dec.cabac_init_state();
            }
            if wpp && ctb_addr_ts != start_ts && ctb_addr_ts % ctb_width == 0 {
                let _ = self.dec.terminate();
                self.dec.cabac.as_mut().unwrap().reinit()?;
                if ctb_width == 1 {
                    self.dec.cabac_init_state();
                } else {
                    self.dec.cabac_state = self.dec.wpp_saved_state;
                }
            }
            let ctb_addr_rs = pps.ctb_addr_ts_to_rs[ctb_addr_ts as usize];
            x_ctb = (ctb_addr_rs % ctb_width) << sps.log2_ctb_size;
            y_ctb = (ctb_addr_rs / ctb_width) << sps.log2_ctb_size;
            hls_decode_neighbour(&mut self.dec, cur, pps, sps, x_ctb, y_ctb, ctb_addr_ts);
            hls_sao_param(
                &mut self.dec,
                cur,
                pps,
                sps,
                x_ctb >> sps.log2_ctb_size,
                y_ctb >> sps.log2_ctb_size,
            );
            cur.deblock[ctb_addr_rs as usize].beta_offset = self.dec.sh.beta_offset;
            cur.deblock[ctb_addr_rs as usize].tc_offset = self.dec.sh.tc_offset;
            cur.filter_slice_edges[ctb_addr_rs as usize] =
                self.dec.sh.slice_loop_filter_across_slices_enabled_flag as u8;
            more_data = hls_coding_quadtree(
                &mut self.dec,
                cur,
                pps,
                sps,
                &dpb,
                x_ctb,
                y_ctb,
                sps.log2_ctb_size,
                0,
            )?;
            ctb_addr_ts += 1;
            if wpp
                && (ctb_addr_ts % ctb_width == 2
                    || (ctb_width == 2 && ctb_addr_ts % ctb_width == 0))
            {
                self.dec.wpp_saved_state = self.dec.cabac_state;
            }
            hls_filters(cur, &self.dec, pps, sps, x_ctb, y_ctb, ctb_size);
        }
        if x_ctb + ctb_size >= sps.width && y_ctb + ctb_size >= sps.height {
            hls_filter(&self.dec, cur, pps, sps, x_ctb, y_ctb, ctb_size);
        }
        self.slice_finished = ctb_addr_ts >= sps.ctb_size;
        Ok(())
    }
}

fn pps_id_of(data: &[u8]) -> u32 {
    let mut gb = BitReader::new_bytes(data);
    gb.ue()
}

impl Default for HevcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for HevcDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.cur_params = Some(par.clone());
        if !par.extradata.is_empty() {
            let nals = parse_nals(&par.extradata);
            for nal in &nals {
                self.decode_nal(nal)?;
            }
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let nals = parse_nals(pkt.data());
                for nal in &nals {
                    self.decode_nal(nal)?;
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        if let Some(f) = self.queue.pop_front() {
            return Ok(f);
        }
        if self.flushed && !self.eof_done {
            self.finish_picture();
            self.drain_output(true, false);
            self.eof_done = true;
            if let Some(f) = self.queue.pop_front() {
                return Ok(f);
            }
            return Err(AVERROR_EOF);
        }
        if self.flushed {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn flush(&mut self) {
        self.dec = DecodeState::default();
        self.dpb.clear();
        self.queue.clear();
        self.poc_tid0 = 0;
        self.cur_pps_id = None;
        self.flushed = false;
        self.eof_done = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_HEVC
    }

    fn name(&self) -> &'static str {
        "hevc"
    }
}

// ===========================================================================
// Motion vector prediction (hevc/mvs.c)
// ===========================================================================

fn clip_int8(x: i32) -> i32 {
    x.clamp(-128, 127)
}

fn clip_intp2(x: i32, bits: i32) -> i32 {
    let lo = -(1i64 << bits);
    let hi = (1i64 << bits) - 1;
    (x as i64).clamp(lo, hi) as i32
}

fn mv_scale(dst: &mut Mv, src: &Mv, td_in: i32, tb_in: i32) {
    let td = clip_int8(td_in);
    let tb = clip_int8(tb_in);
    if td == 0 {
        *dst = Mv::default();
        return;
    }
    let tx = (0x4000 + (td / 2).abs()) / td;
    let scale_factor = clip_intp2((tb * tx + 32) >> 6, 12);
    let sx = scale_factor * src.x;
    let sy = scale_factor * src.y;
    dst.x = clip_int16((sx + 127 + (sx < 0) as i32) >> 8) as i32;
    dst.y = clip_int16((sy + 127 + (sy < 0) as i32) >> 8) as i32;
}

fn compare_mv_ref_idx(a: &MvField, b: &MvField) -> bool {
    if a.pred_flag == b.pred_flag {
        match a.pred_flag {
            PF_BI => {
                a.ref_idx[0] == b.ref_idx[0]
                    && a.mv[0] == b.mv[0]
                    && a.ref_idx[1] == b.ref_idx[1]
                    && a.mv[1] == b.mv[1]
            }
            PF_L0 => a.ref_idx[0] == b.ref_idx[0] && a.mv[0] == b.mv[0],
            PF_L1 => a.ref_idx[1] == b.ref_idx[1] && a.mv[1] == b.mv[1],
            _ => false,
        }
    } else {
        false
    }
}

fn z_scan_block_avail(pps: &Pps, sps: &Sps, x_curr: i32, y_curr: i32, x_n: i32, y_n: i32) -> bool {
    let x_curr_ctb = x_curr >> sps.log2_ctb_size;
    let y_curr_ctb = y_curr >> sps.log2_ctb_size;
    let x_n_ctb = x_n >> sps.log2_ctb_size;
    let y_n_ctb = y_n >> sps.log2_ctb_size;
    if y_n_ctb < y_curr_ctb || x_n_ctb < x_curr_ctb {
        true
    } else {
        let curr = min_tb_addr_zs(
            pps,
            (x_curr >> sps.log2_min_tb_size) & sps.tb_mask,
            (y_curr >> sps.log2_min_tb_size) & sps.tb_mask,
            sps.tb_mask,
        );
        let n = min_tb_addr_zs(
            pps,
            (x_n >> sps.log2_min_tb_size) & sps.tb_mask,
            (y_n >> sps.log2_min_tb_size) & sps.tb_mask,
            sps.tb_mask,
        );
        n <= curr
    }
}

fn is_diff_mer(pps: &Pps, x_n: i32, y_n: i32, x_p: i32, y_p: i32) -> bool {
    let plevel = pps.log2_parallel_merge_level_minus2 + 2;
    x_n >> plevel == x_p >> plevel && y_n >> plevel == y_p >> plevel
}

#[allow(clippy::too_many_arguments)]
fn temporal_luma_motion_vector(
    lc: &DecodeState,
    cur: &CurPic,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
    ref_idx_lx: usize,
    list_x: usize,
) -> (Mv, bool) {
    let mut mvlx = Mv::default();
    let Some(col_idx) = cur.collocated_ref else {
        return (mvlx, false);
    };
    if col_idx >= dpb.len() {
        return (mvlx, false);
    }
    let col = &dpb[col_idx];
    let col_pic = col.poc;
    let min_pu_width = sps.min_pu_width;
    let col_mvf = |x: i32, y: i32| -> MvField {
        let idx = ((y >> (sps.log2_min_cb_size - 1)) * min_pu_width
            + (x >> (sps.log2_min_cb_size - 1))) as usize;
        col.tab_mvf.get(idx).copied().unwrap_or_default()
    };
    let mut available = false;
    let mut temp_col = MvField::default();

    let x = x0 + npb_w;
    let y = y0 + npb_h;
    if (y0 >> sps.log2_ctb_size) == (y >> sps.log2_ctb_size) && y < sps.height && x < sps.width {
        let xx = x & !15;
        let yy = y & !15;
        temp_col = col_mvf(xx, yy);
        available = derive_temporal_colocated_mvs(
            cur,
            temp_col,
            ref_idx_lx,
            &mut mvlx,
            list_x,
            col_pic,
            col.get_ref_list(xx, yy, sps.log2_ctb_size, sps.ctb_width),
        );
    }
    if !available {
        let xx = (x0 + (npb_w >> 1)) & !15;
        let yy = (y0 + (npb_h >> 1)) & !15;
        temp_col = col_mvf(xx, yy);
        available = derive_temporal_colocated_mvs(
            cur,
            temp_col,
            ref_idx_lx,
            &mut mvlx,
            list_x,
            col_pic,
            col.get_ref_list(xx, yy, sps.log2_ctb_size, sps.ctb_width),
        );
    }
    (mvlx, available)
}

fn derive_temporal_colocated_mvs(
    cur: &CurPic,
    temp_col: MvField,
    ref_idx_lx: usize,
    mv_lx_col: &mut Mv,
    list_x: usize,
    col_pic: i32,
    ref_pic_list_col: &[RefPicList; 2],
) -> bool {
    let ref_pic_list = &cur.ref_pic_list;
    if temp_col.pred_flag == PF_INTRA {
        return false;
    }
    let check_mvset = |list: usize, mv_lx_col: &mut Mv| -> bool {
        let mv_col = &temp_col.mv[list];
        let refidx_col = temp_col.ref_idx[list] as usize;
        let cur_lt = ref_pic_list[list_x]
            .is_long_term
            .get(ref_idx_lx)
            .copied()
            .unwrap_or(false);
        let col_lt = ref_pic_list_col[list]
            .is_long_term
            .get(refidx_col)
            .copied()
            .unwrap_or(false);
        if cur_lt != col_lt {
            *mv_lx_col = Mv::default();
            return false;
        }
        let col_poc_diff = col_pic
            - ref_pic_list_col[list]
                .pocs
                .get(refidx_col)
                .copied()
                .unwrap_or(0);
        let cur_poc_diff = cur.frame.poc
            - ref_pic_list[list_x]
                .pocs
                .get(ref_idx_lx)
                .copied()
                .unwrap_or(0);
        if cur_lt || col_poc_diff == cur_poc_diff || col_poc_diff == 0 {
            *mv_lx_col = *mv_col;
        } else {
            mv_scale(mv_lx_col, mv_col, col_poc_diff, cur_poc_diff);
        }
        true
    };
    if temp_col.pred_flag & PF_L0 == 0 {
        check_mvset(1, mv_lx_col)
    } else if temp_col.pred_flag == PF_L0 {
        check_mvset(0, mv_lx_col)
    } else if temp_col.pred_flag == PF_BI {
        let mut check_diffpicount = 0;
        for j in 0..2 {
            for i in 0..ref_pic_list[j].refs.len() {
                if ref_pic_list[j].pocs[i] > cur.frame.poc {
                    check_diffpicount += 1;
                    break;
                }
            }
        }
        if check_diffpicount == 0 {
            if list_x == 0 {
                check_mvset(0, mv_lx_col)
            } else {
                check_mvset(1, mv_lx_col)
            }
        } else if cur.sh_collocated_list_is_l1 {
            check_mvset(0, mv_lx_col)
        } else {
            check_mvset(1, mv_lx_col)
        }
    } else {
        false
    }
}

const L0_L1_CAND_IDX: [[u8; 2]; 12] = [
    [0, 1],
    [1, 0],
    [0, 2],
    [2, 0],
    [1, 2],
    [2, 1],
    [0, 3],
    [3, 0],
    [1, 3],
    [3, 1],
    [2, 3],
    [3, 2],
];

#[allow(clippy::too_many_arguments)]
fn derive_spatial_merge_candidates(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
    _log2_cb_size: i32,
    single_mcl_flag: bool,
    part_idx: i32,
    merge_idx: i32,
) -> MvField {
    let min_pu_width = sps.min_pu_width;
    let log2_min_pu = sps.log2_min_cb_size - 1;
    let cand_bottom_left = lc.na.cand_bottom_left;
    let cand_left = lc.na.cand_left;
    let cand_up_left = lc.na.cand_up_left;
    let cand_up = lc.na.cand_up;
    let cand_up_right = lc.na.cand_up_right_sap;

    let xa1 = x0 - 1;
    let ya1 = y0 + npb_h - 1;
    let xb1 = x0 + npb_w - 1;
    let yb1 = y0 - 1;
    let xb0 = x0 + npb_w;
    let yb0 = y0 - 1;
    let xa0 = x0 - 1;
    let ya0 = y0 + npb_h;
    let xb2 = x0 - 1;
    let yb2 = y0 - 1;

    let nb_refs = if lc.sh.slice_type == HEVC_SLICE_P {
        lc.sh.nb_refs[0]
    } else {
        lc.sh.nb_refs[0].min(lc.sh.nb_refs[1])
    };

    let mvf = |cur: &CurPic, x: i32, y: i32| -> MvField {
        let idx = ((y >> log2_min_pu) * min_pu_width + (x >> log2_min_pu)) as usize;
        cur.frame.tab_mvf.get(idx).copied().unwrap_or_default()
    };
    let available = |m: MvField| m.pred_flag != PF_INTRA;

    let mut cands: Vec<MvField> = Vec::new();
    let mut next = |cur: &mut CurPic, cands: &mut Vec<MvField>, c: MvField| {
        let _ = cur;
        cands.push(c);
    };

    // A1
    let is_available_a1 = if (!single_mcl_flag
        && part_idx == 1
        && (lc.cu.part_mode == PART_Nx2N
            || lc.cu.part_mode == PART_nLx2N
            || lc.cu.part_mode == PART_nRx2N))
        || is_diff_mer(pps, xa1, ya1, x0, y0)
    {
        false
    } else {
        let m = mvf(cur, xa1, ya1);
        if cand_left && available(m) {
            next(cur, &mut cands, m);
            true
        } else {
            false
        }
    };

    // B1
    let is_available_b1 = if (!single_mcl_flag
        && part_idx == 1
        && (lc.cu.part_mode == PART_2NxN
            || lc.cu.part_mode == PART_2NxnU
            || lc.cu.part_mode == PART_2NxnD))
        || is_diff_mer(pps, xb1, yb1, x0, y0)
    {
        false
    } else {
        let m = mvf(cur, xb1, yb1);
        if cand_up && available(m) && !(is_available_a1 && compare_mv_ref_idx(&m, &mvf(cur, xa1, ya1))) {
            next(cur, &mut cands, m);
            true
        } else {
            cand_up && available(m)
        }
    };

    // B0
    let is_available_b0 = available(mvf(cur, xb0, yb0))
        && cand_up_right
        && xb0 < sps.width
        && z_scan_block_avail(pps, sps, x0, y0, xb0, yb0)
        && !is_diff_mer(pps, xb0, yb0, x0, y0);
    if is_available_b0
        && !(is_available_b1 && compare_mv_ref_idx(&mvf(cur, xb0, yb0), &mvf(cur, xb1, yb1)))
    {
        let m = mvf(cur, xb0, yb0);
        next(cur, &mut cands, m);
    }

    // A0
    let is_available_a0 = available(mvf(cur, xa0, ya0))
        && cand_bottom_left
        && ya0 < sps.height
        && z_scan_block_avail(pps, sps, x0, y0, xa0, ya0)
        && !is_diff_mer(pps, xa0, ya0, x0, y0);
    if is_available_a0
        && !(is_available_a1 && compare_mv_ref_idx(&mvf(cur, xa0, ya0), &mvf(cur, xa1, ya1)))
    {
        let m = mvf(cur, xa0, ya0);
        next(cur, &mut cands, m);
    }

    // B2
    let is_available_b2 =
        available(mvf(cur, xb2, yb2)) && cand_up_left && !is_diff_mer(pps, xb2, yb2, x0, y0);
    if is_available_b2
        && !(is_available_a1 && compare_mv_ref_idx(&mvf(cur, xb2, yb2), &mvf(cur, xa1, ya1)))
        && !(is_available_b1 && compare_mv_ref_idx(&mvf(cur, xb2, yb2), &mvf(cur, xb1, yb1)))
        && cands.len() != 4
    {
        let m = mvf(cur, xb2, yb2);
        next(cur, &mut cands, m);
    }

    // temporal motion vector candidate
    if lc.sh.slice_temporal_mvp_enabled_flag && (cands.len() as i32) < lc.sh.max_num_merge_cand {
        let (mv_l0_col, avail_l0) =
            temporal_luma_motion_vector(lc, cur, sps, dpb, x0, y0, npb_w, npb_h, 0, 0);
        let (mv_l1_col, avail_l1) = if lc.sh.slice_type == HEVC_SLICE_B {
            temporal_luma_motion_vector(lc, cur, sps, dpb, x0, y0, npb_w, npb_h, 0, 1)
        } else {
            (Mv::default(), false)
        };
        if avail_l0 || avail_l1 {
            let mut m = MvField::default();
            m.pred_flag = avail_l0 as u8 + ((avail_l1 as u8) << 1);
            m.ref_idx = [0, 0];
            m.mv[0] = mv_l0_col;
            m.mv[1] = mv_l1_col;
            cands.push(m);
        }
    }

    let nb_orig_merge_cand = cands.len();

    // combined bi-predictive merge candidates (applies for B slices)
    if lc.sh.slice_type == HEVC_SLICE_B
        && nb_orig_merge_cand > 1
        && (nb_orig_merge_cand as i32) < lc.sh.max_num_merge_cand
    {
        let ref_pic_list = &cur.ref_pic_list;
        let mut comb_idx = 0usize;
        while (cands.len() as i32) < lc.sh.max_num_merge_cand
            && comb_idx < nb_orig_merge_cand * (nb_orig_merge_cand - 1)
        {
            let l0_cand_idx = L0_L1_CAND_IDX[comb_idx][0] as usize;
            let l1_cand_idx = L0_L1_CAND_IDX[comb_idx][1] as usize;
            let l0_cand = cands[l0_cand_idx];
            let l1_cand = cands[l1_cand_idx];
            if (l0_cand.pred_flag & PF_L0) != 0
                && (l1_cand.pred_flag & PF_L1) != 0
                && (ref_pic_list[0].pocs.get(l0_cand.ref_idx[0] as usize)
                    != ref_pic_list[1].pocs.get(l1_cand.ref_idx[1] as usize)
                    || l0_cand.mv[0] != l1_cand.mv[1])
            {
                let mut m = MvField::default();
                m.ref_idx[0] = l0_cand.ref_idx[0];
                m.ref_idx[1] = l1_cand.ref_idx[1];
                m.pred_flag = PF_BI;
                m.mv[0] = l0_cand.mv[0];
                m.mv[1] = l1_cand.mv[1];
                cands.push(m);
            }
            comb_idx += 1;
        }
    }

    // zero candidates
    let mut zero_idx = 0;
    while (cands.len() as i32) < lc.sh.max_num_merge_cand {
        let mut m = MvField::default();
        m.pred_flag = PF_L0 + (((lc.sh.slice_type == HEVC_SLICE_B) as u8) << 1);
        m.ref_idx[0] = if (zero_idx as usize) < nb_refs {
            zero_idx as i8
        } else {
            0
        };
        m.ref_idx[1] = if (zero_idx as usize) < nb_refs {
            zero_idx as i8
        } else {
            0
        };
        cands.push(m);
        zero_idx += 1;
    }
    cands
        .get(merge_idx.max(0) as usize)
        .copied()
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn luma_mv_merge_mode(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    sps: &Sps,
    pps: &Pps,
    dpb: &[Frame],
    x0_in: i32,
    y0_in: i32,
    npb_w_in: i32,
    npb_h_in: i32,
    log2_cb_size: i32,
    part_idx_in: i32,
    merge_idx: i32,
) -> MvField {
    let mut single_mcl_flag = false;
    let ncs = 1 << log2_cb_size;
    let mut x0 = x0_in;
    let mut y0 = y0_in;
    let mut npb_w = npb_w_in;
    let mut npb_h = npb_h_in;
    let mut part_idx = part_idx_in;
    if pps.log2_parallel_merge_level_minus2 + 2 > 2 && ncs == 8 {
        single_mcl_flag = true;
        x0 = lc.cu.x;
        y0 = lc.cu.y;
        npb_w = ncs;
        npb_h = ncs;
        part_idx = 0;
    }
    set_neighbour_available(lc, sps, x0, y0, npb_w, npb_h);
    let mut mv = derive_spatial_merge_candidates(
        lc,
        cur,
        pps,
        sps,
        dpb,
        x0,
        y0,
        npb_w,
        npb_h,
        log2_cb_size,
        single_mcl_flag,
        part_idx,
        merge_idx,
    );
    if mv.pred_flag == PF_BI && npb_w_in + npb_h_in == 12 {
        mv.pred_flag = PF_L0;
    }
    mv
}

fn dist_scale(
    cur: &CurPic,
    mv: &mut Mv,
    x: i32,
    y: i32,
    elist: usize,
    ref_idx_curr: usize,
    ref_idx: usize,
    min_pu_width: i32,
    log2_min_pu: i32,
) {
    let tab = cur.frame.tab_mvf[((y >> log2_min_pu) * min_pu_width + (x >> log2_min_pu)) as usize];
    let ref_pic_elist = cur.ref_pic_list[elist].pocs[tab.ref_idx[elist] as usize];
    let ref_pic_curr = cur.ref_pic_list[ref_idx_curr].pocs[ref_idx];
    if ref_pic_elist != ref_pic_curr {
        let mut poc_diff = cur.frame.poc - ref_pic_elist;
        if poc_diff == 0 {
            poc_diff = 1;
        }
        let src_mv = *mv;
        mv_scale(mv, &src_mv, poc_diff, cur.frame.poc - ref_pic_curr);
    }
}

fn mv_mp_mode_mx(
    cur: &CurPic,
    x: i32,
    y: i32,
    pred_flag_index: usize,
    mv: &mut Mv,
    ref_idx_curr: usize,
    ref_idx: usize,
    min_pu_width: i32,
    log2_min_pu: i32,
) -> bool {
    let tab = cur.frame.tab_mvf[((y >> log2_min_pu) * min_pu_width + (x >> log2_min_pu)) as usize];
    if tab.pred_flag & (1 << pred_flag_index) != 0 {
        let a = cur.ref_pic_list[pred_flag_index]
            .pocs
            .get(tab.ref_idx[pred_flag_index] as usize);
        let b = cur.ref_pic_list[ref_idx_curr].pocs.get(ref_idx);
        if a == b {
            *mv = tab.mv[pred_flag_index];
            return true;
        }
    }
    false
}

fn mv_mp_mode_mx_lt(
    cur: &CurPic,
    x: i32,
    y: i32,
    pred_flag_index: usize,
    mv: &mut Mv,
    ref_idx_curr: usize,
    ref_idx: usize,
    min_pu_width: i32,
    log2_min_pu: i32,
) -> bool {
    let tab = cur.frame.tab_mvf[((y >> log2_min_pu) * min_pu_width + (x >> log2_min_pu)) as usize];
    if tab.pred_flag & (1 << pred_flag_index) != 0 {
        let curr_is_lt = cur.ref_pic_list[ref_idx_curr]
            .is_long_term
            .get(ref_idx)
            .copied()
            .unwrap_or(false);
        let col_is_lt = cur.ref_pic_list[pred_flag_index]
            .is_long_term
            .get(tab.ref_idx[pred_flag_index] as usize)
            .copied()
            .unwrap_or(false);
        if col_is_lt == curr_is_lt {
            *mv = tab.mv[pred_flag_index];
            if !curr_is_lt {
                dist_scale(
                    cur,
                    mv,
                    x,
                    y,
                    pred_flag_index,
                    ref_idx_curr,
                    ref_idx,
                    min_pu_width,
                    log2_min_pu,
                );
            }
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn luma_mv_mvp_mode(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
    _log2_cb_size: i32,
    part_idx: i32,
    mv: &mut MvField,
    mvp_lx_flag: usize,
    list_x: usize,
) {
    let _ = pps;
    let _ = dpb;
    let min_pu_width = sps.min_pu_width;
    let log2_min_pu = sps.log2_min_cb_size - 1;
    let mut is_scaled_flag_l0 = false;
    let mut available_flag_lxa0 = true;
    let mut available_flag_lxb0 = true;
    let mut num_mvp_cand_lx = 0usize;
    let mut mvpcand_list = [Mv::default(); 2];

    let cand_bottom_left = lc.na.cand_bottom_left;
    let cand_left = lc.na.cand_left;
    let cand_up_left = lc.na.cand_up_left;
    let cand_up = lc.na.cand_up;
    let cand_up_right = lc.na.cand_up_right_sap;

    let ref_idx_curr = list_x;
    let ref_idx = mv.ref_idx[list_x] as usize;
    let pred_flag_index_l0 = list_x;
    let pred_flag_index_l1 = 1 - list_x;

    let xa0 = x0 - 1;
    let ya0 = y0 + npb_h;
    let is_available_a0 = mvf_available(cur, xa0, ya0, min_pu_width, log2_min_pu)
        && cand_bottom_left
        && ya0 < sps.height
        && z_scan_block_avail(pps, sps, x0, y0, xa0, ya0);
    let xa1 = x0 - 1;
    let ya1 = y0 + npb_h - 1;
    let is_available_a1 = mvf_available(cur, xa1, ya1, min_pu_width, log2_min_pu) && cand_left;
    if is_available_a0 || is_available_a1 {
        is_scaled_flag_l0 = true;
    }
    let mut mxa = Mv::default();
    let mut mxb = Mv::default();
    let mut found_a = false;
    if is_available_a0 {
        if mv_mp_mode_mx(
            cur,
            xa0,
            ya0,
            pred_flag_index_l0,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx(
            cur,
            xa0,
            ya0,
            pred_flag_index_l1,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_a = true;
        }
    }
    if !found_a && is_available_a1 {
        if mv_mp_mode_mx(
            cur,
            xa1,
            ya1,
            pred_flag_index_l0,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx(
            cur,
            xa1,
            ya1,
            pred_flag_index_l1,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_a = true;
        }
    }
    if !found_a && is_available_a0 {
        if mv_mp_mode_mx_lt(
            cur,
            xa0,
            ya0,
            pred_flag_index_l0,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx_lt(
            cur,
            xa0,
            ya0,
            pred_flag_index_l1,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_a = true;
        }
    }
    if !found_a && is_available_a1 {
        if mv_mp_mode_mx_lt(
            cur,
            xa1,
            ya1,
            pred_flag_index_l0,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx_lt(
            cur,
            xa1,
            ya1,
            pred_flag_index_l1,
            &mut mxa,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_a = true;
        }
    }
    if found_a {
        available_flag_lxa0 = true;
    } else {
        available_flag_lxa0 = false;
    }

    let xb0 = x0 + npb_w;
    let yb0 = y0 - 1;
    let is_available_b0 = mvf_available(cur, xb0, yb0, min_pu_width, log2_min_pu)
        && cand_up_right
        && xb0 < sps.width
        && z_scan_block_avail(pps, sps, x0, y0, xb0, yb0);
    let xb1 = x0 + npb_w - 1;
    let yb1 = y0 - 1;
    let is_available_b1 = mvf_available(cur, xb1, yb1, min_pu_width, log2_min_pu) && cand_up;
    let xb2 = x0 - 1;
    let yb2 = y0 - 1;
    let is_available_b2 = mvf_available(cur, xb2, yb2, min_pu_width, log2_min_pu) && cand_up_left;

    let mut found_b = false;
    if is_available_b0 {
        if mv_mp_mode_mx(
            cur,
            xb0,
            yb0,
            pred_flag_index_l0,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx(
            cur,
            xb0,
            yb0,
            pred_flag_index_l1,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_b = true;
        }
    }
    if !found_b && is_available_b1 {
        if mv_mp_mode_mx(
            cur,
            xb1,
            yb1,
            pred_flag_index_l0,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx(
            cur,
            xb1,
            yb1,
            pred_flag_index_l1,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_b = true;
        }
    }
    if !found_b && is_available_b2 {
        if mv_mp_mode_mx(
            cur,
            xb2,
            yb2,
            pred_flag_index_l0,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) || mv_mp_mode_mx(
            cur,
            xb2,
            yb2,
            pred_flag_index_l1,
            &mut mxb,
            ref_idx_curr,
            ref_idx,
            min_pu_width,
            log2_min_pu,
        ) {
            found_b = true;
        }
    }
    available_flag_lxb0 = found_b;

    if !is_scaled_flag_l0 {
        if available_flag_lxb0 {
            available_flag_lxa0 = true;
            mxa = mxb;
        }
        available_flag_lxb0 = false;
        if is_available_b0 {
            available_flag_lxb0 = mv_mp_mode_mx_lt(
                cur,
                xb0,
                yb0,
                pred_flag_index_l0,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            ) || mv_mp_mode_mx_lt(
                cur,
                xb0,
                yb0,
                pred_flag_index_l1,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            );
        }
        if is_available_b1 && !available_flag_lxb0 {
            available_flag_lxb0 = mv_mp_mode_mx_lt(
                cur,
                xb1,
                yb1,
                pred_flag_index_l0,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            ) || mv_mp_mode_mx_lt(
                cur,
                xb1,
                yb1,
                pred_flag_index_l1,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            );
        }
        if is_available_b2 && !available_flag_lxb0 {
            available_flag_lxb0 = mv_mp_mode_mx_lt(
                cur,
                xb2,
                yb2,
                pred_flag_index_l0,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            ) || mv_mp_mode_mx_lt(
                cur,
                xb2,
                yb2,
                pred_flag_index_l1,
                &mut mxb,
                ref_idx_curr,
                ref_idx,
                min_pu_width,
                log2_min_pu,
            );
        }
    }

    if available_flag_lxa0 {
        mvpcand_list[num_mvp_cand_lx] = mxa;
        num_mvp_cand_lx += 1;
    }
    if available_flag_lxb0 && (num_mvp_cand_lx == 0 || mxa.x != mxb.x || mxa.y != mxb.y) {
        mvpcand_list[num_mvp_cand_lx] = mxb;
        num_mvp_cand_lx += 1;
    }
    if num_mvp_cand_lx < 2
        && lc.sh.slice_temporal_mvp_enabled_flag
        && mvp_lx_flag == num_mvp_cand_lx
    {
        let (mv_col, available_col) =
            temporal_luma_motion_vector(lc, cur, sps, dpb, x0, y0, npb_w, npb_h, ref_idx, list_x);
        if available_col {
            mvpcand_list[num_mvp_cand_lx] = mv_col;
            num_mvp_cand_lx += 1;
        }
    }
    mv.mv[list_x] = mvpcand_list[mvp_lx_flag & 1];
    let _ = part_idx;
}

fn mvf_available(cur: &CurPic, x: i32, y: i32, min_pu_width: i32, log2_min_pu: i32) -> bool {
    if x < 0 || y < 0 {
        return false;
    }
    let idx = ((y >> log2_min_pu) * min_pu_width + (x >> log2_min_pu)) as usize;
    cur.frame
        .tab_mvf
        .get(idx)
        .map(|m| m.pred_flag != PF_INTRA)
        .unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn hevc_luma_mv_mvp_mode(
    lc: &mut DecodeState,
    cur: &mut CurPic,
    pps: &Pps,
    sps: &Sps,
    dpb: &[Frame],
    x0: i32,
    y0: i32,
    npb_w: i32,
    npb_h: i32,
    log2_cb_size: i32,
    part_idx: i32,
    mv: &mut MvField,
) {
    set_neighbour_available(lc, sps, x0, y0, npb_w, npb_h);
    mv.pred_flag = 0;
    let mut inter_pred_idc = PRED_L0;
    if lc.sh.slice_type == HEVC_SLICE_B {
        inter_pred_idc = lc.inter_pred_idc_decode(npb_w, npb_h);
    }

    if inter_pred_idc != PRED_L1 {
        if lc.sh.nb_refs[0] > 0 {
            mv.ref_idx[0] = lc.ref_idx_lx_decode(lc.sh.nb_refs[0]) as i8;
        }
        mv.pred_flag = PF_L0;
        lc.hls_mvd_coding();
        let mvp_flag = lc.mvp_lx_flag_decode() as usize;
        luma_mv_mvp_mode(
            lc,
            cur,
            pps,
            sps,
            dpb,
            x0,
            y0,
            npb_w,
            npb_h,
            log2_cb_size,
            part_idx,
            mv,
            mvp_flag,
            0,
        );
        mv.mv[0].x += lc.pu.mvd.x;
        mv.mv[0].y += lc.pu.mvd.y;
    }

    if inter_pred_idc != PRED_L0 {
        if lc.sh.nb_refs[1] > 0 {
            mv.ref_idx[1] = lc.ref_idx_lx_decode(lc.sh.nb_refs[1]) as i8;
        }
        if lc.sh.mvd_l1_zero_flag && inter_pred_idc == PRED_BI {
            lc.pu.mvd = Mv::default();
        } else {
            lc.hls_mvd_coding();
        }
        mv.pred_flag += PF_L1;
        let mvp_flag = lc.mvp_lx_flag_decode() as usize;
        luma_mv_mvp_mode(
            lc,
            cur,
            pps,
            sps,
            dpb,
            x0,
            y0,
            npb_w,
            npb_h,
            log2_cb_size,
            part_idx,
            mv,
            mvp_flag,
            1,
        );
        mv.mv[1].x += lc.pu.mvd.x;
        mv.mv[1].y += lc.pu.mvd.y;
    }
}

// ===========================================================================
// Motion compensation (hevc/dsp_template.c, h26x/h2656_inter_template.c)
// ===========================================================================

/// Unshifted 8-tap luma interpolation (`h2656_inter_template.c`), returning
/// values in the C intermediate scale (`x << (14 - bit_depth)` after the
/// `>> (BIT_DEPTH - 8)` normalisation of the horizontal pass).
#[allow(clippy::too_many_arguments)]
fn qpel_block(
    src: &[Pixel],
    sstride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx: usize,
    my: usize,
    pic_w: i32,
    pic_h: i32,
    bit_depth: i32,
) -> Vec<i32> {
    let hf = &QPEL_FILTERS[mx.min(3)];
    let vf = &QPEL_FILTERS[my.min(3)];
    let shift = bit_depth - 8;
    let sample = |x: i32, y: i32| -> i32 {
        let xx = x.clamp(0, pic_w - 1) as usize;
        let yy = y.clamp(0, pic_h - 1) as usize;
        src[yy * sstride + xx] as i32
    };
    let mut out = vec![0i32; w * h];
    if mx == 0 && my == 0 {
        for yy in 0..h {
            for xx in 0..w {
                out[yy * w + xx] = sample(x0 + xx as i32, y0 + yy as i32) << (14 - bit_depth);
            }
        }
    } else if my == 0 {
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += hf[k] as i32 * sample(x0 + xx as i32 - 3 + k as i32, y0 + yy as i32);
                }
                out[yy * w + xx] = acc >> shift;
            }
        }
    } else if mx == 0 {
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += vf[k] as i32 * sample(x0 + xx as i32, y0 + yy as i32 - 3 + k as i32);
                }
                out[yy * w + xx] = acc >> shift;
            }
        }
    } else {
        let rows = h + 7;
        let mut tmp = vec![0i32; rows * w];
        for r in 0..rows {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += hf[k] as i32 * sample(x0 + xx as i32 - 3 + k as i32, y0 - 3 + r as i32);
                }
                tmp[r * w + xx] = acc >> shift;
            }
        }
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += vf[k] as i32 * tmp[(yy + k) * w + xx];
                }
                out[yy * w + xx] = acc >> 6;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn qpel_uni(
    dst: &mut [Pixel],
    doff: usize,
    dstride: usize,
    src: &[Pixel],
    sstride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx: usize,
    my: usize,
    pic_w: i32,
    pic_h: i32,
    weight: Option<(i32, i32, i32)>,
    bit_depth: i32,
) {
    let v = qpel_block(
        src, sstride, w, h, x0, y0, mx, my, pic_w, pic_h, bit_depth,
    );
    let shift = match weight {
        Some((d, _, _)) => d + 14 - bit_depth,
        None => 14 - bit_depth,
    };
    let offset = 1 << (shift - 1);
    for yy in 0..h {
        for xx in 0..w {
            let val = v[yy * w + xx];
            dst[doff + yy * dstride + xx] = match weight {
                Some((_, wx, ox)) => clip_pixel_bd(
                    ((val * wx + offset) >> shift) + (ox << (bit_depth - 8)),
                    bit_depth,
                ),
                None => clip_pixel_bd((val + offset) >> shift, bit_depth),
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qpel_bi(
    dst: &mut [Pixel],
    doff: usize,
    dstride: usize,
    src0: &[Pixel],
    s0stride: usize,
    src1: &[Pixel],
    s1stride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx0: usize,
    my0: usize,
    x1: i32,
    y1: i32,
    mx1: usize,
    my1: usize,
    pic_w: i32,
    pic_h: i32,
    weight: Option<(i32, i32, i32, i32)>,
    bit_depth: i32,
) {
    let a = qpel_block(
        src0, s0stride, w, h, x0, y0, mx0, my0, pic_w, pic_h, bit_depth,
    );
    let b = qpel_block(
        src1, s1stride, w, h, x1, y1, mx1, my1, pic_w, pic_h, bit_depth,
    );
    for yy in 0..h {
        for xx in 0..w {
            let va = a[yy * w + xx];
            let vb = b[yy * w + xx];
            dst[doff + yy * dstride + xx] = match weight {
                Some((denom, w0, w1, off)) => {
                    let log2wd = denom + 14 - bit_depth;
                    let ox = (off << (bit_depth - 8)) + 1;
                    clip_pixel_bd(
                        (vb * w1 + va * w0 + ox * (1 << log2wd)) >> (log2wd + 1),
                        bit_depth,
                    )
                }
                None => clip_pixel_bd(
                    (vb + va + (1 << (14 - bit_depth))) >> (15 - bit_depth),
                    bit_depth,
                ),
            };
        }
    }
}

/// Unshifted 4-tap chroma interpolation, same scale conventions as
/// `qpel_block`.
#[allow(clippy::too_many_arguments)]
fn epel_block(
    src: &[Pixel],
    sstride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx: usize,
    my: usize,
    pic_w: i32,
    pic_h: i32,
    bit_depth: i32,
) -> Vec<i32> {
    let hf = &EPEL_FILTERS[mx.min(7)];
    let vf = &EPEL_FILTERS[my.min(7)];
    let shift = bit_depth - 8;
    let sample = |x: i32, y: i32| -> i32 {
        let xx = x.clamp(0, pic_w - 1) as usize;
        let yy = y.clamp(0, pic_h - 1) as usize;
        src[yy * sstride + xx] as i32
    };
    let mut out = vec![0i32; w * h];
    if mx == 0 && my == 0 {
        for yy in 0..h {
            for xx in 0..w {
                out[yy * w + xx] = sample(x0 + xx as i32, y0 + yy as i32) << (14 - bit_depth);
            }
        }
    } else if my == 0 {
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..4 {
                    acc += hf[k] as i32 * sample(x0 + xx as i32 - 1 + k as i32, y0 + yy as i32);
                }
                out[yy * w + xx] = acc >> shift;
            }
        }
    } else if mx == 0 {
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..4 {
                    acc += vf[k] as i32 * sample(x0 + xx as i32, y0 + yy as i32 - 1 + k as i32);
                }
                out[yy * w + xx] = acc >> shift;
            }
        }
    } else {
        let rows = h + 3;
        let mut tmp = vec![0i32; rows * w];
        for r in 0..rows {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..4 {
                    acc += hf[k] as i32 * sample(x0 + xx as i32 - 1 + k as i32, y0 - 1 + r as i32);
                }
                tmp[r * w + xx] = acc >> shift;
            }
        }
        for yy in 0..h {
            for xx in 0..w {
                let mut acc = 0i32;
                for k in 0..4 {
                    acc += vf[k] as i32 * tmp[(yy + k) * w + xx];
                }
                out[yy * w + xx] = acc >> 6;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn epel_uni(
    dst: &mut [Pixel],
    doff: usize,
    dstride: usize,
    src: &[Pixel],
    sstride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx: usize,
    my: usize,
    pic_w: i32,
    pic_h: i32,
    weight: Option<(i32, i32, i32)>,
    bit_depth: i32,
) {
    let v = epel_block(
        src, sstride, w, h, x0, y0, mx, my, pic_w, pic_h, bit_depth,
    );
    let shift = match weight {
        Some((d, _, _)) => d + 14 - bit_depth,
        None => 14 - bit_depth,
    };
    let offset = 1 << (shift - 1);
    for yy in 0..h {
        for xx in 0..w {
            let val = v[yy * w + xx];
            dst[doff + yy * dstride + xx] = match weight {
                Some((_, wx, ox)) => clip_pixel_bd(
                    ((val * wx + offset) >> shift) + (ox << (bit_depth - 8)),
                    bit_depth,
                ),
                None => clip_pixel_bd((val + offset) >> shift, bit_depth),
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn epel_bi(
    dst: &mut [Pixel],
    doff: usize,
    dstride: usize,
    src0: &[Pixel],
    s0stride: usize,
    src1: &[Pixel],
    s1stride: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    mx0: usize,
    my0: usize,
    x1: i32,
    y1: i32,
    mx1: usize,
    my1: usize,
    pic_w: i32,
    pic_h: i32,
    weight: Option<(i32, i32, i32, i32)>,
    bit_depth: i32,
) {
    let a = epel_block(
        src0, s0stride, w, h, x0, y0, mx0, my0, pic_w, pic_h, bit_depth,
    );
    let b = epel_block(
        src1, s1stride, w, h, x1, y1, mx1, my1, pic_w, pic_h, bit_depth,
    );
    for yy in 0..h {
        for xx in 0..w {
            let va = a[yy * w + xx];
            let vb = b[yy * w + xx];
            dst[doff + yy * dstride + xx] = match weight {
                Some((denom, w0, w1, off)) => {
                    let log2wd = denom + 14 - bit_depth;
                    let ox = (off << (bit_depth - 8)) + 1;
                    clip_pixel_bd(
                        (vb * w1 + va * w0 + ox * (1 << log2wd)) >> (log2wd + 1),
                        bit_depth,
                    )
                }
                None => clip_pixel_bd(
                    (vb + va + (1 << (14 - bit_depth))) >> (15 - bit_depth),
                    bit_depth,
                ),
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn luma_mc_uni(
    cur: &mut CurPic,
    sps: &Sps,
    ref_frame: &Frame,
    mv: &Mv,
    x_off: i32,
    y_off: i32,
    block_w: i32,
    block_h: i32,
    weight: Option<(i32, i32, i32)>,
) {
    let mx = (mv.x & 3) as usize;
    let my = (mv.y & 3) as usize;
    let x = x_off + (mv.x >> 2);
    let y = y_off + (mv.y >> 2);
    let stride = cur.frame.linesize[0];
    qpel_uni(
        &mut cur.frame.data[0],
        (y_off as usize) * stride + x_off as usize,
        stride,
        &ref_frame.data[0],
        ref_frame.linesize[0],
        block_w as usize,
        block_h as usize,
        x,
        y,
        mx,
        my,
        sps.width,
        sps.height,
        weight,
        sps.bit_depth,
    );
}

#[allow(clippy::too_many_arguments)]
fn luma_mc_bi(
    cur: &mut CurPic,
    sps: &Sps,
    ref0: &Frame,
    mv0: &Mv,
    ref1: &Frame,
    mv1: &Mv,
    x_off: i32,
    y_off: i32,
    block_w: i32,
    block_h: i32,
    weight: Option<(i32, i32, i32, i32)>,
) {
    let stride = cur.frame.linesize[0];
    qpel_bi(
        &mut cur.frame.data[0],
        (y_off as usize) * stride + x_off as usize,
        stride,
        &ref0.data[0],
        ref0.linesize[0],
        &ref1.data[0],
        ref1.linesize[0],
        block_w as usize,
        block_h as usize,
        x_off + (mv0.x >> 2),
        y_off + (mv0.y >> 2),
        (mv0.x & 3) as usize,
        (mv0.y & 3) as usize,
        x_off + (mv1.x >> 2),
        y_off + (mv1.y >> 2),
        (mv1.x & 3) as usize,
        (mv1.y & 3) as usize,
        sps.width,
        sps.height,
        weight,
        sps.bit_depth,
    );
}

#[allow(clippy::too_many_arguments)]
fn chroma_mc_uni(
    cur: &mut CurPic,
    sps: &Sps,
    ref_frame: &Frame,
    current_mv: &MvField,
    reflist: usize,
    x_off: i32,
    y_off: i32,
    block_w: i32,
    block_h: i32,
    weight: Option<(i32, i32, i32)>,
    plane: usize,
) {
    let mv = &current_mv.mv[reflist];
    let hshift = sps.hshift[plane];
    let vshift = sps.vshift[plane];
    let pic_w = sps.width >> hshift;
    let pic_h = sps.height >> vshift;
    // FFmpeg: av_zero_extend(mv->x, 2 + hshift)
    let mx = (mv.x & ((1 << (2 + hshift)) - 1)) as usize;
    let my = (mv.y & ((1 << (2 + vshift)) - 1)) as usize;
    let _mx = mx << (1 - hshift);
    let _my = my << (1 - vshift);
    let x = x_off + (mv.x >> (2 + hshift));
    let y = y_off + (mv.y >> (2 + vshift));
    let stride = cur.frame.linesize[plane];
    epel_uni(
        &mut cur.frame.data[plane],
        (y_off as usize) * stride + x_off as usize,
        stride,
        &ref_frame.data[plane],
        ref_frame.linesize[plane],
        block_w as usize,
        block_h as usize,
        x,
        y,
        _mx as usize,
        _my as usize,
        pic_w,
        pic_h,
        weight,
        sps.bit_depth,
    );
}

#[allow(clippy::too_many_arguments)]
fn chroma_mc_bi(
    cur: &mut CurPic,
    sps: &Sps,
    ref0: &Frame,
    ref1: &Frame,
    current_mv: &MvField,
    x_off: i32,
    y_off: i32,
    block_w: i32,
    block_h: i32,
    weight: Option<(i32, i32, i32, i32)>,
    plane: usize,
) {
    let hshift = sps.hshift[plane];
    let vshift = sps.vshift[plane];
    let pic_w = sps.width >> hshift;
    let pic_h = sps.height >> vshift;
    let mv0 = &current_mv.mv[0];
    let mv1 = &current_mv.mv[1];
    let mx0 = (mv0.x & ((1 << (2 + hshift)) - 1)) as usize;
    let my0 = (mv0.y & ((1 << (2 + vshift)) - 1)) as usize;
    let mx1 = (mv1.x & ((1 << (2 + hshift)) - 1)) as usize;
    let my1 = (mv1.y & ((1 << (2 + vshift)) - 1)) as usize;
    let _mx0 = mx0 << (1 - hshift);
    let _my0 = my0 << (1 - vshift);
    let _mx1 = mx1 << (1 - hshift);
    let _my1 = my1 << (1 - vshift);
    let x0 = x_off + (mv0.x >> (2 + hshift));
    let y0 = y_off + (mv0.y >> (2 + vshift));
    let x1 = x_off + (mv1.x >> (2 + hshift));
    let y1 = y_off + (mv1.y >> (2 + vshift));
    let stride = cur.frame.linesize[plane];
    epel_bi(
        &mut cur.frame.data[plane],
        (y_off as usize) * stride + x_off as usize,
        stride,
        &ref0.data[plane],
        ref0.linesize[plane],
        &ref1.data[plane],
        ref1.linesize[plane],
        block_w as usize,
        block_h as usize,
        x0,
        y0,
        _mx0 as usize,
        _my0 as usize,
        x1,
        y1,
        _mx1 as usize,
        _my1 as usize,
        pic_w,
        pic_h,
        weight,
        sps.bit_depth,
    );
}
