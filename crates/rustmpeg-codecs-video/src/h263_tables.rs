//! H.263 tables — ported from FFmpeg 9.1 `libavcodec/h263data.c`,
//! `mpegvideodata.c`, `h263dsp.c`, `mpegvideo_unquantize.c` (scan table)
//! and `mpegvideo.c` (block index layout).
//!
//! All arrays are verbatim copies of the upstream release/9.1 tables.

use rustmpeg_util::AVRational;

/// `ff_mba_max` — largest MBA index per MBA-length class.
pub const MBA_MAX: [u16; 6] = [47, 98, 395, 1583, 6335, 9215];
/// `ff_mba_length` — MBA field width per class.
pub const MBA_LENGTH: [u8; 7] = [6, 7, 9, 11, 13, 14, 14];

/// `ff_h263_format[8][2]` (width, height).
pub const H263_FORMAT: [[u16; 2]; 8] = [
    [0, 0],
    [128, 96],
    [176, 144],
    [352, 288],
    [704, 576],
    [1408, 1152],
    [0, 0],
    [0, 0],
];

/// `ff_h263_pixel_aspect[16]`.
pub const H263_PIXEL_ASPECT: [AVRational; 16] = [
    AVRational { num: 0, den: 1 },
    AVRational { num: 1, den: 1 },
    AVRational { num: 12, den: 11 },
    AVRational { num: 10, den: 11 },
    AVRational { num: 16, den: 11 },
    AVRational { num: 40, den: 33 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
    AVRational { num: 0, den: 1 },
];

/* intra MCBPC, mb_type = (intra), then (intraq) */
pub const INTRA_MCBPC_CODE: [u8; 9] = [1, 1, 2, 3, 1, 1, 2, 3, 1];
pub const INTRA_MCBPC_BITS: [u8; 9] = [1, 3, 3, 3, 4, 6, 6, 6, 9];

/* inter MCBPC, mb_type = (inter), (intra), (interq), (intraq), (inter4v) */
pub const INTER_MCBPC_CODE: [u32; 28] = [
    1, 3, 2, 5, 3, 4, 3, 3, 3, 7, 6, 5, 4, 4, 3, 2, 2, 5, 4, 5, 1, 0, 0, 0, 2, 12, 14, 15,
];
pub const INTER_MCBPC_BITS: [u8; 28] = [
    1, 4, 4, 6, 5, 8, 8, 7, 3, 7, 7, 9, 6, 9, 9, 9, 3, 7, 7, 8, 9, 0, 0, 0, 11, 13, 13, 13,
];

/* B-frame macroblock type table (code, bits) */
pub const MBTYPE_B_TAB: [[u8; 2]; 15] = [
    [1, 1],
    [3, 3],
    [1, 5],
    [4, 4],
    [5, 4],
    [6, 6],
    [2, 4],
    [3, 4],
    [7, 6],
    [4, 6],
    [5, 6],
    [1, 6],
    [1, 10],
    [1, 7],
    [1, 8],
];

/// `h263_mb_type_b_map[15]` — FFmpeg macroblock type flags.
pub const MB_TYPE_B_MAP: [i32; 15] = [
    MB_TYPE_DIRECT2 | MB_TYPE_BIDIR_MV,
    MB_TYPE_DIRECT2 | MB_TYPE_BIDIR_MV | MB_TYPE_CBP,
    MB_TYPE_DIRECT2 | MB_TYPE_BIDIR_MV | MB_TYPE_CBP | MB_TYPE_QUANT,
    MB_TYPE_FORWARD_MV | MB_TYPE_16X16,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_16X16,
    MB_TYPE_FORWARD_MV | MB_TYPE_CBP | MB_TYPE_QUANT | MB_TYPE_16X16,
    MB_TYPE_BACKWARD_MV | MB_TYPE_16X16,
    MB_TYPE_BACKWARD_MV | MB_TYPE_CBP | MB_TYPE_16X16,
    MB_TYPE_BACKWARD_MV | MB_TYPE_CBP | MB_TYPE_QUANT | MB_TYPE_16X16,
    MB_TYPE_BIDIR_MV | MB_TYPE_16X16,
    MB_TYPE_BIDIR_MV | MB_TYPE_CBP | MB_TYPE_16X16,
    MB_TYPE_BIDIR_MV | MB_TYPE_CBP | MB_TYPE_QUANT | MB_TYPE_16X16,
    0, // stuffing
    MB_TYPE_INTRA | MB_TYPE_CBP,
    MB_TYPE_INTRA | MB_TYPE_CBP | MB_TYPE_QUANT,
];

pub const CBPC_B_TAB: [[u8; 2]; 4] = [[0, 1], [2, 2], [7, 3], [6, 3]];

pub const CBPY_TAB: [[u8; 2]; 16] = [
    [3, 4],
    [5, 5],
    [4, 5],
    [9, 4],
    [3, 5],
    [7, 4],
    [2, 6],
    [11, 4],
    [2, 5],
    [3, 6],
    [5, 4],
    [10, 4],
    [4, 4],
    [8, 4],
    [6, 4],
    [3, 2],
];

pub const MVTAB: [[u8; 2]; 33] = [
    [1, 1],
    [1, 2],
    [1, 3],
    [1, 4],
    [3, 6],
    [5, 7],
    [4, 7],
    [3, 7],
    [11, 9],
    [10, 9],
    [9, 9],
    [17, 10],
    [16, 10],
    [15, 10],
    [14, 10],
    [13, 10],
    [12, 10],
    [11, 10],
    [10, 10],
    [9, 10],
    [8, 10],
    [7, 10],
    [6, 10],
    [5, 10],
    [4, 10],
    [7, 11],
    [6, 11],
    [5, 11],
    [4, 11],
    [3, 11],
    [2, 11],
    [3, 12],
    [2, 12],
];

/* third non intra table: ff_inter_vlc[n] = (code, bits) */
pub const INTER_VLC: [[u16; 2]; 103] = [
    [0x2, 2],
    [0xf, 4],
    [0x15, 6],
    [0x17, 7],
    [0x1f, 8],
    [0x25, 9],
    [0x24, 9],
    [0x21, 10],
    [0x20, 10],
    [0x7, 11],
    [0x6, 11],
    [0x20, 11],
    [0x6, 3],
    [0x14, 6],
    [0x1e, 8],
    [0xf, 10],
    [0x21, 11],
    [0x50, 12],
    [0xe, 4],
    [0x1d, 8],
    [0xe, 10],
    [0x51, 12],
    [0xd, 5],
    [0x23, 9],
    [0xd, 10],
    [0xc, 5],
    [0x22, 9],
    [0x52, 12],
    [0xb, 5],
    [0xc, 10],
    [0x53, 12],
    [0x13, 6],
    [0xb, 10],
    [0x54, 12],
    [0x12, 6],
    [0xa, 10],
    [0x11, 6],
    [0x9, 10],
    [0x10, 6],
    [0x8, 10],
    [0x16, 7],
    [0x55, 12],
    [0x15, 7],
    [0x14, 7],
    [0x1c, 8],
    [0x1b, 8],
    [0x21, 9],
    [0x20, 9],
    [0x1f, 9],
    [0x1e, 9],
    [0x1d, 9],
    [0x1c, 9],
    [0x1b, 9],
    [0x1a, 9],
    [0x22, 11],
    [0x23, 11],
    [0x56, 12],
    [0x57, 12],
    [0x7, 4],
    [0x19, 9],
    [0x5, 11],
    [0xf, 6],
    [0x4, 11],
    [0xe, 6],
    [0xd, 6],
    [0xc, 6],
    [0x13, 7],
    [0x12, 7],
    [0x11, 7],
    [0x10, 7],
    [0x1a, 8],
    [0x19, 8],
    [0x18, 8],
    [0x17, 8],
    [0x16, 8],
    [0x15, 8],
    [0x14, 8],
    [0x13, 8],
    [0x18, 9],
    [0x17, 9],
    [0x16, 9],
    [0x15, 9],
    [0x14, 9],
    [0x13, 9],
    [0x12, 9],
    [0x11, 9],
    [0x7, 10],
    [0x6, 10],
    [0x5, 10],
    [0x4, 10],
    [0x24, 11],
    [0x25, 11],
    [0x26, 11],
    [0x27, 11],
    [0x58, 12],
    [0x59, 12],
    [0x5a, 12],
    [0x5b, 12],
    [0x5c, 12],
    [0x5d, 12],
    [0x5e, 12],
    [0x5f, 12],
    [0x3, 7],
];

pub const INTER_LEVEL: [i8; 102] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3,
    1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1,
    2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1,
];

pub const INTER_RUN: [i8; 102] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5,
    6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    25, 26, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
];

/* intra AIC table: intra_vlc_aic[n] = (code, bits) */
pub const INTRA_VLC_AIC: [[u16; 2]; 103] = [
    [0x2, 2],
    [0x6, 3],
    [0xe, 4],
    [0xc, 5],
    [0xd, 5],
    [0x10, 6],
    [0x11, 6],
    [0x12, 6],
    [0x16, 7],
    [0x1b, 8],
    [0x20, 9],
    [0x21, 9],
    [0x1a, 9],
    [0x1b, 9],
    [0x1c, 9],
    [0x1d, 9],
    [0x1e, 9],
    [0x1f, 9],
    [0x23, 11],
    [0x22, 11],
    [0x57, 12],
    [0x56, 12],
    [0x55, 12],
    [0x54, 12],
    [0x53, 12],
    [0xf, 4],
    [0x14, 6],
    [0x14, 7],
    [0x1e, 8],
    [0xf, 10],
    [0x21, 11],
    [0x50, 12],
    [0xb, 5],
    [0x15, 7],
    [0xe, 10],
    [0x9, 10],
    [0x15, 6],
    [0x1d, 8],
    [0xd, 10],
    [0x51, 12],
    [0x13, 6],
    [0x23, 9],
    [0x7, 11],
    [0x17, 7],
    [0x22, 9],
    [0x52, 12],
    [0x1c, 8],
    [0xc, 10],
    [0x1f, 8],
    [0xb, 10],
    [0x25, 9],
    [0xa, 10],
    [0x24, 9],
    [0x6, 11],
    [0x21, 10],
    [0x20, 10],
    [0x8, 10],
    [0x20, 11],
    [0x7, 4],
    [0xc, 6],
    [0x10, 7],
    [0x13, 8],
    [0x11, 9],
    [0x12, 9],
    [0x4, 10],
    [0x27, 11],
    [0x26, 11],
    [0x5f, 12],
    [0xf, 6],
    [0x13, 9],
    [0x5, 10],
    [0x25, 11],
    [0xe, 6],
    [0x14, 9],
    [0x24, 11],
    [0xd, 6],
    [0x6, 10],
    [0x5e, 12],
    [0x11, 7],
    [0x7, 10],
    [0x13, 7],
    [0x5d, 12],
    [0x12, 7],
    [0x5c, 12],
    [0x14, 8],
    [0x5b, 12],
    [0x15, 8],
    [0x1a, 8],
    [0x19, 8],
    [0x18, 8],
    [0x17, 8],
    [0x16, 8],
    [0x19, 9],
    [0x15, 9],
    [0x16, 9],
    [0x18, 9],
    [0x17, 9],
    [0x4, 11],
    [0x5, 11],
    [0x58, 12],
    [0x59, 12],
    [0x5a, 12],
    [0x3, 7],
];

pub const INTRA_RUN_AIC: [i8; 102] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 11, 12, 13, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
];

pub const INTRA_LEVEL_AIC: [i8; 102] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 1,
    2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1,
    1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// `H263_RL_NB_ELEMS`.
pub const H263_RL_NB_ELEMS: usize = 102;
/// `H263_RL_NON_LAST_CODES` (`rl->last`): first index of last=1 entries.
pub const H263_RL_NON_LAST_CODES: usize = 58;

/// `ff_aic_dc_scale_table[32]`.
pub const AIC_DC_SCALE_TABLE: [u8; 32] = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48,
    50, 52, 54, 56, 58, 60, 62,
];

/// `ff_mpeg12_dc_scale_table[0]` = `ff_mpeg1_dc_scale_table[32]`.
pub const MPEG1_DC_SCALE_TABLE: [u8; 32] = [8; 32];

/// `ff_modified_quant_tab[2][32]`.
pub const MODIFIED_QUANT_TAB: [[u8; 32]; 2] = [
    [
        0, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28,
    ],
    [
        0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27,
        28, 29, 30, 31, 31, 31, 26,
    ],
];

/// `ff_h263_chroma_qscale_table[32]`.
pub const H263_CHROMA_QSCALE_TABLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14,
    14, 15, 15, 15, 15, 15,
];

/// `ff_default_chroma_qscale_table[32]`.
pub const DEFAULT_CHROMA_QSCALE_TABLE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

/// `ff_alternate_horizontal_scan[64]` (used for AIC AC prediction, top).
pub const ALTERNATE_HORIZONTAL_SCAN: [u8; 64] = [
    0, 1, 2, 3, 8, 9, 16, 17, 10, 11, 4, 5, 6, 7, 15, 14, 13, 12, 19, 18, 24, 25, 32, 33, 26,
    27, 20, 21, 22, 23, 28, 29, 30, 31, 34, 35, 40, 41, 48, 49, 42, 43, 36, 37, 38, 39, 44, 45,
    46, 47, 50, 51, 56, 57, 58, 59, 52, 53, 54, 55, 60, 61, 62, 63,
];

/// `ff_alternate_vertical_scan[64]` (used for AIC AC prediction, left).
pub const ALTERNATE_VERTICAL_SCAN: [u8; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12,
    19, 27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37,
    45, 53, 61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];

/// FFmpeg macroblock type flags (`mpegutils.h`).
pub const MB_TYPE_INTRA: i32 = 0x0001;
pub const MB_TYPE_CBP: i32 = 0x0002;
pub const MB_TYPE_QUANT: i32 = 0x0004;
pub const MB_TYPE_16X16: i32 = 0x0008;
pub const MB_TYPE_16X8: i32 = 0x0010;
pub const MB_TYPE_8X8: i32 = 0x0020;
pub const MB_TYPE_8X16: i32 = 0x0040;
pub const MB_TYPE_DIRECT2: i32 = 0x0100;
pub const MB_TYPE_ACPRED: i32 = 0x0200;
pub const MB_TYPE_FORWARD_MV: i32 = 0x1000;
pub const MB_TYPE_BACKWARD_MV: i32 = 0x2000;
pub const MB_TYPE_BIDIR_MV: i32 = 0x4000;
pub const MB_TYPE_SKIP: i32 = 0x8000;

pub const MV_DIR_FORWARD: i32 = 1;
pub const MV_DIR_BACKWARD: i32 = 2;
pub const MV_DIR_DIRECT: i32 = 4;

pub const MV_TYPE_16X16: i32 = 0;
pub const MV_TYPE_8X8: i32 = 1;

/// Picture type constants (`AVPictureType`).
pub const AV_PICTURE_TYPE_I: i32 = 1;
pub const AV_PICTURE_TYPE_P: i32 = 2;
pub const AV_PICTURE_TYPE_B: i32 = 3;

pub const _: () = {
    assert!(MB_TYPE_CBP != 0 && MB_TYPE_QUANT != 0);
};

/// `ff_h263_loop_filter_strength[32]`.
pub const H263_LOOP_FILTER_STRENGTH: [u8; 32] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11,
    12, 12, 12,
];

/// `BlockDSPContext` pixel layout for one 16x16 macroblock's six blocks.
///
/// Mirrors the FFmpeg `block_index[]` / `block_wrap[]` layout of
/// `ff_mpv_init_context_frame` + `ff_init_block_index`:
/// ```text
/// buffer = [b8_block(0..b8_array) | chroma(0..2*c_size)]
/// xy of block n = block_index[0] + offset[n]
///   luma:   block n at (x - S + (n&1)*2) + (y + (n>>1)) * b8_stride
///           where b8_stride = 2*mb_width + 1, stored in b8-block units
///   chroma: block 4 at chroma_base + (y + 1) * mb_stride + x - 1
///           block 5 at chroma_base + (y + mb_height + 2) * mb_stride + x - 1
///           mb_stride = mb_width + 1
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BlockLayout {
    pub b8_stride: i32,
    pub mb_stride: i32,
    pub mb_width: i32,
    pub mb_height: i32,
    /// block_index[0..6] for macroblock (x, y).
    pub block_index: [i32; 6],
}

impl BlockLayout {
    /// Compute `block_index[]` exactly as `ff_init_block_index`.
    pub fn new(mb_width: i32, mb_height: i32, x: i32, y: i32) -> Self {
        let b8_stride = mb_width * 2 + 1;
        let mb_stride = mb_width + 1;
        let mut bi = [0i32; 6];
        bi[0] = b8_stride * (y * 2) - 2 + x * 2;
        bi[1] = b8_stride * (y * 2) - 1 + x * 2;
        bi[2] = b8_stride * (y * 2 + 1) - 2 + x * 2;
        bi[3] = b8_stride * (y * 2 + 1) - 1 + x * 2;
        bi[4] = mb_stride * (y + 1) + b8_stride * mb_height * 2 + x - 1;
        bi[5] = mb_stride * (y + mb_height + 2) + b8_stride * mb_height * 2 + x - 1;
        Self {
            b8_stride,
            mb_stride,
            mb_width,
            mb_height,
            block_index: bi,
        }
    }

    /// `b8_stride * mb_height * 2` (suffix from `ff_init_block_index`).
    #[inline]
    pub fn b8_array_size(&self) -> i32 {
        self.b8_stride * self.mb_height * 2
    }

    /// `xy` of block `n` in the FFmpeg block-index layout for (x, y).
    #[inline]
    pub fn xy(&self, x: i32, y: i32, n: usize) -> i32 {
        let b8_stride = self.b8_stride;
        let mb_stride = self.mb_stride;
        let mb_height = self.mb_height;
        match n {
            0 => b8_stride * (y * 2) - 2 + x * 2,
            1 => b8_stride * (y * 2) - 1 + x * 2,
            2 => b8_stride * (y * 2 + 1) - 2 + x * 2,
            3 => b8_stride * (y * 2 + 1) - 1 + x * 2,
            4 => mb_stride * (y + 1) + b8_stride * mb_height * 2 + x - 1,
            _ => mb_stride * (y + mb_height + 2) + b8_stride * mb_height * 2 + x - 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_ff_init_block_index() {
        // QCIF: mb_width=11, mb_height=9
        let l = BlockLayout::new(11, 9, 3, 4);
        let mut bi = [0i32; 6];
        let b8 = 11 * 2 + 1;
        let mb = 11 + 1;
        bi[0] = b8 * 8 - 2 + 6;
        bi[1] = b8 * 8 - 1 + 6;
        bi[2] = b8 * 9 - 2 + 6;
        bi[3] = b8 * 9 - 1 + 6;
        bi[4] = mb * 5 + b8 * 18 + 3 - 1;
        bi[5] = mb * 15 + b8 * 18 + 3 - 1;
        assert_eq!(l.block_index, bi);
        for n in 0..6 {
            assert_eq!(l.xy(3, 4, n), bi[n]);
        }
    }
}
