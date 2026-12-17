//! Constant tables for the H.264 decoder.
//!
//! Ported from FFmpeg release/9.1 `libavcodec/h264data.c`, `h264_slice.c`
//! (scan tables), `h264_cavlc.c` (CAVLC VLC tables), `h264_ps.c`
//! (default scaling lists) and `h264_loopfilter.c` (deblocking tables).

// ---------------------------------------------------------------------------
// Scan orders (h264_slice.c / libavcodec/mathtables.c)
// ---------------------------------------------------------------------------

/// `ff_zigzag_scan` (libavcodec/mathtables.c).
pub(crate) const ZIGZAG_SCAN: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
pub(crate) const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// `field_scan[16+1]` (h264_slice.c).
pub(crate) const FIELD_SCAN: [u8; 16] = [
    0 + 0 * 4,
    0 + 1 * 4,
    1 + 0 * 4,
    0 + 2 * 4,
    0 + 3 * 4,
    1 + 1 * 4,
    1 + 2 * 4,
    1 + 3 * 4,
    2 + 0 * 4,
    2 + 1 * 4,
    2 + 2 * 4,
    2 + 3 * 4,
    3 + 0 * 4,
    3 + 1 * 4,
    3 + 2 * 4,
    3 + 3 * 4,
];

/// `field_scan8x8[64+1]` (h264_slice.c).
pub(crate) const FIELD_SCAN8X8: [u8; 64] = [
    0 + 0 * 8, 0 + 1 * 8, 0 + 2 * 8, 1 + 0 * 8, 1 + 1 * 8, 0 + 3 * 8, 0 + 4 * 8, 1 + 2 * 8, 2 + 0 * 8,
    1 + 3 * 8, 0 + 5 * 8, 0 + 6 * 8, 0 + 7 * 8, 1 + 4 * 8, 2 + 1 * 8, 3 + 0 * 8, 2 + 2 * 8, 1 + 5 * 8,
    1 + 6 * 8, 1 + 7 * 8, 2 + 3 * 8, 3 + 1 * 8, 4 + 0 * 8, 3 + 2 * 8, 2 + 4 * 8, 2 + 5 * 8, 2 + 6 * 8,
    2 + 7 * 8, 3 + 3 * 8, 4 + 1 * 8, 5 + 0 * 8, 4 + 2 * 8, 3 + 4 * 8, 3 + 5 * 8, 3 + 6 * 8, 3 + 7 * 8,
    4 + 3 * 8, 5 + 1 * 8, 6 + 0 * 8, 5 + 2 * 8, 4 + 4 * 8, 4 + 5 * 8, 4 + 6 * 8, 4 + 7 * 8, 5 + 3 * 8,
    6 + 1 * 8, 6 + 2 * 8, 5 + 4 * 8, 5 + 5 * 8, 5 + 6 * 8, 5 + 7 * 8, 6 + 3 * 8, 7 + 0 * 8, 7 + 1 * 8,
    6 + 4 * 8, 6 + 5 * 8, 6 + 6 * 8, 6 + 7 * 8, 7 + 2 * 8, 7 + 3 * 8, 7 + 4 * 8, 7 + 5 * 8, 7 + 6 * 8,
    7 + 7 * 8,
];

/// `field_scan8x8_cavlc[64+1]` (h264_slice.c).
pub(crate) const FIELD_SCAN8X8_CAVLC: [u8; 64] = [
    0 + 0 * 8, 1 + 1 * 8, 2 + 0 * 8, 0 + 7 * 8, 2 + 2 * 8, 2 + 3 * 8, 2 + 4 * 8, 3 + 3 * 8, 3 + 4 * 8,
    4 + 3 * 8, 4 + 4 * 8, 5 + 3 * 8, 5 + 5 * 8, 7 + 0 * 8, 6 + 6 * 8, 7 + 4 * 8, 0 + 1 * 8, 0 + 3 * 8,
    1 + 3 * 8, 1 + 4 * 8, 1 + 5 * 8, 3 + 1 * 8, 2 + 5 * 8, 4 + 1 * 8, 3 + 5 * 8, 5 + 1 * 8, 4 + 5 * 8,
    6 + 1 * 8, 5 + 6 * 8, 7 + 1 * 8, 6 + 7 * 8, 7 + 5 * 8, 0 + 2 * 8, 0 + 4 * 8, 0 + 5 * 8, 2 + 1 * 8,
    1 + 6 * 8, 4 + 0 * 8, 2 + 6 * 8, 5 + 0 * 8, 3 + 6 * 8, 6 + 0 * 8, 4 + 6 * 8, 6 + 2 * 8, 5 + 7 * 8,
    6 + 4 * 8, 7 + 2 * 8, 7 + 6 * 8, 1 + 0 * 8, 1 + 2 * 8, 0 + 6 * 8, 3 + 0 * 8, 1 + 7 * 8, 3 + 2 * 8,
    2 + 7 * 8, 4 + 2 * 8, 3 + 7 * 8, 5 + 2 * 8, 4 + 7 * 8, 5 + 4 * 8, 6 + 3 * 8, 6 + 5 * 8, 7 + 3 * 8,
    7 + 7 * 8,
];

/// `zigzag_scan8x8_cavlc[64+1]` (h264_slice.c).
pub(crate) const ZIGZAG_SCAN8X8_CAVLC: [u8; 64] = [
    0 + 0 * 8, 1 + 1 * 8, 1 + 2 * 8, 2 + 2 * 8, 4 + 1 * 8, 0 + 5 * 8, 3 + 3 * 8, 7 + 0 * 8, 3 + 4 * 8,
    1 + 7 * 8, 5 + 3 * 8, 6 + 3 * 8, 2 + 7 * 8, 6 + 4 * 8, 5 + 6 * 8, 7 + 5 * 8, 1 + 0 * 8, 2 + 0 * 8,
    0 + 3 * 8, 3 + 1 * 8, 3 + 2 * 8, 0 + 6 * 8, 4 + 2 * 8, 6 + 1 * 8, 2 + 5 * 8, 2 + 6 * 8, 6 + 2 * 8,
    5 + 4 * 8, 3 + 7 * 8, 7 + 3 * 8, 4 + 7 * 8, 7 + 6 * 8, 0 + 1 * 8, 3 + 0 * 8, 0 + 4 * 8, 4 + 0 * 8,
    2 + 3 * 8, 1 + 5 * 8, 5 + 1 * 8, 5 + 2 * 8, 1 + 6 * 8, 3 + 5 * 8, 7 + 1 * 8, 4 + 5 * 8, 4 + 6 * 8,
    7 + 4 * 8, 5 + 7 * 8, 6 + 7 * 8, 0 + 2 * 8, 2 + 1 * 8, 1 + 3 * 8, 5 + 0 * 8, 1 + 4 * 8, 2 + 4 * 8,
    6 + 0 * 8, 4 + 3 * 8, 0 + 7 * 8, 4 + 4 * 8, 7 + 2 * 8, 3 + 6 * 8, 5 + 5 * 8, 6 + 5 * 8, 6 + 6 * 8,
    7 + 7 * 8,
];

// ---------------------------------------------------------------------------
// Macroblock type descriptions (h264data.c)
// ---------------------------------------------------------------------------

/// `IMbInfo` (h264data.h).
#[derive(Clone, Copy)]
pub(crate) struct IMbInfo {
    pub typ: u32,
    pub pred_mode: i32,
    pub cbp: i32,
}

/// `PMbInfo` (h264data.h).
#[derive(Clone, Copy)]
pub(crate) struct PMbInfo {
    pub typ: u32,
    pub partition_count: i32,
}

// MB_TYPE_* flags (mpegutils.h + h264_parse.h).
pub(crate) const MB_TYPE_INTRA4X4: u32 = 1 << 0;
pub(crate) const MB_TYPE_INTRA16X16: u32 = 1 << 1;
pub(crate) const MB_TYPE_INTRA_PCM: u32 = 1 << 2;
pub(crate) const MB_TYPE_16X16: u32 = 1 << 3;
pub(crate) const MB_TYPE_16X8: u32 = 1 << 4;
pub(crate) const MB_TYPE_8X16: u32 = 1 << 5;
pub(crate) const MB_TYPE_8X8: u32 = 1 << 6;
pub(crate) const MB_TYPE_INTERLACED: u32 = 1 << 7;
pub(crate) const MB_TYPE_DIRECT2: u32 = 1 << 8;
pub(crate) const MB_TYPE_CODEC_SPECIFIC: u32 = 1 << 9;
pub(crate) const MB_TYPE_REF0: u32 = MB_TYPE_CODEC_SPECIFIC;
pub(crate) const MB_TYPE_CBP: u32 = 1 << 10;
pub(crate) const MB_TYPE_QUANT: u32 = 1 << 11;
pub(crate) const MB_TYPE_P0L0: u32 = 1 << 12;
pub(crate) const MB_TYPE_P1L0: u32 = 1 << 13;
pub(crate) const MB_TYPE_P0L1: u32 = 1 << 14;
pub(crate) const MB_TYPE_P1L1: u32 = 1 << 15;
pub(crate) const MB_TYPE_L0: u32 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub(crate) const MB_TYPE_L1: u32 = MB_TYPE_P0L1 | MB_TYPE_P1L1;
pub(crate) const MB_TYPE_L0L1: u32 = MB_TYPE_L0 | MB_TYPE_L1;
pub(crate) const MB_TYPE_SKIP: u32 = 1 << 17;
pub(crate) const MB_TYPE_8X8DCT: u32 = 0x0100_0000;

#[inline]
pub(crate) const fn is_intra4x4(a: u32) -> bool {
    a & MB_TYPE_INTRA4X4 != 0
}
#[inline]
pub(crate) const fn is_intra16x16(a: u32) -> bool {
    a & MB_TYPE_INTRA16X16 != 0
}
#[inline]
pub(crate) const fn is_intra(a: u32) -> bool {
    a & 7 != 0
}
#[inline]
pub(crate) const fn is_inter(a: u32) -> bool {
    a & (MB_TYPE_16X16 | MB_TYPE_16X8 | MB_TYPE_8X16 | MB_TYPE_8X8) != 0
}
#[inline]
pub(crate) const fn is_skip(a: u32) -> bool {
    a & MB_TYPE_SKIP != 0
}
#[inline]
pub(crate) const fn is_direct(a: u32) -> bool {
    a & MB_TYPE_DIRECT2 != 0
}
#[inline]
pub(crate) const fn is_intra_pcm(a: u32) -> bool {
    a & MB_TYPE_INTRA_PCM != 0
}
#[inline]
pub(crate) const fn is_sub_8x8(a: u32) -> bool {
    a & MB_TYPE_16X16 != 0 // note reused
}
#[inline]
pub(crate) const fn is_sub_8x4(a: u32) -> bool {
    a & MB_TYPE_16X8 != 0 // note reused
}
#[inline]
pub(crate) const fn is_sub_4x8(a: u32) -> bool {
    a & MB_TYPE_8X16 != 0 // note reused
}
#[inline]
pub(crate) const fn is_ref0(a: u32) -> bool {
    a & MB_TYPE_REF0 != 0
}
#[inline]
pub(crate) const fn is_16x16(a: u32) -> bool {
    a & MB_TYPE_16X16 != 0
}
#[inline]
pub(crate) const fn is_16x8(a: u32) -> bool {
    a & MB_TYPE_16X8 != 0
}
#[inline]
pub(crate) const fn is_8x16(a: u32) -> bool {
    a & MB_TYPE_8X16 != 0
}
#[inline]
pub(crate) const fn is_8x8(a: u32) -> bool {
    a & MB_TYPE_8X8 != 0
}
#[inline]
pub(crate) const fn is_8x8dct(a: u32) -> bool {
    a & MB_TYPE_8X8DCT != 0
}
#[inline]
pub(crate) const fn uses_list(a: u32, list: usize) -> bool {
    a & (MB_TYPE_P0L0 | MB_TYPE_P1L0) << (2 * list) != 0
}
#[inline]
pub(crate) const fn is_dir(a: u32, part: usize, list: usize) -> bool {
    a & MB_TYPE_P0L0 << (part + 2 * list) != 0
}

/// `ff_h264_i_mb_type_info[26]`.
pub(crate) const I_MB_TYPE_INFO: [IMbInfo; 26] = [
    IMbInfo { typ: MB_TYPE_INTRA4X4, pred_mode: -1, cbp: -1 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 0 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 0 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 0 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 0 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 16 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 16 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 16 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 16 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 32 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 32 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 32 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 32 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 15 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 15 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 15 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 15 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 31 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 31 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 31 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 31 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 2, cbp: 47 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 1, cbp: 47 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 0, cbp: 47 },
    IMbInfo { typ: MB_TYPE_INTRA16X16, pred_mode: 3, cbp: 47 },
    IMbInfo { typ: MB_TYPE_INTRA_PCM, pred_mode: -1, cbp: -1 },
];

/// `ff_h264_p_mb_type_info[5]`.
pub(crate) const P_MB_TYPE_INFO: [PMbInfo; 5] = [
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 4 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_REF0, partition_count: 4 },
];

/// `ff_h264_p_sub_mb_type_info[4]`.
pub(crate) const P_SUB_MB_TYPE_INFO: [PMbInfo; 4] = [
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0, partition_count: 4 },
];

/// `ff_h264_b_mb_type_info[23]`.
pub(crate) const B_MB_TYPE_INFO: [PMbInfo; 23] = [
    PMbInfo { typ: MB_TYPE_DIRECT2 | MB_TYPE_L0L1, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L1, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 4 },
];

/// `ff_h264_b_sub_mb_type_info[13]`.
pub(crate) const B_SUB_MB_TYPE_INFO: [PMbInfo; 13] = [
    PMbInfo { typ: MB_TYPE_DIRECT2, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L1, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1, partition_count: 1 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_16X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 2 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P1L0, partition_count: 4 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L1 | MB_TYPE_P1L1, partition_count: 4 },
    PMbInfo { typ: MB_TYPE_8X8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1, partition_count: 4 },
];

/// `ff_h264_golomb_to_intra4x4_cbp[48]`.
pub(crate) const GOLOMB_TO_INTRA4X4_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// `ff_h264_golomb_to_inter_cbp[48]`.
pub(crate) const GOLOMB_TO_INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// `ff_h264_chroma_dc_scan[4]`.
pub(crate) const CHROMA_DC_SCAN: [u8; 4] = [0, 16, 32, 48];

/// `ff_h264_mb_sizes[4]`: bytes (8-bit samples) per macroblock per chroma format.
pub(crate) const MB_SIZES: [usize; 4] = [256, 512, 768, 768];

// ---------------------------------------------------------------------------
// Dequantisation (h264data.c)
// ---------------------------------------------------------------------------

/// `ff_h264_dequant4_coeff_init[6][3]`.
pub(crate) const DEQUANT4_COEFF_INIT: [[u8; 3]; 6] =
    [[10, 13, 16], [11, 14, 18], [13, 16, 20], [14, 18, 23], [16, 20, 25], [18, 23, 29]];

/// `ff_h264_dequant8_coeff_init_scan[16]`.
pub(crate) const DEQUANT8_COEFF_INIT_SCAN: [u8; 16] =
    [0, 3, 4, 3, 3, 1, 5, 1, 4, 5, 2, 5, 3, 1, 5, 1];

/// `ff_h264_dequant8_coeff_init[6][6]`.
pub(crate) const DEQUANT8_COEFF_INIT: [[u8; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// `QP_MAX_NUM` (h264.h): `51 + 6*6`.
pub(crate) const QP_MAX_NUM: usize = 51 + 6 * 6;

// ---------------------------------------------------------------------------
// Default scaling lists (h264_ps.c)
// ---------------------------------------------------------------------------

pub(crate) const DEFAULT_SCALING4: [[u8; 16]; 2] = [
    [6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42],
    [10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34],
];

pub(crate) const DEFAULT_SCALING8: [[u8; 64]; 2] = [
    [
        6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13, 16, 18, 23, 25, 27, 29,
        31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33,
        36, 38, 25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    ],
    [
        9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15, 17, 19, 21, 22, 24, 25,
        27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28,
        30, 32, 22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    ],
];

// ---------------------------------------------------------------------------
// CAVLC VLC tables (h264_cavlc.c)
// ---------------------------------------------------------------------------

/// `coeff_token_len[4][4*17]`; symbol = `4*total_coeff + trailing_ones`.
pub(crate) const COEFF_TOKEN_LEN: [[u8; 68]; 4] = [
    [
        1, 0, 0, 0, 6, 2, 0, 0, 8, 6, 3, 0, 9, 8, 7, 5, 10, 9, 8, 6, 11, 10, 9, 7, 13, 11, 10, 8,
        13, 13, 11, 9, 13, 13, 13, 10, 14, 14, 13, 11, 14, 14, 14, 13, 15, 15, 14, 14, 15, 15, 15,
        14, 16, 15, 15, 15, 16, 16, 16, 15, 16, 16, 16, 16, 16, 16, 16, 16,
    ],
    [
        2, 0, 0, 0, 6, 2, 0, 0, 6, 5, 3, 0, 7, 6, 6, 4, 8, 6, 6, 4, 8, 7, 7, 5, 9, 8, 8, 6, 11, 9,
        9, 6, 11, 11, 11, 7, 12, 11, 11, 9, 12, 12, 12, 11, 12, 12, 12, 11, 13, 13, 13, 12, 13, 13,
        13, 13, 13, 14, 13, 13, 14, 14, 14, 13, 14, 14, 14, 14,
    ],
    [
        4, 0, 0, 0, 6, 4, 0, 0, 6, 5, 4, 0, 6, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 6, 6, 4, 7, 6,
        6, 4, 8, 7, 7, 5, 8, 8, 7, 6, 9, 8, 8, 7, 9, 9, 8, 8, 9, 9, 9, 8, 10, 9, 9, 9, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 10,
    ],
    [
        6, 0, 0, 0, 6, 6, 0, 0, 6, 6, 6, 0, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6,
    ],
];

/// `coeff_token_bits[4][4*17]`.
pub(crate) const COEFF_TOKEN_BITS: [[u16; 68]; 4] = [
    [
        1, 0, 0, 0, 5, 1, 0, 0, 7, 4, 1, 0, 7, 6, 5, 3, 7, 6, 5, 3, 7, 6, 5, 4, 15, 6, 5, 4, 11,
        14, 5, 4, 8, 10, 13, 4, 15, 14, 9, 4, 11, 10, 13, 12, 15, 14, 9, 12, 11, 10, 13, 8, 15, 1,
        9, 12, 11, 14, 13, 8, 7, 10, 9, 12, 4, 6, 5, 8,
    ],
    [
        3, 0, 0, 0, 11, 2, 0, 0, 7, 7, 3, 0, 7, 10, 9, 5, 7, 6, 5, 4, 4, 6, 5, 6, 7, 6, 5, 8, 15,
        6, 5, 4, 11, 14, 13, 4, 15, 10, 9, 4, 11, 14, 13, 12, 8, 10, 9, 8, 15, 14, 13, 12, 11, 10,
        9, 12, 7, 11, 6, 8, 9, 8, 10, 1, 7, 6, 5, 4,
    ],
    [
        15, 0, 0, 0, 15, 14, 0, 0, 11, 15, 13, 0, 8, 12, 14, 12, 15, 10, 11, 11, 11, 8, 9, 10, 9,
        14, 13, 9, 8, 10, 9, 8, 15, 14, 13, 13, 11, 14, 10, 12, 15, 10, 13, 12, 11, 14, 9, 12, 8,
        10, 13, 8, 13, 7, 9, 12, 9, 12, 11, 10, 5, 8, 7, 6, 1, 4, 3, 2,
    ],
    [
        3, 0, 0, 0, 0, 1, 0, 0, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
        45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    ],
];

/// `chroma_dc_coeff_token_len[4*5]`; symbol = `4*total_coeff + trailing_ones`.
pub(crate) const CHROMA_DC_COEFF_TOKEN_LEN: [u8; 20] =
    [2, 0, 0, 0, 6, 1, 0, 0, 6, 6, 3, 0, 6, 7, 7, 6, 6, 8, 8, 7];

/// `chroma_dc_coeff_token_bits[4*5]`.
pub(crate) const CHROMA_DC_COEFF_TOKEN_BITS: [u8; 20] =
    [1, 0, 0, 0, 7, 1, 0, 0, 4, 6, 1, 0, 3, 3, 2, 5, 2, 3, 2, 0];

/// `total_zeros_len[15][16]` (row `total_coeff-1`).
pub(crate) const TOTAL_ZEROS_LEN: [[u8; 16]; 15] = [
    [1, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 9],
    [3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6, 6, 6, 0],
    [4, 3, 3, 3, 4, 4, 3, 3, 4, 5, 5, 6, 5, 6, 0, 0],
    [5, 3, 4, 4, 3, 3, 3, 4, 3, 4, 5, 5, 5, 0, 0, 0],
    [4, 4, 4, 3, 3, 3, 3, 3, 4, 5, 4, 5, 0, 0, 0, 0],
    [6, 5, 3, 3, 3, 3, 3, 3, 4, 3, 6, 0, 0, 0, 0, 0],
    [6, 5, 3, 3, 3, 2, 3, 4, 3, 6, 0, 0, 0, 0, 0, 0],
    [6, 4, 5, 3, 2, 2, 3, 3, 6, 0, 0, 0, 0, 0, 0, 0],
    [6, 6, 4, 2, 2, 3, 2, 5, 0, 0, 0, 0, 0, 0, 0, 0],
    [5, 5, 3, 2, 2, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 4, 3, 3, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [4, 4, 2, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

/// `total_zeros_bits[15][16]`.
pub(crate) const TOTAL_ZEROS_BITS: [[u8; 16]; 15] = [
    [1, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1],
    [7, 6, 5, 4, 3, 5, 4, 3, 2, 3, 2, 3, 2, 1, 0, 0],
    [5, 7, 6, 5, 4, 3, 4, 3, 2, 3, 2, 1, 1, 0, 0, 0],
    [3, 7, 5, 4, 6, 5, 4, 3, 3, 2, 2, 1, 0, 0, 0, 0],
    [5, 4, 3, 7, 6, 5, 4, 3, 2, 1, 1, 0, 0, 0, 0, 0],
    [1, 1, 7, 6, 5, 4, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0],
    [1, 1, 5, 4, 3, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 3, 3, 2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 2, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

/// `chroma_dc_total_zeros_len[3][4]` (row `total_coeff-1`).
pub(crate) const CHROMA_DC_TOTAL_ZEROS_LEN: [[u8; 4]; 3] =
    [[1, 2, 3, 3], [1, 2, 2, 0], [1, 1, 0, 0]];

/// `chroma_dc_total_zeros_bits[3][4]`.
pub(crate) const CHROMA_DC_TOTAL_ZEROS_BITS: [[u8; 4]; 3] =
    [[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]];

/// `run_len[7][16]` (row `min(zeros_left,7)-1`).
pub(crate) const RUN_LEN: [[u8; 16]; 7] = [
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0],
];

/// `run_bits[7][16]`.
pub(crate) const RUN_BITS: [[u8; 16]; 7] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 2, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [3, 0, 1, 3, 2, 5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
];

// ---------------------------------------------------------------------------
// Deblocking strength tables (h264_loopfilter.c)
// ---------------------------------------------------------------------------

/// `alpha_table[52*3]`.
/// `alpha_table[52*3]`.
pub(crate) const ALPHA_TABLE: [u8; 52 * 3] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13,
    15, 17, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63,
    71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
];

/// `beta_table[52*3]`.
/// `beta_table[52*3]`.
pub(crate) const BETA_TABLE: [u8; 52 * 3] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
    12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
];

/// `tc0_table[52*3][4]`.
/// `tc0_table[52*3][4]`.
pub(crate) const TC0_TABLE: [[i8; 4]; 52 * 3] = [
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 0],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 0, 1],
    [-1, 0, 1, 1],
    [-1, 0, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 1],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 1, 2],
    [-1, 1, 2, 3],
    [-1, 1, 2, 3],
    [-1, 2, 2, 3],
    [-1, 2, 2, 4],
    [-1, 2, 3, 4],
    [-1, 2, 3, 4],
    [-1, 3, 3, 5],
    [-1, 3, 4, 6],
    [-1, 3, 4, 6],
    [-1, 4, 5, 7],
    [-1, 4, 5, 8],
    [-1, 4, 6, 9],
    [-1, 5, 7, 10],
    [-1, 6, 8, 11],
    [-1, 6, 8, 13],
    [-1, 7, 10, 14],
    [-1, 8, 11, 16],
    [-1, 9, 12, 18],
    [-1, 10, 13, 20],
    [-1, 11, 15, 23],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
    [-1, 13, 17, 25],
];

// ---------------------------------------------------------------------------
// Intra prediction modes (h264pred.h)
// ---------------------------------------------------------------------------

pub(crate) const VERT_PRED: usize = 0;
pub(crate) const HOR_PRED: usize = 1;
pub(crate) const DC_PRED: usize = 2;
pub(crate) const DIAG_DOWN_LEFT_PRED: usize = 3;
pub(crate) const DIAG_DOWN_RIGHT_PRED: usize = 4;
pub(crate) const VERT_RIGHT_PRED: usize = 5;
pub(crate) const HOR_DOWN_PRED: usize = 6;
pub(crate) const VERT_LEFT_PRED: usize = 7;
pub(crate) const HOR_UP_PRED: usize = 8;
pub(crate) const LEFT_DC_PRED: usize = 9;
pub(crate) const TOP_DC_PRED: usize = 10;
pub(crate) const DC_128_PRED: usize = 11;

pub(crate) const DC_PRED8X8: usize = 0;
pub(crate) const HOR_PRED8X8: usize = 1;
pub(crate) const VERT_PRED8X8: usize = 2;
pub(crate) const PLANE_PRED8X8: usize = 3;
pub(crate) const LEFT_DC_PRED8X8: usize = 4;
pub(crate) const TOP_DC_PRED8X8: usize = 5;
pub(crate) const DC_128_PRED8X8: usize = 6;
pub(crate) const ALZHEIMER_DC_L0T_PRED8X8: usize = 7;
pub(crate) const ALZHEIMER_DC_0LT_PRED8X8: usize = 8;
pub(crate) const ALZHEIMER_DC_L00_PRED8X8: usize = 9;
pub(crate) const ALZHEIMER_DC_0L0_PRED8X8: usize = 10;

pub(crate) const PART_NOT_AVAILABLE: i8 = -2;
pub(crate) const LIST_NOT_USED: i8 = -1;
